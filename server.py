#!/usr/bin/env python3
"""Brush Studio - paint over a watermark in a video and remove it on CPU.

Backend:
  * serves the editor UI (web/)
  * serves video frames for the preview and timeline
  * stores brush marks (strokes) per frame; a mark carries to all later frames
  * previews / exports: copy real pixels from nearby frames (temporal fill),
    then LaMa inpainting for what is left; audio is copied from the source
  * optional mask tracking follows a moving watermark frame by frame
  * stdlib HTTP server + OpenCV + the repo's LaMa adapter (no extra packages)
"""

import hashlib
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import urlopen

import cv2
import numpy as np

STUDIO_DIR = Path(__file__).resolve().parent
# Fallback paths when the app is run inside the original source tree. The
# standalone package has its own lama_inpaint/ and assets/ next to this file.
REPO = STUDIO_DIR.parent / "repo"
DATA = Path(os.environ.get("BRUSH_STUDIO_DATA") or (STUDIO_DIR / "data")).expanduser()
WEB = STUDIO_DIR / "web"
SAMPLE = STUDIO_DIR / "assets" / "clip-pre.mp4"
if not SAMPLE.is_file():
    SAMPLE = REPO / "assets" / "clip-pre.mp4"
ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

sys.path.insert(0, str(STUDIO_DIR))
if (REPO / "lama_inpaint").is_dir():
    sys.path.append(str(REPO))


def find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


FFMPEG = find_ffmpeg()

# ---------------------------------------------------------------------------
# LaMa model (lazy, shared, one inference at a time)
# ---------------------------------------------------------------------------

_lama = None
_model_lock = threading.Lock()
_infer_lock = threading.Lock()


def get_lama():
    global _lama
    with _model_lock:
        if _lama is None:
            from lama_inpaint.runtime import LamaInpaint
            _lama = LamaInpaint("auto")  # MPS on Apple Silicon, CUDA if available, else CPU
        return _lama


def get_device_label():
    """Return a short label for the active inference device."""
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# SAM2 model (lazy, shared — one inference at a time via _infer_lock)
# ---------------------------------------------------------------------------

_sam2_predictor = None
_sam2_lock = threading.Lock()
SAM2_CKPT = Path(__file__).parent / "checkpoints" / "sam2.1_hiera_tiny.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_t"
SAM2_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
SAM2_SIZE = 156008466
SAM2_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
_sam2_download_lock = threading.Lock()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sam2_checkpoint_ok(path=SAM2_CKPT):
    """True only for the exact official SAM2 checkpoint (size + SHA-256)."""
    try:
        return (
            path.is_file()
            and path.stat().st_size == SAM2_SIZE
            and _file_sha256(path) == SAM2_SHA256
        )
    except OSError:
        return False


def ensure_sam2_checkpoint():
    """Return True when the verified SAM2 checkpoint is on disk.

    Downloads it once when it is missing or does not match the pinned
    checksum. Set BRUSH_STUDIO_NO_DOWNLOAD=1 to forbid the download.
    """
    if _sam2_checkpoint_ok():
        return True
    with _sam2_download_lock:
        if _sam2_checkpoint_ok():
            return True
        if os.environ.get("BRUSH_STUDIO_NO_DOWNLOAD") == "1":
            print("SAM2 checkpoint missing and downloads are disabled", flush=True)
            return False
        tmp = SAM2_CKPT.with_name(SAM2_CKPT.name + ".tmp")
        try:
            SAM2_CKPT.parent.mkdir(parents=True, exist_ok=True)
            ctx = None
            flag = os.environ.get("BRUSH_STUDIO_INSECURE_TLS", "").strip().lower()
            if flag in ("1", "true", "yes", "on"):
                ctx = ssl._create_unverified_context()
            print("Downloading SAM2 checkpoint (~156 MB) ...", flush=True)
            with urlopen(SAM2_URL, timeout=60, context=ctx) as response, open(tmp, "wb") as stream:
                shutil.copyfileobj(response, stream, 1024 * 1024)
            if not _sam2_checkpoint_ok(tmp):
                print("SAM2 checkpoint failed size/checksum check", flush=True)
                tmp.unlink(missing_ok=True)
                return False
            os.replace(tmp, SAM2_CKPT)
            print("SAM2 checkpoint ready", flush=True)
            return True
        except Exception as exc:
            print(f"SAM2 checkpoint download failed: {exc}", flush=True)
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False


def get_sam2():
    global _sam2_predictor
    with _sam2_lock:
        if _sam2_predictor is None:
            if not ensure_sam2_checkpoint():
                return None
            try:
                import torch
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
                dev = "mps" if torch.backends.mps.is_available() else \
                      "cuda" if torch.cuda.is_available() else "cpu"
                model = build_sam2(SAM2_CONFIG, str(SAM2_CKPT), device=dev)
                _sam2_predictor = SAM2ImagePredictor(model)
                print(f"SAM2 tiny ready on {dev}", flush=True)
            except Exception as exc:
                print(f"SAM2 not available: {exc}", flush=True)
                return None
        return _sam2_predictor


def sam2_segment(frame_bgr, x_norm, y_norm):
    """
    Run SAM2 on one BGR frame given a normalised click point (0-1).
    Returns a dict with:
      - mask_rle: run-length encoded mask rows as list of [col, length] pairs
      - bbox: {x1,y1,x2,y2} tight bounding box around the mask
      - score: SAM2 confidence
    or raises RuntimeError if SAM2 unavailable.
    """
    predictor = get_sam2()
    if predictor is None:
        raise RuntimeError("SAM2 model is not available — see the server log")

    import numpy as np
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    px = float(x_norm) * w
    py = float(y_norm) * h

    with _infer_lock:
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[px, py]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )

    # Pick highest-confidence mask
    best = int(np.argmax(scores))
    mask = masks[best].astype(np.uint8)   # H×W  0/1

    # Tight bounding box
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = (int(np.where(rows)[0][0]),  int(np.where(rows)[0][-1]))  if rows.any() else (0, h-1)
    cmin, cmax = (int(np.where(cols)[0][0]),  int(np.where(cols)[0][-1]))  if cols.any() else (0, w-1)

    # Encode mask as a simple list of filled rows for the frontend
    # Each entry: [row_norm, x1_norm, x2_norm]  (all 0-1)
    rows_data = []
    for r in range(rmin, rmax + 1):
        run = np.where(mask[r])[0]
        if len(run) == 0:
            continue
        rows_data.append([
            round(r / h, 5),
            round(int(run[0])  / w, 5),
            round(int(run[-1]) / w, 5),
        ])

    return {
        "score":  round(float(scores[best]), 4),
        "bbox":   {"x1": cmin, "y1": rmin, "x2": cmax, "y2": rmax,
                   "nx1": round(cmin/w, 5), "ny1": round(rmin/h, 5),
                   "nx2": round(cmax/w, 5), "ny2": round(rmax/h, 5)},
        "rows":   rows_data,          # sparse row-by-row mask representation
        "width":  w,
        "height": h,
    }


def sam2_box_mask(frame_bgr, box):
    """Segment one object with a SAM2 box prompt (x0, y0, x1, y1 pixels).

    Returns (mask_uint8 HxW, score) or None when SAM2 is not available.
    """
    predictor = get_sam2()
    if predictor is None:
        return None
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]
    x0 = max(0.0, min(w - 2.0, x0))
    y0 = max(0.0, min(h - 2.0, y0))
    x1 = max(x0 + 1.0, min(w - 1.0, x1))
    y1 = max(y0 + 1.0, min(h - 1.0, y1))
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with _infer_lock:
        predictor.set_image(rgb)
        masks, scores, _ = predictor.predict(
            box=np.array([x0, y0, x1, y1], dtype=np.float32),
            multimask_output=False,
        )
    mask = np.asarray(masks).reshape(-1, h, w)[0]
    mask = (mask > 0.5).astype(np.uint8) * 255
    score = float(np.asarray(scores).reshape(-1)[0])
    return mask, score


def inpaint(frame_bgr, mask):
    """Inpaint a BGR uint8 frame with a binary mask. Returns BGR uint8."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with _infer_lock:
        result = get_lama()(rgb, mask)
    if result.dtype != np.uint8:
        result = np.clip(result, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(result)


def fill_frame(frame_bgr, mask, neighbors=None, use_temporal=True):
    """Fill the mask with the real background, then LaMa for what is left.

    1. Copy real pixels from nearby frames where the watermark hides them
       (temporal fill). These are the true background pixels, not a blur.
    2. Inpaint only the pixels that no nearby frame can supply.

    A still mark sits on the same pixels in every frame, so nearby frames
    cannot show what is behind it. With `use_temporal=False` the whole mask
    goes straight to LaMa.
    """
    if not mask.any():
        return frame_bgr
    if neighbors and use_temporal:
        from lama_inpaint.temporal import temporal_fill

        # Only a neighbour whose mark does not cover the whole current mark can
        # show real pixels behind it. A still mark has none: skip the work.
        target = mask > 0
        sources = [(nb, nbm) for nb, nbm in neighbors if np.any(target & (nbm <= 0))]
        if sources:
            out, remaining = temporal_fill(frame_bgr, mask, sources)
            if not remaining.any():
                return out
            return inpaint(out, remaining)
    return inpaint(frame_bgr, mask)


# Frame offsets (both sides) used to look for the hidden background.
JOB_NEIGHBORS = (1, 2, 3, 4, 6, 8, 12)
JOB_NEIGHBORS_BIG = (1, 2, 3, 5, 8)


def neighbor_offsets(width, height):
    """Offsets that fit into memory for this frame size."""
    return JOB_NEIGHBORS_BIG if width * height > 1920 * 1080 else JOB_NEIGHBORS


# ---------------------------------------------------------------------------
# Sessions, metadata and strokes
# ---------------------------------------------------------------------------

SID_RE = re.compile(r"^[a-f0-9]{12}$")
_sessions_lock = threading.Lock()
JOBS = {}
_job_lock = threading.Lock()

_MEM_FRAMES = OrderedDict()
_MEM_LOCK = threading.Lock()
_MEM_MAX = 240


def sdir(sid):
    if not SID_RE.match(sid or ""):
        return None
    d = DATA / sid
    return d if d.is_dir() else None


def read_meta(sid):
    d = sdir(sid)
    if d is None:
        return None
    try:
        return json.loads((d / "meta.json").read_text())
    except Exception:
        return None


def read_strokes(sid):
    d = sdir(sid)
    if d is None:
        return []
    try:
        data = json.loads((d / "strokes.json").read_text())
        return data.get("strokes", [])
    except Exception:
        return []


def write_strokes(sid, strokes):
    d = sdir(sid)
    tmp = d / "strokes.json.tmp"
    tmp.write_text(json.dumps({"strokes": strokes}))
    os.replace(tmp, d / "strokes.json")


def clean_strokes(payload, frames):
    if not isinstance(payload, list):
        raise ValueError("strokes must be a list")
    if len(payload) > 2000:
        raise ValueError("too many strokes")
    out = []
    for s in payload:
        if not isinstance(s, dict):
            raise ValueError("bad stroke")
        frame = int(s.get("frame", 0))
        size = float(s.get("size", 0.05))
        size = min(0.6, max(0.002, size))
        pts = s.get("points")
        if not isinstance(pts, list) or not (1 <= len(pts) <= 4000):
            raise ValueError("bad stroke points")
        cpts = []
        for p in pts:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                raise ValueError("bad point")
            x = min(1.0, max(0.0, float(p[0])))
            y = min(1.0, max(0.0, float(p[1])))
            cpts.append([round(x, 5), round(y, 5)])
        sid_ = str(s.get("id", ""))[:40] or uuid.uuid4().hex[:8]
        out.append(
            {
                "id": sid_,
                "frame": max(0, min(frames - 1, frame)),
                "size": round(size, 5),
                "points": cpts,
            }
        )
    return out


def build_mask(strokes, frame, width, height):
    """Mask for `frame`: union of every stroke that starts at or before it."""
    mask = np.zeros((height, width), np.uint8)
    for s in strokes:
        if int(s.get("frame", 0)) > frame:
            continue
        pts = s.get("points") or []
        if not pts:
            continue
        thickness = max(1, int(round(float(s.get("size", 0.05)) * width)))
        radius = max(1, thickness // 2)
        xy = [
            (int(round(p[0] * (width - 1))), int(round(p[1] * (height - 1))))
            for p in pts
        ]
        for p in xy:
            cv2.circle(mask, p, radius, 255, -1)
        for a, b in zip(xy, xy[1:]):
            cv2.line(mask, a, b, 255, thickness, cv2.LINE_8)
    return mask


def strokes_signature(strokes, meta):
    """Short fingerprint of the marks; the track cache is rebuilt when it changes."""
    payload = json.dumps(strokes, sort_keys=True, separators=(",", ":"))
    payload += f"|{meta['width']}x{meta['height']}|{meta['frames']}|track4"
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def read_track(sid):
    d = sdir(sid)
    if d is None:
        return None
    try:
        return json.loads((d / "track.json").read_text())
    except Exception:
        return None


def ensure_track(sid, meta, strokes, on_stage=None):
    """Follow the mark drawn at the first mark frame through the rest of the video.

    The result is cached in the session (track.json) and rebuilt when the
    marks change. Returns the track dict, or None when tracking is not
    possible (no marks, unreadable video, empty mask).
    """
    if not strokes:
        return None
    sig = strokes_signature(strokes, meta)
    track = read_track(sid)
    if track is not None and track.get("sig") == sig:
        return track
    if on_stage:
        on_stage("tracking")
    d = sdir(sid)
    width, height, n = meta["width"], meta["height"], meta["frames"]
    start = max(0, min(n - 1, min(int(s.get("frame", 0)) for s in strokes)))
    cap = cv2.VideoCapture(str(d / meta["source"]))
    track = None
    if cap.isOpened():
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            ok, first = cap.read()
            if not ok:
                first = None
            start_mask = build_mask(strokes, start, width, height)
            state = {"idx": start, "frame": first}

            def read_frame(idx):
                if idx == state["idx"]:
                    return state["frame"]
                if idx != state["idx"] + 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok2, fr = cap.read()
                if not ok2:
                    state["idx"], state["frame"] = idx, None
                    return None
                state["idx"], state["frame"] = idx, fr
                return fr

            from lama_inpaint.tracking import track_mask

            track = track_mask(read_frame, n, start, start_mask)
        except Exception as exc:
            print(f"watermark tracking failed: {exc}", flush=True)
            track = None
        finally:
            cap.release()
    if track is None:
        if on_stage:
            on_stage("filling")
        return None
    track["sig"] = sig
    try:
        _write_atomic(d / "track.json", json.dumps(track).encode())
    except OSError:
        pass
    if on_stage:
        on_stage("filling")
    return track


def mask_for_frame(meta, strokes, track, frame):
    """Watermark mask at `frame`: tracked position when available, else static."""
    w, h = meta["width"], meta["height"]
    start = int(track.get("start", 0)) if track else 0
    if track and frame >= start:
        pos = (track.get("boxes") or {}).get(str(frame))
        if pos is not None:
            from lama_inpaint.tracking import decode_runs, soft_mask
            mask = decode_runs(track.get("runs") or [], int(pos[0]), int(pos[1]), w, h)
            # A mark that moved from its painted spot is often soft-edged
            # (motion blur), so its mask grows a little; a still mark keeps
            # the painted size exactly.
            shape = track.get("shape") or {}
            sx, sy = int(shape.get("x", pos[0])), int(shape.get("y", pos[1]))
            if abs(int(pos[0]) - sx) + abs(int(pos[1]) - sy) > 3:
                score = (track.get("scores") or {}).get(str(frame))
                mask = soft_mask(mask, shape, score)
            # Marks painted on a later frame add their own static region.
            extra = [s for s in strokes if start < int(s.get("frame", 0)) <= frame]
            if extra:
                np.maximum(mask, build_mask(extra, frame, w, h), out=mask)
            return mask
    return build_mask(strokes, frame, w, h)


def temporal_ok(track, frame):
    """Temporal fill needs a crisp moved mark. A blurred or blooming mark at
    `frame` has no clear edge, so LaMa fills it alone."""
    if track is None:
        return False
    from lama_inpaint.tracking import soft_mark

    return not soft_mark(track, frame)


def track_moves(track):
    """True when the tracked mark changes position by more than 2 pixels."""
    boxes = (track or {}).get("boxes") or {}
    # A frame where the tracker found nothing has no position (None).
    values = [v for v in boxes.values() if v]
    if len(values) < 2:
        return False
    xs = [int(v[0]) for v in values]
    ys = [int(v[1]) for v in values]
    return max(xs) - min(xs) > 2 or max(ys) - min(ys) > 2


def probe_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frames <= 0:
        frames = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            frames += 1
            if frames > 2_000_000:
                break
    cap.release()
    if width <= 0 or height <= 0 or frames <= 0:
        return None
    if fps <= 0 or fps > 480:
        fps = 30.0
    return {
        "width": width,
        "height": height,
        "frames": frames,
        "fps": round(float(fps), 4),
        "duration": round(frames / float(fps), 3),
    }


def create_session(src_path, name, ext):
    if ext not in ALLOWED_EXT:
        ext = ".mp4"
    info = probe_video(src_path)
    if info is None:
        return None
    sid = uuid.uuid4().hex[:12]
    d = DATA / sid
    d.mkdir(parents=True, exist_ok=True)
    os.replace(src_path, d / ("source" + ext))
    meta = {
        "id": sid,
        "name": name,
        "source": "source" + ext,
        "created": time.time(),
        **info,
    }
    (d / "meta.json").write_text(json.dumps(meta))
    write_strokes(sid, [])
    return meta


def detect_watermark(sid, sample_frames=8):
    """
    Auto-detect a bright, static logo or sparkle watermark anywhere in the frame.
    Uses temporal consistency: a watermark pixel is bright in EVERY sampled frame;
    background pixels vary. Returns normalised bbox (0-1) or None if not found.
    """
    meta = read_meta(sid)
    if meta is None:
        return None
    d = sdir(sid)
    width, height = meta["width"], meta["height"]
    n = meta["frames"]

    cap = cv2.VideoCapture(str(d / meta["source"]))
    if not cap.isOpened():
        return None

    indices = [int(i * (n - 1) / max(sample_frames - 1, 1)) for i in range(sample_frames)]
    brightness_stack = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        brightness_stack.append(grey)

    cap.release()
    if len(brightness_stack) < 3:
        return None

    stack = np.stack(brightness_stack, axis=0)   # shape: (T, H, W)

    # Watermark pixels are both bright AND stable (low std across frames).
    # Background/clothing pixels vary as the person moves.
    mean_g = stack.mean(axis=0)
    std_g  = stack.std(axis=0)

    std_norm  = std_g  / (std_g.max()  + 1e-6)
    mean_norm = mean_g / (mean_g.max() + 1e-6)

    # High score = bright + not varying
    static_bright = mean_norm * (1.0 - std_norm)

    # Also require local contrast — eliminates flat bright regions like grey walls
    blur = cv2.GaussianBlur(mean_g, (51, 51), 0)
    local_contrast = np.clip(mean_g - blur, 0, 255) / 255.0

    score = static_bright * local_contrast

    # Keep only the top 2% most distinctive pixels
    thresh = float(np.percentile(score, 98))
    if thresh <= 0:
        return None
    binary = (score >= thresh).astype(np.uint8)

    # Close small gaps within the watermark shape
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    n_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels < 2:
        return None

    # Score each component: prefer high score density, penalise huge blobs.
    # A 4-pointed sparkle is tall and thin — don't filter purely on size.
    best = None
    best_score = -1.0
    max_area = width * height * 0.05
    for i in range(1, n_labels):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        ca = int(stats[i, cv2.CC_STAT_AREA])
        # Hard cap: no single dimension > 35% of the frame, area <= 5% of the frame
        if cw > width * 0.35 or ch > height * 0.35 or ca > max_area:
            continue
        cx = int(stats[i, cv2.CC_STAT_LEFT])
        cy = int(stats[i, cv2.CC_STAT_TOP])
        # Mean score within the component bounding box
        region_score = float(score[cy:cy+ch, cx:cx+cw].mean())
        if region_score > best_score:
            best_score = region_score
            best = i

    if best is None:
        return None

    x = int(stats[best, cv2.CC_STAT_LEFT])
    y = int(stats[best, cv2.CC_STAT_TOP])
    w = int(stats[best, cv2.CC_STAT_WIDTH])
    h = int(stats[best, cv2.CC_STAT_HEIGHT])

    pad = 25
    abs_x1 = int(max(0,     x - pad))
    abs_y1 = int(max(0,     y - pad))
    abs_x2 = int(min(width,  x + w + pad))
    abs_y2 = int(min(height, y + h + pad))

    return {
        "x1": abs_x1, "y1": abs_y1,
        "x2": abs_x2, "y2": abs_y2,
        "nx":  round(abs_x1 / width,  5),
        "ny":  round(abs_y1 / height, 5),
        "nw":  round((abs_x2 - abs_x1) / width,  5),
        "nh":  round((abs_y2 - abs_y1) / height, 5),
        "confidence": round(float(score[y:y+h, x:x+w].mean()), 4),
    }


# ---------------------------------------------------------------------------
# Frames for the UI
# ---------------------------------------------------------------------------


def _write_atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp" + uuid.uuid4().hex[:6])
    tmp.write_bytes(data)
    os.replace(tmp, path)


def frame_jpeg(sid, idx, width=720, quality=86):
    meta = read_meta(sid)
    if meta is None:
        return None
    n = meta["frames"]
    if idx < 0 or idx >= n:
        return None
    width = max(64, min(int(width), meta["width"]))
    key = (sid, idx, width, quality)
    with _MEM_LOCK:
        if key in _MEM_FRAMES:
            _MEM_FRAMES.move_to_end(key)
            return _MEM_FRAMES[key]
    d = sdir(sid)
    cache_dir = d / "cache"
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / f"f_{idx:06d}_{width}_{quality}.jpg"
    data = None
    if cache_file.is_file():
        try:
            data = cache_file.read_bytes()
        except OSError:
            data = None
    if data is None:
        cap = cv2.VideoCapture(str(d / meta["source"]))
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return None
        if width < meta["width"]:
            scale = width / meta["width"]
            frame = cv2.resize(
                frame,
                (width, max(1, int(round(meta["height"] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        if not ok:
            return None
        data = buf.tobytes()
        try:
            _write_atomic(cache_file, data)
        except OSError:
            pass
    with _MEM_LOCK:
        _MEM_FRAMES[key] = data
        while len(_MEM_FRAMES) > _MEM_MAX:
            _MEM_FRAMES.popitem(last=False)
    return data


def preview_frame(sid, frame_idx, track=False):
    """Fill one frame with the saved marks. Returns JPEG bytes or None if no mark."""
    meta = read_meta(sid)
    if meta is None:
        return None
    strokes = read_strokes(sid)
    w, h = meta["width"], meta["height"]
    frame_idx = max(0, min(meta["frames"] - 1, int(frame_idx)))
    track_data = ensure_track(sid, meta, strokes) if track else None
    mask = mask_for_frame(meta, strokes, track_data, frame_idx)
    if not mask.any():
        return None
    d = sdir(sid)
    cap = cv2.VideoCapture(str(d / meta["source"]))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    if not ok:
        cap.release()
        return None
    use_temporal = track_moves(track_data)
    neighbors = []
    if use_temporal:
        for off in neighbor_offsets(w, h):
            for k in (frame_idx - off, frame_idx + off):
                if k < 0 or k >= meta["frames"]:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                ok, nb = cap.read()
                if ok:
                    neighbors.append((nb, mask_for_frame(meta, strokes, track_data, k)))
    cap.release()
    out = fill_frame(
        frame, mask, neighbors, use_temporal=use_temporal and temporal_ok(track_data, frame_idx)
    )
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return buf.tobytes() if ok else None


# ---------------------------------------------------------------------------
# Export job (LaMa per frame + optional 3-frame temporal median, audio kept)
# ---------------------------------------------------------------------------


def _median_frame(raw, target_idx):
    """Median of the raw frames around target_idx, applied inside the target mask."""
    tgt_frame, tgt_mask = raw[target_idx]
    if not tgt_mask.any():
        return tgt_frame
    frames = [raw[k][0] for k in sorted(raw)]
    x, y, w, h = cv2.boundingRect(tgt_mask)
    if w <= 0 or h <= 0:
        return tgt_frame
    stack = np.stack(
        [fr[y : y + h, x : x + w] for fr in frames], axis=0
    )
    med = np.median(stack, axis=0).astype(np.uint8)
    out = tgt_frame.copy()
    region = out[y : y + h, x : x + w]
    sub = tgt_mask[y : y + h, x : x + w] > 0
    region[sub] = med[sub]
    return out


def _run_job(sid, smooth, track=False):
    job = JOBS[sid]
    d = sdir(sid)
    try:
        meta = read_meta(sid)
        strokes = read_strokes(sid)
        if meta is None or not strokes:
            raise RuntimeError("nothing to process: paint the watermark first")
        if FFMPEG is None:
            raise RuntimeError("FFmpeg was not found")
        track_data = None
        if track:
            def _stage(name):
                job["stage"] = name
            track_data = ensure_track(sid, meta, strokes, on_stage=_stage)
        job["stage"] = "filling"
        width, height, fps = meta["width"], meta["height"], meta["fps"]
        source = d / meta["source"]
        tmp_out = d / "out_tmp.mp4"
        final_out = d / "out.mp4"
        log_path = d / "ffmpeg.log"

        cmd = [
            FFMPEG,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        log_file = open(log_path, "wb")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log_file,
        )
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            proc.kill()
            raise RuntimeError("could not open the source video")
        use_temporal = track_moves(track_data)
        # The 3-frame median blends fills from neighbouring frames. That is
        # safe for copied real pixels, but it ghosts a still mark when the
        # background behind it moves (for example, a hand passes by).
        smooth = bool(smooth) and use_temporal

        job.update(
            state="running",
            stage="filling",
            frame=0,
            total=meta["frames"],
            started=time.time(),
            elapsed=0.0,
            error=None,
            smooth=bool(smooth),
            track=bool(track_data),
        )

        written = 0
        raw = {}
        emit_idx = 0
        last_idx = -1
        offsets = neighbor_offsets(width, height)
        window = offsets[-1]
        buffer = {}          # frame index -> (frame_bgr, mask), around the target
        next_read = 0
        next_emit = 0
        eof = False

        def emit(frame_bgr):
            nonlocal written
            proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
            written += 1

        def flush_ready():
            nonlocal emit_idx
            while True:
                if emit_idx == 0 and last_idx >= 1:
                    target = 0
                    keys = [k for k in sorted(raw) if k <= 1]
                    emit(_median_frame({k: raw[k] for k in keys}, 0))
                    emit_idx = 1
                elif (
                    emit_idx > 0
                    and last_idx >= emit_idx + 1
                    and (emit_idx - 1) in raw
                ):
                    keys = [emit_idx - 1, emit_idx, emit_idx + 1]
                    emit(_median_frame({k: raw[k] for k in keys}, emit_idx))
                    emit_idx += 1
                else:
                    break
                for k in [k for k in raw if k < emit_idx - 1]:
                    raw.pop(k, None)

        # Frames are kept in a sliding window so each frame can use its
        # neighbours as the source of the real background.
        while True:
            if job.get("cancel"):
                break
            while not eof and next_read <= next_emit + window:
                ok, frame = cap.read()
                if not ok:
                    eof = True
                    break
                buffer[next_read] = (
                    frame,
                    mask_for_frame(meta, strokes, track_data, next_read),
                )
                next_read += 1
            if next_emit not in buffer:
                break
            frame, mask = buffer[next_emit]
            neighbors = []
            for off in offsets:
                for k in (next_emit - off, next_emit + off):
                    if k in buffer:
                        neighbors.append(buffer[k])
            out = fill_frame(
                frame,
                mask,
                neighbors,
                use_temporal=use_temporal and temporal_ok(track_data, next_emit),
            )
            if smooth:
                raw[next_emit] = (out, mask)
                last_idx = next_emit
                flush_ready()
            else:
                emit(out)
            job["frame"] = next_emit + 1
            job["elapsed"] = round(time.time() - job["started"], 1)
            next_emit += 1
            for k in [k for k in buffer if k < next_emit - window]:
                buffer.pop(k, None)

        cap.release()

        if job.get("cancel"):
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait()
            log_file.close()
            for p in (tmp_out,):
                try:
                    p.unlink()
                except OSError:
                    pass
            job.update(state="idle", canceled=True)
            return

        if smooth and raw:
            if emit_idx == 0 and len(raw) == 1:
                emit(raw[0][0])
                emit_idx = 1
            elif emit_idx == 1 and len(raw) == 2 and 0 in raw and 1 in raw:
                # 2-frame video: frame 0 was not emitted by median2 (needs last_idx >= 1)
                pass
            while emit_idx < last_idx + 1:
                if emit_idx == 0 and last_idx >= 1:
                    emit(_median_frame(raw, 0))
                elif emit_idx > 0 and (emit_idx - 1) in raw and emit_idx in raw:
                    emit(_median_frame(raw, emit_idx))
                else:
                    emit(raw[emit_idx][0])
                emit_idx += 1

        try:
            proc.stdin.close()
        except Exception:
            pass
        rc = proc.wait()
        log_file.close()
        if rc != 0:
            tail = ""
            try:
                tail = log_path.read_text(errors="replace")[-800:]
            except OSError:
                pass
            raise RuntimeError(f"FFmpeg failed with code {rc}: {tail}")
        if written == 0:
            raise RuntimeError("no frames were written")
        os.replace(tmp_out, final_out)
        job.update(
            state="done",
            frame=written,
            elapsed=round(time.time() - job["started"], 1),
            frames_written=written,
        )
    except Exception as exc:  # report to the UI
        job.update(state="error", error=str(exc), elapsed=round(time.time() - job.get("started", time.time()), 1))
    finally:
        _job_lock.release()


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "BrushStudio/1.0"

    def log_message(self, fmt, *args):
        pass

    # -- helpers ----------------------------------------------------------
    def send_json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_error_json(self, msg, status=400):
        self.send_json({"error": msg}, status)

    def send_bytes(self, data, content_type="application/octet-stream", status=200, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def read_json(self, limit=20 * 1024 * 1024):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if length <= 0 or length > limit:
            return None
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            return None

    def serve_file(self, path, content_type, download_name=None):
        if not path.is_file():
            return self.send_error_json("not found", 404)
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        partial = False
        if rng and rng.startswith("bytes="):
            spec = rng[6:].split(",")[0].strip()
            a, _, b = spec.partition("-")
            try:
                if a:
                    start = int(a)
                    end = int(b) if b else size - 1
                elif b:
                    start = max(0, size - int(b))
                    end = size - 1
                partial = True
            except ValueError:
                partial = False
                start, end = 0, size - 1
            start = max(0, min(start, size - 1))
            end = max(start, min(end, size - 1))
        if partial:
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "no-store")
        if download_name:
            self.send_header(
                "Content-Disposition", f'attachment; filename="{download_name}"'
            )
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def static_file(self, name, content_type):
        path = (WEB / name).resolve()
        if not path.is_file() or WEB.resolve() not in path.parents:
            return self.send_error_json("not found", 404)
        data = path.read_bytes()
        self.send_bytes(data, content_type)

    # -- GET --------------------------------------------------------------
    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        query = parse_qs(url.query)

        if path == "/" or path == "/index.html":
            return self.static_file("index.html", "text/html; charset=utf-8")
        if path == "/style.css":
            return self.static_file("style.css", "text/css; charset=utf-8")
        if path == "/app.js":
            return self.static_file("app.js", "application/javascript; charset=utf-8")
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path == "/api/info":
            return self.send_json({
                "device": get_device_label(),
                "version": "2.0",
                "sam2": SAM2_CKPT.is_file(),
            })

        parts = [p for p in path.split("/") if p]
        if len(parts) == 3 and parts[0] == "api" and parts[1] == "session":
            meta = read_meta(parts[2])
            if meta is None:
                return self.send_error_json("session not found", 404)
            return self.send_json(meta)
        if len(parts) >= 4 and parts[0] == "api" and parts[1] == "session":
            sid, what = parts[2], parts[3]
            arg = parts[4] if len(parts) > 4 else ""
            meta = read_meta(sid)
            if meta is None:
                return self.send_error_json("session not found", 404)

            if what == "frame" and len(parts) == 5:
                try:
                    idx = int(arg)
                except ValueError:
                    return self.send_error_json("bad frame", 400)
                try:
                    w = int((query.get("w") or ["720"])[0])
                except ValueError:
                    w = 720
                data = frame_jpeg(sid, idx, w)
                if data is None:
                    return self.send_error_json("frame not available", 404)
                return self.send_bytes(data, "image/jpeg")

            if what == "strokes" and len(parts) == 4:
                return self.send_json({"strokes": read_strokes(sid)})

            if what == "job" and len(parts) == 4:
                job = JOBS.get(sid) or {"state": "idle"}
                return self.send_json(job)

            if what == "detect" and len(parts) == 4:
                result = detect_watermark(sid)
                if result is None:
                    return self.send_json({"found": False})
                return self.send_json({"found": True, **result})

            if what == "source" and len(parts) == 4:
                ext = Path(meta["source"]).suffix.lower()
                ctype = "video/mp4" if ext in (".mp4", ".m4v", ".mov") else "application/octet-stream"
                return self.serve_file(sdir(sid) / meta["source"], ctype)

            if what == "output" and len(parts) == 4:
                out = sdir(sid) / "out.mp4"
                if not out.is_file():
                    return self.send_error_json("output not ready", 404)
                dl = None
                if (query.get("download") or ["0"])[0] == "1":
                    stem = Path(meta.get("name") or "video").stem
                    dl = f"{stem}_clean.mp4"
                return self.serve_file(out, "video/mp4", dl)

        return self.send_error_json("not found", 404)

    # -- PUT --------------------------------------------------------------
    def do_PUT(self):
        parts = [p for p in urlparse(self.path).path.split("/") if p]
        if (
            len(parts) == 4
            and parts[0] == "api"
            and parts[1] == "session"
            and parts[3] == "strokes"
        ):
            sid = parts[2]
            meta = read_meta(sid)
            if meta is None:
                return self.send_error_json("session not found", 404)
            body = self.read_json()
            if body is None or "strokes" not in body:
                return self.send_error_json("bad request: strokes missing", 400)
            try:
                strokes = clean_strokes(body["strokes"], meta["frames"])
            except (ValueError, TypeError) as exc:
                return self.send_error_json(f"bad strokes: {exc}", 400)
            write_strokes(sid, strokes)
            return self.send_json({"ok": True, "strokes": strokes})
        return self.send_error_json("not found", 404)

    # -- POST -------------------------------------------------------------
    def do_POST(self):
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]

        if url.path == "/api/sample":
            if not SAMPLE.is_file():
                return self.send_error_json("sample clip is missing", 404)
            tmp = DATA / ("up_" + uuid.uuid4().hex[:8] + ".mp4")
            shutil.copyfile(SAMPLE, tmp)
            meta = create_session(tmp, SAMPLE.name, ".mp4")
            if meta is None:
                return self.send_error_json("could not read the sample clip", 400)
            return self.send_json(meta)

        if url.path == "/api/upload":
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0:
                return self.send_error_json("empty upload", 400)
            if length > 2 * 1024 * 1024 * 1024:
                return self.send_error_json("file is too big (max 2 GB)", 413)
            raw_name = unquote(self.headers.get("X-Filename") or "video.mp4")
            raw_name = os.path.basename(raw_name.replace("\\", "/"))
            name = raw_name[:120] or "video.mp4"
            ext = Path(name).suffix.lower()
            if ext not in ALLOWED_EXT:
                ext = ".mp4"
            DATA.mkdir(parents=True, exist_ok=True)
            tmp = DATA / ("up_" + uuid.uuid4().hex[:8] + ext)
            remaining = length
            try:
                with open(tmp, "wb") as f:
                    while remaining > 0:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
            except Exception:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return self.send_error_json("upload failed", 500)
            if remaining > 0:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return self.send_error_json("upload was cut off", 400)
            meta = create_session(tmp, name, ext)
            if meta is None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return self.send_error_json("this file is not a video OpenCV can read", 400)
            return self.send_json(meta)

        if len(parts) == 4 and parts[0] == "api" and parts[1] == "session":
            sid, what = parts[2], parts[3]
            meta = read_meta(sid)
            if meta is None:
                return self.send_error_json("session not found", 404)

            if what == "preview":
                body = self.read_json() or {}
                try:
                    frame_idx = int(body.get("frame", 0))
                except (TypeError, ValueError):
                    return self.send_error_json("bad frame", 400)
                track = bool(body.get("track", False))
                try:
                    data = preview_frame(sid, frame_idx, track)
                except Exception as exc:
                    return self.send_error_json(f"preview failed: {exc}", 500)
                if data is None:
                    return self.send_error_json(
                        "no brush mark on this frame yet", 409
                    )
                return self.send_bytes(data, "image/jpeg")

            if what == "process":
                body = self.read_json() or {}
                smooth = bool(body.get("smooth", True))
                track = bool(body.get("track", False))
                if not read_strokes(sid):
                    return self.send_error_json("paint the watermark first", 400)
                if not _job_lock.acquire(blocking=False):
                    return self.send_error_json(
                        "another export is still running; wait for it to finish", 409
                    )
                JOBS[sid] = {
                    "state": "running",
                    "stage": "tracking" if track else "filling",
                    "frame": 0,
                    "total": meta["frames"],
                    "started": time.time(),
                    "elapsed": 0.0,
                    "error": None,
                    "cancel": False,
                }
                thread = threading.Thread(
                    target=_run_job, args=(sid, smooth, track), daemon=True
                )
                thread.start()
                return self.send_json(JOBS[sid])

            if what == "cancel":
                job = JOBS.get(sid)
                if job and job.get("state") == "running":
                    job["cancel"] = True
                    return self.send_json({"ok": True})
                return self.send_json({"ok": False, "state": job.get("state") if job else "idle"})

            if what == "sam" and len(parts) == 4:
                body = self.read_json() or {}
                try:
                    x_norm = float(body.get("x", 0))
                    y_norm = float(body.get("y", 0))
                    frame_idx = int(body.get("frame", 0))
                except (TypeError, ValueError):
                    return self.send_error_json("bad params", 400)
                frame_idx = max(0, min(meta["frames"] - 1, frame_idx))
                d = sdir(sid)
                cap = cv2.VideoCapture(str(d / meta["source"]))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame_bgr = cap.read()
                cap.release()
                if not ok:
                    return self.send_error_json("could not read frame", 500)
                try:
                    result = sam2_segment(frame_bgr, x_norm, y_norm)
                    return self.send_json(result)
                except RuntimeError as exc:
                    return self.send_error_json(str(exc), 503)
                except Exception as exc:
                    return self.send_error_json(f"SAM error: {exc}", 500)

        return self.send_error_json("not found", 404)


def _warm_model():
    """Load (or download and verify) the LaMa model and SAM2 in the background at start."""
    try:
        t0 = time.time()
        get_lama()
        print(f"LaMa model ready ({time.time() - t0:.1f} s)", flush=True)
    except Exception as exc:
        print(f"LaMa model not ready yet: {exc}", flush=True)
    try:
        t0 = time.time()
        get_sam2()
        print(f"SAM2 model ready ({time.time() - t0:.1f} s)", flush=True)
    except Exception as exc:
        print(f"SAM2 not available: {exc}", flush=True)


def cleanup_uploads():
    """Remove temporary upload files left behind by an interrupted upload."""
    DATA.mkdir(parents=True, exist_ok=True)
    for path in DATA.glob("up_*"):
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass


def main():
    port = 3000
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    elif os.environ.get("PORT"):
        port = int(os.environ["PORT"])
    host = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("HOST", "0.0.0.0")
    cleanup_uploads()
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(f"Brush Studio running on http://{host}:{port}", flush=True)
    print(f"Data folder: {DATA}", flush=True)
    print(f"FFmpeg: {FFMPEG or 'NOT FOUND'}", flush=True)
    if os.environ.get("BRUSH_STUDIO_NO_WARMUP") != "1":
        threading.Thread(target=_warm_model, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
