"""Follow a watermark mask through the video.

The mark is treated as an overlay layer: a fixed shape and look drawn on top of
the video. The tracker estimates that layer once, then finds it in every frame.

* Layer template: the "brightness excess" of a frame (gray minus a blurred
  copy of itself) keeps small bright marks and drops the slow background. The
  pixel-wise median of the excess over sampled frames keeps what is always at
  the painted position: the mark. Moving background cancels out.
* Per frame: a normalized correlation of the template with the excess map
  gives a score for every possible position of the mark.
* Path: a beam search follows the position with the best total score and small
  frame-to-frame moves. Short slides and bounces are followed when the score
  supports them. Low score frames hold the last position. At a scene cut the
  move cost is dropped, so the mark can be found again anywhere near its
  painted position.

The mask keeps the shape from the start frame; only its position changes.
"""

import cv2
import numpy as np

# Path search parameters.
SCORE_FLOOR = 0.40   # correlation a position must pass before it earns score
MOVE_COST = 0.003    # score lost per pixel moved between frames
BEAM = 12            # paths kept alive per frame
LOCAL_PEAKS = 3      # peaks tried around each predicted position
WIDE_PEAKS = 4       # peaks tried around the painted position
PEAK_GAP = 24        # minimum distance between two candidate peaks
LOCAL_RADIUS = 44    # search radius around a predicted position
CUT_MAE = 35.0       # frame difference (gray levels) that marks a scene cut
CUT_JUMP_SCORE = 0.50  # at a cut, only a clear match may jump for free
SOFT_PAD = 0.10      # mask padding for a moved (soft-edged) mark, per mark size
SOFT_PAD_MAX = 12    # extra padding (px) for a blurred or blooming mark
SHARP_SCORE = 0.84   # layer match score of a crisp mark
BLOOM_SCORE = 0.66   # layer match score of a fully soft (blooming) mark
SOFT_SCORE = 0.70    # below this, a moved mark is too soft to copy pixels for
SAMPLES = 36         # frames used to estimate the layer template


def mask_box(mask):
    """Tight bounding box (x0, y0, x1, y1) of a non-zero mask, or None."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def encode_runs(mask, box):
    """Encode a mask inside `box` as horizontal runs [row, x0, x1]."""
    x0, y0, x1, y1 = box
    sub = mask[y0:y1, x0:x1] > 0
    runs = []
    for r in range(sub.shape[0]):
        row = sub[r].astype(np.int8)
        if not row.any():
            continue
        edges = np.diff(np.concatenate(([0], row, [0])))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1) - 1
        for a, b in zip(starts, ends):
            runs.append([int(r), int(a), int(b)])
    return runs


def decode_runs(runs, x, y, width, height):
    """Draw encoded runs with the shape's top-left corner at (x, y).

    Returns a full-frame uint8 mask (values 0 or 255).
    """
    mask = np.zeros((height, width), np.uint8)
    for r, a, b in runs:
        yy = int(y) + int(r)
        if not 0 <= yy < height:
            continue
        x1 = max(0, int(x) + int(a))
        x2 = min(width - 1, int(x) + int(b))
        if x1 <= x2:
            mask[yy, x1 : x2 + 1] = 255
    return mask


def soft_mark(track, frame):
    """True when the tracked mark at `frame` is blurred or blooming."""
    if not track:
        return False
    score = (track.get("scores") or {}).get(str(frame))
    return score is not None and float(score) < SOFT_SCORE


def soft_mask(mask, shape, score=None):
    """Grow the mask of a moved mark: its edge is soft.

    A crisp mark needs a small pad. A blurred mark, and a mark that blooms
    (grows and fades) at a transition, covers more pixels than the template
    and has a lower match score, so it gets a larger pad.
    """
    size = min(int(shape.get("w", 0)), int(shape.get("h", 0)))
    if size <= 0:
        return mask
    radius = max(2, min(SOFT_PAD_MAX, int(round(SOFT_PAD * size))))
    if score is not None:
        soft = (SHARP_SCORE - float(score)) / (SHARP_SCORE - BLOOM_SCORE)
        radius += int(round(SOFT_PAD_MAX * max(0.0, min(1.0, soft))))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.dilate(mask, kernel)


def _excess(gray, sigma):
    """Gray minus a blurred copy: small bright marks stay, slow light drops."""
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def _thumb(gray):
    """Small gray copy for the frame-to-frame difference (cut detection)."""
    h, w = gray.shape[:2]
    scale = 96.0 / max(1, min(h, w))
    sw, sh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    return cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)


def _ellipse(radius):
    size = 2 * int(radius) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _membership(layer, frame_excess):
    """Cosine similarity: does `frame_excess` contain `layer` at this spot?"""
    a = layer.ravel().astype(np.float64)
    b = frame_excess.ravel().astype(np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return -1.0
    return float(a @ b) / (na * nb)


def build_layer(read_frame, n_frames, start_frame, start_mask):
    """Estimate the mark layer from the video.

    Returns a dict with the template, the template's offset from the mask
    bounding box and the excess sigma, or None when the mark is not visible.

    The median over sampled frames removes everything that moves or changes
    behind the mark. When the mark itself moves in every frame (no still
    frames) the median is not the mark; the start frame is used instead.
    """
    h, w = start_mask.shape[:2]
    box = mask_box(start_mask)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    sigma = max(6.0, 0.25 * max(bw, bh))
    pad = max(4, min(16, max(bw, bh) // 8))
    wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
    wx1, wy1 = min(w, x1 + pad), min(h, y1 + pad)
    if wx1 - wx0 < 8 or wy1 - wy0 < 8:
        return None
    margin = int(np.ceil(3.0 * sigma))
    cx0, cy0 = max(0, wx0 - margin), max(0, wy0 - margin)
    cx1, cy1 = min(w, wx1 + margin), min(h, wy1 + margin)
    region = cv2.dilate(start_mask, _ellipse(4))[wy0:wy1, wx0:wx1] > 0

    def window_excess(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        big = _excess(gray[cy0:cy1, cx0:cx1], sigma)
        return big[wy0 - cy0 : wy1 - cy0, wx0 - cx0 : wx1 - cx0]

    first = read_frame(start_frame)
    if first is None:
        return None
    start_ex = window_excess(first)
    # Bright marks add to the excess, dark marks subtract from it.
    sign = -1.0 if float(start_ex.min()) < -float(start_ex.max()) else 1.0
    span = n_frames - start_frame
    count = min(SAMPLES, span)
    samples = []
    for i in range(count):
        idx = start_frame + int(i * span / max(1, count))
        frame = read_frame(idx)
        if frame is not None:
            samples.append(window_excess(frame))
    if not samples:
        return None
    med = sign * np.median(np.stack(samples), axis=0).astype(np.float32)
    med[~region] = 0.0
    peak = float(med.max())
    if peak < 3.0:
        return None
    support = med > max(3.0, 0.2 * peak)
    template = np.where(support, med, 0.0).astype(np.float32)

    # The median is only the mark when most sampled frames look like it at the
    # painted position, and when a scaled copy of it explains the mark seen at
    # the start frame. Otherwise the mark moved away: the start frame is used.
    agree = float(
        np.median(
            [
                _membership(template, np.clip(sign * s, 0.0, None) * region)
                for s in samples
            ]
        )
    )
    start_pos = np.clip(sign * start_ex, 0.0, None) * region
    start_energy = float((start_pos * start_pos).sum())
    energy = float((template * template).sum())
    scale = float((template * start_pos).sum()) / energy if energy > 0 else 0.0
    resid = np.clip(start_pos - scale * template, 0.0, None)
    unexplained = float((resid * resid).sum()) / max(start_energy, 1e-9)
    if agree < 0.45 or unexplained > 0.65:
        template = start_pos.astype(np.float32)
        if float(template.max()) < 3.0:
            return None
    ys, xs = np.nonzero(template > 0)
    if len(xs) < 16:
        return None
    tx0, ty0 = max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4)
    tx1, ty1 = min(wx1 - wx0, int(xs.max()) + 5), min(wy1 - wy0, int(ys.max()) + 5)
    template = np.ascontiguousarray(template[ty0:ty1, tx0:tx1])
    if template.shape[0] >= h or template.shape[1] >= w:
        return None
    if template.shape[0] < 4 or template.shape[1] < 4:
        return None
    return {
        "template": template,
        "offset": (int(wx0 + tx0 - x0), int(wy0 + ty0 - y0)),
        "sigma": float(sigma),
    }


def _peaks(r, to_r, rad, k, nms):
    """Up to k peaks of r inside rad of the given center (position coords)."""
    cx, cy = to_r
    x0, x1 = max(0, cx - rad), min(r.shape[1], cx + rad + 1)
    y0, y1 = max(0, cy - rad), min(r.shape[0], cy + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return []
    sub = r[y0:y1, x0:x1].copy()
    out = []
    for _ in range(k):
        _, best, _, loc = cv2.minMaxLoc(sub)
        if best < -0.5:
            break
        out.append((x0 + int(loc[0]), y0 + int(loc[1])))
        cv2.circle(sub, loc, nms // 2, -2.0, -1)
    return out


def track_mask(read_frame, n_frames, start_frame, start_mask):
    """Follow one mask from `start_frame` to the end of the video.

    read_frame(idx) -> BGR uint8 frame, or None when the frame cannot be read.

    Returns a dict with the shape runs, the start frame and a {frame: [x, y]}
    position table (forward frames only), or None when the mask is empty or
    the mark cannot be seen.
    """
    start_box = mask_box(start_mask)
    if start_box is None or n_frames <= 0:
        return None
    h, w = start_mask.shape[:2]
    start_frame = max(0, min(int(start_frame), n_frames - 1))
    runs = encode_runs(start_mask, start_box)
    if not runs:
        return None
    layer = build_layer(read_frame, n_frames, start_frame, start_mask)
    if layer is None:
        return None
    template = layer["template"]
    offx, offy = layer["offset"]
    sigma = layer["sigma"]
    tsy, tsx = template.shape[:2]

    # Positions are the mask bounding box's top-left corner. The template sits
    # at position + (offx, offy). Keep it inside the frame.
    lo_x, hi_x = -offx, w - tsx - offx
    lo_y, hi_y = -offy, h - tsy - offy
    if hi_x < lo_x or hi_y < lo_y:
        return None
    home = (int(start_box[0]), int(start_box[1]))
    wide = int(round(max(48, min(320, 0.22 * min(w, h)))))
    margin = int(np.ceil(3.0 * sigma))

    def clamp(p):
        return (
            max(lo_x, min(hi_x, int(p[0]))),
            max(lo_y, min(hi_y, int(p[1]))),
        )

    first = read_frame(start_frame)
    if first is None:
        return None
    prev_thumb = _thumb(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY))

    beam = [(home, (0, 0), 0.0)]  # (position, velocity, value)
    hist = [[(home[0], home[1], -1, 1.0)]]
    last = start_frame

    for k in range(start_frame + 1, n_frames):
        frame = read_frame(k)
        if frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thumb = _thumb(gray)
        cut = float(np.abs(thumb.astype(np.int16) - prev_thumb).mean()) > CUT_MAE
        prev_thumb = thumb

        # Search region: around the painted position plus around every
        # predicted position of the current paths.
        x_a = home[0] + offx - wide
        x_b = home[0] + offx + wide
        y_a = home[1] + offy - wide
        y_b = home[1] + offy + wide
        for pos, vel, _ in beam:
            px, py = clamp((pos[0] + vel[0], pos[1] + vel[1]))
            x_a = min(x_a, px + offx - LOCAL_RADIUS)
            x_b = max(x_b, px + offx + LOCAL_RADIUS)
            y_a = min(y_a, py + offy - LOCAL_RADIUS)
            y_b = max(y_b, py + offy + LOCAL_RADIUS)
        rx0, ry0 = max(0, x_a), max(0, y_a)
        rx1, ry1 = min(w, x_b + tsx), min(h, y_b + tsy)
        if rx1 - rx0 < tsx or ry1 - ry0 < tsy:
            break  # the search window fell outside the frame
        ex0, ey0 = max(0, rx0 - margin), max(0, ry0 - margin)
        ex1, ey1 = min(w, rx1 + margin), min(h, ry1 + margin)
        big = _excess(gray[ey0:ey1, ex0:ex1], sigma)
        sub = big[ry0 - ey0 : ry1 - ey0, rx0 - ex0 : rx1 - ex0]
        r = cv2.matchTemplate(sub, template, cv2.TM_CCORR_NORMED)
        r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0).astype(np.float32)

        def r_at(p):
            ix, iy = p[0] + offx - rx0, p[1] + offy - ry0
            if 0 <= iy < r.shape[0] and 0 <= ix < r.shape[1]:
                return float(r[iy, ix])
            return -1.0

        cands = {}

        def add(p):
            q = clamp(p)
            cands[q] = None

        for pos, vel, _ in beam:
            add(pos)
            px, py = clamp((pos[0] + vel[0], pos[1] + vel[1]))
            add((px, py))
            to_r = (px + offx - rx0, py + offy - ry0)
            for ix, iy in _peaks(r, to_r, LOCAL_RADIUS, LOCAL_PEAKS, PEAK_GAP):
                add((rx0 + ix - offx, ry0 + iy - offy))
        wide_r = (home[0] + offx - rx0, home[1] + offy - ry0)
        for ix, iy in _peaks(r, wide_r, wide, WIDE_PEAKS, PEAK_GAP):
            add((rx0 + ix - offx, ry0 + iy - offy))

        scored = []
        for c in cands:
            score = r_at(c)
            reward = max(0.0, score - SCORE_FLOOR)
            move_cost = 0.0 if (cut and score >= CUT_JUMP_SCORE) else MOVE_COST
            best_v, best_i = None, -1
            for i, (pos, _vel, val) in enumerate(beam):
                d = abs(c[0] - pos[0]) + abs(c[1] - pos[1])
                v = val + reward - move_cost * d
                if best_v is None or v > best_v:
                    best_v, best_i = v, i
            scored.append((best_v, best_i, c, score))
        scored.sort(key=lambda item: -item[0])
        new_beam = []
        frame_states = []
        for v, i, c, score in scored[:BEAM]:
            par = beam[i]
            vel = (c[0] - par[0][0], c[1] - par[0][1])
            if abs(vel[0]) + abs(vel[1]) > 60:
                vel = (0, 0)  # a jump is not a speed
            new_beam.append((c, vel, v))
            frame_states.append((c[0], c[1], i, score))
        top = new_beam[0][2]
        beam = [(p, v, val - top) for (p, v, val) in new_beam]
        hist.append(frame_states)
        last = k

    # Backtrack the best final path. `hist[i]` belongs to frame start_frame + i.
    boxes = {}
    scores = {}
    cur = max(range(len(hist[-1])), key=lambda i: beam[i][2])
    for i in range(len(hist) - 1, -1, -1):
        x, y, parent, score = hist[i][cur]
        if start_frame + i <= last:
            boxes[str(start_frame + i)] = [int(x), int(y)]
            scores[str(start_frame + i)] = round(float(score), 3)
        cur = parent

    return {
        "start": int(start_frame),
        "shape": {
            "x": int(start_box[0]),
            "y": int(start_box[1]),
            "w": int(start_box[2] - start_box[0]),
            "h": int(start_box[3] - start_box[1]),
        },
        "runs": runs,
        "boxes": boxes,
        "scores": scores,
        "lost": None if last >= n_frames - 1 else last + 1,
    }
