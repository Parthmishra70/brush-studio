"""Temporal fill: recover the real pixels hidden behind a static watermark.

A watermark sits at the same screen position in every frame. When the camera
or the subject moves, the true background behind it is visible in nearby
frames. For each masked pixel this module estimates the motion between the
target frame and a nearby frame (feature matches + homography), then copies
the real pixel from that frame.

Local motion (a person or object that moves differently from the camera) is
handled with a small per-region shift search on the ring of pixels around the
mask. Small brightness changes are corrected with an offset taken from that
same ring.

A source pixel is rejected only when the nearby frame's own watermark mask
covers it. The target frame's mask does not block a source: a moving
watermark uncovers real background in nearby frames. A local consistency
check around the mask rejects a nearby frame when the motion model does not
fit the pixels next to the hole; the check is strict (a few gray levels), so
fast moving scenes fall through to LaMa instead of copying stale pixels.
Pixels with no valid source stay masked, so the caller can fill them with
LaMa inpainting.
"""

import cv2
import numpy as np


def _ellipse(radius):
    size = 2 * int(radius) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _dilate(mask, radius):
    if radius <= 0:
        return mask
    return cv2.dilate(mask, _ellipse(radius))


def _small_features(gray_full, exclude_mask, max_side):
    """Return ORB features on a downscaled copy of the frame.

    Feature points inside `exclude_mask` are ignored, so the watermark itself
    never takes part in the motion estimate.
    """
    h, w = gray_full.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        small = cv2.resize(gray_full, (sw, sh), interpolation=cv2.INTER_AREA)
        excluded = cv2.resize(exclude_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        small, excluded = gray_full, exclude_mask
    allowed = cv2.bitwise_not(excluded)
    orb = cv2.ORB_create(nfeatures=1500, fastThreshold=12)
    keypoints, descriptors = orb.detectAndCompute(small, allowed)
    return scale, keypoints, descriptors


def _estimate_homography(scale_t, kp_t, des_t, scale_n, kp_n, des_n, min_inliers):
    """Homography from target-frame pixels to a nearby-frame pixels (full size)."""
    if des_t is None or des_n is None or len(kp_t) < 4 or len(kp_n) < 4:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des_t, des_n), key=lambda m: m.distance)
    if len(matches) < min_inliers:
        return None
    matches = [m for m in matches[:400] if m.distance <= 64]
    if len(matches) < min_inliers:
        return None
    pts_t = np.float32([kp_t[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_n = np.float32([kp_n[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    h_small, inliers = cv2.findHomography(pts_t, pts_n, cv2.RANSAC, 2.5)
    if h_small is None or inliers is None or int(inliers.sum()) < min_inliers:
        return None
    # small target coords -> small neighbor coords. Convert to full resolution:
    # full_n = (1/scale_n) * h_small * (scale_t * full_t)
    to_small_t = np.diag([scale_t, scale_t, 1.0])
    from_small_n = np.diag([1.0 / scale_n, 1.0 / scale_n, 1.0])
    h_full = from_small_n @ h_small @ to_small_t
    if not np.isfinite(h_full).all() or abs(h_full[2, 2]) < 1e-12:
        return None
    h_full = h_full / h_full[2, 2]
    det = float(np.linalg.det(h_full[:2, :2]))
    if not (0.1 < det < 10.0):
        return None
    return h_full


def _local_shift(target_gray, warped_gray, x0, y0, x1, y1, ring, max_shift):
    """Find a small pixel shift that aligns the ring around the hole.

    The ring (pixels just outside the mask) is used as a template mask, so the
    watermark pixels never take part in the match. Returns (dx, dy) where
    shifted(x, y) = warped(x + dx, y + dy).
    """
    h, w = target_gray.shape[:2]
    sx0, sy0 = max(0, x0 - max_shift), max(0, y0 - max_shift)
    sx1, sy1 = min(w, x1 + max_shift), min(h, y1 + max_shift)
    template = target_gray[y0:y1, x0:x1]
    search = warped_gray[sy0:sy1, sx0:sx1]
    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
        return 0, 0
    mask = (ring.astype(np.uint8) * 255)
    try:
        result = cv2.matchTemplate(search, template, cv2.TM_SQDIFF, mask=mask)
    except cv2.error:
        return 0, 0
    _, _, min_loc, _ = cv2.minMaxLoc(result)
    dx = (sx0 + int(min_loc[0])) - x0
    dy = (sy0 + int(min_loc[1])) - y0
    return int(dx), int(dy)


def temporal_fill(
    target_bgr,
    target_mask,
    neighbors,
    *,
    max_ring_error=2.5,
    ring_radius=10,
    mask_dilate=4,
    max_side=560,
    min_inliers=10,
    max_neighbors=18,
    max_shift=20,
    max_brightness_offset=24.0,
):
    """Copy real background pixels from nearby frames into the mask.

    target_bgr   : HxWx3 uint8 frame to clean
    target_mask  : HxW uint8 mask (non-zero = watermark)
    neighbors    : list of (frame_bgr, mask_uint8), nearest frames first

    Returns (out_bgr, remaining_mask). Pixels set in `remaining_mask` found no
    valid source and still need inpainting.
    """
    mask = np.where(target_mask > 0, 255, 0).astype(np.uint8)
    if not mask.any():
        return target_bgr, np.zeros(mask.shape, np.uint8)
    h, w = mask.shape[:2]

    out = target_bgr.copy()
    remaining = mask.copy()
    exclude = _dilate(mask, mask_dilate)  # watermark area, unsafe as a source

    target_gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    scale_t, kp_t, des_t = _small_features(target_gray, exclude, max_side)
    if des_t is None:
        return out, remaining

    # Work on each mask blob separately so one bad region does not block another.
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, n_labels):
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        x0, y0 = max(0, x - ring_radius), max(0, y - ring_radius)
        x1, y1 = min(w, x + cw + ring_radius), min(h, y + ch + ring_radius)
        comp = labels[y0:y1, x0:x1] == i
        ring = ~(exclude[y0:y1, x0:x1] > 0)
        if int(comp.sum()) < 1 or int(ring.sum()) < 16:
            continue
        comps.append((x0, y0, x1, y1, comp, ring))
    if not comps:
        return out, remaining

    tried = 0
    for nb_bgr, nb_mask in neighbors:
        if tried >= max_neighbors or not remaining.any():
            break
        if nb_bgr.shape[:2] != (h, w):
            continue
        tried += 1
        nb = np.where(nb_mask > 0, 255, 0).astype(np.uint8)
        # A source pixel is rejected only by this nearby frame's own watermark
        # mask. The target mask does not block it: the mark may have moved away.
        nb_exclude = _dilate(nb, 2)
        nb_gray = cv2.cvtColor(nb_bgr, cv2.COLOR_BGR2GRAY)
        scale_n, kp_n, des_n = _small_features(nb_gray, nb_exclude, max_side)
        h_full = _estimate_homography(
            scale_t, kp_t, des_t, scale_n, kp_n, des_n, min_inliers
        )
        if h_full is None:
            continue
        warped = cv2.warpPerspective(
            nb_bgr,
            h_full,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
        )
        valid_src = np.where(nb_exclude > 0, 0, 255).astype(np.uint8)
        valid = cv2.warpPerspective(
            valid_src,
            h_full,
            (w, h),
            flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0
        warped_gray = None

        for x0, y0, x1, y1, comp, ring in comps:
            rem_region = remaining[y0:y1, x0:x1] > 0
            todo = comp & rem_region
            if not todo.any():
                continue
            source_patch = warped[y0:y1, x0:x1]
            source_valid = valid[y0:y1, x0:x1]

            # First try the camera motion alone (no extra shift).
            check = ring & source_valid
            if int(check.sum()) < 16:
                continue
            target_px = target_bgr[y0:y1, x0:x1][check].astype(np.float32)
            source_px = source_patch[check].astype(np.float32)
            offset = np.clip(
                target_px.mean(axis=0) - source_px.mean(axis=0),
                -max_brightness_offset,
                max_brightness_offset,
            )
            diff = float(np.abs(source_px + offset - target_px).mean())
            shifted = source_patch
            shifted_valid = source_valid

            if diff > max_ring_error and max_shift > 0:
                # Local motion: search a small shift around the hole.
                if warped_gray is None:
                    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
                dx, dy = _local_shift(
                    target_gray, warped_gray, x0, y0, x1, y1, ring, max_shift
                )
                if dx or dy:
                    move = np.float32([[1, 0, dx], [0, 1, dy]])
                    shifted = cv2.warpAffine(
                        source_patch,
                        move,
                        (x1 - x0, y1 - y0),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_CONSTANT,
                    )
                    valid_region = valid[y0:y1, x0:x1].astype(np.uint8) * 255
                    shifted_valid = cv2.warpAffine(
                        valid_region,
                        move,
                        (x1 - x0, y1 - y0),
                        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    ) > 0
                    check = ring & shifted_valid
                    if int(check.sum()) < 16:
                        continue
                    target_px = target_bgr[y0:y1, x0:x1][check].astype(np.float32)
                    source_px = shifted[check].astype(np.float32)
                    offset = np.clip(
                        target_px.mean(axis=0) - source_px.mean(axis=0),
                        -max_brightness_offset,
                        max_brightness_offset,
                    )
                    diff = float(np.abs(source_px + offset - target_px).mean())

            if not np.isfinite(diff) or diff > max_ring_error:
                continue
            fill = todo & shifted_valid
            if not fill.any():
                continue
            filled_px = np.clip(
                shifted[fill].astype(np.float32) + offset, 0, 255
            ).astype(np.uint8)
            out[y0:y1, x0:x1][fill] = filled_px
            remaining[y0:y1, x0:x1][fill] = 0

    return out, remaining
