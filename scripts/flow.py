#!/usr/bin/env python3
"""Sparse optical flow as a measurement, not a reconstruction.

`keyframes.py` already measures how far the rig has travelled between two
frames, because it needs to pick keyframes on drift rather than on a fixed frame
rate. It throws away the direction, since all it wants is a magnitude to
threshold.

The real-time stage wants the direction. For a camera pointing straight down at
flat soil, the median flow *vector* between consecutive frames IS the rig's
displacement over the ground, up to the one unknown scale that converts pixels
to ground units. There is no solver here and nothing to triangulate -- it is a
median of a few hundred tracked corners, and on this footage it costs 2.7 ms a
frame pair, which is 25x faster than the 15 fps the camera recorded at.

Two things are deliberate:

Median, not mean. Copied from `keyframes.py:80` and for the same reason: a few
plants waving in the wind, or a tracker that latches onto the rig bolted in
front of the lens, cannot drag the estimate around.

`keyframes.py` is left untouched, and **not** because it was convenient. The two
functions reduce the same tracks differently and are not interchangeable:

    keyframes.py drift()   median(|delta|)      median of magnitudes
    median_flow()          |median(delta)|      magnitude of the median

By the triangle inequality the second is never larger, and the gap is worst
exactly where `keyframes.py` is most sensitive. Measured on this clip: 7.90 vs
7.15 px in a moving window (10%), but 0.08 vs 0.02 px in a parked one (4x) --
which straddles `STATIONARY_DRIFT`. Unifying them would silently change which
frames become keyframes, invalidate the measured 2.5%-drift knee table in
`keyframes.py`'s own docstring, and desynchronise the existing 1583-row
`keyframes.csv` from `frames.npz`. So `drift()` keeps its own copy on purpose.

Magnitude-of-median is the right reduction *here*, because a displacement is
what the ego-motion needs and a median of magnitudes throws the direction away.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent

# Lifted verbatim from keyframes.py so the two stages measure the same thing.
TRACK_PARAMS = dict(maxCorners=400, qualityLevel=0.01, minDistance=8, blockSize=7)
LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

# Below this the rig is parked. keyframes.py's STATIONARY_DRIFT, as a fraction
# of frame width. A window of parked frames has no baseline and no ego-motion,
# so it reconstructs nothing -- worth refusing rather than rendering.
STATIONARY_DRIFT = 0.004

MIN_TRACKED = 12          # fewer corners than this and the estimate is noise


def median_flow(prev_gray: np.ndarray, gray: np.ndarray) -> tuple[float, float, int]:
    """Median feature displacement between two frames, as (dx, dy, n_tracked).

    Returns n_tracked == 0 when the frames cannot be measured -- a sun flare, a
    soil close-up, or a tracker that lost everything. The caller decides what to
    do about it; this function does not guess.
    """
    pts = cv2.goodFeaturesToTrack(prev_gray, **TRACK_PARAMS)
    if pts is None or len(pts) < MIN_TRACKED:
        return 0.0, 0.0, 0

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **LK_PARAMS)
    if nxt is None:
        return 0.0, 0.0, 0

    ok = status.ravel() == 1
    if ok.sum() < MIN_TRACKED:
        return 0.0, 0.0, 0

    delta = (nxt[ok] - pts[ok]).reshape(-1, 2)
    return float(np.median(delta[:, 0])), float(np.median(delta[:, 1])), int(ok.sum())


def flow_field(prev_gray: np.ndarray, gray: np.ndarray):
    """The same tracks, returned rather than reduced.

    `median_flow` collapses the tracks to one vector. `--parallax-height` needs
    them individually: under a translating nadir camera a point nearer the lens
    moves faster, so flow magnitude inside a plant against flow magnitude on the
    surrounding soil is a relative height. Same cost -- one call, two uses.

    Returns (points, deltas) in the coordinates of the frames passed in, or
    (None, None) if the pair cannot be measured.
    """
    pts = cv2.goodFeaturesToTrack(prev_gray, **TRACK_PARAMS)
    if pts is None or len(pts) < MIN_TRACKED:
        return None, None

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **LK_PARAMS)
    if nxt is None:
        return None, None

    ok = status.ravel() == 1
    if ok.sum() < MIN_TRACKED:
        return None, None

    return pts[ok].reshape(-1, 2), (nxt[ok] - pts[ok]).reshape(-1, 2)


def scan_motion(video: Path, downscale: int = 2, progress: bool = True) -> np.ndarray:
    """Per-frame-pair displacement over a whole clip, as an (N, 2) array of px.

    Measured at `downscale`, in the downscaled frame's pixels. Costs about 12 s
    for the 4561-frame cabbage clip, and only needs doing once per clip -- the
    caller caches it.
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // downscale
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // downscale
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out: list[tuple[float, float]] = []
    prev = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            dx, dy, n = median_flow(prev, gray)
            # An unmeasurable pair is recorded as zero motion rather than as a
            # gap, so indices stay aligned with frame numbers. There is one such
            # pair in the cabbage clip.
            out.append((dx, dy) if n else (0.0, 0.0))
            if progress and len(out) % 1000 == 0:
                print(f"  {len(out)}/{max(0, total - 1)} pairs")
        prev = gray
    cap.release()
    return np.asarray(out, dtype=np.float32)


def motion_cache(crop: str, video: Path, cam: str = "3",
                 downscale: int = 2, force: bool = False) -> np.ndarray:
    """`scan_motion`, cached under work/<crop>/cam<cam>/motion.npy."""
    path = REPO / "work" / crop / f"cam{cam}" / "motion.npy"
    if path.exists() and not force:
        return np.load(path)
    print(f"scanning motion over {video.name} (once, ~12 s)")
    m = scan_motion(video, downscale=downscale)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, m)
    print(f"-> {path.relative_to(REPO)}")
    return m


def travel(motion: np.ndarray, start_pair: int, n_pairs: int) -> float:
    """Total path length over a window, in downscaled pixels.

    Path length rather than net displacement: the rig drives a row, so the two
    agree, and path length degrades gracefully if it ever jitters.
    """
    seg = motion[start_pair:start_pair + n_pairs]
    return float(np.hypot(seg[:, 0], seg[:, 1]).sum())


def windows_by_travel(motion: np.ndarray, n_pairs: int, frame_w: int,
                      top: int = 10, min_gap: int | None = None) -> list[tuple[int, float]]:
    """Disjoint windows ranked by how far the rig travels in them.

    Returns (start_pair_index, travel_in_frame_widths), best first. Disjoint
    because the top N overlapping windows are all the same burst of motion.
    """
    mags = np.hypot(motion[:, 0], motion[:, 1])
    cs = np.concatenate([[0.0], np.cumsum(mags)])
    tot = cs[n_pairs:] - cs[:-n_pairs]
    if min_gap is None:
        min_gap = n_pairs
    picked: list[tuple[int, float]] = []
    for i in np.argsort(tot)[::-1]:
        if all(abs(int(i) - s) >= min_gap for s, _ in picked):
            picked.append((int(i), float(tot[i]) / frame_w))
        if len(picked) >= top:
            break
    return picked
