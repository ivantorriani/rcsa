#!/usr/bin/env python3
"""Coarse 3D field from a short nadir clip, faster than the clip plays.

This is the cheap counterpart to `reconstruct.py`, and it exists because that
one is not affordable. VGGT costs about 26 s per 16-frame window on an M4, so
the default 360-keyframe run takes a quarter of an hour and a whole clip takes
over an hour, all of it sustained GPU load. For proving that a 3D field can be
built at all, that is the wrong trade.

So nothing here solves anything. The claim is deliberately small:

  Where the plants are, as uniform boxes on a plane, built faster than
  the camera recorded.

Shape is not measured. Size is not measured. **Height is not measured at all**
-- every box gets the same assumed height, and the output says so in
`height_source`. `--parallax-height` turns on the one height signal that is
genuinely free (see below), and stamps the output differently when it does.

WHY IT IS CHEAP
---------------
cam3 points straight down. For a nadir camera over flat soil the map from pixel
to ground is a pure scale -- no intrinsics, no distortion model, no pose solve:

    X = (u - cx) / W        Y = (v - cy) / W        [frame widths]

and the rig's own motion over the ground is the median optical-flow vector
between consecutive frames, which `flow.median_flow` measures in 2.7 ms. A
plant's world position is then its in-frame position plus the accumulated camera
offset. That is the entire reconstruction. There is no bundle adjustment, no
triangulation, no COLMAP, no VGGT, no depth network.

The scale W is left unapplied, exactly as `lift_boxes.py` leaves `SCALE`: this
rig has never been calibrated, has no measured focal length and no recorded
camera height, so units are frame widths at the soil surface and
`scale_applied` is false. One real measurement would fix it later.

MEASURED ON THIS FOOTAGE (cabbage_3.avi, 640x480, 15 fps, 4561 frames)
----------------------------------------------------------------------
decode + flow over the whole clip: 12.1 s, i.e. 2.7 ms a frame pair, 25x
faster than the frame rate. The detector is therefore the only real cost, and
it was swept rather than guessed -- YOLOE-11L-seg on MPS, 20 real frames:

    imgsz  conf    ms/frame   det/frame
      640  0.10        68.9        4.10
      640  0.05        61.2        7.40      <- default
      448  0.10        32.8        2.25
      448  0.05        32.6        3.95

448 is half the cost and loses nearly half the plants, so the cheap knob is
already paid for in recall and is not taken.

That leaves the stride as the only knob worth turning, and it is where the whole
margin comes from. Detection is about 80% of the per-frame cost, so the
amortised cost is roughly 61/N ms:

    stride 1   ~66 ms/frame   ~15 fps   1.0x real time   -- inside budget by 1%
    stride 2   ~35 ms/frame   ~29 fps   1.9x
    stride 3   ~24 ms/frame   ~43 fps   2.9x             <- default

Stride 1 technically clears 15 fps, by about one percent, which is not a margin
worth claiming. Stride 3 leaves nearly 3x, which absorbs a throttled machine and
the 68 ms worst-case inference that was also measured.

Stride 3 is also where the *geometry* stops having margin, which is a happier
coincidence than it looks. Between detector calls the rig moves 3 x 6.7 = 20 px,
about 10% of a 205 px head and roughly half the association radius. At stride 4
it would be 71% of the radius and association would start eating its own
tolerance. So 3 is simultaneously the speed knee and the last safe stride.

`--conf` sits at 0.05 rather than `detect.py`'s 0.10 because
`detect.py` says of its own floor that open-vocabulary scores run low and are
"filtered properly at the 3D stage" -- here the 3D stage is sighting count, and
a plant that appears once is dropped by `MIN_OBSERVATIONS` whatever it scored.

WHICH THREE SECONDS
-------------------
Not a free choice, and the reason is worth knowing before reading the output.
Scanning travel per 3 s window across the clip:

    t=  0-120s   median travel 0.01-0.04 frame widths   -- parked
    t=150-300s   median travel 0.62-1.12 frame widths   -- driving

The rig sits still for the first two minutes. It also sits still over the
densest part of the bed: sampling the detector along the row gives about 5.4
plants a frame before t=120 s and about 2.4 after t=180 s. So the footage offers
dense-but-parked or moving-but-sparse, and reconstruction needs motion -- a
parked camera has no baseline, and `README.md` already warns that parked
footage reconstructs deceptively well and cannot be stitched.

So the window is ranked on travel x plant density rather than on travel alone,
which picks **t=249.3 s**: 1.20 frame widths of travel at 7.6 detections a
frame. The shortlist and its scores go into the output so the choice is
auditable rather than magic.

A 3 s window there yields 14 plants. That is thin, and it is a property of the
clip rather than of this code -- `--seconds 10` covers three times the row and
still runs faster than real time. Past 10 s the lack of drift correction starts
to matter and the stage says so; past 30 s it refuses. Any writeup should carry
the 3 s number, because that is what was asked for, and note what a longer
window buys.

ASSOCIATION
-----------
Greedy nearest-neighbour in world coordinates, after ego-motion compensation,
with a radius taken from the clip's own median detection footprint. A running
mean over each plant's sightings is the whole of the evidence accumulation.

Only real detections are evidence. Between detector calls the previous boxes are
carried forward on the measured flow so the live view does not stutter, but
those carried boxes never reach the associator -- counting them would multiply
every plant's `observations` by the stride while adding no information, and
`observations` is precisely the number the viewer renders as confidence.

An occupancy log-odds grid was the first design here, copying what Tesla's
occupancy network does and what FlashOcc reimplementations render. It was cut:
with ~7 detections a frame over 45 frames there is no occlusion to reason about
and no free space worth modelling, so the grid was all cost and no information.
What survives from that idea is the part that does carry information --
sighting count drives opacity in the viewer, so a plant seen three times reads
as less certain than one seen twenty, instead of both reading as fact.

Writes work/<crop>/cam3/realtime.json. `scripts/realtime_viewer.py` turns that
into a standalone HTML page.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

import flow as flowlib
from detect import CONF as DETECT_CONF  # noqa: F401  (recorded for provenance)
from detect import MIN_AREA_FRAC, load_model, prompts_for

REPO = Path(__file__).resolve().parent.parent
FOOTAGE = REPO / "original_footage"
WORK = REPO / "work"

CAM = "3"                 # nadir only; see the module docstring
CONF = 0.05               # see the sweep above
IMGSZ = 640               # 448 halves the cost and loses half the plants
STRIDE = 3                # detect every 3rd frame; see the stride note below

# A sighting count below this is noise at conf 0.05. Same value and same reason
# as lift_boxes.py's MIN_OBSERVATIONS.
MIN_OBSERVATIONS = 3

# How long to coast on the last good flow estimate when a pair cannot be
# measured (sun flare, soil close-up, a motion-blurred burst). Past this the
# world frame has stopped advancing and every later plant would pile up at one
# position, so the run aborts instead of returning a quietly wrong scene.
MAX_FLOW_GAP = 3

# No drift correction exists here. Translation-only accumulation bends over
# time for the same reason flatten.py has to exist; over a few seconds it is
# invisible, over minutes it is not.
WARN_SECONDS, MAX_SECONDS = 10.0, 30.0

# Association radius as a fraction of the median detection footprint. Checked
# against in-frame plant spacing at run time, which is the number that would
# actually be violated, and warned about rather than silently applied.
ASSOC_FRAC = 0.45    # the measured knee: a sweep over this window gives 21
                     # tracks at 0.22 and 9 at 0.84, flat between 0.45 and 0.56

# The assumed box height, as a fraction of the footprint. Cabbage heads are
# wider than tall. This is a drawing choice, not a measurement, and it is
# stamped as one in the output.
HEIGHT_FRAC = 0.5

# How big to DRAW each box, as a fraction of the detected footprint, and as a
# fraction of the measured gap to the nearest neighbour. Both are legibility
# choices and neither is a measurement -- the brief for this stage is uniform
# generic boxes with no size estimation at all.
#
# They are needed because the detected footprint is wider than the gap between
# plants: measured here at 1.66x, which is the same pathology README.md reports
# at 1.94x for the VGGT field, and for the same reason -- an open-vocabulary box
# drawn round a cabbage from overhead takes in the neighbour's foliage. Drawn at
# full width the boxes interpenetrate and the row reads as one mass. Clamping to
# a fraction of the measured spacing makes them read as separate plants without
# pretending to know how big any of them is.
BOX_DRAW_FRAC = 0.62        # of the detected footprint, for the live preview
BOX_SPACING_FRAC = 0.80     # of median nearest-neighbour spacing, authoritative

FLOW_DOWNSCALE = 2        # flow is measured on a half-size grey copy


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def to_ground(u: float, v: float, w: int, h: int) -> tuple[float, float]:
    """Nadir pixel -> ground offset from the frame centre, in frame widths.

    Both axes are divided by width so the aspect ratio survives. Y grows with
    v, i.e. down the image, which is the direction the row scrolls.
    """
    return (u - w / 2) / w, (v - h / 2) / w


class Field:
    """Plants in the world frame, built by greedy association.

    `centre` is a running mean over sightings, so a plant seen often is
    positioned better than one seen once, with no filter to tune.
    """

    def __init__(self, radius: float):
        self.radius = radius
        self.plants: list[dict] = []

    def observe(self, x: float, y: float, z: float, score: float,
                frame: int, t: float, det_index: int,
                px: list | None = None) -> tuple[int, bool]:
        """Fold one detection in. Returns (plant id, is_new).

        `px` is the detection's pixel box, carried through so the viewer can
        draw it back over the source video. It is provenance, not geometry --
        nothing downstream of here computes with it.
        """
        best, best_d = None, self.radius
        for p in self.plants:
            d = np.hypot(p["centre"][0] - x, p["centre"][1] - y)
            if d < best_d:
                best, best_d = p, d

        if best is None:
            p = {
                "id": len(self.plants),
                "centre": [x, y, z],
                "n": 1,
                "score_sum": score,
                "first_frame": frame,
                "last_frame": frame,
                "members": [{"frame": frame, "t": round(t, 4),
                             "det_index": det_index, "score": round(score, 4),
                             "px": px}],
            }
            self.plants.append(p)
            return p["id"], True

        n = best["n"] + 1
        best["centre"] = [
            best["centre"][0] + (x - best["centre"][0]) / n,
            best["centre"][1] + (y - best["centre"][1]) / n,
            best["centre"][2] + (z - best["centre"][2]) / n,
        ]
        best["n"] = n
        best["score_sum"] += score
        best["last_frame"] = frame
        best["members"].append({"frame": frame, "t": round(t, 4),
                                "det_index": det_index, "score": round(score, 4),
                                "px": px})
        return best["id"], False

    def confirmed(self) -> list[dict]:
        return [p for p in self.plants if p["n"] >= MIN_OBSERVATIONS]


# --------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------

def detect_frame(model, frame: np.ndarray, conf: float, imgsz: int,
                 device: str, rig_mask: np.ndarray | None) -> list[dict]:
    """One in-memory detection pass. Boxes only -- masks buy us nothing here.

    `detect.py` predicts from a file path because its input is a directory of
    keyframe JPEGs. Passing the decoded array skips an encode, a write and a
    re-decode per frame, which matters at 15 fps.
    """
    res = model.predict(frame, imgsz=imgsz, conf=conf, device=device,
                        verbose=False)[0]
    h, w = res.orig_shape
    min_area = MIN_AREA_FRAC * h * w

    out = []
    for k in range(len(res.boxes)):
        x1, y1, x2, y2 = res.boxes.xyxy[k].tolist()
        if (x2 - x1) * (y2 - y1) < min_area:
            continue
        cu, cv = (x1 + x2) / 2, (y1 + y2) / 2
        # The rig is bolted in front of the lens and looks like world geometry.
        # rig_mask.png is reused if an earlier run left one; its absence is not
        # an error, just one fewer free filter. Polarity matters and is easy to
        # get backwards: rig_mask.py writes 255 where the chassis is (8.2% of
        # this frame) and 0 for everything to keep.
        if rig_mask is not None:
            ry, rx = int(min(max(cv, 0), h - 1)), int(min(max(cu, 0), w - 1))
            if rig_mask[ry, rx] != 0:
                continue
        out.append({"u": cu, "v": cv, "w": x2 - x1, "h": y2 - y1,
                    "score": float(res.boxes.conf[k])})
    return out


def carry_forward(dets: list[dict], dx: float, dy: float,
                  w: int, h: int) -> list[dict]:
    """Shift the previous frame's detections by the measured flow.

    This is the one borrowed trick that matters. Tesla's visualiser runs
    perception well below render rate and draws one perception frame behind,
    interpolating between; the same move lets the detector run at stride 2 while
    every frame still gets boxes. At 6.7 px of travel a frame against a ~205 px
    footprint, a one-frame extrapolation is a 3% error.
    """
    out = []
    for d in dets:
        u, v = d["u"] + dx, d["v"] + dy
        if -d["w"] / 2 <= u <= w + d["w"] / 2 and -d["h"] / 2 <= v <= h + d["h"] / 2:
            out.append({**d, "u": u, "v": v, "carried": True})
    return out


# --------------------------------------------------------------------------
# parallax height (optional)
# --------------------------------------------------------------------------

def parallax_height(pts, deltas, dets, median_mag: float,
                    scale: int) -> list[float]:
    """Relative height per detection from flow magnitude, or [] if unusable.

    Under a translating nadir camera, flow magnitude is inversely proportional
    to distance from the lens, so a point on top of a plant moves faster than
    the soil around it. The ratio of the two is a relative height that needs no
    depth network and no second camera -- the tracks were computed for
    ego-motion anyway, so this costs one median per detection.

    It is coarse and it is relative, never metric. Returned as a multiple of the
    assumed height so a value of 1.0 means "as tall as the default box".
    """
    if pts is None or median_mag <= 1e-6:
        return []
    mags = np.hypot(deltas[:, 0], deltas[:, 1])
    heights = []
    for d in dets:
        u, v, hw, hh = d["u"] / scale, d["v"] / scale, d["w"] / (2 * scale), d["h"] / (2 * scale)
        inside = ((np.abs(pts[:, 0] - u) < hw) & (np.abs(pts[:, 1] - v) < hh))
        if inside.sum() < 4:
            heights.append(1.0)
            continue
        # flow_plant / flow_soil - 1 is the fractional height above the plane.
        ratio = float(np.median(mags[inside])) / median_mag
        heights.append(float(np.clip((ratio - 1.0) * 6.0, 0.25, 3.0)))
    return heights


def choose_window(crop: str, video: Path, motion, n_frames: int, W: int,
                  fps: float, model, conf: float, imgsz: int, device: str,
                  rig_mask, force: bool = False) -> tuple[int, list[dict]]:
    """Pick a window on travel AND plant density, not travel alone.

    Ranking on travel alone is not enough, and the reason is specific to this
    footage: the rig is parked for the first two minutes, which is also where
    the bed is densest. So the fastest-moving windows are all in the thin end of
    the row, and the densest are all unusable. The two signals disagree and the
    choice has to see both.

    Travel is free (it is already in motion.npy). Density costs a handful of
    detector calls on the shortlist, about 3 s once, cached -- cheap enough to
    measure rather than assume, which is the only reason it is measured.
    """
    cache = WORK / crop / f"cam{CAM}" / f"window_{n_frames}.json"
    if cache.exists() and not force:
        d = json.loads(cache.read_text())
        return d["start_frame"], d["ranked"]

    cands = flowlib.windows_by_travel(motion, n_frames, W // FLOW_DOWNSCALE, top=10)
    cap = cv2.VideoCapture(str(video))
    ranked = []
    for start, widths in cands:
        counts = []
        for i in np.linspace(start, start + n_frames, 5).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                counts.append(len(detect_frame(model, f, conf, imgsz, device, rig_mask)))
        dens = float(np.mean(counts)) if counts else 0.0
        ranked.append({"start_frame": start, "start_s": round(start / fps, 2),
                       "travel_frame_widths": round(widths, 3),
                       "det_per_frame": round(dens, 2),
                       "score": round(widths * dens, 3)})
    cap.release()
    ranked.sort(key=lambda r: -r["score"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"start_frame": ranked[0]["start_frame"],
                                 "n_frames": n_frames, "ranked": ranked}, indent=1))
    return ranked[0]["start_frame"], ranked


# --------------------------------------------------------------------------
# live window
# --------------------------------------------------------------------------

BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
_SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)


def box_corners(centre, extent):
    """Eight corners of an axis-aligned box. Same convention as viewer.py."""
    return np.asarray(centre) + _SIGNS * (np.asarray(extent) / 2)


class Scene:
    """A flat-shaded wireframe 3D view drawn with cv2 lines.

    Deliberately not a 3D library. One orthographic projection and a line loop
    per box is a few dozen lines of numpy, draws ~12 boxes in well under a
    millisecond, and adds no dependency to a script whose entire point is being
    cheap. The look is taken from Tesla's occupancy view -- unlit, one accent
    colour, a ground grid for scale, opacity standing in for confidence, and a
    camera that lags the action instead of being welded to it.
    """

    def __init__(self, size: int = 480, follow: float = 0.08):
        self.size = size
        self.follow = follow
        self.centre = np.zeros(3)
        self.yaw = 0.0

    def _project(self, pts: np.ndarray, zoom: float) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        x = pts[:, 0] * c - pts[:, 1] * s
        y = pts[:, 0] * s + pts[:, 1] * c
        # Fixed isometric tilt: enough to read as 3D, cheap, never degenerate.
        u = x
        v = y * 0.5 - pts[:, 2] * 0.85
        return np.stack([u * zoom + self.size / 2, v * zoom + self.size * 0.62], 1)

    def draw(self, plants, track, extent, t) -> np.ndarray:
        img = np.full((self.size, self.size, 3), 16, np.uint8)

        if plants:
            target = np.array([np.mean([p["centre"][0] for p in plants]),
                               np.mean([p["centre"][1] for p in plants]), 0.0])
            self.centre += (target - self.centre) * self.follow
        self.yaw = 0.35 + 0.25 * np.sin(t * 0.6)

        span = max(1.0, max((abs(p["centre"][1] - self.centre[1])
                             for p in plants), default=1.0) * 2 + 1.0)
        zoom = self.size * 0.42 / span

        # ground grid, in frame-width units so it carries the scale
        g = []
        lo, hi = self.centre[1] - span, self.centre[1] + span
        for yy in np.arange(np.floor(lo * 2) / 2, hi, 0.5):
            g.append(([-0.6, yy, 0], [0.6, yy, 0]))
        for xx in (-0.5, 0.0, 0.5):
            g.append(([xx, lo, 0], [xx, hi, 0]))
        for a, b in g:
            p = self._project(np.array([a, b]) - self.centre, zoom).astype(int)
            cv2.line(img, tuple(p[0]), tuple(p[1]), (44, 40, 36), 1, cv2.LINE_AA)

        # the rig's own path: the one thing in this scene that actually moves
        if len(track) > 1:
            tr = self._project(np.array(track) - self.centre, zoom).astype(int)
            for i in range(1, len(tr)):
                cv2.line(img, tuple(tr[i - 1]), tuple(tr[i]), (120, 90, 40), 1, cv2.LINE_AA)

        for p in plants:
            conf = min(1.0, p["n"] / 12.0)
            fresh = p.get("fresh", 1.0)
            base = np.array([247, 115, 79], float) if p["n"] >= MIN_OBSERVATIONS \
                else np.array([110, 110, 110], float)
            col = tuple((base * (0.30 + 0.70 * conf) * (0.45 + 0.55 * fresh)).astype(int).tolist())
            ext = [extent[0], extent[1], extent[2] * p.get("height_mult", 1.0)]
            # sitting on the plane, not straddling it
            centre = [p["centre"][0], p["centre"][1], ext[2] / 2]
            c = box_corners(centre, ext) - self.centre
            q = self._project(c, zoom).astype(int)
            for a, b in BOX_EDGES:
                cv2.line(img, tuple(q[a]), tuple(q[b]), col, 1, cv2.LINE_AA)

        cv2.putText(img, f"t={t:5.2f}s  {len(plants)} boxes", (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.putText(img, "height assumed, not measured", (12, self.size - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)
        return img


# --------------------------------------------------------------------------

def run_window(args, ctx, start_frame: int, n_frames: int) -> dict:
    """Reconstruct one window. Everything expensive is already in `ctx`.

    Split out of `main` so a single model load can do several windows -- the
    demo page offers a random clip, and re-paying 1.7 s of startup per window
    to build it would be silly.
    """
    cap, W, H, fps = ctx["cap"], ctx["W"], ctx["H"], ctx["fps"]
    video, motion, model = ctx["video"], ctx["motion"], ctx["model"]
    has_masks, rig_mask = ctx["has_masks"], ctx["rig_mask"]
    prompts, boot, ranked = ctx["prompts"], ctx["boot"], ctx["ranked"]

    moved = flowlib.travel(motion, start_frame, n_frames) / (W // FLOW_DOWNSCALE)
    parked = moved < flowlib.STATIONARY_DRIFT * n_frames
    if parked:
        # Warned, not refused. Any window has to work -- being able to point
        # this at an arbitrary three seconds is the whole claim. A parked window
        # still produces a correct scene: the plants in view are placed at their
        # true in-frame positions, because the nadir projection does not need
        # motion. What motion buys is new ground, so a parked window maps one
        # frame's worth of row and stops. That is a smaller result, not a wrong
        # one, and the output records it rather than hiding it.
        print(f"NOTE: the rig is parked over this window ({moved:.3f} frame widths "
              f"of travel). The plants in view will still be placed correctly, but "
              f"the camera sweeps no new ground, so expect one frame's worth of "
              f"row rather than a strip.")

    # --- run --------------------------------------------------------------
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    sw, sh = W // FLOW_DOWNSCALE, H // FLOW_DOWNSCALE

    cam_xy = np.zeros(2)            # accumulated camera offset, frame widths
    track = [[0.0, 0.0, 0.0]]
    prev_small = None
    dets: list[dict] = []
    footprints: list[float] = []
    field: Field | None = None
    events: list[dict] = []
    scene = None if args.no_live else Scene()

    ms = {"decode": 0.0, "flow": 0.0, "detect": 0.0, "assoc": 0.0, "draw": 0.0}
    frame_ms: list[float] = []
    detect_ms: list[float] = []
    detect_calls = 0
    flow_gap = 0
    flow_gaps = 0
    last_flow = np.zeros(2)
    t_start = time.perf_counter()

    for i in range(n_frames):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            n_frames = i
            break
        small = cv2.cvtColor(cv2.resize(frame, (sw, sh)), cv2.COLOR_BGR2GRAY)
        t1 = time.perf_counter()

        # --- ego-motion ---------------------------------------------------
        pts = deltas = None
        measured = True
        if prev_small is None:
            dx = dy = 0.0
        else:
            if args.parallax_height:
                pts, deltas = flowlib.flow_field(prev_small, small)
                if deltas is None:
                    dx = dy = 0.0
                    measured = False
                else:
                    dx = float(np.median(deltas[:, 0])) * FLOW_DOWNSCALE
                    dy = float(np.median(deltas[:, 1])) * FLOW_DOWNSCALE
            else:
                fx, fy, n = flowlib.median_flow(prev_small, small)
                measured = n > 0
                dx, dy = fx * FLOW_DOWNSCALE, fy * FLOW_DOWNSCALE

            if not measured:
                # Coasting on the last good velocity, not on zero. Zero would
                # silently stop the world frame and pile every later plant up
                # at one position, which looks like a result rather than a
                # failure -- the exact kind of confident nonsense this repo
                # spends its validation gates avoiding.
                flow_gap += 1
                flow_gaps += 1
                if flow_gap > MAX_FLOW_GAP:
                    raise SystemExit(
                        f"flow unmeasurable for {flow_gap} consecutive frames at "
                        f"frame {start_frame + i} (t={(start_frame + i) / fps:.1f}s). "
                        f"The world frame has stopped advancing, so every plant "
                        f"after this point would be placed wrongly. Aborting "
                        f"rather than writing a wrong scene -- pick another --start.")
                dx, dy = float(last_flow[0]), float(last_flow[1])
            else:
                flow_gap = 0
                last_flow = np.array([dx, dy])
        prev_small = small
        # A ground point at image p moves to p + flow, so the camera moved by
        # -flow. World position of a plant is then its image position plus this.
        cam_xy -= np.array([dx, dy]) / W
        t2 = time.perf_counter()

        # --- detection, strided -------------------------------------------
        # `is_real` is load-bearing. Carried-forward boxes exist so the live
        # view does not stutter between detector calls; they are NOT evidence.
        # Folding them into the field would multiply every plant's observation
        # count by the stride while adding no information, and `observations`
        # is exactly the number the viewer turns into confidence.
        is_real = (i % args.stride == 0)
        if is_real:
            dets = detect_frame(model, frame, args.conf, args.imgsz,
                                args.device, rig_mask)
            detect_calls += 1
            detect_ms.append(1000 * (time.perf_counter() - t2))
            footprints.extend(d["w"] for d in dets)
        else:
            dets = carry_forward(dets, dx, dy, W, H)
        t3 = time.perf_counter()

        # The association radius comes from the clip, so it needs the first
        # detections before the field can exist.
        if field is None and footprints:
            foot = float(np.median(footprints)) / W
            field = Field(radius=ASSOC_FRAC * foot)
            detected_foot = foot
            draw = foot * BOX_DRAW_FRAC     # provisional; clamped after the run
            extent = [draw, draw, draw * HEIGHT_FRAC]
            print(f"median detection footprint {foot:.3f} frame widths "
                  f"({np.median(footprints):.0f} px) -> association radius "
                  f"{field.radius:.3f}")

        heights = []
        if field is not None and is_real:
            if args.parallax_height and deltas is not None:
                heights = parallax_height(
                    pts, deltas, dets,
                    float(np.median(np.hypot(deltas[:, 0], deltas[:, 1]))),
                    FLOW_DOWNSCALE)
            new_ids, seen_ids = [], []
            for k, d in enumerate(dets):
                gx, gy = to_ground(d["u"], d["v"], W, H)
                pid, is_new = field.observe(
                    gx + cam_xy[0], gy + cam_xy[1], 0.0, d["score"], i, i / fps, k,
                    px=[round(d["u"], 1), round(d["v"], 1),
                        round(d["w"], 1), round(d["h"], 1)])
                seen_ids.append(pid)
                if is_new:
                    new_ids.append(pid)
                if heights:
                    p = field.plants[pid]
                    hm = heights[k]
                    p["height_mult"] = p.get("height_mult", hm) * 0.7 + hm * 0.3
            events.append({"frame": i, "t": round(i / fps, 4),
                           "cam": [round(float(cam_xy[0]), 5), round(float(cam_xy[1]), 5)],
                           "new": sorted(set(new_ids)), "seen": sorted(set(seen_ids))})

        if field is not None:
            # Freshness decays on every frame, not only on detector frames --
            # it is a display property, so it may run at render rate.
            for p in field.plants:
                p["fresh"] = 1.0 if p["last_frame"] == i else max(
                    0.0, 1.0 - (i - p["last_frame"]) / 10.0)
        track.append([float(cam_xy[0]), float(cam_xy[1]), 0.0])
        t4 = time.perf_counter()

        ms["decode"] += t1 - t0
        ms["flow"] += t2 - t1
        ms["detect"] += t3 - t2
        ms["assoc"] += t4 - t3
        frame_ms.append(1000 * (t4 - t0))

        t_draw = time.perf_counter()
        if scene is not None and field is not None:
            left = frame.copy()
            for d in dets:
                x1 = int(d["u"] - d["w"] / 2); y1 = int(d["v"] - d["h"] / 2)
                x2 = int(d["u"] + d["w"] / 2); y2 = int(d["v"] + d["h"] / 2)
                col = (120, 170, 120) if d.get("carried") else (79, 115, 247)
                cv2.rectangle(left, (x1, y1), (x2, y2), col, 2)
            left = cv2.resize(left, (scene.size, scene.size))
            right = scene.draw(field.plants, track, extent, i / fps)
            cv2.imshow("rcsa realtime3d  --  nadir | coarse 3D field",
                       np.hstack([left, right]))
            if cv2.waitKey(1) & 0xFF == 27:
                break
        ms["draw"] += time.perf_counter() - t_draw

    elapsed = time.perf_counter() - t_start
    if scene is not None:
        cv2.destroyAllWindows()

    if field is None:
        # A window with nothing in it is an answer, not a failure. Bare soil
        # between beds is real, and refusing to report it would break the one
        # property that matters here -- that an arbitrary three seconds can be
        # pointed at this and get back whatever is actually there.
        print("no detections in this window -- bare soil, or nothing the "
              "prompts match. Reporting an empty field.")
        field = Field(radius=0.0)
        detected_foot = 0.0
        extent = [0.0, 0.0, 0.0]

    # --- report -----------------------------------------------------------
    per = {k: 1000 * v / max(1, n_frames) for k, v in ms.items()}
    # The live window is a presentation cost, not a reconstruction cost, so the
    # headline number excludes it -- and says that it does, with both figures
    # printed, because quoting only the flattering one is how this sort of claim
    # goes wrong.
    pipeline_s = elapsed - ms["draw"]
    achieved = n_frames / pipeline_s
    wall_fps = n_frames / elapsed
    print(f"\ndecode {per['decode']:.1f}ms  flow {per['flow']:.1f}ms  "
          f"detect {per['detect']:.1f}ms (every {args.stride})  "
          f"assoc {per['assoc']:.1f}ms"
          + (f"  [draw {per['draw']:.1f}ms, excluded]" if ms["draw"] else ""))
    print(f"{n_frames} frames in {elapsed:.2f}s  ->  {achieved:.1f} fps "
          f"(clip is {fps:g} fps, so {achieved / fps:.2f}x real time); "
          f"worst frame {max(frame_ms):.1f}ms against a {1000 / fps:.1f}ms budget")
    if ms["draw"]:
        print(f"  with the live window drawn: {wall_fps:.1f} fps "
              f"({wall_fps / fps:.2f}x real time)")

    # Box size is settled only now, because it is clamped against the plant
    # spacing this window actually produced.
    confirmed = field.confirmed()
    if len(confirmed) >= 2:
        pc = np.array([p["centre"][:2] for p in confirmed])
        dd = np.hypot(pc[:, None, 0] - pc[None, :, 0], pc[:, None, 1] - pc[None, :, 1])
        np.fill_diagonal(dd, np.inf)
        nn_spacing = float(np.median(dd.min(1)))
        draw = min(detected_foot * BOX_DRAW_FRAC, nn_spacing * BOX_SPACING_FRAC)
        extent = [draw, draw, draw * HEIGHT_FRAC]
        print(f"detected footprint {detected_foot:.3f}, median plant spacing "
              f"{nn_spacing:.3f} ({detected_foot / nn_spacing:.2f}x) -> boxes drawn "
              f"at {draw:.3f} so neighbours stay separate")
    else:
        nn_spacing = None

    print(f"{len(confirmed)} plants ({len(field.plants) - len(confirmed)} dropped "
          f"below {MIN_OBSERVATIONS} sightings), {detect_calls} detector calls"
          + (f", {flow_gaps} unmeasurable flow frames coasted" if flow_gaps else ""))
    print(f"height is {'from flow parallax -- relative, never metric' if args.parallax_height else 'ASSUMED, not measured'}; "
          f"every footprint is the same")

    pct = lambda a, q: round(float(np.percentile(a, q)), 2) if len(a) else None

    out = {
        "stage": "realtime3d",
        "claim": "coarse plant map: position measured from motion, "
                 "height and size assumed",
        "crop": args.crop,
        "cam": CAM,
        "scale": 1.0,
        "scale_applied": False,
        "unitless": True,
        "unit": "one frame width on the soil plane",
        "metres_per_unit": None,
        "metres_per_unit_note": "the ground width of one video frame, i.e. "
                                "2*h*tan(hfov/2). One tape measure in the field "
                                "sets it and makes every number here metric.",
        "frame": "nadir ground plane; x across the row, y along it, z up; "
                 "origin at the first frame's centre",
        # Guard rail. `plants.json` uses the same field names but its units are
        # VGGT reconstruction units in a flatten.py-straightened frame, so
        # diffing centre_ground between the two files produces nonsense.
        "comparable_to_plants_json": False,
        "height_source": "flow-parallax (relative)" if args.parallax_height else "assumed",
        "method": "nadir similarity approximation + optical-flow ego-motion; "
                  "no solver, no triangulation, no depth network",
        "assumptions": [
            "The camera is nadir and the soil is flat, so pixel-to-ground is a "
            "pure scale. rig_solve.py measured cam3 at 107 and 75 degrees to the "
            "two ground cameras rather than 90 and 90, so cam3 is a few degrees "
            "off nadir and the true mapping is a homography. Over one window the "
            "residual is far below one box width.",
            "Ego-motion is pure translation. No rotation is estimated and there "
            "is no drift correction -- flatten.py exists because that error "
            "compounds. Valid over seconds, not over minutes.",
            "Box size is a drawing choice and carries no information. The "
            "detected footprint runs wider than the gap between plants (the same "
            "effect README.md reports at 1.94x for the VGGT field), so boxes are "
            "drawn smaller than detected purely so neighbours read as separate.",
            ("Height is relative, from flow parallax, and never metric."
             if args.parallax_height else
             "Height is 0.5x the footprint and was never measured at all. For "
             "scale, lift_boxes.py measured height-to-footprint at 0.38 for "
             "nadir-only plants and 0.77 for side-observed ones."),
        ],
        "clip": {"video": str(video.relative_to(REPO)), "start_s": round(start_frame / fps, 3),
                 "seconds": round(n_frames / fps, 3), "fps": fps,
                 "frames": n_frames, "travel_frame_widths": round(moved, 3),
                 "window_mode": "auto (ranked on travel x plant density)"
                                if args.start is None else "explicit --start",
                 "parked": bool(parked),
                 "window_shortlist": ranked},
        "detector": {"model": "yoloe-11l-seg.pt" if has_masks else "yolov8x-worldv2.pt",
                     "prompts": prompts, "conf": args.conf, "imgsz": args.imgsz,
                     "stride": args.stride, "calls": detect_calls,
                     "masks_available": has_masks, "masks_used": False,
                     "rig_mask_used": rig_mask is not None},
        "association": {"method": "greedy nearest neighbour in ego-compensated "
                                  "world coordinates",
                        "radius": round(field.radius, 5),
                        "rule": f"{ASSOC_FRAC} x median detected head width",
                        "median_footprint_px": round(float(np.median(footprints)), 1),
                        "carried_detections_counted_as_evidence": False},
        "timing": {**{f"{k}_ms": round(v, 2) for k, v in per.items()},
                   "total_s": round(pipeline_s, 3), "fps": round(achieved, 2),
                   "realtime_factor": round(achieved / fps, 3),
                   "wall_s_including_draw": round(elapsed, 3),
                   "fps_including_draw": round(wall_fps, 2),
                   "frame_ms_p50": pct(frame_ms, 50),
                   "frame_ms_p90": pct(frame_ms, 90),
                   "frame_ms_max": round(max(frame_ms), 2) if frame_ms else None,
                   "frame_budget_ms": round(1000 / fps, 2),
                   # Throughput and latency are different claims and only the
                   # first one is comfortable. The stride makes the cost
                   # bimodal: a detector frame runs ~63 ms and the two after it
                   # run ~4 ms, so the average clears the budget nearly 3x
                   # while the worst single frame grazes it. Reading this clip
                   # from a file that does not matter. Off a live camera it
                   # would need a one-frame queue -- which is the
                   # "draw one perception frame behind" design already borrowed
                   # here, so the buffer is the design rather than a patch.
                   "latency_note": "cost is bimodal by stride: detector frames "
                                   "~63ms, carried frames ~4ms. Throughput "
                                   "clears real time ~3x; a live feed would "
                                   "need a one-frame queue.",
                   "detect_ms_when_run_p50": pct(detect_ms, 50),
                   "detect_ms_when_run_max": round(max(detect_ms), 2) if detect_ms else None,
                   "clock": "steady state, live-window drawing excluded; "
                            "startup reported separately in `startup`",
                   "flow_gaps": flow_gaps},
        "startup": boot,
        "box_extent": [round(e, 5) for e in extent],
        "extent_source": "a drawing size, not a measurement: min(0.62 x detected "
                         "footprint, 0.80 x median plant spacing), height 0.5 x "
                         "that. No per-plant size was estimated.",
        "detected_footprint": round(detected_foot, 5),
        "median_plant_spacing": round(nn_spacing, 5) if nn_spacing else None,
        "footprint_over_spacing": round(detected_foot / nn_spacing, 3) if nn_spacing else None,
        "min_observations": MIN_OBSERVATIONS,
        "camera_track": [[round(c, 5) for c in p] for p in track],
        "plants": [{
            "id": p["id"],
            # Boxes sit ON the plane, so the centre's z is half the height.
            "centre_ground": [round(p["centre"][0], 5), round(p["centre"][1], 5),
                              round(extent[2] * p.get("height_mult", 1.0) / 2, 5)],
            "extent": [round(extent[0], 5), round(extent[1], 5),
                       round(extent[2] * p.get("height_mult", 1.0), 5)],
            "height_mult": round(p.get("height_mult", 1.0), 4),
            "observations": p["n"],
            "score": round(p["score_sum"] / p["n"], 4),
            "first_frame": p["first_frame"],
            "last_frame": p["last_frame"],
            "confirmed": p["n"] >= MIN_OBSERVATIONS,
            "members": p["members"],
        } for p in field.plants],
        "events": events,
    }

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop")
    ap.add_argument("--start", type=float, default=None,
                    help="window start in seconds; default picks the best-moving window")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--stride", type=int, default=STRIDE,
                    help="detect every Nth frame, carry the rest forward on flow")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--parallax-height", action="store_true",
                    help="derive coarse relative height from flow instead of assuming it")
    ap.add_argument("--no-live", action="store_true", help="skip the live window")
    ap.add_argument("--rescan", action="store_true", help="recompute motion.npy")
    ap.add_argument("--html", action="store_true",
                    help="also build the standalone viewer page for this window")
    ap.add_argument("--windows", type=int, default=1, metavar="N",
                    help="reconstruct N random windows instead of one, so the "
                         "page can offer a random clip. Uniform over the whole "
                         "video on purpose: a demo that only works on windows "
                         "chosen for it is not a demo of working on any window.")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed for --windows, so a page can be rebuilt identically")
    args = ap.parse_args()

    video = FOOTAGE / args.crop / f"{args.crop}_{CAM}.avi"
    if not video.exists():
        raise SystemExit(f"no nadir clip at {video}")

    if args.seconds > MAX_SECONDS:
        raise SystemExit(
            f"--seconds {args.seconds:g} refused: there is no drift correction in "
            f"this stage, so translation-only accumulation bends the field the "
            f"longer it runs (that is what flatten.py exists to undo). "
            f"{MAX_SECONDS:g}s is the cap.")
    if args.seconds > WARN_SECONDS:
        print(f"WARNING: {args.seconds:g}s is past the {WARN_SECONDS:g}s point where "
              f"uncorrected ego-motion drift starts to matter. Positions near the "
              f"end of the window are less trustworthy than those near the start.")

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(round(args.seconds * fps))

    motion = flowlib.motion_cache(args.crop, video, CAM, FLOW_DOWNSCALE, args.rescan)

    # --- model ------------------------------------------------------------
    # Startup is measured but kept out of the frame clock, and reported
    # separately. It has to be: the first MPS inference pays about 3.3 s of
    # graph compilation and the text embedding about 1.2 s, so folding those
    # into a 45-frame run would read as 8 fps -- slower than the clip -- while
    # the steady state is three times faster than the clip. Quoting either
    # number alone is misleading, so the output carries both.
    boot = {}
    t = time.perf_counter()
    prompts = prompts_for(args.crop, CAM)
    model, has_masks = load_model(prefer_seg=True)
    boot["model_load_s"] = round(time.perf_counter() - t, 3)

    t = time.perf_counter()
    try:
        if has_masks:
            model.set_classes(prompts, model.get_text_pe(prompts))
        else:
            model.set_classes(prompts)
    except Exception as exc:
        raise SystemExit(
            f"text prompt embedding failed ({type(exc).__name__}: {exc}).\n"
            f"YOLOE's text encoder needs mobileclip_blt.ts in the repo root; it "
            f"is gitignored via *.ts, so a fresh clone does not have it. "
            f"Ultralytics downloads it on first use -- run "
            f"scripts/detect.py once, or pass --boxes-only to use YOLO-World.")
    boot["text_embedding_s"] = round(time.perf_counter() - t, 3)
    print(f"prompts: {prompts}")

    rig_mask = None
    mask_path = WORK / args.crop / f"cam{CAM}" / "rig_mask.png"
    if mask_path.exists():
        rig_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if rig_mask is not None and rig_mask.shape != (H, W):
            rig_mask = cv2.resize(rig_mask, (W, H), interpolation=cv2.INTER_NEAREST)
        print(f"reusing cached {mask_path.relative_to(REPO)}")

    t = time.perf_counter()
    blank = np.zeros((H, W, 3), np.uint8)
    for _ in range(3):
        model.predict(blank, imgsz=args.imgsz, conf=args.conf,
                      device=args.device, verbose=False)
    boot["warmup_s"] = round(time.perf_counter() - t, 3)
    boot["total_s"] = round(sum(boot.values()), 3)
    print(f"startup {boot['total_s']:.1f}s "
          f"(load {boot['model_load_s']:.1f} + text {boot['text_embedding_s']:.1f} "
          f"+ warm-up {boot['warmup_s']:.1f}) -- excluded from the frame clock")

    # --- which window(s) --------------------------------------------------
    ranked = []
    if args.windows > 1:
        # Uniform over the clip, not cherry-picked. Some of these will land in
        # the parked first two minutes and come back with a handful of plants
        # and no sweep; that is the honest shape of this footage and the page
        # says so per clip rather than hiding the dull ones.
        rng = random.Random(args.seed)
        last = max(0, len(motion) - n_frames - 1)
        starts = sorted(rng.randint(0, last) for _ in range(args.windows))
        print(f"{args.windows} random windows (seed {args.seed}): "
              + ", ".join("%.0fs" % (s / fps) for s in starts))
    elif args.start is None:
        start_frame, ranked = choose_window(
            args.crop, video, motion, n_frames, W, fps, model, args.conf,
            args.imgsz, args.device, rig_mask, args.rescan)
        best = ranked[0]
        runners = ", ".join("%.0fs" % r["start_s"] for r in ranked[1:4])
        print(f"window chosen on travel x density: t={best['start_s']:.1f}s "
              f"({best['travel_frame_widths']:.2f} frame widths, "
              f"{best['det_per_frame']:.1f} det/frame); runners-up {runners}")
        starts = [start_frame]
    else:
        starts = [int(round(args.start * fps))]

    ctx = {"cap": cap, "W": W, "H": H, "fps": fps, "video": video,
           "motion": motion, "model": model, "has_masks": has_masks,
           "rig_mask": rig_mask, "prompts": prompts, "boot": boot,
           "ranked": ranked}

    results = []
    for k, sf in enumerate(starts):
        if len(starts) > 1:
            print(f"\n[{k + 1}/{len(starts)}] t={sf / fps:.1f}s")
        results.append(run_window(args, ctx, sf, n_frames))
    cap.release()

    out_dir = WORK / args.crop / f"cam{CAM}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(results) > 1:
        payload = {"crop": args.crop, "cam": CAM, "seed": args.seed,
                   "windows": results}
        path = out_dir / "realtime_multi.json"
    else:
        payload = results[0]
        path = out_dir / "realtime.json"
    path.write_text(json.dumps(payload, indent=1))
    print(f"\n-> {path.relative_to(REPO)} ({path.stat().st_size / 1024:.0f} KB)")

    if args.html:
        import realtime_viewer
        realtime_viewer.render(
            payload, REPO / "results" / "field" / f"{args.crop}_realtime.html",
            palette=realtime_viewer.load_palette(out_dir))


if __name__ == "__main__":
    main()
