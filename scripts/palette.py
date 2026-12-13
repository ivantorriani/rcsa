#!/usr/bin/env python3
"""Read the demo's colours off the footage instead of inventing them.

The realtime viewer used to draw its boxes in `#ff7043`, which is a colour no
cabbage has ever been. It was chosen to match `viewer.py`, which is a reason to
keep two pages consistent and not a reason to pick orange. If the page is
claiming "this box is that plant", the box may as well be the colour the plant
actually is, and the ground may as well be the colour the ground actually is.

So both come out of the clip. For every detector frame in a window, the plant
pixels are the excess-green survivors inside the detection boxes and the soil
pixels are everything outside them that excess-green rejects. `plant_features.py`
already established why the mask is needed: an axis-aligned box over a plant is
only 0.57-0.86 vegetation, so unmasked box contents are part soil and the median
lands somewhere between the two.

Two things the measured numbers cannot be used for directly:

  Saturation. These are 640x480 MJPEG frames with a median saturation of 0.169,
  so the honest plant colour is a desaturated olive that disappears against a
  dark scene. The hue is the part worth trusting; the accent keeps the measured
  hue and lifts S and V to something a screen can draw.

  The soil. It is measured under whatever the sky was doing that afternoon, and
  the shader needs a base to vary around rather than a single flat value, so the
  render gets a dark and a light sample a fixed distance either side of the
  median in value.

This writes `work/<crop>/cam3/palette.json` and prints it. Re-run it if the
footage changes; nothing downstream re-derives it.
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"

EXG_FLOOR = 0.02      # plant_features.py's threshold, same footage
SOIL_EXG_CEIL = -0.01  # comfortably not-vegetation, so leaf edges do not leak in
MAX_FRAMES = 80        # plenty; the colour converges in far fewer


def excess_green(bgr: np.ndarray) -> np.ndarray:
    """2g - r - b over the channel sum, which is what the mask in route B uses."""
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    s = np.clip(r + g + b, 1e-6, None)
    return (2 * g - r - b) / s


def sample(video: Path, windows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Collect plant and soil pixels over every detector frame of every window."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0

    plant, soil = [], []
    taken = 0
    for w in windows:
        start = w["clip"]["start_s"]
        boxes_by_frame: dict[int, list] = {}
        for p in w["plants"]:
            for m in p["members"]:
                if m.get("px"):
                    boxes_by_frame.setdefault(m["frame"], []).append(m["px"])
        for f in sorted(boxes_by_frame):
            if taken >= MAX_FRAMES:
                break
            cap.set(cv2.CAP_PROP_POS_MSEC, (start + f / w["clip"]["fps"]) * 1000)
            ok, bgr = cap.read()
            if not ok:
                continue
            taken += 1
            h, wd = bgr.shape[:2]
            exg = excess_green(bgr)
            inside = np.zeros((h, wd), bool)
            for u, v, bw, bh in boxes_by_frame[f]:
                x0, x1 = int(max(0, u - bw / 2)), int(min(wd, u + bw / 2))
                y0, y1 = int(max(0, v - bh / 2)), int(min(h, v + bh / 2))
                inside[y0:y1, x0:x1] = True
            plant.append(bgr[inside & (exg > EXG_FLOOR)])
            soil.append(bgr[~inside & (exg < SOIL_EXG_CEIL)])
    cap.release()
    print(f"  sampled {taken} detector frames at {fps:g} fps")
    return np.vstack([p for p in plant if len(p)]), np.vstack([s for s in soil if len(s)])


HUE_FLOOR_SAT = 0.12   # below this, hue is compression noise with an angle


def hsv_of(px: np.ndarray) -> tuple[float, float, float]:
    """Colour as H in degrees, S and V in 0..1.

    S and V are medians -- these selections still contain stragglers and a mean
    lets them vote. H is not: a per-channel median taken in RGB and converted
    afterwards is not a median colour, and on the soil it collapsed to exactly
    0 degrees because the median red happened to top the median green by one
    count. Hue gets the same treatment `plant_features.py` gives it instead: a
    saturation-weighted circular mean over pixels saturated enough to have a
    meaningful hue, so 350 and 10 average to 0 rather than 180 and a grey pixel
    cannot outvote a brown one.
    """
    flat = px.reshape(-1, 3)
    hsv = cv2.cvtColor(flat.reshape(-1, 1, 3).astype(np.uint8),
                       cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0] * 2, hsv[:, 1] / 255, hsv[:, 2] / 255
    keep = s > HUE_FLOOR_SAT
    if keep.sum() < 64:
        keep = np.ones_like(s, bool)
    ang, wgt = np.deg2rad(h[keep]), s[keep]
    mean = np.arctan2(float((np.sin(ang) * wgt).sum()),
                      float((np.cos(ang) * wgt).sum()))
    # and then the median of the offsets from that mean, which is the circular
    # median: on the soil the mean sat at 11 degrees while three quarters of
    # the pixels were between 16 and 26, because the dark end of a wet-brown
    # distribution has a long red tail and a mean follows it. 11 degrees is a
    # mauve; the soil is not mauve.
    off = np.rad2deg(((ang - mean + np.pi) % (2 * np.pi)) - np.pi)
    o = np.argsort(off)
    cw = np.cumsum(wgt[o])
    med = off[o][min(len(o) - 1, int(np.searchsorted(cw, cw[-1] / 2)))]
    return float((np.rad2deg(mean) + med) % 360), float(np.median(s)), float(np.median(v))


def hexof(h_deg: float, s: float, v: float) -> str:
    r, g, b = colorsys.hsv_to_rgb((h_deg % 360) / 360, min(1, max(0, s)),
                                  min(1, max(0, v)))
    return "#%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255))


def build(crop: str, src: Path) -> dict:
    payload = json.loads(src.read_text())
    windows = payload.get("windows", [payload])
    video = REPO / windows[0]["clip"]["video"]
    plant_px, soil_px = sample(video, windows)
    ph, ps, pv = hsv_of(plant_px)
    sh, ss, sv = hsv_of(soil_px)
    print(f"  plant: {len(plant_px):>7} px  H={ph:6.1f} S={ps:.3f} V={pv:.3f}  "
          f"{hexof(ph, ps, pv)}")
    print(f"  soil : {len(soil_px):>7} px  H={sh:6.1f} S={ss:.3f} V={sv:.3f}  "
          f"{hexof(sh, ss, sv)}")
    return {
        "crop": crop,
        "source": str(video.relative_to(REPO)),
        "plant_measured": {"hex": hexof(ph, ps, pv), "h": round(ph, 1),
                           "s": round(ps, 3), "v": round(pv, 3),
                           "pixels": int(len(plant_px))},
        "soil_measured": {"hex": hexof(sh, ss, sv), "h": round(sh, 1),
                          "s": round(ss, 3), "v": round(sv, 3),
                          "pixels": int(len(soil_px))},
        # measured hue, drawable S and V
        "accent": hexof(ph, max(0.62, min(0.88, ps * 3.2)), max(0.74, min(0.95, pv * 1.9))),
        # the head itself, which is drawn as a surface and not as a signal, so
        # it keeps far more of the measured saturation than the accent does
        "leaf": hexof(ph, min(0.58, ps * 3.4), min(0.64, pv * 1.26)),
        "leaf_hi": hexof(ph - 5, min(0.44, ps * 2.6), min(0.88, pv * 1.74)),
        "leaf_lo": hexof(ph + 7, min(0.66, ps * 3.8), max(0.12, pv * 0.34)),
        "accent_deep": hexof(ph, max(0.70, min(0.95, ps * 3.4)), max(0.34, pv * 0.85)),
        "provisional": hexof(ph, 0.14, 0.52),
        "soil": hexof(sh, min(0.45, ss * 1.5), min(0.42, sv * 1.0)),
        "soil_dark": hexof(sh, min(0.52, ss * 1.7), max(0.10, min(0.26, sv * 0.62))),
        "soil_light": hexof(sh, min(0.38, ss * 1.2), min(0.60, sv * 1.42)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop")
    ap.add_argument("--in", dest="src", default=None)
    args = ap.parse_args()
    src = Path(args.src) if args.src else (
        WORK / args.crop / "cam3" / "realtime_multi.json")
    if not src.exists():
        raise SystemExit(f"no {src}; run scripts/realtime3d.py {args.crop} first")
    pal = build(args.crop, src)
    out = src.parent / "palette.json"
    out.write_text(json.dumps(pal, indent=2) + "\n")
    print(f"-> {out.relative_to(REPO)}")
    print(json.dumps(pal, indent=2))


if __name__ == "__main__":
    main()
