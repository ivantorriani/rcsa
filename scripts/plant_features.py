#!/usr/bin/env python3
"""Measure every plant, twice where possible, and say which measurement is which.

`plants.json` holds where each plant is and how big its box is. Nothing in the
pipeline has ever looked at what colour a plant is, and colour is most of what a
camera can contribute to a harvest decision once absolute size turns out to be
unavailable. This stage fills that in, and computes the shape ratios that
survive an unknown scale.

Colour is measured along two independent routes, and they are kept apart on
purpose:

  route A, the point cloud.  `cloud_flat.ply` already carries per-point RGB in
    the same straightened ground frame as the boxes, so selecting the points
    inside a plant's box is a pure spatial query. Cheap, and it sees the plant
    from every keyframe at once.

  route B, the keyframes.  Re-crop the source JPEG through the detection polygon
    that produced the plant. Tighter -- the polygon excludes the soil an
    axis-aligned box cannot -- but it sees only the handful of frames used.

Two routes that agree are worth more than either alone, and where they disagree
that disagreement is the most honest uncertainty signal available here. It is
reported per plant rather than averaged away, because averaging two numbers that
contradict each other produces a third number that is wrong in a new way.

Soil has to come out first. The boxes over-span -- measured, median footprint is
1.94x the median gap to the next plant -- so an axis-aligned selection around a
plant contains a good deal of ground. Measured on this field, box contents run
only 0.57 to 0.86 vegetation, and masking changed one plant's mean hue from 144
to 106 degrees. Every colour statistic below is computed on excess-green
survivors, never on raw box contents.

Hue needs a second guard, and it turns out to be the one that decides whether
colour is usable here at all. These clips are 640x480 MJPEG and the voxel filter
averages colour within each cell, so saturation is low -- median 0.169 across
the field, with only about one plant in ten above 0.25. Hue is unstable as
saturation approaches zero, which would let a grey pixel vote as confidently as
a green leaf. Two consequences, both of them reported rather than smoothed over:

  Hue means are saturation-weighted circular means, so a washed-out pixel
  cannot outvote a saturated one and 350 degrees averaged with 10 does not come
  out at 180.

  Pixel-fraction statistics -- how much of this plant is yellow -- count only
  pixels saturated past HUE_SEPARABLE_SAT. Without that term the field's
  apparent yellow fraction has a median of 0.181 and exceeds 5% on 82% of
  plants, which would condemn nearly the whole bed on the strength of
  compression noise. With it the median falls to 0.021, and the plants whose
  colour genuinely cannot be read are flagged as such instead of being handed a
  reassuring low number.

Both flags go to the rules layer as preconditions, not as numbers to threshold.
A gate that cannot be evaluated says so and names what was missing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"

# Excess green, 2G-R-B, on channels in [0,1]. The whole-cloud distribution runs
# p5 -0.039 / p25 -0.012 / p50 0.039 / p75 0.102 / p95 0.169, so the soil and
# vegetation modes sit either side of roughly zero. 0.02 is placed just into the
# vegetation side: a threshold at zero would admit half the soil, and one at the
# median would discard genuine leaf.
EXG_FLOOR = 0.02

# Below this a plant's colour is not reported as decision-grade. Both guards
# matter for different reasons -- too few points means no statistic, too little
# saturation means the hue of those points is noise.
MIN_COLOUR_POINTS = 20       # 4 of 190 plants fall under this; they are kept
                             # and marked, not dropped
MIN_SATURATION = 0.10        # below this a plant's colour is effectively grey

# Saturation a pixel needs before its hue is allowed to vote on which colour
# band it falls in. This is the threshold that decides whether colour defects
# are measurable at all on this footage, and the measurement says mostly not:
# at 0.0 the field's apparent "yellow" fraction has a median of 0.181 and
# exceeds 5% on 82% of plants, which would condemn almost the whole bed. Most
# of that is hue noise on washed-out pixels. Requiring 0.25 drops the median to
# 0.021 -- but only 11% of plants have a mean saturation that high, so for the
# rest the honest answer is that this footage cannot tell. That is reported as
# an unmet precondition rather than as a low number.
HUE_SEPARABLE_SAT = 0.25

# Radial bands for the crown test, as fractions of the footprint radius. A
# wrapped head stands proud in the middle; a rosette does not. The gap between
# the bands keeps a noisy middle ring out of both.
CROWN_INNER = 0.40
CROWN_OUTER = 0.60

# Specular highlight proxy for leaf turgor: bright and unsaturated at once.
# Crude at this resolution, which is why the gate that uses it is support-only.
GLOSS_V_FLOOR = 0.75
GLOSS_S_CEIL = 0.15

# How many of a plant's sightings route B re-crops. Members are stored
# best-scoring first, so this takes the clearest views rather than a sample.
KEYFRAME_CROPS = 5

# Above this the extents are not reporting one plant each. Plants in this bed
# sit 0.09-0.12 apart against footprints of 0.07-0.33, and a footprint wider
# than the gap to the next plant has taken in its neighbour. 1.2 allows for
# genuinely touching canopy; 1.94, which is what this field measures, does not.
EXTENT_TRUST_RATIO = 1.2

SRC_W, SRC_H = 640, 480      # detection polygons are in source pixels


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Nx3 RGB in [0,1] -> Nx3 HSV, hue in degrees. Written out rather than
    pulled from matplotlib so this stage needs nothing the 3D venv lacks."""
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx = rgb.max(axis=1)
    mn = rgb.min(axis=1)
    d = mx - mn
    h = np.zeros_like(mx)
    nz = d > 1e-12
    # Standard piecewise hue, guarded so a grey pixel gets 0 rather than a nan.
    ri = nz & (mx == r)
    gi = nz & (mx == g) & ~ri
    bi = nz & (mx == b) & ~ri & ~gi
    h[ri] = ((g[ri] - b[ri]) / d[ri]) % 6
    h[gi] = (b[gi] - r[gi]) / d[gi] + 2
    h[bi] = (r[bi] - g[bi]) / d[bi] + 4
    s = np.where(mx > 1e-12, d / np.maximum(mx, 1e-12), 0.0)
    return np.stack([h * 60.0, s, mx], axis=1)


def circular_mean_deg(angles: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean of angles that wrap. A plain mean of 350 and 10 degrees is
    180, which is the opposite of the answer."""
    if weights.sum() <= 0:
        return float("nan")
    rad = np.deg2rad(angles)
    x = np.average(np.cos(rad), weights=weights)
    y = np.average(np.sin(rad), weights=weights)
    return float(np.rad2deg(np.arctan2(y, x)) % 360.0)


def colour_stats(rgb: np.ndarray, yellow_below_deg: float) -> dict:
    """Colour statistics for one plant's pixels, vegetation only.

    `rgb` is every pixel the selection caught, soil included; the excess-green
    mask is applied here so no caller can forget it.
    """
    n_all = len(rgb)
    if n_all == 0:
        return {"colour_points": 0, "veg_fraction": None, "hue_deg": None,
                "sat_mean": None, "hue_iqr_deg": None, "yellow_fraction": None,
                "hue_separable_fraction": None, "gloss_fraction": None}

    exg = 2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]
    veg = exg > EXG_FLOOR
    veg_fraction = float(veg.mean())
    if veg.sum() < MIN_COLOUR_POINTS:
        return {"colour_points": int(veg.sum()), "veg_fraction": veg_fraction,
                "hue_deg": None, "sat_mean": None, "hue_iqr_deg": None,
                "yellow_fraction": None, "hue_separable_fraction": None,
                "gloss_fraction": None}

    hsv = rgb_to_hsv(rgb[veg])
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    # Saturation-weighted, so a washed-out pixel cannot outvote a saturated one.
    hue_mean = circular_mean_deg(hue, sat)
    q1, q3 = np.percentile(hue, [25, 75])

    return {
        "colour_points": int(veg.sum()),
        "veg_fraction": veg_fraction,
        "hue_deg": hue_mean,
        "sat_mean": float(sat.mean()),
        "hue_iqr_deg": float(q3 - q1),
        # Yellowing, as a share of vegetation. Both conditions are needed: the
        # hue has to be out of the green band *and* the pixel has to be
        # saturated enough for that hue to be a measurement rather than noise.
        # Dropping the saturation term triples this number without any plant
        # having changed colour.
        "yellow_fraction": float(((hue < yellow_below_deg) &
                                  (sat > HUE_SEPARABLE_SAT)).mean()),
        "hue_separable_fraction": float((sat > HUE_SEPARABLE_SAT).mean()),
        "gloss_fraction": float(((val > GLOSS_V_FLOOR) &
                                 (sat < GLOSS_S_CEIL)).mean()),
    }


def crown_rise(pts: np.ndarray, centre: np.ndarray, footprint: float) -> float | None:
    """Does the middle of the plant stand above its edge?

    The project's own v2 prompt leans on this discriminator in words -- cabbage
    leaves curve inward and hide the centre, broccoli leaves arch outward and
    leave it open. This is that, as a number, and it needs no scale.
    """
    if footprint <= 0 or len(pts) < MIN_COLOUR_POINTS:
        return None
    r = np.linalg.norm(pts[:, :2] - centre[:2], axis=1) / (footprint / 2)
    inner = pts[r <= CROWN_INNER, 2]
    outer = pts[(r >= CROWN_OUTER) & (r <= 1.0), 2]
    if len(inner) < 5 or len(outer) < 5:
        return None
    hi, ho = float(np.median(inner)), float(np.median(outer))
    if ho <= 1e-6:
        return None
    return hi / ho


def route_a(plants: list[dict], cloud_path: Path, yellow_below: float) -> list[dict]:
    """Colour and crown shape from the point cloud, by box selection."""
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(cloud_path))
    P = np.asarray(cloud.points)
    C = np.asarray(cloud.colors)
    print(f"  cloud {len(P):,} points")
    if len(C) != len(P):
        raise SystemExit(f"{cloud_path} has no per-point colour; "
                         "colour cannot be measured from the cloud")

    out = []
    for p in plants:
        centre = np.asarray(p["centre_ground"], dtype=float)
        extent = np.asarray(p["extent"], dtype=float)
        lo, hi = centre - extent / 2, centre + extent / 2
        sel = np.all((P >= lo) & (P <= hi), axis=1)
        pts, rgb = P[sel], C[sel]

        stats = colour_stats(rgb, yellow_below)
        fp = float((extent[0] + extent[1]) / 2)
        stats["crown_rise"] = crown_rise(pts, centre, fp)
        stats["box_points"] = int(sel.sum())
        out.append(stats)
    return out


def route_b(plants: list[dict], crop: str, yellow_below: float) -> list[dict]:
    """Colour from the source keyframes, through each detection's own polygon."""
    import cv2

    cache: dict[tuple[str, str], np.ndarray] = {}
    out = []
    for p in plants:
        pixels = []
        used = []
        for m in p["members"][:KEYFRAME_CROPS]:
            cam = m["cam"]
            src = WORK / crop / f"cam{cam}"
            key = (cam, m["keyframe"])
            if key not in cache:
                img = cv2.imread(str(src / "keyframes" / m["keyframe"]))
                if img is None:
                    continue
                cache[key] = img
            img = cache[key]

            dets = _detections(src)
            frame = dets.get(m["keyframe"]) or []
            if m["det_index"] >= len(frame):
                continue
            det = frame[m["det_index"]]
            poly = det.get("polygon")
            if poly is None:
                x1, y1, x2, y2 = det["bbox"]
                poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

            h, w = img.shape[:2]
            scaled = np.asarray(poly, dtype=float) * [w / SRC_W, h / SRC_H]
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [scaled.round().astype(np.int32)], 1)
            ys, xs = np.nonzero(mask)
            if len(ys) == 0:
                continue
            # cv2 reads BGR; reverse to RGB and scale to [0,1] so both routes
            # feed colour_stats the same units.
            pixels.append(img[ys, xs][:, ::-1].astype(np.float32) / 255.0)
            used.append(m["keyframe"])

        rgb = np.concatenate(pixels) if pixels else np.zeros((0, 3), np.float32)
        stats = colour_stats(rgb, yellow_below)
        stats = {f"{k}_kf": v for k, v in stats.items()}
        stats["kf_crops_used"] = len(used)
        stats["kf_keyframes"] = used
        out.append(stats)

    print(f"  read {len(cache)} keyframes for {len(plants)} plants")
    return out


_DET_CACHE: dict[Path, dict] = {}


def _detections(src_dir: Path) -> dict:
    if src_dir not in _DET_CACHE:
        _DET_CACHE[src_dir] = json.loads(
            (src_dir / "detections.json").read_text())["frames"]
    return _DET_CACHE[src_dir]


def main() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import harvest_rules as rules

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop")
    ap.add_argument("--cam", default="3")
    ap.add_argument("--fused", action="store_true",
                    help="read the merged three-camera field instead of one camera")
    ap.add_argument("--no-keyframes", dest="keyframes", action="store_false",
                    help="skip route B; colour comes from the cloud only")
    # Both absolute-size preconditions fail on this footage, and they fail for
    # different reasons -- SCALE is unset, and the extents over-span their
    # neighbours. That means the dormant half of the criteria table can never
    # run here, and a claim that it *would* run given a better capture is
    # untestable unless it can be forced. This flag forces it. Everything it
    # touches is marked `what_if` so no artifact it produces can be mistaken
    # for a measurement.
    ap.add_argument("--what-if-metric", type=float, default=None,
                    metavar="METRES_PER_UNIT",
                    help="pretend this scale is known and the extents are "
                         "clean, to show what the decision log becomes once "
                         "the capture supports absolute size. Not a "
                         "measurement; every output says so.")
    args = ap.parse_args()

    cam_dir = (WORK / args.crop / "fused") if args.fused \
        else (WORK / args.crop / f"cam{args.cam}")
    for required in ("plants.json", "cloud_flat.ply"):
        if not (cam_dir / required).exists():
            raise SystemExit(f"missing {cam_dir / required}; "
                             f"run lift_boxes.py and flatten.py first")

    doc = json.loads((cam_dir / "plants.json").read_text())
    plants = doc["plants"]
    if not plants:
        raise SystemExit(f"{cam_dir / 'plants.json'} holds no plants")
    if "members" not in plants[0]:
        raise SystemExit("plants.json predates the `members` field; "
                         "re-run lift_boxes.py so colour can find its pixels")

    crop = rules.base_crop(args.crop)
    if crop not in rules.GATES:
        raise SystemExit(f"no criteria for crop {crop!r}; "
                         f"known: {', '.join(rules.GATES)}")
    yellow_below = rules.TARGETS[crop]["hue_band_deg"][0] \
        if "hue_band_deg" in rules.TARGETS[crop] else 60.0

    print(f"{len(plants)} plants from {cam_dir.relative_to(REPO)}")

    # --- geometry, which needs no pixels ------------------------------------
    ext = np.array([p["extent"] for p in plants], dtype=float)
    ctr = np.array([p["centre_ground"] for p in plants], dtype=float)
    fp = (ext[:, 0] + ext[:, 1]) / 2
    order = np.argsort(np.argsort(fp))
    pct = order / max(len(fp) - 1, 1)

    # Nearest-neighbour spacing, to decide whether the extents can be trusted
    # to describe one plant each.
    d = np.linalg.norm(ctr[:, None, :2] - ctr[None, :, :2], axis=-1)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    span_ratio = float(np.median(fp) / np.median(nn))
    extents_trustworthy = span_ratio <= EXTENT_TRUST_RATIO
    print(f"  median footprint {np.median(fp):.3f} against median neighbour "
          f"spacing {np.median(nn):.3f} -> ratio {span_ratio:.2f}")
    if not extents_trustworthy:
        print(f"  extents over-span (> {EXTENT_TRUST_RATIO}); absolute size "
              f"gates will report unassessable")

    scale = float(doc.get("scale", 1.0))
    scale_known = bool(scale != 1.0)
    what_if = args.what_if_metric is not None
    if what_if:
        scale = float(args.what_if_metric)
        scale_known = True
        extents_trustworthy = True
        print(f"  WHAT-IF: assuming {scale} m per unit and clean extents. "
              f"Absolute gates will run on numbers that are NOT measured.")
    elif not scale_known:
        print("  scale is 1.0: every distance is unitless, absolute gates dormant")

    # --- colour -------------------------------------------------------------
    print("  route A: colour from the point cloud")
    a = route_a(plants, cam_dir / "cloud_flat.ply", yellow_below)
    if args.keyframes:
        print("  route B: colour from the source keyframes")
        b = route_b(plants, args.crop, yellow_below)
    else:
        b = [{"kf_crops_used": 0, "kf_keyframes": []} for _ in plants]

    # --- assemble -----------------------------------------------------------
    records = []
    for i, p in enumerate(plants):
        f = {
            "footprint": float(fp[i]),
            "footprint_roundness": float(min(ext[i, 0], ext[i, 1]) /
                                         max(ext[i, 0], ext[i, 1])),
            "height_to_footprint": float(ext[i, 2] / fp[i]) if fp[i] > 0 else None,
            "footprint_percentile": float(pct[i]),
            "nn_spacing": float(nn[i]),
        }
        f.update(a[i])
        f.update(b[i])

        # Absolute size, present only when it means something. Writing a
        # centimetre figure that is actually a reconstruction unit times one
        # would be the single easiest way for this whole stage to mislead.
        f["head_diameter_cm"] = (float(fp[i]) * scale * 100.0
                                 if scale_known and extents_trustworthy else None)

        reliable = (f.get("colour_points") or 0) >= MIN_COLOUR_POINTS and \
                   (f.get("sat_mean") or 0.0) >= MIN_SATURATION
        flags = {
            "side_observed": bool(p["side_observed"]),
            "colour_reliable": bool(reliable),
            # Separate from colour_reliable on purpose. A plant can have plenty
            # of clean green pixels and still be too washed out for a hue band
            # to mean anything, which is the usual case on this footage.
            "hue_separable": bool(reliable and
                                  (f.get("sat_mean") or 0.0) >= HUE_SEPARABLE_SAT),
            "scale_known": scale_known,
            "extents_trustworthy": extents_trustworthy,
        }

        records.append({
            "id": p["id"],
            "centre_ground": p["centre_ground"],
            "extent": p["extent"],
            "observations": p["observations"],
            "score": p["score"],
            "cameras": p["cameras"],
            "side_observed": p["side_observed"],
            "features": f,
            "flags": flags,
        })

    out = {
        "crop": args.crop,
        "base_crop": crop,
        "source": str(cam_dir.relative_to(REPO)),
        "scale": scale,
        "scale_applied": False,
        "what_if": what_if,
        "field": {
            "plants": len(plants),
            "median_footprint": float(np.median(fp)),
            "median_nn_spacing": float(np.median(nn)),
            "span_ratio": span_ratio,
            "extents_trustworthy": extents_trustworthy,
            "extent_trust_ratio": EXTENT_TRUST_RATIO,
            "scale_known": scale_known,
            "what_if": what_if,
        },
        "thresholds": {
            "exg_floor": EXG_FLOOR,
            "min_colour_points": MIN_COLOUR_POINTS,
            "min_saturation": MIN_SATURATION,
            "hue_separable_sat": HUE_SEPARABLE_SAT,
            "crown_bands": [CROWN_INNER, CROWN_OUTER],
            "keyframe_crops": KEYFRAME_CROPS,
            "yellow_below_deg": yellow_below,
        },
        "plants": records,
    }
    path = cam_dir / "plant_features.json"
    path.write_text(json.dumps(out, indent=1))

    # --- what came out ------------------------------------------------------
    def col(key):
        return np.array([r["features"][key] for r in records
                         if r["features"].get(key) is not None], dtype=float)

    print(f"\n{len(records)} plants measured")
    for key in ("veg_fraction", "hue_deg", "sat_mean", "yellow_fraction",
                "crown_rise", "footprint_roundness"):
        v = col(key)
        if len(v):
            print(f"  {key:22s} median {np.median(v):7.3f}  "
                  f"p10 {np.percentile(v, 10):7.3f}  p90 {np.percentile(v, 90):7.3f}  "
                  f"(n={len(v)})")
    n_rel = sum(r["flags"]["colour_reliable"] for r in records)
    print(f"  colour decision-grade on {n_rel} of {len(records)} plants")
    both = [r for r in records
            if r["features"].get("hue_deg") is not None
            and r["features"].get("hue_deg_kf") is not None]
    if both:
        dh = np.array([abs(r["features"]["hue_deg"] - r["features"]["hue_deg_kf"])
                       for r in both])
        dh = np.minimum(dh, 360 - dh)
        print(f"  route A vs route B hue: median gap {np.median(dh):.1f} deg "
              f"on {len(both)} plants (p90 {np.percentile(dh, 90):.1f})")

    print(f"-> {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
