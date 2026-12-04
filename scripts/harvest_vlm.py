#!/usr/bin/env python3
"""Ask a model about the cues a 3D measurement cannot see, one plant at a time.

The VLM baseline in this repo judged whole frames. A whole frame holds a dozen
plants, so an answer about it cannot be attached to any of them -- which is the
gap `docs/vlm.html` already names: "A stage judgement is far more useful
attached to a specific plant at a known position than to an anonymous frame."
This stage closes it. Each plant's box carries the keyframes and detection
polygons it was built from, so the crop handed to the model is the plant the
geometry measured, not a frame that happens to contain it.

Doing it this way also sidesteps a trap. The existing VLM track reads the 12
second excerpts in `assets/field/`, while the 3D track reads the 305 second
clips in `original_footage/`. Those two have no frame correspondence at all, so
no VLM answer in `results/` can be joined to any plant in `plants.json`.
Cropping from `work/<crop>/cam<n>/keyframes/` instead means the two halves of
the project are finally looking at the same pixels.

Two deliberate departures from `run_vlm.py`:

**The model is told nothing about the measurements.** It would be easy to paste
each plant's footprint and height into the prompt, and it would make the
rationales read better. But this stage's answer is compared against the rule
engine's, and that comparison is the only calibrated uncertainty signal the
project has -- the existing 360 records put `confidence` at 0.90 or 0.95 on 352
of them, so the models' own certainty carries no information whatsoever.
Anchoring the model on the numbers it is meant to disagree with would quietly
destroy the one signal worth having.

**Two models, not one.** For the same reason. `results/SUMMARY.md` already
states the principle -- "agreement between independently trained models is the
strongest available signal" -- and this stage is built to exploit it rather than
to average it away. Where the two models disagree about a cue, the decision log
reports a disagreement instead of a cue.

Models load one at a time; 16 GB of unified memory will not hold two.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
PROMPT_FILE = REPO / "prompts" / "harvest_cues.txt"

# Same registry as run_vlm.py, so a model that was benchmarked there means the
# same thing here. Molmo is omitted from the default pair: on the stage task it
# agreed with Qwen on only 11% of frames, which is close to what random
# labelling produces, so including it would add noise rather than a third
# opinion.
MODELS = {
    "qwen3.5-4b": "mlx-community/Qwen3.5-4B-MLX-4bit",
    "gemma4-e4b": "mlx-community/gemma-4-e4b-it-4bit",
    "molmo2-8b": "mlx-community/Molmo2-8B-4bit",
}
DEFAULT_MODELS = ("qwen3.5-4b", "gemma4-e4b")

VALID_OCCLUSION = {"clear", "partial", "heavy"}
VALID_READINESS = {"not_ready", "ready", "over_mature", "cannot_tell"}
VALID_BLOCKING = {"none", "too_occluded", "no_head_formed", "image_unclear",
                  "not_a_plant"}
BOOL_CUES = ("head_visible", "split_visible", "seedstalk_visible",
             "open_flowers_visible", "yellowing_visible",
             "outer_leaves_curling")

# Padding around the detection polygon's bounding box, as a fraction of its
# size. A polygon cut exactly at the plant's edge removes the context the cues
# in STEP 3 and STEP 4 need -- whether the outer leaf collar is flaring is a
# question about the boundary, so the boundary has to be inside the crop.
CROP_PAD = 0.25
# Below this the crop is too small to carry texture at 640x480. Upscaling it
# would invent detail rather than reveal any.
MIN_CROP_PX = 48


def extract_json(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply.

    Lifted from run_vlm.py unchanged: models drift from the requested format
    constantly -- markdown fences, a sentence of preamble, reasoning before the
    answer -- so scan for the outermost balanced {...} rather than demanding
    clean output.
    """
    if not text:
        return None
    text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "")
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return {"true": True, "false": False, "yes": True,
                "no": False}.get(v.strip().lower())
    return None


def normalize(obj: dict | None) -> dict:
    """Coerce a reply into the cue schema.

    Follows run_vlm.normalize's convention of prefixing an off-vocabulary value
    with '?' rather than discarding it -- a model answering "slightly occluded"
    is telling us something, and silently nulling it would hide a prompt problem
    behind what looks like a parse failure.
    """
    out = {k: None for k in BOOL_CUES}
    out.update({"occlusion": None, "readiness": None, "blocking_reason": None,
                "rationale": None, "parse_ok": False, "schema_ok": False})
    if not obj:
        return out

    out["parse_ok"] = True
    for k in BOOL_CUES:
        out[k] = _as_bool(obj.get(k))

    occ = str(obj.get("occlusion", "")).strip().lower()
    rdy = str(obj.get("readiness", "")).strip().lower()
    blk = str(obj.get("blocking_reason", "")).strip().lower()
    out["occlusion"] = occ if occ in VALID_OCCLUSION else f"?{occ}"
    out["readiness"] = rdy if rdy in VALID_READINESS else f"?{rdy}"
    out["blocking_reason"] = blk if blk in VALID_BLOCKING else f"?{blk}"

    rat = obj.get("rationale")
    out["rationale"] = str(rat)[:300] if rat is not None else None

    # The head gate is the one decisive cue, so a reply missing it is not
    # schema-ok however well-formed the rest is.
    out["schema_ok"] = (occ in VALID_OCCLUSION and rdy in VALID_READINESS
                        and blk in VALID_BLOCKING
                        and isinstance(out["head_visible"], bool))
    return out


def already_done(path: Path) -> set[tuple]:
    """(model, plant id) pairs already recorded, so a resumed run skips them."""
    if not path.is_file():
        return set()
    done = set()
    with path.open() as fh:
        for line in fh:
            try:
                r = json.loads(line)
                done.add((r["model"], r["plant_id"]))
            except (json.JSONDecodeError, KeyError):
                continue  # tolerate a torn final line from a hard kill
    return done


def crop_for_plant(plant: dict, crop: str, n_crops: int) -> list[dict]:
    """Cut this plant out of its own best keyframes.

    `members` is stored best-scoring first, so taking the head of the list takes
    the clearest views rather than a sample of all of them.
    """
    import cv2
    import numpy as np

    out = []
    for m in plant["members"]:
        if len(out) >= n_crops:
            break
        src = WORK / crop / f"cam{m['cam']}"
        img = cv2.imread(str(src / "keyframes" / m["keyframe"]))
        if img is None:
            continue
        frame = _detections(src).get(m["keyframe"]) or []
        if m["det_index"] >= len(frame):
            continue
        det = frame[m["det_index"]]
        poly = det.get("polygon")
        if poly is None:
            x1, y1, x2, y2 = det["bbox"]
            poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

        h, w = img.shape[:2]
        p = np.asarray(poly, dtype=float) * [w / 640.0, h / 480.0]
        x0, y0 = p.min(axis=0)
        x1, y1 = p.max(axis=0)
        pad_x, pad_y = (x1 - x0) * CROP_PAD, (y1 - y0) * CROP_PAD
        x0 = int(max(0, x0 - pad_x))
        y0 = int(max(0, y0 - pad_y))
        x1 = int(min(w, x1 + pad_x))
        y1 = int(min(h, y1 + pad_y))
        if x1 - x0 < MIN_CROP_PX or y1 - y0 < MIN_CROP_PX:
            continue

        out.append({"image": img[y0:y1, x0:x1],
                    "keyframe": m["keyframe"], "cam": m["cam"],
                    "det_score": m["score"],
                    "box": [x0, y0, x1, y1],
                    # Whether the crop ran into the frame edge. A plant cut off
                    # by the edge is a different kind of partial view from one
                    # hidden by a leaf, and the model cannot tell them apart.
                    "touches_edge": bool(x0 == 0 or y0 == 0
                                         or x1 == w or y1 == h)})
    return out


_DET_CACHE: dict[Path, dict] = {}


def _detections(src_dir: Path) -> dict:
    if src_dir not in _DET_CACHE:
        _DET_CACHE[src_dir] = json.loads(
            (src_dir / "detections.json").read_text())["frames"]
    return _DET_CACHE[src_dir]


def run_model(key: str, repo: str, plants: list[dict], crop: str, prompt: str,
              out_path: Path, n_crops: int, max_tokens: int,
              done: set[tuple]) -> int:
    import cv2
    from PIL import Image
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    todo = [p for p in plants if (key, p["id"]) not in done]
    if not todo:
        print(f"  {key}: all {len(plants)} plants already recorded")
        return 0
    print(f"  {key}: {len(todo)} plants to do ({len(plants) - len(todo)} cached)")

    model, processor = load(repo)
    config = model.config
    written = 0

    with out_path.open("a") as fh:
        for n, plant in enumerate(todo, 1):
            crops = crop_for_plant(plant, crop, n_crops)
            if not crops:
                # No usable pixels is a result, not a gap to skip over. The
                # decision log needs to be able to say "no model could see this
                # plant" rather than leaving it silently absent.
                rec = {"model": key, "model_repo": repo, "plant_id": plant["id"],
                       "prompt": PROMPT_FILE.name, "error": "no usable crop",
                       "crops": 0, **normalize(None)}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                written += 1
                continue

            for ci, c in enumerate(crops):
                rgb = cv2.cvtColor(c["image"], cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                t0 = time.time()
                err = None
                raw = ""
                try:
                    formatted = apply_chat_template(processor, config, prompt,
                                                    num_images=1)
                    result = generate(model, processor, formatted, [img],
                                      max_tokens=max_tokens, temperature=0.0,
                                      verbose=False)
                    raw = result.text if hasattr(result, "text") else str(result)
                except Exception as exc:               # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"

                fields = normalize(extract_json(raw))
                rec = {
                    "model": key,
                    "model_repo": repo,
                    "prompt": PROMPT_FILE.name,
                    "plant_id": plant["id"],
                    "crop_index": ci,
                    "crops": len(crops),
                    "keyframe": c["keyframe"],
                    "cam": c["cam"],
                    "det_score": c["det_score"],
                    "crop_box": c["box"],
                    "touches_edge": c["touches_edge"],
                    "latency_s": round(time.time() - t0, 3),
                    "error": err,
                    **fields,
                    "raw_output": raw[:2000],
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()          # survive a hard kill
                written += 1

            head = crops and fields.get("head_visible")
            print(f"  [{key}] {n}/{len(todo)} plant {plant['id']:3d}  "
                  f"{'ok' if fields['schema_ok'] else ('parse' if fields['parse_ok'] else 'FAIL')}"
                  f"  head={head}  {fields.get('readiness')}"
                  f"  occl={fields.get('occlusion')}")

    del model, processor
    return written


def main() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import harvest_rules as rules

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop")
    ap.add_argument("--cam", default="3")
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help="comma separated; two give a disagreement signal, "
                         "one gives none")
    ap.add_argument("--crops-per-plant", type=int, default=1,
                    help="how many of each plant's keyframes to ask about")
    ap.add_argument("--limit", type=int, default=0,
                    help="first N plants only, for a dry run")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="discard existing answers and start over")
    args = ap.parse_args()

    cam_dir = (WORK / args.crop / "fused") if args.fused \
        else (WORK / args.crop / f"cam{args.cam}")
    plants_path = cam_dir / "plants.json"
    if not plants_path.exists():
        raise SystemExit(f"missing {plants_path}; run lift_boxes.py first")
    if not PROMPT_FILE.exists():
        raise SystemExit(f"missing {PROMPT_FILE}")

    doc = json.loads(plants_path.read_text())
    plants = doc["plants"]
    if not plants or "members" not in plants[0]:
        raise SystemExit("plants.json has no `members`; re-run lift_boxes.py so "
                         "each plant knows which keyframes it came from")

    base = rules.base_crop(args.crop)
    if base not in rules.RUNNABLE:
        print(f"  note: {base} has criteria but no reconstruction in this repo")

    if args.limit:
        plants = plants[:args.limit]
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model(s) {unknown}; "
                         f"known: {', '.join(MODELS)}")
    if len(keys) < 2:
        print("  warning: one model gives no cross-model disagreement signal, "
              "and model self-reported confidence is known to carry none either")

    out_path = cam_dir / "harvest_vlm.jsonl"
    if not args.resume and out_path.exists():
        out_path.unlink()
    done = already_done(out_path) if args.resume else set()

    prompt = PROMPT_FILE.read_text()
    print(f"{len(plants)} plants, {len(keys)} model(s), "
          f"{args.crops_per_plant} crop(s) each "
          f"-> {len(plants) * len(keys) * args.crops_per_plant} calls")

    total = 0
    for key in keys:
        # One broken model must not stop the others, the same reason run_vlm.py
        # wraps each model separately.
        try:
            total += run_model(key, MODELS[key], plants, args.crop, prompt,
                               out_path, args.crops_per_plant,
                               args.max_tokens, done)
        except Exception as exc:                        # noqa: BLE001
            print(f"  !! {key} failed: {type(exc).__name__}: {exc}")

    print(f"\n{total} records written")
    print(f"-> {out_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
