#!/usr/bin/env python3
"""Render the harvest decisions as footage you can watch.

The decision log is the authoritative artifact, but a 190-plant markdown file is
not a demo. This renders the same records as a walkthrough: one scene per plant,
the plant's own keyframe on the left with its detection box highlighted, and the
full evidence trail on the right.

The point is the right-hand panel. A video that showed only coloured boxes would
be the kind of demo that looks more convincing than the system deserves --
anybody can tint a box green. What is worth showing is *why*: which criteria were
evaluated, which failed, which could not be evaluated and what blocked them, what
the models said in their own words, and which triggers pulled the verdict to
CONFUSED. That is the thing the log exists to say, and it reads better at 3
seconds a plant than in a scrolling file.

Scene selection defaults to `interesting` rather than to the first N plants.
Across this field most plants reach the same verdict for the same reason, so a
prefix of the row is a boring and slightly dishonest sample. `interesting` keeps
every plant whose verdict was not the field's majority, every plant where a
trigger fired or two models disagreed, and then fills the remainder with a spread
of ordinary cases so the common path is represented too. `--select all` renders
everything.

Nothing here re-runs a model or re-reads the point cloud. It reads
results/harvest/*_decisions.jsonl and the keyframe JPEGs, so it is cheap to
re-render after changing the layout.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
RESULTS = REPO / "results" / "harvest"
OUT_DIR = REPO / "results" / "footage"

FRAME_W, FRAME_H = 640, 480      # the source clips
PANEL_W = 660                    # evidence panel beside the photo
BANNER_H = 92
PAD = 14
CARD_W, CARD_H = FRAME_W + PANEL_W, FRAME_H + BANNER_H

# Same palette as make_footage.py, so the two sets of footage read as one
# project rather than two.
BG = (18, 18, 20)
FG = (238, 238, 238)
DIM = (150, 150, 155)
GOOD = (86, 196, 120)
BAD = (232, 92, 92)
WARN = (226, 170, 72)
COOL = (120, 170, 235)
RULE = (60, 60, 66)

VERDICT_COLOUR = {"READY": GOOD, "NOT_READY": WARN, "CONFUSED": COOL}
# Over-maturity is not the same instruction as immaturity -- one says wait, the
# other says you already missed it -- so it does not get the same colour.
REASON_COLOUR = {"over_mature": BAD}

SOURCE_COLOUR = {"3d": COOL, "colour": (190, 150, 220), "vlm": (226, 200, 120)}

# Kept in step with harvest_decide.ALWAYS_ESCALATE. The rest are flags recorded
# against a verdict that still stands, and the end card marks the difference.
ESCALATING = ("no_view", "rule_model_conflict", "cross_model_cue")


def font(size: int, bold: bool = False):
    """Menlo if present; fixed width keeps the evidence columns from jittering."""
    for path in ("/System/Library/Fonts/Menlo.ttc",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
                 if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(
                path, size, index=1 if bold and path.endswith(".ttc") else 0)
        except OSError:
            continue
    return ImageFont.load_default()


F_H1 = font(30, bold=True)
F_H2 = font(21, bold=True)
F_BODY = font(15)
F_MONO = font(13)
F_SMALL = font(12)


# ---------------------------------------------------------------- data
_DET_CACHE: dict[Path, dict] = {}


def detections(src_dir: Path) -> dict:
    if src_dir not in _DET_CACHE:
        _DET_CACHE[src_dir] = json.loads(
            (src_dir / "detections.json").read_text())["frames"]
    return _DET_CACHE[src_dir]


def plant_view(plant: dict, crop: str) -> dict | None:
    """The clearest keyframe this plant appears in, and where it sits in it.

    `members` is stored best-scoring first by lift_boxes.py, so the head of the
    list is the clearest view rather than an arbitrary one.
    """
    for m in plant.get("members", []):
        src = WORK / crop / f"cam{m['cam']}"
        path = src / "keyframes" / m["keyframe"]
        if not path.is_file():
            continue
        frame = detections(src).get(m["keyframe"]) or []
        if m["det_index"] >= len(frame):
            continue
        det = frame[m["det_index"]]
        poly = det.get("polygon")
        if poly is None:
            x1, y1, x2, y2 = det["bbox"]
            poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        return {"path": path, "polygon": poly, "bbox": det["bbox"],
                "keyframe": m["keyframe"], "cam": m["cam"]}
    return None


def select(decisions: list[dict], mode: str, cap: int) -> list[dict]:
    """Which plants to show.

    `interesting` is the default because a prefix of the row is a misleading
    sample -- most plants here reach the same verdict for the same reason, so
    the first forty would hide every case where the reasoning did any work.
    """
    if mode == "all":
        return decisions
    if mode == "first":
        return decisions[:cap]

    from collections import Counter
    majority = Counter(d["verdict"] for d in decisions).most_common(1)[0][0]
    keep, ordinary = [], []
    for d in decisions:
        unusual = (d["verdict"] != majority
                   or d["reason_class"] == "over_mature"
                   or bool(d["cues"].get("disagreements"))
                   or len(d["triggers"]) >= 2)
        (keep if unusual else ordinary).append(d)
    # Fill with an even spread of the common case rather than its first few, so
    # the majority path is represented without being front-loaded.
    room = max(cap - len(keep), 0)
    if room and ordinary:
        step = max(len(ordinary) // room, 1)
        keep += ordinary[::step][:room]
    keep.sort(key=lambda d: d["id"])
    return keep[:cap]


# ---------------------------------------------------------------- drawing
def wrap(d: ImageDraw.ImageDraw, text: str, fnt, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if d.textlength(trial, font=fnt) <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def photo_panel(dec: dict, view: dict | None, colour) -> Image.Image:
    """The plant in its frame, with its own outline picked out."""
    img = Image.new("RGB", (FRAME_W, FRAME_H), (10, 10, 12))
    if view is None:
        d = ImageDraw.Draw(img)
        d.text((PAD, FRAME_H // 2), "no keyframe available for this plant",
               font=F_BODY, fill=DIM)
        return img

    photo = Image.open(view["path"]).convert("RGB")
    sx, sy = photo.width / FRAME_W, photo.height / FRAME_H
    if photo.size != (FRAME_W, FRAME_H):
        photo = photo.resize((FRAME_W, FRAME_H))
        sx, sy = 1.0, 1.0
    img.paste(photo, (0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    # Dim everything outside the plant so the eye lands on the right one. The
    # frames hold a dozen plants and the verdict is about exactly one.
    poly = [(x / sx, y / sy) for x, y in view["polygon"]]
    shade = Image.new("RGBA", (FRAME_W, FRAME_H), (0, 0, 0, 120))
    hole = Image.new("L", (FRAME_W, FRAME_H), 0)
    ImageDraw.Draw(hole).polygon(poly, fill=255)
    shade.putalpha(Image.eval(hole, lambda v: 120 - int(v * 120 / 255)))
    img.paste(Image.alpha_composite(img.convert("RGBA"), shade).convert("RGB"),
              (0, 0))

    d = ImageDraw.Draw(img)
    d.polygon(poly, outline=colour)
    for w in (2, 3):
        d.line(poly + [poly[0]], fill=colour, width=w)

    tag = f"{view['keyframe']}  cam{view['cam']}"
    tw = d.textlength(tag, font=F_SMALL)
    d.rectangle([PAD - 5, FRAME_H - 26, PAD + tw + 6, FRAME_H - 7],
                fill=(12, 12, 14))
    d.text((PAD, FRAME_H - 24), tag, font=F_SMALL, fill=DIM)
    return img


def evidence_panel(dec: dict, colour) -> Image.Image:
    """The reasoning. This is the part worth watching."""
    img = Image.new("RGB", (PANEL_W, FRAME_H), BG)
    d = ImageDraw.Draw(img)
    x, y = PAD, PAD
    inner = PANEL_W - 2 * PAD

    d.text((x, y), f"COVERAGE  {dec['assessed']} of {dec['assessable']} "
                   f"assessable criteria ({dec['coverage']:.0%})",
           font=F_BODY, fill=FG)
    y += 24
    d.line([(x, y), (x + inner, y)], fill=RULE, width=1)
    y += 10

    def rows(label, want, tint):
        nonlocal y
        d.text((x, y), label, font=F_SMALL, fill=tint)
        y += 17
        got = [r for r in dec["evidence"] if r["direction"] == want]
        if not got:
            d.text((x + 10, y), "(none)", font=F_MONO, fill=DIM)
            y += 16
            return
        for r in got[:6]:
            sc = SOURCE_COLOUR.get(r["source"], DIM)
            d.text((x + 10, y), f"{r['key'][:22]:<22s}", font=F_MONO, fill=FG)
            d.text((x + 10 + 172, y), f"{r['value']:>8s}", font=F_MONO, fill=tint)
            d.text((x + 10 + 248, y), r["threshold"][:16], font=F_MONO, fill=DIM)
            d.text((x + 10 + 385, y), r["source"], font=F_MONO, fill=sc)
            if not r["decisive"]:
                d.text((x + 10 + 452, y), "support", font=F_MONO, fill=DIM)
            y += 16
        if len(got) > 6:
            d.text((x + 10, y), f"+ {len(got) - 6} more", font=F_MONO, fill=DIM)
            y += 16

    rows("EVIDENCE FOR", "for", GOOD)
    y += 6
    rows("EVIDENCE AGAINST", "against", BAD)
    y += 6

    blocked = [r for r in dec["evidence"] if r["direction"] == "missing"]
    d.text((x, y), f"COULD NOT ASSESS  ({len(blocked)})", font=F_SMALL, fill=WARN)
    y += 17
    for r in blocked[:5]:
        d.text((x + 10, y), f"{r['key'][:22]:<22s}", font=F_MONO, fill=DIM)
        d.text((x + 10 + 172, y), "blocked by " + ", ".join(r["blocked_by"])[:34],
               font=F_MONO, fill=WARN)
        y += 16
    if len(blocked) > 5:
        d.text((x + 10, y), f"+ {len(blocked) - 5} more", font=F_MONO, fill=DIM)
        y += 16
    y += 6

    cues = dec["cues"]
    d.text((x, y), "WHAT THE MODELS SAW", font=F_SMALL, fill=COOL)
    y += 17
    if not cues.get("cue_seen"):
        d.text((x + 10, y), cues.get("why_unseen", "not observed")[:60],
               font=F_MONO, fill=DIM)
        y += 16
    else:
        for model, rat in list((cues.get("rationales") or {}).items())[:2]:
            if not rat:
                continue
            for i, line in enumerate(wrap(d, f"{model}: “{rat}”",
                                          F_MONO, inner - 14)[:2]):
                d.text((x + 10, y), line, font=F_MONO,
                       fill=FG if i == 0 else DIM)
                y += 15
        for dis in cues.get("disagreements", [])[:2]:
            ans = ", ".join(f"{m}={v}" for m, v in dis["answers"].items())
            txt = f"* disagree on {dis['cue']}: {ans}"
            for i, line in enumerate(wrap(d, txt, F_MONO, inner - 14)[:2]):
                d.text((x + 10, y), line, font=F_MONO, fill=BAD)
                y += 15

    if dec["triggers"]:
        y += 6
        d.text((x, y), "WHY THIS IS NOT A CLEAN CALL", font=F_SMALL, fill=WARN)
        y += 17
        for t in dec["triggers"][:4]:
            d.text((x + 10, y), f"• {t}", font=F_MONO, fill=WARN)
            y += 15

    return img


def scene(dec: dict, view: dict | None, n: int, total: int,
          crop: str) -> Image.Image:
    colour = REASON_COLOUR.get(dec["reason_class"],
                               VERDICT_COLOUR.get(dec["verdict"], FG))
    card = Image.new("RGB", (CARD_W, CARD_H), BG)
    card.paste(photo_panel(dec, view, colour), (0, 0))
    card.paste(evidence_panel(dec, colour), (FRAME_W, 0))

    d = ImageDraw.Draw(card)
    d.line([(FRAME_W, 0), (FRAME_W, FRAME_H)], fill=RULE, width=2)
    d.line([(0, FRAME_H), (CARD_W, FRAME_H)], fill=RULE, width=2)

    y = FRAME_H + 12
    d.text((PAD, y), f"plant {dec['id']}", font=F_H2, fill=FG)
    d.text((PAD + 120, y + 2), dec["verdict"], font=F_H2, fill=colour)
    d.text((PAD + 120 + d.textlength(dec['verdict'], font=F_H2) + 14, y + 5),
           dec["reason_class"].replace("_", " "), font=F_BODY, fill=DIM)

    meta = (f"seen in {dec['observations']} keyframes   "
            f"detection score {dec['score']:.3f}   "
            f"cameras {','.join(dec['cameras']) or 'n/a'}")
    d.text((PAD, y + 34), meta, font=F_SMALL, fill=DIM)

    counter = f"{crop}   {n}/{total}"
    d.text((CARD_W - PAD - d.textlength(counter, font=F_SMALL), y + 34),
           counter, font=F_SMALL, fill=DIM)
    return card


def title_card(doc: dict, shown: int) -> Image.Image:
    from collections import Counter
    img = Image.new("RGB", (CARD_W, CARD_H), BG)
    d = ImageDraw.Draw(img)
    x, y = 56, 54
    d.text((x, y), "Harvest decisions", font=F_H1, fill=FG)
    y += 44
    d.text((x, y), f"{doc['crop']}  —  {len(doc['decisions'])} plants, "
                   f"{shown} shown", font=F_BODY, fill=DIM)
    y += 40

    for line in [
        "Every line in the right-hand panel traces to a measurement or a named",
        "visual cue. The verdict is the least interesting part.",
        "",
        "READY       every decisive criterion was evaluated and passed",
        "NOT_READY   one failed — immature, or already gone past",
        "CONFUSED    a decisive criterion could not be evaluated, or two",
        "            sources of evidence contradicted each other",
        "",
        "Confidence means evidence coverage, not certainty. Model self-reported",
        "confidence is 0.90 or 0.95 on 352 of this project's 360 existing",
        "records, so it carries no information and is not used.",
        "",
        "For cabbage the governing USDA standard is head compactness under hand",
        "pressure. No camera can measure it. Every verdict here rests on proxies",
        "for a test that was never performed, and says so.",
    ]:
        colour = FG
        for key, tint in (("READY ", GOOD), ("NOT_READY", WARN),
                          ("CONFUSED", COOL)):
            if line.startswith(key):
                colour = tint
        d.text((x, y), line, font=F_MONO if line.startswith(" ") or
               any(line.startswith(k) for k in
                   ("READY", "NOT_READY", "CONFUSED")) else F_BODY,
               fill=colour if line else DIM)
        y += 22

    counts = Counter(d_["verdict"] for d_ in doc["decisions"])
    y += 14
    d.text((x, y), "   ".join(f"{v} {counts.get(v, 0)}"
                              for v in ("READY", "NOT_READY", "CONFUSED")),
           font=F_H2, fill=DIM)
    return img


def end_card(doc: dict) -> Image.Image:
    from collections import Counter
    img = Image.new("RGB", (CARD_W, CARD_H), BG)
    d = ImageDraw.Draw(img)
    x, y = 56, 44
    d.text((x, y), "What the evidence supported", font=F_H1, fill=FG)
    y += 44

    counts = Counter(dd["verdict"] for dd in doc["decisions"])
    reasons = Counter(dd["reason_class"] for dd in doc["decisions"])
    n = len(doc["decisions"])
    for v in ("READY", "NOT_READY", "CONFUSED"):
        c = counts.get(v, 0)
        d.text((x, y), f"{v:<12s}", font=F_H2,
               fill=VERDICT_COLOUR.get(v, FG))
        d.text((x + 160, y + 2), f"{c:>4d}   {c / n:.0%}", font=F_H2, fill=FG)
        y += 28
    y += 12

    d.text((x, y), "why", font=F_SMALL, fill=DIM)
    y += 18
    for r, c in reasons.most_common(6):
        d.text((x, y), f"{r.replace('_', ' '):<28s} {c:>4d}", font=F_MONO,
               fill=DIM)
        y += 17
    y += 14

    trig = Counter(t for dd in doc["decisions"] for t in dd["triggers"])
    # Only a few of these force CONFUSED; the rest are recorded against a
    # verdict that still stands. Labelling the whole list as escalations would
    # overstate how often the system was stopped.
    d.text((x, y), "flags raised  (* forces CONFUSED)", font=F_SMALL, fill=WARN)
    y += 18
    for t, c in trig.most_common(5):
        star = "*" if t in ESCALATING else " "
        d.text((x, y), f"{star} {t:<28s} {c:>4d}", font=F_MONO, fill=WARN)
        y += 17

    y += 14
    if counts.get("READY", 0) == 0:
        for line in ["READY was unreachable here: it needs every decisive criterion to",
                     "pass, and both head-diameter criteria were blocked on all 190",
                     "plants by unknown scale and over-spanning extents. Zero READY is",
                     "not a finding about these cabbages."]:
            d.text((x, y), line, font=F_BODY, fill=FG)
            y += 20
        y += 8
    for line in ["There is no harvest ground truth in this project. Nothing here is",
                 "validated against whether these cabbages actually were ready.",
                 "This is what the evidence supported, which is a smaller claim."]:
        d.text((x, y), line, font=F_BODY, fill=DIM)
        y += 20
    return img


def encode(frames: list[Image.Image], dest: Path, fps: float) -> None:
    """PNG sequence -> H.264. yuv420p + even dims so QuickTime will play it."""
    tmp = Path(tempfile.mkdtemp())
    try:
        for i, im in enumerate(frames):
            if im.width % 2 or im.height % 2:
                im = im.crop((0, 0, im.width - im.width % 2,
                              im.height - im.height % 2))
            im.save(tmp / f"{i:05d}.png")
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
             "-i", str(tmp / "%05d.png"), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "20", str(dest)],
            check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop", help="work dir name, e.g. cabbage_360")
    ap.add_argument("--cam", default="3")
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--select", choices=("interesting", "all", "first"),
                    default="interesting")
    ap.add_argument("--limit", type=int, default=45,
                    help="how many plants to show unless --select all")
    ap.add_argument("--seconds", type=float, default=3.0,
                    help="hold per plant; the panel takes a moment to read")
    ap.add_argument("--fps", type=float, default=4.0)
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found - brew install ffmpeg")

    stem = args.crop + ("_fused" if args.fused else f"_cam{args.cam}")
    jsonl = RESULTS / f"{stem}_decisions.jsonl"
    if not jsonl.exists():
        raise SystemExit(f"missing {jsonl}; run scripts/harvest_decide.py first")

    decisions = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    doc = {"crop": args.crop, "decisions": decisions}

    plants_dir = (WORK / args.crop / "fused") if args.fused \
        else (WORK / args.crop / f"cam{args.cam}")
    plants = {p["id"]: p for p in
              json.loads((plants_dir / "plants.json").read_text())["plants"]}

    chosen = select(decisions, args.select, args.limit)
    print(f"{len(decisions)} decisions, showing {len(chosen)} "
          f"({args.select})")

    hold = max(int(round(args.seconds * args.fps)), 1)
    frames: list[Image.Image] = []
    frames += [title_card(doc, len(chosen))] * int(round(5 * args.fps))

    missing = 0
    for n, dec in enumerate(chosen, 1):
        view = plant_view(plants.get(dec["id"], {}), args.crop)
        if view is None:
            missing += 1
        frames += [scene(dec, view, n, len(chosen), args.crop)] * hold
        if n % 10 == 0:
            print(f"  {n}/{len(chosen)} scenes")

    frames += [end_card(doc)] * int(round(6 * args.fps))

    dest = OUT_DIR / f"harvest_{stem}.mp4"
    print(f"encoding {len(frames)} frames at {args.fps} fps "
          f"({len(frames) / args.fps:.0f}s)")
    encode(frames, dest, args.fps)
    if missing:
        print(f"  {missing} plants had no readable keyframe and show a "
              f"placeholder")
    print(f"-> {dest.relative_to(REPO)}")


if __name__ == "__main__":
    main()
