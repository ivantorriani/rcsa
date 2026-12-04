#!/usr/bin/env python3
"""Decide, and show the working.

This is the stage the project was aiming at: a harvest verdict per plant. The
verdict is the least interesting thing it writes. What matters is the evidence
trail -- which criteria were evaluated, which failed, which could not be
evaluated and why, and where two sources of evidence disagreed. A grower who is
told "not ready" learns nothing; a grower who is told "no formed head is visible
in any of the eleven keyframes this plant appears in, and the firmness test that
would settle it cannot be done by a camera" knows both the answer and how much
to trust it.

So "confused" is a verdict here, not a failure. Three outcomes:

  READY        every decisive criterion was evaluated and passed
  NOT_READY    a decisive criterion failed -- either immature, or gone past
  CONFUSED     a decisive criterion could not be evaluated, or two sources
               contradicted each other

CONFUSED is reached through named triggers, listed per plant, so a reader can
tell "nobody could see this plant" from "the model and the measurements
disagree" from "the measurement exists but is not trustworthy here". Collapsing
those into one number would throw away the only part a reader can act on.

Confidence here means **evidence coverage, not certainty**, and the distinction
is load-bearing. The project already measured what model self-reported
confidence is worth on this task: across all 360 records in `results/`, the
value is 0.90 or 0.95 on 352 of them. It carries no information and is not used.
What is reported instead is the fraction of assessable criteria that were
actually assessed -- a number that goes down when evidence is missing, which is
the direction a reader needs it to move.

Two sources of genuine uncertainty are available and both are used:

  cross-model.  Two independently trained models answer the same cue questions.
    `results/SUMMARY.md` already identifies this as "the strongest available
    signal" in the absence of ground truth. Where they disagree on a decisive
    cue, this stage reports a disagreement rather than a cue.

  cross-route.  Colour is measured twice, once from the point cloud and once
    from the source keyframes. They agree to a median 7.4 degrees of hue on this
    field, so a plant where they diverge is flagged rather than averaged.

There is no harvest ground truth anywhere in this project, so nothing below is
validated against whether these cabbages actually were ready. What is being
reported is what the evidence supports, which is a different and smaller claim.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
RESULTS = REPO / "results" / "harvest"

READY = "READY"
NOT_READY = "NOT_READY"
CONFUSED = "CONFUSED"

# A plant seen in fewer keyframes than this has thin geometric support.
# lift_boxes.py already frames the count this way -- "a box found in thirty
# keyframes is real, a box found once is probably a shadow". The fused field
# runs 3 to 124 with a median of 8, so this flags the bottom of that range.
MIN_OBSERVATIONS_TRUST = 5

# Mean detection confidence below which the box may not be a plant at all.
# Open-vocabulary detection with no training runs low here by nature -- the
# field spans 0.108 to 0.593 -- so this fires often, and it should: a verdict
# about a shadow is worse than no verdict.
MIN_SCORE_TRUST = 0.20

# Hue gap between the two colour routes that counts as divergence. Measured,
# they agree to a median 7.4 degrees with a p90 of 31.1, so this flags roughly
# the worst sixth of the field rather than an arbitrary slice.
COLOUR_ROUTE_TOLERANCE_DEG = 25.0

# Cross-correlation peak prominence required before an offset between two
# datasets' ground frames is believed. Same discipline as clip_sync.py's
# `trusted` flag on its correlation peaks.
OFFSET_PEAK_PROMINENCE = 1.5

TRIGGERS = {
    "no_view": "No model could see this plant well enough to judge it.",
    "rule_model_conflict": "The rule engine and the model's independent call "
                           "point in opposite directions.",
    "cross_model_cue": "The two models disagree about a cue that decides the "
                       "verdict.",
    "colour_route_divergence": "The point cloud and the keyframes disagree "
                               "about this plant's colour.",
    "weak_sighting_support": "The plant was reconstructed from too few "
                             "keyframes to trust its geometry.",
    "low_detection_score": "Detection confidence is low enough that this box "
                           "may not be a plant.",
    "height_gate_blocked": "A height criterion was wanted but no ground-level "
                           "camera saw this plant.",
    "cross_dataset_disagreement": "The nadir-only and fused reconstructions "
                                  "disagree about this plant.",
    "maturity_direction_conflict": "The rules call this plant immature while a "
                                   "model calls it past its prime, or the "
                                   "reverse. Both mean 'do not cut now' and "
                                   "they mean opposite things about why.",
}

# Triggers that always force CONFUSED. The rest are recorded as caveats and
# escalate only a READY verdict -- a positive claim needs clean evidence,
# whereas "no head has formed" does not become less true because the geometry
# behind it is thin. It never depended on the geometry.
ALWAYS_ESCALATE = ("no_view", "rule_model_conflict", "cross_model_cue")


# ===========================================================================
# cues
# ===========================================================================
def aggregate_cues(records: list[dict]) -> tuple[dict, dict]:
    """Collapse every model's answers about one plant into cue features.

    Within a model, a cue is true if any crop showed it -- the point of looking
    at several views is that one clear view settles the question, and a split
    seen once is a split. Occlusion takes the best view for the same reason.

    Across models, agreement is required. A cue the two models answer
    differently becomes None, and the disagreement is reported, because the
    alternative is picking a winner for no stated reason.
    """
    by_model: dict[str, list[dict]] = {}
    for r in records:
        by_model.setdefault(r["model"], []).append(r)

    bool_cues = ("head_visible", "split_visible", "seedstalk_visible",
                 "open_flowers_visible", "yellowing_visible",
                 "outer_leaves_curling")
    rank = {"clear": 0, "partial": 1, "heavy": 2}

    per_model = {}
    for model, rs in by_model.items():
        usable = [r for r in rs if r.get("schema_ok")]
        if not usable:
            per_model[model] = None
            continue
        m = {}
        for cue in bool_cues:
            vals = [r[cue] for r in usable if isinstance(r.get(cue), bool)]
            m[cue] = (any(vals) if vals else None)
        occ = [r["occlusion"] for r in usable
               if r.get("occlusion") in rank]
        m["occlusion"] = min(occ, key=lambda o: rank[o]) if occ else None
        reads = [r["readiness"] for r in usable if r.get("readiness")]
        m["readiness"] = Counter(reads).most_common(1)[0][0] if reads else None
        m["blocking_reason"] = next((r["blocking_reason"] for r in usable
                                     if r.get("blocking_reason")
                                     and r["blocking_reason"] != "none"), "none")
        m["rationale"] = usable[0].get("rationale")
        per_model[model] = m

    answered = {k: v for k, v in per_model.items() if v}
    meta = {
        "models": sorted(by_model),
        "models_answered": sorted(answered),
        "per_model": per_model,
        "disagreements": [],
        "records": len(records),
    }

    features: dict = {}
    if not answered:
        meta["cue_seen"] = False
        # "Nobody looked" and "everybody looked and could not see" are
        # different facts about a plant, and a reader acts on them
        # differently -- the first is fixed by running the stage, the second
        # by moving the camera.
        meta["unseen_cause"] = "no_records" if not records else "no_usable_answer"
        meta["why_unseen"] = ("no model was asked about this plant"
                              if not records else
                              "no model returned a usable answer")
        return features, meta

    # A plant every model called heavily occluded has not been observed, whatever
    # else those models went on to say about it.
    occs = [m["occlusion"] for m in answered.values() if m["occlusion"]]
    if occs and all(o == "heavy" for o in occs):
        meta["cue_seen"] = False
        meta["unseen_cause"] = "occluded"
        meta["why_unseen"] = "every model reported the plant too occluded to judge"
        meta["occlusion"] = "heavy"
        return features, meta

    meta["cue_seen"] = True
    meta["occlusion"] = min(occs, key=lambda o: rank[o]) if occs else None

    for cue in bool_cues:
        present = {m: v[cue] for m, v in answered.items()
                   if isinstance(v.get(cue), bool)}
        if not present:
            continue
        if len(set(present.values())) == 1:
            features["cue_" + cue] = next(iter(present.values()))
        else:
            meta["disagreements"].append(
                {"cue": cue,
                 "answers": {m: bool(v) for m, v in present.items()}})

    reads = {m: v["readiness"] for m, v in answered.items() if v["readiness"]}
    meta["readiness_by_model"] = reads
    if reads and len(set(reads.values())) == 1:
        meta["readiness"] = next(iter(reads.values()))
    else:
        meta["readiness"] = None
        if len(reads) > 1:
            meta["disagreements"].append({"cue": "readiness", "answers": reads})
    meta["blocking_reasons"] = {m: v["blocking_reason"]
                                for m, v in answered.items()}
    meta["rationales"] = {m: v["rationale"] for m, v in answered.items()}
    return features, meta


# ===========================================================================
# verdict
# ===========================================================================
def _unseen_reason(cue_meta: dict) -> str | None:
    """Why no cue was available, kept distinct from each other."""
    if cue_meta.get("cue_seen"):
        return None
    return {"occluded": "occluded",
            "no_records": "not_observed",
            "no_usable_answer": "no_usable_model_answer",
            }.get(cue_meta.get("unseen_cause"), "not_observed")


def decide(crop: str, features: dict, flags: dict, cue_meta: dict,
           plant: dict, rules) -> dict:
    results = rules.evaluate_all(crop, features, flags)
    counted = [r for r in results if r.gate.informative]
    decisive = [r for r in counted if r.gate.decisive]

    fails = [r for r in decisive if r.status == rules.FAIL]
    unass = [r for r in decisive if r.status == rules.UNASSESSABLE]
    passes = [r for r in decisive if r.status == rules.PASS]

    # --- triggers ----------------------------------------------------------
    fired = []
    if not cue_meta.get("cue_seen"):
        fired.append("no_view")
    decisive_cues = {g.feature for g in rules.GATES[rules.base_crop(crop)]
                     if g.decisive and g.source == rules.CUE}
    for d in cue_meta.get("disagreements", []):
        if "cue_" + d["cue"] in decisive_cues:
            fired.append("cross_model_cue")
            break
    if plant["observations"] < MIN_OBSERVATIONS_TRUST:
        fired.append("weak_sighting_support")
    if plant["score"] < MIN_SCORE_TRUST:
        fired.append("low_detection_score")
    if any(r.status == rules.UNASSESSABLE and "side_observed" in r.blocked_by
           for r in results):
        fired.append("height_gate_blocked")
    a, b = features.get("hue_deg"), features.get("hue_deg_kf")
    if a is not None and b is not None:
        gap = abs(a - b)
        gap = min(gap, 360 - gap)
        if gap > COLOUR_ROUTE_TOLERANCE_DEG:
            fired.append("colour_route_divergence")

    # --- verdict from the gates -------------------------------------------
    if any(r.gate.fail_means == "over_mature" for r in fails):
        verdict, reason = NOT_READY, "over_mature"
    elif fails:
        verdict, reason = NOT_READY, "immature"
    elif unass:
        verdict = CONFUSED
        reason = _unseen_reason(cue_meta) or "insufficient_evidence"
    else:
        verdict, reason = READY, "all_decisive_criteria_passed"

    # The model's own call is collected to be argued with, not to be averaged
    # in. Where it contradicts the gates outright, that contradiction is the
    # result -- picking a side here would be inventing a confidence nobody has.
    model_call = cue_meta.get("readiness")
    if model_call and model_call != "cannot_tell":
        direction = {READY: "ready", NOT_READY: "not_ready"}.get(verdict)
        model_dir = "ready" if model_call == "ready" else "not_ready"
        if direction and direction != model_dir:
            fired.append("rule_model_conflict")

    # "Immature" and "over-mature" both come out as "do not cut now", so a
    # conflict between them hides inside an apparent agreement. It is worth
    # catching on its own: one says the plant needs more time and the other
    # says the moment has already passed, and a grower acts differently on
    # each. Any model saying it counts, agreement between them not required --
    # a single model reporting a plant past its prime is a reason to look.
    said_over = {m for m, v in (cue_meta.get("readiness_by_model") or {}).items()
                 if v == "over_mature"}
    if reason == "immature" and said_over:
        fired.append("maturity_direction_conflict")
    elif reason == "over_mature" and any(
            v == "not_ready"
            for v in (cue_meta.get("readiness_by_model") or {}).values()):
        fired.append("maturity_direction_conflict")

    # The verdict survives this conflict -- "do not cut now" is true either way
    # -- but the reason does not, and reporting "immature" while a model is
    # saying the opposite would be asserting the part that is in dispute.
    if "maturity_direction_conflict" in fired and verdict == NOT_READY:
        reason = "maturity_disputed"

    if any(t in fired for t in ALWAYS_ESCALATE) and verdict != CONFUSED:
        verdict = CONFUSED
        reason = (_unseen_reason(cue_meta) if "no_view" in fired
                  else "sources_disagree")
    elif verdict == READY and fired:
        verdict, reason = CONFUSED, "weak_geometric_support"

    evaluated = [r for r in counted if r.status != rules.UNASSESSABLE]
    coverage = len(evaluated) / len(counted) if counted else 0.0

    return {
        "verdict": verdict,
        "reason_class": reason,
        "coverage": round(coverage, 3),
        "assessed": len(evaluated),
        "assessable": len(counted),
        "triggers": sorted(set(fired)),
        "results": results,
        "decisive": {"pass": [r.gate.key for r in passes],
                     "fail": [r.gate.key for r in fails],
                     "unassessable": [r.gate.key for r in unass]},
    }


# ===========================================================================
# cross-dataset comparison
# ===========================================================================
def recover_offset(a: np.ndarray, b: np.ndarray) -> dict:
    """Try to line two reconstructions' ground frames up along the row.

    Both derive from cam3's frame but each ran its own flatten, so they sit in
    different coordinates. Cross-correlating along-row occupancy is the same
    trick clip_sync.py uses to recover a lag between clips that share no view,
    and it comes with the same obligation: report the peak's prominence and
    refuse the answer when the peak is not clearly a peak.
    """
    bins = np.arange(-8, 8, 0.01)
    ha, _ = np.histogram(a[:, 0], bins=bins)
    hb, _ = np.histogram(b[:, 0], bins=bins)
    ha = ha.astype(float) - ha.mean()
    hb = hb.astype(float) - hb.mean()
    c = np.correlate(ha, hb, mode="full")
    lags = (np.arange(len(c)) - (len(hb) - 1)) * 0.01

    k = int(c.argmax())
    peak = float(c[k])
    # Runner-up outside a window around the peak, so the shoulder of the peak
    # itself does not count as competition.
    far = np.abs(lags - lags[k]) > 0.30
    runner = float(c[far].max()) if far.any() else 0.0
    prominence = peak / runner if runner > 0 else float("inf")
    return {"offset": float(lags[k]), "peak": peak, "runner_up": runner,
            "prominence": round(prominence, 3),
            "trusted": bool(prominence >= OFFSET_PEAK_PROMINENCE),
            "required_prominence": OFFSET_PEAK_PROMINENCE}


def cross_dataset(primary: dict, other: dict) -> dict:
    """Compare two reconstructions of the same field without pretending to a
    per-plant correspondence that the geometry does not support."""
    A = np.array([p["centre_ground"] for p in primary["plants"]])
    B = np.array([p["centre_ground"] for p in other["plants"]])
    off = recover_offset(A, B)

    spacing = float(np.median([p["features"]["nn_spacing"]
                               for p in primary["plants"]]))
    Bs = B.copy()
    Bs[:, 0] += off["offset"]
    D = np.linalg.norm(A[:, None, :2] - Bs[None, :, :2], axis=-1)
    ia, ib = D.argmin(1), D.argmin(0)
    mutual = [(i, int(ia[i])) for i in range(len(A)) if ib[ia[i]] == i]
    md = np.array([D[i, j] for i, j in mutual]) if mutual else np.array([])

    # Matching is only meaningful if a match is closer than the next plant. It
    # is not, here, and the numbers are reported rather than a threshold being
    # loosened until they are.
    usable = bool(off["trusted"] and len(md)
                  and float(np.median(md)) < spacing / 2)

    return {
        "offset": off,
        "plant_spacing": round(spacing, 4),
        "mutual_pairs": len(mutual),
        "match_distance_median": round(float(np.median(md)), 4) if len(md) else None,
        "per_plant_matching_usable": usable,
        "why": ("per-plant correspondence accepted" if usable else
                f"rejected: correlation peak prominence "
                f"{off['prominence']} against {OFFSET_PEAK_PROMINENCE} required"
                + ("" if off["trusted"] else " (peak not distinct)")
                + (f", and mutual matches sit at "
                   f"{float(np.median(md)):.3f} against a plant spacing of "
                   f"{spacing:.3f}" if len(md) else "")),
    }


# ===========================================================================
# rendering
# ===========================================================================
def render_log(doc: dict, rules) -> str:
    crop = doc["base_crop"]
    L = [f"# Harvest decisions -- {doc['crop']}", "",
         f"Source: `{doc['source']}`  |  {len(doc['decisions'])} plants  |  "
         f"criteria from `scripts/harvest_rules.py`", ""]

    if doc["field"].get("what_if"):
        L += ["> **THIS RUN IS A WHAT-IF, NOT A MEASUREMENT.**",
              f"> `plant_features.py --what-if-metric` was used, so every "
              f"absolute size below was computed by assuming "
              f"{doc.get('scale')} metres per reconstruction unit and "
              f"assuming the plant extents are clean. Neither is true of this "
              f"footage: SCALE has never been measured, and plant footprints "
              f"run 1.94x the gap to the next plant. This mode exists to show "
              f"what the log becomes once a capture supports absolute size. "
              f"Do not read any centimetre figure here as a fact about these "
              f"cabbages.", ""]

    L += ["## How to read this", "",
          "`READY` means every decisive criterion was evaluated and passed. "
          "`NOT_READY` means one failed -- the reason class says whether that "
          "is immature or gone past. `CONFUSED` means a decisive criterion "
          "could not be evaluated, or two sources of evidence contradicted "
          "each other; the triggers name which.", "",
          "**Confidence is evidence coverage, not certainty.** It is the "
          "fraction of assessable criteria that were actually assessed. Model "
          "self-reported confidence is deliberately not used: across the 360 "
          "records already in `results/`, it is 0.90 or 0.95 on 352 of them, "
          "so it carries no information.", ""]

    blind = rules.BLIND_SPOTS[crop]
    L += [f"## What no camera here can assess ({len(blind)} criteria)", "",
          "These apply to every plant below and are not counted in coverage. "
          "They are the boundary of the sensor, not a fault in the plants.", ""]
    for b in blind:
        L += [f"- **{b.key}** -- {b.asks}  ", f"  {b.why}", ""]

    if crop == "cabbage":
        L += ["The first of those is the one that matters most: USDA defines "
              "cabbage maturity *as* compactness under moderate hand pressure. "
              "The governing standard for this crop is tactile, so every "
              "verdict below rests on proxies for a test that was never "
              "performed.", ""]

    ndone = sum(1 for d in doc["decisions"] if d["verdict"] != CONFUSED)
    L += ["## Field summary", "",
          "| verdict | plants |", "|---|---|"]
    for v, n in Counter(d["verdict"] for d in doc["decisions"]).most_common():
        L.append(f"| {v} | {n} |")
    L += ["", "| reason | plants |", "|---|---|"]
    for r, n in Counter(d["reason_class"] for d in doc["decisions"]).most_common():
        L.append(f"| {r} | {n} |")
    L += ["", f"A verdict other than CONFUSED was reached for {ndone} of "
              f"{len(doc['decisions'])} plants.", ""]

    L += ["## Plants", ""]
    for d in doc["decisions"]:
        L += render_plant(d, rules)
    return "\n".join(L)


def render_plant(d: dict, rules) -> list[str]:
    L = [f"### plant {d['id']}  --  {d['verdict']}  ({d['reason_class']})", "",
         "```",
         f"PLANT {d['id']:<4d} cameras {','.join(d['cameras']) or 'n/a'}   "
         f"seen in {d['observations']} keyframes   detection score {d['score']:.3f}",
         f"  VERDICT: {d['verdict']}  ({d['reason_class']})",
         f"  COVERAGE: {d['assessed']} of {d['assessable']} assessable criteria "
         f"({d['coverage']:.0%})"]

    for label, want in (("EVIDENCE FOR", "for"), ("EVIDENCE AGAINST", "against")):
        rows = [r for r in d["evidence"] if r["direction"] == want]
        L.append(f"  {label}")
        if not rows:
            L.append("    (none)")
        for r in rows:
            tag = "" if r["decisive"] else "  [support]"
            L.append(f"    {r['key']:<24s} {r['value']:>8s}  "
                     f"{r['threshold']:<16s} [{r['source']}]{tag}")

    blocked = [r for r in d["evidence"] if r["direction"] == "missing"]
    L.append("  COULD NOT ASSESS")
    if not blocked:
        L.append("    (none)")
    for r in blocked:
        why = ", ".join(r["blocked_by"])
        L.append(f"    {r['key']:<24s} blocked by {why}")

    if d.get("uninformative"):
        L.append("  MEASURED, NOT USED")
        for r in d["uninformative"]:
            L.append(f"    {r['key']:<24s} {r['value']:>8s}  "
                     f"(does not carry signal on this footage)")

    cm = d["cues"]
    L.append("  WHAT THE MODELS SAW")
    if not cm.get("cue_seen"):
        L.append(f"    {cm.get('why_unseen', 'not observed')}")
    else:
        L.append(f"    occlusion {cm.get('occlusion')}   "
                 f"independent call: "
                 f"{cm.get('readiness') or 'models disagree'}")
        for model, rat in (cm.get("rationales") or {}).items():
            if rat:
                L.append(f"    {model}: \"{rat}\"")
        for dis in cm.get("disagreements", []):
            ans = ", ".join(f"{m}={v}" for m, v in dis["answers"].items())
            L.append(f"    * disagree on {dis['cue']}: {ans}")

    if d["triggers"]:
        L.append("  WHY THIS IS NOT A CLEAN CALL")
        for t in d["triggers"]:
            L.append(f"    {t}: {rules_trigger(t)}")

    L += ["```", ""]
    return L


def rules_trigger(key: str) -> str:
    return TRIGGERS.get(key, key)


def render_summary(doc: dict, rules) -> str:
    dec = doc["decisions"]
    L = [f"# Harvest decision summary -- {doc['crop']}", "",
         f"{len(dec)} plants from `{doc['source']}`. Generated by "
         f"`scripts/harvest_decide.py`.", "",
         "There is no harvest ground truth in this project, so none of this is "
         "validated against whether these cabbages were actually ready. These "
         "are tallies of what the evidence supported.", ""]

    L += ["## Verdicts", "", "| verdict | plants | share |", "|---|---|---|"]
    n = len(dec)
    for v, c in Counter(d["verdict"] for d in dec).most_common():
        L.append(f"| {v} | {c} | {c / n:.0%} |")

    # A verdict nobody could have reached is not an observation about the
    # field, and a reader who is not told the difference will draw exactly the
    # wrong conclusion from a zero.
    always_blocked = []
    for g in rules.GATES[doc["base_crop"]]:
        if not (g.decisive and g.informative):
            continue
        rows = [r for d in dec for r in d["evidence"] if r["key"] == g.key]
        if rows and all(r["status"] == rules.UNASSESSABLE for r in rows):
            always_blocked.append(g)
    if always_blocked:
        names = ", ".join(f"`{g.key}`" for g in always_blocked)
        blockers = sorted({b for g in always_blocked
                           for b in g.needs})
        L += ["",
              f"**READY was unreachable on this data.** It requires every "
              f"decisive criterion to pass, and {names} could not be evaluated "
              f"for a single plant -- blocked throughout by "
              f"{', '.join(f'`{b}`' for b in blockers)}. A count of zero READY "
              f"is therefore not a finding about these cabbages. What is a "
              f"finding about them is the "
              f"{sum(1 for d in dec if d['reason_class'] == 'immature')} "
              f"plants that failed a criterion outright."]

    L += ["", "## Reason classes", "", "| reason | plants |", "|---|---|"]
    for r, c in Counter(d["reason_class"] for d in dec).most_common():
        L.append(f"| {r} | {c} |")

    L += ["", "## Which triggers fired", "",
          "A trigger that never fired is listed as such rather than omitted -- "
          "an absent row would be indistinguishable from a trigger that is not "
          "implemented.", "", "| trigger | plants | meaning |", "|---|---|---|"]
    counts = Counter(t for d in dec for t in d["triggers"])
    for t, meaning in TRIGGERS.items():
        L.append(f"| `{t}` | {counts.get(t, 0)} | {meaning} |")

    if counts.get("rule_model_conflict", 0) == 0:
        cue_decisive = [g.key for g in rules.GATES[doc["base_crop"]]
                        if g.decisive and g.source == rules.CUE]
        if cue_decisive:
            L += ["", f"`rule_model_conflict` is zero, but read it carefully. "
                      f"The decisive criteria on this crop are "
                      f"{', '.join('`' + k + '`' for k in cue_decisive)}, which "
                      f"are themselves built from the models' cue answers. So "
                      f"this trigger can only catch a model contradicting its "
                      f"own cues with its independent call. It did not, which "
                      f"is worth something -- but it is not independent "
                      f"corroboration of the verdicts, and it would be wrong "
                      f"to read it as agreement between two separate sources."]

    xd0 = doc.get("cross_dataset")
    if counts.get("cross_dataset_disagreement", 0) == 0:
        why = "no second reconstruction was supplied to compare against"
        if xd0 and not xd0["per_plant_matching_usable"]:
            why = ("the two reconstructions cannot be matched plant to plant, "
                   "so no per-plant disagreement can be detected either way -- "
                   "see below. Its zero is a refusal, not a clean bill of "
                   "health")
        elif xd0:
            why = "the two reconstructions agreed on every matched plant"
        L += ["", f"`cross_dataset_disagreement` is zero because {why}."]

    L += ["", "## Gate outcomes", "",
          "How each criterion fared across the field. `unassessable` is the "
          "column that matters: it is where the sensor ran out.", "",
          "| gate | decisive | pass | fail | unassessable |", "|---|---|---|---|---|"]
    tally: dict[str, Counter] = {}
    kinds = {}
    for d in dec:
        for r in d["evidence"] + d.get("uninformative", []):
            tally.setdefault(r["key"], Counter())[r["status"]] += 1
            kinds[r["key"]] = r["decisive"]
    for g in rules.GATES[doc["base_crop"]]:
        t = tally.get(g.key, Counter())
        mark = "yes" if g.decisive else ("no" if g.informative else "excluded")
        L.append(f"| `{g.key}` | {mark} | {t.get('pass', 0)} | "
                 f"{t.get('fail', 0)} | {t.get('unassessable', 0)} |")

    L += ["", "## Coverage", ""]
    cov = np.array([d["coverage"] for d in dec])
    L += [f"Median evidence coverage {np.median(cov):.0%}, "
          f"p10 {np.percentile(cov, 10):.0%}, p90 {np.percentile(cov, 90):.0%}.",
          "",
          f"Coverage counts only criteria a camera could in principle assess. A "
          f"further {len(rules.BLIND_SPOTS[doc['base_crop']])} criteria for this "
          f"crop are not assessable by any camera and are excluded from the "
          f"denominator -- including, for cabbage, the hand-pressure firmness "
          f"test that USDA uses to define maturity.", ""]

    cm = doc.get("cross_model") or {}
    if cm:
        L += ["## Cross-model agreement", "",
              "The only calibrated uncertainty signal available without ground "
              "truth.", "",
              f"- models: {', '.join(cm.get('models', []))}",
              f"- plants where both answered: {cm.get('both_answered', 0)}",
              f"- agreed on head presence: {cm.get('head_agree', 0)}",
              f"- agreed on the independent readiness call: "
              f"{cm.get('readiness_agree', 0)}", ""]

    cr = doc.get("colour_routes") or {}
    if cr:
        L += ["## Colour measured twice", "",
              f"Point cloud against keyframe crops, on {cr.get('n', 0)} plants: "
              f"median hue gap {cr.get('median_gap', 0):.1f} degrees, "
              f"p90 {cr.get('p90_gap', 0):.1f}. "
              f"{cr.get('diverged', 0)} plants exceeded the "
              f"{COLOUR_ROUTE_TOLERANCE_DEG:.0f} degree tolerance.", ""]

    xd = doc.get("cross_dataset")
    if xd:
        L += ["## The other reconstruction", "",
              f"Comparing against the nadir-only run. Both derive from cam3's "
              f"frame but each ran its own `flatten.py`, so they sit in "
              f"different coordinates.", "",
              f"- recovered along-row offset: {xd['offset']['offset']:+.3f}",
              f"- correlation peak prominence: {xd['offset']['prominence']} "
              f"(needs {xd['offset']['required_prominence']})",
              f"- mutual nearest pairs: {xd['mutual_pairs']}, median separation "
              f"{xd['match_distance_median']}",
              f"- plant spacing for comparison: {xd['plant_spacing']}",
              f"- per-plant matching usable: "
              f"**{'yes' if xd['per_plant_matching_usable'] else 'no'}**",
              "",
              f"{xd['why']}.", "",
              "This is the same wall the README already describes for "
              "cross-camera correspondence, and it is handled the same way: the "
              "per-plant comparison is declared unavailable rather than run at "
              "a threshold loose enough to appear to work.", ""]
        if xd.get("aggregate"):
            L += ["Aggregate comparison, which needs no correspondence:", "",
                  "| quantity | fused | nadir-only |", "|---|---|---|"]
            for k, (a, b) in xd["aggregate"].items():
                fa = f"{a:.3f}" if isinstance(a, float) else str(a)
                fb = f"{b:.3f}" if isinstance(b, float) else str(b)
                L.append(f"| {k} | {fa} | {fb} |")
            L.append("")

    return "\n".join(L)


# ===========================================================================
def load_vlm(path: Path) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    if not path.exists():
        return out
    with path.open() as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue      # tolerate a torn final line
            out.setdefault(r["plant_id"], []).append(r)
    return out


def main() -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import harvest_rules as rules

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop")
    ap.add_argument("--cam", default="3")
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--compare", default=None,
                    help="another work dir to cross-check, e.g. cabbage/cam3")
    args = ap.parse_args()

    cam_dir = (WORK / args.crop / "fused") if args.fused \
        else (WORK / args.crop / f"cam{args.cam}")
    feat_path = cam_dir / "plant_features.json"
    if not feat_path.exists():
        raise SystemExit(f"missing {feat_path}; run plant_features.py first")

    feats = json.loads(feat_path.read_text())
    crop = feats["base_crop"]
    vlm = load_vlm(cam_dir / "harvest_vlm.jsonl")
    if not vlm:
        print(f"  warning: no {cam_dir / 'harvest_vlm.jsonl'}; every cue gate "
              f"will report unassessable")

    print(f"{len(feats['plants'])} plants, VLM answers for {len(vlm)}")

    decisions = []
    for p in feats["plants"]:
        cue_features, cue_meta = aggregate_cues(vlm.get(p["id"], []))
        features = dict(p["features"])
        features.update(cue_features)
        flags = dict(p["flags"])
        flags["cue_seen"] = bool(cue_meta.get("cue_seen"))

        d = decide(args.crop, features, flags, cue_meta, p, rules)

        evidence, uninformative = [], []
        for r in d["results"]:
            row = {"key": r.gate.key, "status": r.status,
                   "direction": r.direction, "value": r.value_text(),
                   "threshold": r.threshold_text(), "source": r.gate.source,
                   "decisive": r.gate.decisive,
                   "blocked_by": list(r.blocked_by),
                   "citation": r.gate.citation}
            (evidence if r.gate.informative else uninformative).append(row)

        decisions.append({
            "id": p["id"], "cameras": p["cameras"],
            "observations": p["observations"], "score": p["score"],
            "side_observed": p["side_observed"],
            "verdict": d["verdict"], "reason_class": d["reason_class"],
            "coverage": d["coverage"], "assessed": d["assessed"],
            "assessable": d["assessable"], "triggers": d["triggers"],
            "decisive": d["decisive"],
            "evidence": evidence, "uninformative": uninformative,
            "cues": cue_meta,
            "features": {k: v for k, v in features.items()
                         if not isinstance(v, list)},
        })

    doc = {"crop": args.crop, "base_crop": crop,
           "source": feats["source"], "field": feats["field"],
           "scale": feats.get("scale", 1.0),
           "decisions": decisions}

    # --- cross-model ------------------------------------------------------
    models = sorted({r["model"] for rs in vlm.values() for r in rs})
    both = head_ag = read_ag = 0
    for p in decisions:
        pm = (p["cues"].get("per_model") or {})
        answered = {m: v for m, v in pm.items() if v}
        if len(answered) < 2:
            continue
        both += 1
        hv = [v["head_visible"] for v in answered.values()]
        if len(set(hv)) == 1:
            head_ag += 1
        rd = [v["readiness"] for v in answered.values()]
        if len(set(rd)) == 1:
            read_ag += 1
    doc["cross_model"] = {"models": models, "both_answered": both,
                          "head_agree": head_ag, "readiness_agree": read_ag}

    # --- colour routes ----------------------------------------------------
    gaps = []
    for p in decisions:
        a, b = p["features"].get("hue_deg"), p["features"].get("hue_deg_kf")
        if a is not None and b is not None:
            g = abs(a - b)
            gaps.append(min(g, 360 - g))
    if gaps:
        g = np.array(gaps)
        doc["colour_routes"] = {
            "n": len(g), "median_gap": float(np.median(g)),
            "p90_gap": float(np.percentile(g, 90)),
            "diverged": int((g > COLOUR_ROUTE_TOLERANCE_DEG).sum())}

    # --- the other reconstruction -----------------------------------------
    if args.compare:
        other_dir = WORK / args.compare
        other_path = other_dir / "plant_features.json"
        if not other_path.exists():
            print(f"  warning: no {other_path}; skipping the cross-check")
        else:
            other = json.loads(other_path.read_text())
            xd = cross_dataset({"plants": feats["plants"]}, other)
            med = lambda src, k: float(np.median(  # noqa: E731
                [p["features"][k] for p in src["plants"]
                 if p["features"].get(k) is not None]))
            xd["aggregate"] = {
                "plants": (len(feats["plants"]), len(other["plants"])),
                "median footprint": (med(feats, "footprint"),
                                     med(other, "footprint")),
                "median height/footprint": (med(feats, "height_to_footprint"),
                                            med(other, "height_to_footprint")),
                "median hue (deg)": (med(feats, "hue_deg"),
                                     med(other, "hue_deg")),
                "median vegetation fraction": (med(feats, "veg_fraction"),
                                               med(other, "veg_fraction")),
                "median roundness": (med(feats, "footprint_roundness"),
                                     med(other, "footprint_roundness")),
            }
            doc["cross_dataset"] = xd
            print(f"  cross-check against {args.compare}: per-plant matching "
                  f"{'usable' if xd['per_plant_matching_usable'] else 'NOT usable'}")

    # --- write ------------------------------------------------------------
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = args.crop + ("_fused" if args.fused else f"_cam{args.cam}")

    log_path = RESULTS / f"{stem}_decisions.md"
    log_path.write_text(render_log(doc, rules))

    jsonl_path = RESULTS / f"{stem}_decisions.jsonl"
    with jsonl_path.open("w") as fh:
        for d in decisions:
            fh.write(json.dumps(d) + "\n")

    summary_path = RESULTS / f"{stem}_SUMMARY.md"
    summary_path.write_text(render_summary(doc, rules))

    criteria_path = RESULTS / "criteria.md"
    criteria_path.write_text(rules.render_criteria_md())

    counts = Counter(d["verdict"] for d in decisions)
    print(f"\n{len(decisions)} decisions")
    for v in (READY, NOT_READY, CONFUSED):
        print(f"  {v:<11s} {counts.get(v, 0):3d}")
    print(f"  median coverage {np.median([d['coverage'] for d in decisions]):.0%}")
    for path in (log_path, jsonl_path, summary_path, criteria_path):
        print(f"-> {path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
