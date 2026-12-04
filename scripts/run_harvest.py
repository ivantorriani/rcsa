#!/usr/bin/env python3
"""Run the harvest-decision stages in order.

A sibling to `run_field3d.py` rather than an extension of it, for one reason:
these three stages do not share a virtualenv. `plant_features.py` needs open3d
to read the point cloud, which lives in `.venv-3d`; `harvest_vlm.py` needs
mlx-vlm, which lives in `.venv` and is kept separate precisely so the VLM
baseline stays reproducible. `run_field3d.py` hardcodes `.venv-3d` and works, so
it is left alone and the stage table here carries a venv per stage instead.

Caching follows the same contract: each stage names one output file as its
sentinel, an existing sentinel means the stage is skipped, and `--force` redoes
everything. The expensive stage by far is the model pass -- roughly six seconds
per call, so about forty minutes for 190 plants against two models -- and it
also resumes internally, so an interrupted run picks up where it stopped rather
than starting over.

This pipeline assumes `run_field3d.py` has already produced `plants.json` and
`cloud_flat.ply`. It adds no reconstruction of its own and never calls VGGT.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
WORK = REPO / "work"
RESULTS = REPO / "results" / "harvest"

VENV_3D = REPO / ".venv-3d" / "bin" / "python"
VENV_VLM = REPO / ".venv" / "bin" / "python"


def run(venv: Path, script: str, cargs: list[str], label: str) -> None:
    py = str(venv) if venv.exists() else sys.executable
    cmd = [py, str(SCRIPTS / script), *cargs]
    print(f"\n=== {label} ===")
    t0 = time.perf_counter()
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"{script} failed ({result.returncode})")
    print(f"    {time.perf_counter() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crop")
    ap.add_argument("--cam", default="3")
    ap.add_argument("--fused", action="store_true",
                    help="decide over the merged three-camera field")
    ap.add_argument("--compare", default=None,
                    help="another work dir to cross-check against, "
                         "e.g. cabbage/cam3")
    ap.add_argument("--models", default=None,
                    help="passed through to harvest_vlm.py; two models give a "
                         "cross-model disagreement signal, one gives none")
    ap.add_argument("--crops-per-plant", type=int, default=1)
    ap.add_argument("--no-vlm", dest="vlm", action="store_false",
                    help="skip the model pass; every cue gate then reports "
                         "unassessable, which is a legitimate run but a much "
                         "quieter log")
    ap.add_argument("--force", action="store_true",
                    help="redo stages whose output already exists")
    args = ap.parse_args()

    crop = args.crop
    cam_dir = (WORK / crop / "fused") if args.fused \
        else (WORK / crop / f"cam{args.cam}")
    if not (cam_dir / "plants.json").exists():
        raise SystemExit(
            f"missing {cam_dir / 'plants.json'}; run scripts/run_field3d.py "
            f"{crop}{' --fuse' if args.fused else ''} first")

    sel = ["--fused"] if args.fused else ["--cam", args.cam]
    stem = crop + ("_fused" if args.fused else f"_cam{args.cam}")

    vlm_args = [crop, *sel, "--crops-per-plant", str(args.crops_per_plant)]
    if args.models:
        vlm_args += ["--models", args.models]

    decide_args = [crop, *sel]
    if args.compare:
        decide_args += ["--compare", args.compare]

    stages = [
        (VENV_3D, "plant_features.py", [crop, *sel],
         cam_dir / "plant_features.json", "measure every plant"),
    ]
    if args.vlm:
        stages.append(
            (VENV_VLM, "harvest_vlm.py", vlm_args,
             cam_dir / "harvest_vlm.jsonl", "visual cues, two models (slow)"))
    stages.append(
        (VENV_3D, "harvest_decide.py", decide_args,
         RESULTS / f"{stem}_decisions.md", "decide, and show the working"))

    t0 = time.perf_counter()
    for venv, script, cargs, output, label in stages:
        if output.exists() and not args.force:
            print(f"\n=== {label} === cached ({output.relative_to(REPO)})")
            continue
        run(venv, script, cargs, label)

    print(f"\ntotal {time.perf_counter() - t0:.0f}s")
    log = RESULTS / f"{stem}_decisions.md"
    if log.exists():
        print(f"\nread the decisions:  {log.relative_to(REPO)}")
        print(f"field tallies:        "
              f"{(RESULTS / f'{stem}_SUMMARY.md').relative_to(REPO)}")
        print(f"criteria and sources: "
              f"{(RESULTS / 'criteria.md').relative_to(REPO)}")


if __name__ == "__main__":
    main()
