# rcsa

Four things live here:

- **3D field pipeline** — turn AMIGA rig footage into an interactive 3D field of
  per-plant bounding boxes. `scripts/run_field3d.py`
- **Real-time coarse field** — the same question asked cheaply: where the plants
  are, as uniform boxes, built faster than the clip plays.
  `scripts/realtime3d.py`
- **Harvest decisions** — decide per plant whether it is ready to cut, and write
  out why. `scripts/run_harvest.py`
- **VLM crop-staging baseline** — the earlier experiment comparing three
  vision-language models on crop/stage identification. `scripts/run_vlm.py`,
  results in `results/`

---

## 3D field pipeline

```bash
.venv-3d/bin/python scripts/run_field3d.py cabbage           # nadir camera only
.venv-3d/bin/python scripts/run_field3d.py cabbage --fuse    # all three cameras
open results/field/cabbage_fused.html
```

The argument is a folder name under `original_footage/`: `cabbage`, `pepper` or
`broccoli`. Each holds three synchronized clips from the robot's camera rig.
Every stage caches, so a re-run only redoes what is missing; `--force` redoes
everything.

### What the footage actually is

Three cameras, but **not** a stereo rig. Cam1 and cam2 sit at ground level
pointing roughly opposite ways; cam3 looks straight down. A cabbage seen from the
side and the same cabbage seen from above share no matchable features, so the
usual multi-view approach — VGGT, DUSt3R, MASt3R fusing several views of one
instant — has nothing to work with.

Depth comes from **motion** instead. The robot drives, so each camera on its own
is a monocular sequence with real temporal baseline. Phase A reconstructs the
nadir camera alone, which is the one that sees the field as a field.

Other things measured from the clips, which the parameters are built around:

- Motion is **bursty stop-and-go**. Some one-second gaps are pixel-identical,
  others change the frame almost completely. Fixed-fps sampling is wrong in both
  directions, so keyframes are chosen on measured drift.
- The **rig is in every frame** and, being bolted to the camera, looks like static
  world geometry to a reconstruction solver. It has to be masked.
- Everything is **unitless**. Monocular reconstruction fixes shape, not size. Set
  `SCALE` in `scripts/lift_boxes.py` once you have one real measurement — the
  nadir camera's height above the soil is the easiest.

### Stages

| Stage | Script | Output |
|---|---|---|
| Keyframe selection | `keyframes.py` | `keyframes/*.jpg`, `keyframes.csv` |
| Rig mask | `rig_mask.py` | `rig_mask.png`, `rig_mask_overlay.jpg` |
| Reconstruction | `reconstruct.py` | `cloud.ply`, `frames.npz` |
| Detection | `detect.py` | `detections.json` |
| 3D boxes | `lift_boxes.py` | `plants.json` |
| Viewer | `viewer.py` | `results/field/<crop>_cam<n>.html` |
| Top-down figure | `render_topdown.py` | `field_topdown.png` |

Phase B adds four stages in front of the last three, which then run once on the
merged result rather than per camera:

| Stage | Script | Output |
|---|---|---|
| Clip synchronisation | `clip_sync.py` | `clip_sync.json` |
| Rig transform | `rig_solve.py` | `rig.json` |
| Merge | `fuse.py` | `fused/cloud.ply` |
| Everything after | `flatten.py --fused`, `lift_boxes.py --fused`, `viewer.py --fused` | `results/field/<crop>_fused.html` |

`render_topdown.py` is a side tool rather than a pipeline stage. It collapses the
cloud to a plan view by averaging the video colours of every point that lands in
each output pixel — useful for checking at a glance whether the rows came out
straight and how many plants detection missed.

All intermediates live in `work/<crop>/cam<n>/` (git-ignored, as is
`original_footage/`).

### Parameters that were measured, not guessed

Keyframe spacing is the one that matters most. VGGT solves jointly across every
frame in a window, so it needs high mutual co-visibility; once consecutive frames
stop overlapping heavily the reconstruction turns from a soil plane with
separable cabbage heads into an undifferentiated curtain.

| drift between keyframes | ground-plane inliers | trajectory straightness | depth confidence |
|---|---|---|---|
| 2.5% of frame width | 46% | 9.7 | 3.1 |
| 5% | 31% | 5.2 | 1.1 |
| 10% | 32% | 4.6 | 1.0 |

Window size trades co-visibility against coverage — 16 frames beat both 8 and 24.
Keeping only the top fifth of points by confidence lifted plane inliers from 46%
to 55%.

A caution worth keeping: a **parked** camera produces a reconstruction that looks
far cleaner than a moving one, because with no baseline VGGT falls back on its
monocular depth prior. It is not triangulated and cannot be stitched. That is why
stationary stretches are dropped rather than sampled.

### Phase B: registering the ground cameras

The two ground cameras share no field of view with the nadir camera and no
amount of feature matching will invent one. What all three share is the robot:
they are bolted to one chassis, so the three trajectories are one curve in three
coordinate frames, and the constant transform between those frames falls out of
the motion alone. That is the hand-eye problem, `rig_solve.py`, with two
wrinkles this footage adds -- each camera's monocular scale is arbitrary so only
the ratio is recoverable, and the three clips were started by hand so the time
offset is a continuous unknown.

Two results are worth stating because they are not what you would guess.

**The cheaper reconstruction is the better one.** What conditions the rig solve
is how long a span of time a camera tracks without breaking, not how many points
it produces. cam1's whole-clip run broke track and kept a 780-keyframe segment
covering 52 s; its 360-keyframe run tracked 150 s unbroken. The second is the one
that solves. `--ground-limit` defaults accordingly.

**Hand-eye's weak unknowns are fixed geometrically, not statistically.** The
rotation's two tilt components and the baseline both ride on `(I - R_A)`, which
is near-singular at one degree of rotation. Rather than trust them, both are
re-derived from the one surface all three cameras genuinely share despite having
no common view: the soil. Making the cameras' ground planes coincide pins the
tilts and the baseline's normal component, and leaves hand-eye only the yaw and
the scale, which it does estimate well. Scale is then refined again by aligning
the trajectories directly, which is a four-unknown linear fit over hundreds of
samples instead of a near-singular three-by-three.

The checks that say it worked are physical ones the solver never saw. cam1 and
cam2's recovered optical axes come out 175 degrees apart -- the two ground
cameras do face opposite ways -- and each sits near perpendicular to the nadir
camera, at 107 and 75 degrees. Nothing in the solve was told the rig's layout.

What this buys, measured: plants seen by a ground camera have a median
height-to-footprint ratio of 0.77, against 0.38 for plants only the nadir camera
saw. An overhead view systematically under-measures how tall a plant is, which
is the whole reason for having cameras at ground level.

### Runtime

On an M4 / 16 GB, VGGT runs locally on MPS at roughly 26s per 16-frame window.
The default `--limit 360` keyframes takes about 15 minutes; `--limit 0` does the
whole clip and takes well over an hour. Benchmark your own machine with
`scripts/bench_reconstruct.py`.

### Known limits

- Reconstruction quality is moderate. 640×480, a low camera, and a self-similar
  canopy are all working against it — the same repeated-texture problem the NSF
  snap-bean work describes.
- Detection is open-vocabulary with no training, so per-frame recall is partial.
  Clustering across many keyframes covers most of the gap.
- Cross-camera plant correspondence is below the registration accuracy, and the
  numbers say so plainly. The rig transform places the ground cameras within
  about 0.11-0.14 of the nadir camera, which is roughly one plant wide -- but
  plants in this bed sit 0.09-0.12 apart, so a nearest-neighbour match between a
  cam1 plant and a cam3 plant is about as likely to pick the neighbour as the
  plant itself. The clustering threshold is therefore left where single-camera
  evidence puts it and plants are reported per detecting camera, with the dozen
  that do merge shown as their own legend group. Raising the threshold to make
  the merge counts look better would be exactly the confident nonsense
  `rig_solve.py` spends its validation gate trying to avoid. Closing this needs a
  better reconstruction, not a looser threshold.
- The ground cameras reach only as far as their clips track. cam3 covers the
  whole 303 s row; cam1 and cam2 contribute over the first 150 s and 136 s, so
  roughly the first 40% of the strip is three-camera and the rest is nadir only.

---

## Real-time coarse field

```bash
# six random windows, with a "Random 3-second clip" button on the page
.venv-3d/bin/python scripts/realtime3d.py cabbage --windows 6 --seed 7 --html
open results/field/cabbage_realtime.html

# or one window you name
.venv-3d/bin/python scripts/realtime3d.py cabbage --start 188 --html

# or let it pick on measured motion and plant density
.venv-3d/bin/python scripts/realtime3d.py cabbage --html
```

The page plays the clip in the corner and builds the field beside it in step.
**The video is the clock** -- box positions, the detection overlay and the
timeline all read `video.currentTime`, so the scene cannot drift out of sync
with the footage you are watching.

`--windows N` reconstructs N windows drawn **uniformly at random over the whole
video** and puts a random-clip button under the scene. Uniform on purpose: a
demo that only runs on windows chosen for it is not a demo of running on any
window. So the set includes the dull cases, and the page labels them rather
than dropping them -- parked stretches say the rig is parked, and a window of
bare soil between beds reports zero plants instead of inventing any. Six clips
is about 2.2 MB, nearly all of it video; the scenes themselves are ~30 KB each
and the whole page works with the network off.

The pipeline above is honest but expensive: VGGT runs 26 s per 16-frame window,
so a 360-keyframe field is a quarter of an hour of sustained GPU. This asks a
smaller question and answers it in about a second.

**What it measures: where the plants are.** cam3 points straight down, so for a
nadir camera over flat soil the map from pixel to ground is a pure scale — no
intrinsics, no distortion model, no pose solve. The rig's own motion is the
median optical-flow vector between consecutive frames. A plant's world position
is its in-frame position plus the accumulated camera offset, and that is the
whole of it. No bundle adjustment, no triangulation, no VGGT, no depth network.

**What it does not measure: anything else.** Every box is the same size, and the
height is a drawing choice rather than an estimate — the output says so in
`height_source` and the viewer says so under the scene. `--parallax-height`
turns on the one height signal that is free: under a translating nadir camera
a point nearer the lens moves faster, so flow inside a detection against flow on
the surrounding soil is a relative height. Relative, never metric.

### What it costs, measured

| stage | ms/frame |
|---|---|
| MJPEG decode | 1.5 |
| sparse LK flow, 320×240 | 2.5 |
| YOLOE-11L-seg, 640, MPS, every 3rd frame | 20.1 |
| association | 0.1 |
| **total** | **~24 → 41 fps, 2.8× the 15 fps footage** |

Startup — model load, text embedding, MPS graph compile — is about 1.7 s and is
excluded from that clock and reported separately, because folding it into a
45-frame run would read as 8 fps while the steady state is three times real
time. Neither number alone is the truth.

The detector is 80% of the cost, so it was swept rather than guessed:

| imgsz | conf | ms/frame | detections/frame |
|---|---|---|---|
| 640 | 0.10 | 68.9 | 4.10 |
| 640 | 0.05 | 61.2 | 7.40 |
| 448 | 0.10 | 32.8 | 2.25 |
| 448 | 0.05 | 32.6 | 3.95 |

448 halves the cost and loses nearly half the plants, so the cheap knob is
already paid for in recall and is not taken. The stride is the knob that works:
stride 1 clears 15 fps by about one percent, which is not a margin worth
claiming; stride 3 leaves nearly 3×. Stride 3 is also the last stride with
geometric headroom — between detector calls the rig moves about 10% of a head
width, roughly half the association radius, and at stride 4 that becomes 71%.

Five runs back to back held 32.5–40.6 fps. The duty cycle is 15 detector calls
over about a second, against VGGT's fifteen sustained minutes.

### Which three seconds, and why it matters

Not a free choice. Scanning travel per 3 s window across the whole clip:

| | median travel per 3 s window |
|---|---|
| t = 0–120 s | 0.01–0.04 frame widths — **parked** |
| t = 150–300 s | 0.62–1.12 frame widths — driving |

The rig sits still for the first two minutes, and it sits still over the densest
part of the bed: about 5.4 plants a frame before t=120 s against 2.4 after
t=180 s. So the footage offers dense-but-parked or moving-but-sparse, and this
needs motion — a parked camera has no baseline, which is the same caution the
reconstruction section makes about VGGT, arriving by a different route. A parked
`--start` is refused rather than rendered.

Windows are therefore ranked on travel × plant density, which picks **t=249.3 s**
(1.20 frame widths of travel, 7.6 detections a frame). The shortlist and its
scores go into the output, so the choice is auditable rather than magic.

### What it found, and what that is worth

14 plants over 1.95 frame widths of row, from 45 frames. That is **thin, and it
is a property of the clip** — three seconds of a stop-and-go rig covers about one
and a half frame heights of new ground. `--seconds 12` gives 53 plants and still
runs at 2.6× real time. Past 10 s the stage warns, because nothing here corrects
drift; past 30 s it refuses.

The one cross-check available: 7.2 plants per frame width here against 4.9 in the
VGGT field, a ratio of 1.47. That is the direction and roughly the size you would
expect from this stage running at conf 0.05 against a pipeline whose detection
recall is about 60%. Consistent, not validated — there is still no harvest ground
truth, and this adds none.

### Known limits

- **Two of the three dimensions are measured and one is asserted.** Position
  across and along the row comes from pixels and flow. Height does not come from
  anywhere. Calling the result a reconstruction is generous; it is a coarse map
  with a drawn third axis.
- **Box size carries no information.** The detected footprint runs 1.66× the gap
  to the nearest plant — the same effect this README records at 1.94× for the
  VGGT field, and for the same reason: an overhead box takes in the neighbour's
  foliage. Boxes are drawn smaller than detected purely so neighbours read as
  separate objects.
- **Unitless, and in a different unit from `plants.json`.** Here the unit is one
  frame width at the soil; there it is a VGGT reconstruction unit in a
  `flatten.py`-straightened frame. The two `centre_ground` fields are not
  comparable and the output carries `comparable_to_plants_json: false` saying so.
  One tape measure of the ground width of a frame would make this one metric.
- **cam3 is not exactly nadir.** `rig_solve.py` measured it at 107° and 75° to
  the two ground cameras rather than 90° and 90°, so the true mapping is a
  homography and the pure-scale version is an approximation. Over one window the
  residual is far below one box width.
- **Ego-motion is translation only.** No rotation is estimated and there is no
  drift correction, which is what `flatten.py` exists to undo for the heavy
  pipeline. Valid over seconds, not over minutes.
- Nadir only. The pixel-to-ground collapse is simply false for a ground camera,
  so `--cam` is not offered rather than producing a plausible-looking wrong map.

---

## Harvest decisions

```bash
.venv-3d/bin/python scripts/run_harvest.py cabbage_360 --fused --compare cabbage/cam3
open results/harvest/cabbage_360_fused_decisions.md

# the same decisions as a walkthrough, three seconds a plant
.venv-3d/bin/python scripts/make_harvest_footage.py cabbage_360 --fused
open results/footage/harvest_cabbage_360_fused.mp4
```

On the 190-plant fused cabbage field: **154 NOT_READY, 36 CONFUSED, 0 READY**,
median evidence coverage 58%.

That zero needs reading carefully, and the summary says so itself. `READY`
requires every decisive criterion to pass, and both head-diameter criteria were
blocked on all 190 plants, so `READY` was *unreachable* here — not rare,
unreachable. The finding about these cabbages is the 154 that failed outright,
every one on `head_present`: no formed head, so nothing to grade. The 36
confused are almost exactly the 35 where the two models disagreed about whether
a head was there.

Three stages on top of a finished field. None of them reconstructs anything, so
this runs in minutes against work already on disk — except the model pass, which
is about six seconds a call and resumes if interrupted.

| Stage | Script | Output |
|---|---|---|
| Measure every plant | `plant_features.py` | `plant_features.json` |
| Visual cues, two models | `harvest_vlm.py` | `harvest_vlm.jsonl` |
| Decide, and show the working | `harvest_decide.py` | `results/harvest/*_decisions.md` |

The criteria themselves live in `scripts/harvest_rules.py` as data, with the
source cited on every threshold, and are rendered to
`results/harvest/criteria.md` so they can be read without opening code. Cabbage,
pepper and broccoli are all encoded; only cabbage has a reconstruction in this
repo, so only cabbage runs.

Verdicts are `READY`, `NOT_READY` or `CONFUSED`, and the third is a real outcome
rather than a failure — reached through named triggers so a reader can tell "no
model could see this plant" from "the model and the measurements disagree" from
"the measurement exists but is not trustworthy here".

### What the evidence actually supports

The headline is uncomfortable and worth stating first: **of the three crops
researched, cabbage is the one a camera is worst equipped to judge, and it is the
only one with a reconstruction.** USDA defines cabbage maturity *as* compactness
under moderate hand pressure, and issues no fresh-market size requirement at all
— size is per contract. Broccoli would have been the easy case; all three legs of
the UC Davis maturity index are optical. So every cabbage verdict here rests on
proxies for a test that was never performed, and names that test in its missing
evidence.

Three measurements then decided which proxies were allowed to count.

**Absolute size is blocked twice, not once.** `SCALE` is unset, so distances are
unitless. But median plant footprint is 0.166 against a median neighbour spacing
of 0.086 — the boxes are **1.94×** wider than the gap to the next plant, which no
real plant can be. The extents have taken in neighbouring foliage, so setting
`SCALE` would buy confident wrong diameters rather than right ones. Both
preconditions are carried separately and the absolute gates stay dormant until
both clear. `plant_features.py --what-if-metric` forces them on to show what the
log becomes after a better capture; everything it touches is stamped as a
what-if.

**The shape gates do not survive their own test.** Footprint roundness,
height-to-footprint and a purpose-built crown-rise statistic were all written as
decisive. None converges as sighting support grows — roundness holds an IQR of
0.22–0.33 whether a plant was seen in four keyframes or forty — and
height-to-footprint is unimodal and flat across 0.0–1.0, so there is no
separation between a wrapped head and an open rosette to threshold. Crown rise is
worse: it correlates with nothing and reads *higher* on nadir-only plants (1.121)
than on side-observed ones (0.987), which is backwards for a dome and is the
signature of monocular depth relief inside a blob. All three are demoted to
support; crown rise is excluded from the evidence count entirely.

**Colour is not a cabbage maturity signal, and could not be read here anyway.**
Head colour is a cultivar-identity check — green, red or pale yellow-green are
all "typical" — and USDA scores yellowing as a quality defect, not a maturity
indicator. That is a horticultural reason, true of perfect imagery. There is also
a measurement reason: vegetation saturation runs a median of **0.169** on these
640×480 MJPEG clips and only 11% of plants exceed 0.25, so a hue-band pixel
fraction is mostly reading compression. Without a saturation term the field's
apparent yellow fraction has a median of 0.181 and exceeds 5% on 82% of plants,
which would condemn nearly the whole bed. The `hue_separable` precondition fails
on about nine plants in ten, and the log says so rather than reporting a number
it cannot stand behind.

What that leaves decisive is head presence and two over-maturity rule-outs, all
three visual cues rather than measurements. Thin, and said plainly.

### Two things measured twice

Neither is free, and both earn their keep.

**Colour, two independent routes.** Route A selects points inside each plant's
box from `cloud_flat.ply`, which already carries per-point RGB in the same ground
frame. Route B re-crops the source keyframe through the detection polygon that
produced the plant. They agree to a median **7.4°** of hue (p90 31.1°), so the
routes corroborate, and a plant where they diverge is flagged rather than
averaged.

**Cues, two independent models.** `results/SUMMARY.md` already names the
principle — "agreement between independently trained models is the strongest
available signal" — and this is built to exploit it. The models are told nothing
about the measurements, deliberately: their answers are compared against the rule
engine, and anchoring them on the numbers they exist to disagree with would
destroy the comparison.

Model self-reported confidence is **not** used anywhere. The project already
measured what it is worth: across the 360 records in `results/`, it is 0.90 or
0.95 on 352 of them. Confidence in the decision log means evidence coverage —
the fraction of assessable criteria actually assessed — which moves in the
direction a reader needs.

### What it cannot do

- **No harvest ground truth exists**, so none of this is validated against
  whether these cabbages were ready. It reports what the evidence supports, which
  is a smaller claim. `docs/vlm.html` makes the same argument about stage labels.
- **Per-plant comparison between the two reconstructions is unavailable.** Both
  derive from cam3's frame but each ran its own `flatten.py`, so they sit in
  different coordinates. Recovering the offset by correlating along-row occupancy
  — `clip_sync.py`'s trick — gives a peak only 1.34× its runner-up against the
  1.5 required, and even after shifting, mutual matches sit at 0.039 against a
  plant spacing of 0.086. Declared unavailable rather than run at a threshold
  loose enough to appear to work; the aggregate comparison, which needs no
  correspondence, runs regardless.
- **Detection recall is roughly 60%** of visible plants, so field tallies are of
  detected plants, not of the field.
- **84% of plant crops touch the frame edge**, which is a ceiling on how much of
  any plant a model can be asked about.
- USDA and UC Davis figures in `criteria.md` marked `[VERIFY]` came from
  search-index excerpts, because those domains block direct fetching. They should
  be read from the primary PDF before anyone treats them as authoritative.

### Environment

`.venv-3d` (torch, open3d, ultralytics, plotly, vggt) is separate from `.venv`
(mlx-vlm) so the VLM baseline stays reproducible.

```bash
python3 -m venv .venv-3d
.venv-3d/bin/pip install torch torchvision open3d ultralytics plotly opencv-python scipy transformers
.venv-3d/bin/pip install git+https://github.com/facebookresearch/vggt.git
.venv-3d/bin/pip install "numpy>=2.0,<2.8"   # vggt pins numpy<2; the pin is conservative
```
