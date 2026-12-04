#!/usr/bin/env python3
"""What "ready to harvest" means, per crop, as data rather than as code.

This module is the project's criteria table. Every threshold in it carries the
source it came from, because the single most useful thing a harvest decision can
say is not "ready" but "ready by whose standard, and measured how". A number
without a citation is indistinguishable from a number someone made up, and the
whole point of this stage is that its decisions can be audited.

Three things are kept deliberately separate, and the separation is the design:

  GATES   criteria a camera can actually evaluate. Each returns pass, fail, or
          unassessable -- never a silent default.
  BLIND   criteria that genuinely govern the crop but that no camera can reach.
          These are reported on every plant. They are not failures of this
          system; they are the boundary of it, and hiding them would make the
          confident half look more complete than it is.
  NEEDS   preconditions. A gate whose precondition is unmet returns unassessable
          and names what was missing, rather than quietly evaluating on bad
          input.

The uncomfortable finding that shaped this file: **for cabbage, the governing
standard is tactile.** USDA defines maturity by compactness under hand pressure
-- "a compact head can be only slightly compressed with moderate hand pressure.
A very loose head is immature, and a very firm or hard head is mature" -- and
issues no size requirement at all for fresh-market cabbage, leaving size to each
contract. Of the three crops here, broccoli is the best fit for a camera (all
three legs of the UC Davis maturity index -- bead closure, head diameter,
compactness -- are optical) and cabbage is the worst. Cabbage is also the only
crop in this repo with a reconstruction.

So the cabbage gates below are proxies, and they are labelled as proxies. Head
firmness appears in BLIND for every single cabbage verdict. That is the honest
report, and it is more useful than a confident one.

A second finding sets which gates can run at all. Measured on the 190-plant
fused field, median plant footprint is 0.166 against a median nearest-neighbour
spacing of 0.086 -- the boxes are 1.94x wider than the gap to the next plant. A
plant cannot be twice as wide as the distance to its neighbour, so the extents
are taking in neighbouring foliage. Absolute size is therefore blocked twice:
once because SCALE is unset and the reconstruction is unitless, and once because
the extents would be wrong even in metres. Absolute gates carry both
preconditions and stay dormant until both clear.

A third finding cost this file most of its convenient gates. Ratios tolerate a
scale error that sizes do not, so footprint roundness, height-to-footprint and a
purpose-built crown-rise statistic were all written as decisive shape tests.
Measured, none of them converges as sighting support grows -- roundness holds an
IQR of 0.22 to 0.33 whether a plant was seen in four keyframes or forty, and
height-to-footprint is unimodal and flat across 0.0 to 1.0 even among plants a
ground camera saw. There is no separation between a wrapped head and an open
rosette to put a threshold on. Crown rise is worse: it correlates with nothing,
and it reads *higher* on nadir-only plants than on side-observed ones, which is
backwards for a dome and is the signature of monocular depth relief inside a
blob. All three are demoted to support, and crown rise is marked uninformative
and excluded from the evidence count entirely.

What that leaves decisive for cabbage is head presence and the two
over-maturity rule-outs, all three of them visual cues rather than
measurements. That is a thin basis for a confident verdict, and the log is
built to say so plainly rather than to dress up the proxies that remain.

Thresholds that are cultivar- or market-dependent are marked as such and live in
TARGETS, which is the thing a user is expected to change. Hardcoding them would
be asserting a universal where the sources plainly disagree -- broccoli harvest
diameter is 3-6 in per UMass and Clemson, 4-6 in per UGA, and 6-12 in per Utah
State, and no amount of averaging makes that one number.

Sources are cited inline. Those marked [VERIFY] came from search-index excerpts
of USDA and UC Davis documents whose domains blocked direct fetching; they
should be read from the primary PDF before anyone treats them as authoritative.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- gate outcomes ---------------------------------------------------------
PASS = "pass"
FAIL = "fail"
UNASSESSABLE = "unassessable"

# --- what a gate is measured from ------------------------------------------
# Kept as a label on each gate so the log can say where a number came from. A
# reader who distrusts the point cloud can discount every "3d" line at once.
GEOM = "3d"          # from plants.json geometry
COLOUR = "colour"    # from the point cloud or the keyframe crops
CUE = "vlm"          # a visual cue a model was asked to look for


@dataclass(frozen=True)
class Gate:
    """One criterion a camera can evaluate.

    `kind` says how `threshold` is compared against `feature`:
      min   feature >= threshold
      max   feature <= threshold
      band  threshold[0] <= feature <= threshold[1]
      true  feature is truthy        (a cue that must be present)
      false feature is falsy         (a cue that must be absent)
    """
    key: str
    crop: str
    asks: str                       # the question, in words, for the log
    feature: str                    # key into the measured feature dict
    kind: str
    threshold: object
    source: str
    citation: str
    decisive: bool = True           # can this gate alone settle the verdict
    # Measured and kept, but excluded from both the verdict and the evidence
    # count. A feature that was tested and found not to carry signal is worth
    # printing -- a reader should see that it was looked at and discounted --
    # but letting it vote, or letting it inflate the evidence coverage, would
    # be counting noise as knowledge.
    informative: bool = True
    needs: tuple = ()               # precondition flags that must be true
    unit: str = ""
    # A failing gate does not always mean "not yet". Splitting and bolting mean
    # the opposite -- the plant is past it. The log needs to tell a grower to
    # cut now from to stop waiting, so each gate says which way its failure points.
    fail_means: str = "immature"    # "immature" | "over_mature"
    cultivar_dependent: bool = False
    note: str = ""


@dataclass(frozen=True)
class Blind:
    """A criterion that governs the crop and that this sensor cannot reach."""
    key: str
    crop: str
    asks: str
    why: str
    citation: str


# ===========================================================================
# PRECONDITION FLAGS
# ===========================================================================
# Named here so a gate's `needs` reads as prose and so the log can explain a
# blocked gate without a lookup table in the reader's head.
PRECONDITIONS = {
    "scale_known":
        "SCALE in lift_boxes.py is still 1.0, so every distance is in "
        "reconstruction units. One real measurement -- the nadir camera's "
        "height above the soil is the easiest -- unblocks this.",
    "extents_trustworthy":
        "Plant footprints are wider than the gap to the next plant, so the "
        "boxes are taking in neighbouring foliage. A size read off them would "
        "be confidently wrong rather than merely unitless.",
    "side_observed":
        "No ground-level camera saw this plant. An overhead view systematically "
        "under-measures height -- median height/footprint is 0.385 for "
        "nadir-only plants against 0.556 for side-observed ones on this field -- "
        "so a height criterion cannot be evaluated from nadir alone.",
    "colour_reliable":
        "Too few vegetation pixels survived the excess-green mask, or those "
        "that did are so close to grey that their hue is arbitrary.",
    "hue_separable":
        "This plant's vegetation is too desaturated to tell one hue band from "
        "another. Field-median saturation is 0.169 on these 640x480 MJPEG "
        "clips and only about one plant in ten exceeds 0.25, so a hue-band "
        "pixel fraction here would be measuring compression and lighting "
        "rather than the plant. More pixels on the plant is the fix, not a "
        "looser threshold.",
    "cue_seen":
        "No model reported on this plant, or it reported the plant as too "
        "occluded to judge.",
}


# ===========================================================================
# TARGETS -- the knobs. Cultivar and market, not physics.
# ===========================================================================
TARGETS = {
    "cabbage": {
        # USDA issues NO size requirement for fresh-market cabbage; size is set
        # per contract (SDSU Extension states this explicitly). So there is no
        # federal number to anchor to and this must be a parameter.
        #   Iowa State  : harvest when firm and "the size of a softball" (~9-10 cm)
        #   Illinois    : early cultivars 1-3 lb, late cultivars 4-8 lb
        #   UMass (NE)  : fresh market wants 3-4 lb heads
        #   NC State    : fresh market averages 2-2.5 lb
        #   UNECE FFV-09: 350 g early / 500 g other minimum marketing weight
        #   UAV study   : measured field diameters 20.0-24.3 cm, mean 22.2
        "head_diameter_min_cm": 10.0,
        "head_diameter_max_cm": 25.0,
        # Green, red and pale yellow-green are all "typical of the cultivar".
        # This band is for a green type; a red cultivar needs a different one,
        # which is exactly why it is here and not in the gate.
        "hue_band_deg": (75.0, 150.0),
        "type_firmness": "firm",   # USDA branches: pointed and southern Domestic
                                   # types need only be "fairly firm"; Northern
                                   # Domestic and Danish/Hollander must be "firm".
    },
    "pepper": {
        # This single setting inverts the sign of the colour feature, which is
        # why it is the first thing to set and the easiest thing to get wrong.
        #   green_pack  : any colour break is a DEFECT (UGA lists "breakers" as
        #                 undesirable in the green market)
        #   colour_50   : UC Davis minimum 50% coloration [VERIFY]
        #   colour_90   : Alberta commercial practice, harvest at 85-90% colour
        "target_mode": "colour_90",
        "colour_fraction_min": 0.875,     # midpoint of Alberta's 85-90%
        "diameter_min_cm": 6.35,          # USDA U.S. No. 1: 2.5 in [VERIFY]
        "length_min_cm": 6.35,            # USDA U.S. No. 1: 2.5 in [VERIFY]
        "preferred_lobes": 4,             # UGA: 3 lobes instead of 4 is a defect
        "shrivel_damage_frac": 0.05,      # USDA ladder: damage >5% of surface,
        "shrivel_serious_frac": 0.15,     # serious damage >15% [VERIFY]
    },
    "broccoli": {
        # Irreconcilable across sources, hence a parameter:
        #   UMass, Clemson : 3-6 in
        #   UGA            : 4-6 in, most harvests start at 5 in
        #   Utah State     : 6-12 in
        # Market channel shifts it again (crown-cut ~5x5 in vs bunched vs floret).
        "head_diameter_min_cm": 10.0,
        "head_diameter_max_cm": 15.0,
        # From the published yellowness rubric (Sensors/PMC7174615):
        #   Level 0 none | 1 <1% | 2 <5% | 3 5-10% | 4 >10% (no commercial value)
        # UC Davis is harsher still: any yellow bead ends storage life [VERIFY].
        "yellow_bead_frac_max": 0.01,
        # Breeder bead scale 1-5 (5 = very large). Ideal 3.0-4.0, max desirable
        # 3.7-3.8. Cultivars are bred to different points on it, so "too large"
        # is cultivar-relative.
        "bead_scale_target": (3.0, 4.0),
        "bud_colour": "green",   # purple-budded cultivars exist; see the gate note
    },
}


# ===========================================================================
# CABBAGE
# ===========================================================================
# The runnable crop. Every gate here is a proxy for a tactile standard, and the
# citations say so rather than implying the camera measures the real thing.

CABBAGE_GATES = [
    # --- is there a head at all --------------------------------------------
    # The only decisive readiness criterion that survives on this footage, and
    # the one that needs no measurement this reconstruction cannot supply. A
    # cabbage with no formed head is not harvestable at any size or colour, so
    # this gate is horticulturally unimpeachable in a way the proxies below are
    # not. It is also the gate the project has already run once: the v2 prompt
    # answered head_visible false on 72 of 72 frames.
    Gate("head_present", "cabbage",
         "Is there actually a formed head, distinct in texture from the leaves?",
         "cue_head_visible", "true", None, CUE,
         "USDA grades a head; a plant that has not formed one has nothing to "
         "grade. The project's v2 prompt already encodes the strict version of "
         "this test -- \"a head is only present if you can see a distinct, dense "
         "structure that is clearly different in texture from the surrounding "
         "leaves. Overlapping leaves alone are NOT a head.\"",
         needs=("cue_seen",)),

    # --- shape: support only, and the reason is measured --------------------
    # These three were written as decisive and demoted on evidence. Across the
    # 190-plant fused field, none of them converges as sighting support grows,
    # which is what a real measurement of a real shape would do:
    #   roundness   obs 3-5 / 6-10 / 11-25 / 26+  medians 0.69 0.79 0.77 0.72
    #   h/footprint                               medians 0.47 0.45 0.37 0.41
    # and height/footprint is flat rather than bimodal across 0.0-1.0, so there
    # is no separation between a wrapped head and an open rosette to threshold.
    # The geometry locates plants well; it does not measure their shape. Saying
    # so costs the system its most convenient gates and is still the right call.
    Gate("head_roundness", "cabbage",
         "Is the plant's footprint round enough to be a closed head?",
         "footprint_roundness", "min", 0.70, GEOM,
         "USDA bases cabbage maturity on head compactness; a very loose head is "
         "immature. Geometric proxy only -- the standard is hand pressure. "
         "Support rather than decisive: measured on this field the statistic "
         "does not tighten with more sightings (IQR 0.33 at 3-5 keyframes "
         "against 0.22 at 11-25 and 0.32 above 26), so it is not converging on "
         "a property of the plant.",
         decisive=False, unit="min/max axis ratio"),

    Gate("height_to_footprint", "cabbage",
         "Is the head's height-to-width ratio in the range a formed head takes?",
         "height_to_footprint", "band", (0.35, 1.20), GEOM,
         "A formed cabbage head is roughly hemispherical to slightly flattened. "
         "Fenced behind a ground-level sighting because nadir depth "
         "under-measures height -- median 0.385 nadir-only against 0.556 "
         "side-observed. Support rather than decisive: the distribution is "
         "unimodal and flat across 0.0-1.0 even among side-observed plants, so "
         "no threshold on it separates a head from a rosette.",
         decisive=False, needs=("side_observed",), unit="ratio"),

    Gate("crown_rise", "cabbage",
         "Does the centre stand above the outer leaves, as a wrapped head does?",
         "crown_rise", "min", 1.15, GEOM,
         "Written to operationalise the discriminator the v2 prompt relies on in "
         "words -- cabbage leaves curve inward and hide the centre. Measured, it "
         "does not work on this footage: it correlates with nothing (|r| <= 0.20 "
         "against size, roundness and sighting count), shows no trend as "
         "sightings grow, and runs *higher* on nadir-only plants (1.121) than on "
         "side-observed ones (0.987). A real dome would behave the opposite way, "
         "since overhead views under-measure height. What it is reading is "
         "monocular depth relief in the middle of a blob, not a wrapped head. "
         "Reported for transparency, excluded from the verdict and from the "
         "evidence count.",
         decisive=False, informative=False, unit="inner/outer height ratio"),

    # --- colour: a defect check for this crop, not a ripeness clock ----------
    # Two separate reasons neither of these is decisive, and the distinction
    # matters because only one of them is a property of this footage.
    #
    # Horticultural: for cabbage, colour is not a maturity signal at all. Head
    # colour is "typical of the cultivar" -- green, red, or pale yellow-green --
    # and USDA scores yellowing as a quality defect rather than a maturity
    # indicator. This is unlike pepper, where colour fraction is the decision.
    # So no colour gate should settle cabbage readiness even on perfect imagery.
    #
    # Measured: these clips are too desaturated to read colour defects anyway.
    # Field-median saturation of a plant's vegetation pixels is 0.169 and only
    # 11% of plants exceed 0.25, so a hue-band pixel fraction is mostly
    # measuring hue noise. Hence the hue_separable precondition, which this
    # footage fails on roughly nine plants in ten -- and the log says so rather
    # than reporting a number it cannot stand behind.
    Gate("hue_in_cultivar_band", "cabbage",
         "Is the foliage the colour this cultivar should be?",
         "hue_deg", "band", TARGETS["cabbage"]["hue_band_deg"], COLOUR,
         "Cabbage head colour is a cultivar-identity check, not a ripeness "
         "clock -- unlike pepper, hue does not advance with maturity. Out of "
         "band means the wrong plant or a stressed one, not an unready one. "
         "Band is for a green type and is a TARGETS setting.",
         decisive=False, needs=("colour_reliable",),
         cultivar_dependent=True, unit="degrees"),

    Gate("not_yellowing", "cabbage",
         "Is the plant free of the yellowing USDA scores as a defect?",
         "yellow_fraction", "max", 0.10, COLOUR,
         "USDA scores discoloration and yellowing as a defect -- quality, not "
         "maturity. Counted only over pixels saturated enough for their hue to "
         "mean something, so this is a stricter measure than it looks.",
         decisive=False, needs=("colour_reliable", "hue_separable"),
         fail_means="over_mature", unit="fraction of vegetation"),

    Gate("colour_uniform", "cabbage",
         "Is the colour even, rather than blotchy?",
         "hue_iqr_deg", "max", 45.0, COLOUR,
         "Blotchy colour is a defect category rather than a maturity signal.",
         decisive=False, needs=("colour_reliable", "hue_separable"),
         unit="degrees IQR"),

    # --- field context -----------------------------------------------------
    Gate("size_vs_field", "cabbage",
         "Is this plant large relative to the rest of this field?",
         "footprint_percentile", "min", 0.35, GEOM,
         "The bed was planted at one time, so spread in size is largely spread "
         "in maturity -- which would make this a good gate on clean extents. It "
         "is excluded because the extents are not clean: footprints are 1.94x "
         "the gap to the next plant, so a box that swallowed a neighbour ranks "
         "large for exactly the wrong reason, and the ranking inherits that "
         "error wholesale. Reported for transparency only.",
         decisive=False, informative=False, unit="percentile within field"),

    # --- cues no geometry can reach ----------------------------------------
    Gate("no_split", "cabbage",
         "Is the head free of the crack that marks a burst head?",
         "cue_split_visible", "false", None, CUE,
         "USDA scores damage caused by bursting, and badly burst heads as "
         "seriously damaged. Splitting follows maturity when rain or irrigation "
         "arrives after a dry spell. The realised split is externally visible, "
         "which is why this is a gate; split *risk* is genotypic and is not.",
         fail_means="over_mature", needs=("cue_seen",)),

    Gate("no_seedstalk", "cabbage",
         "Is the plant free of an elongating seedstalk?",
         "cue_seedstalk_visible", "false", None, CUE,
         "U.S. No. 1 requires heads free from seedstems. Bolting follows roughly "
         "ten days below 50 F in the rosette stage and gives small unmarketable "
         "heads or a flower stalk. An elongated external stalk is visible; a "
         "short internal seedstem is not, and sits in BLIND.",
         fail_means="over_mature", needs=("cue_seen",)),

    Gate("no_yellowing_seen", "cabbage",
         "Does the plant look free of yellowing to an independent observer?",
         "cue_yellowing_visible", "false", None, CUE,
         "Carries the yellowing check that the colour route cannot: at a "
         "field-median saturation of 0.169 only one plant in ten is saturated "
         "enough for a hue band to be measured, so `not_yellowing` is "
         "unassessable on most of the field. A model looking at the pixels is "
         "not a measurement and does not get to be decisive, but it is better "
         "than reporting nothing on a defect USDA actually scores.",
         decisive=False, needs=("cue_seen",), fail_means="over_mature"),

    Gate("outer_leaves_curling", "cabbage",
         "Are the outer leaves peeling back, as they do at maturity?",
         "cue_outer_leaves_curling", "true", None, CUE,
         "A reported maturity cue, but its provenance is garden literature "
         "rather than extension or USDA, and the outermost head leaf is easy to "
         "confuse with a free wrapper leaf. Kept as support only -- it is not "
         "allowed to settle a verdict on evidence that thin.",
         decisive=False, needs=("cue_seen",)),

    # --- absolute size: dormant until both preconditions clear --------------
    Gate("head_diameter_min", "cabbage",
         "Is the head at least the contracted minimum diameter?",
         "head_diameter_cm", "min", TARGETS["cabbage"]["head_diameter_min_cm"],
         GEOM,
         "No USDA fresh-market size standard exists for cabbage -- size is set "
         "per contract -- so this is a TARGETS value, not a standard. Default is "
         "Iowa State's softball floor. Illinois splits early cultivars at 1-3 lb "
         "from late at 4-8 lb; UMass wants 3-4 lb for New England fresh market.",
         needs=("scale_known", "extents_trustworthy"),
         cultivar_dependent=True, unit="cm"),

    Gate("head_diameter_max", "cabbage",
         "Has the head grown past the point where it splits and downgrades?",
         "head_diameter_cm", "max", TARGETS["cabbage"]["head_diameter_max_cm"],
         GEOM,
         "Set just above the 20.0-24.3 cm range a UAV study measured in the "
         "field. A head past its contracted size gains no value and starts "
         "risking the burst USDA scores as damage.",
         needs=("scale_known", "extents_trustworthy"),
         fail_means="over_mature", cultivar_dependent=True, unit="cm"),
]

CABBAGE_BLIND = [
    Blind("head_firmness", "cabbage",
          "Is the head firm and solid under moderate hand pressure?",
          "Requires compression. There is no optical equivalent of hand pressure, "
          "and no proxy in this file is a substitute for it.",
          "USDA, the governing maturity definition: \"Maturity is based on head "
          "compactness. A compact head can be only slightly compressed with "
          "moderate hand pressure. A very loose head is immature, and a very "
          "firm or hard head is mature.\" This is the criterion that decides "
          "cabbage maturity, and this system does not measure it."),

    Blind("head_weight", "cabbage",
          "Does the head weigh what the contract calls for?",
          "Requires mass. Estimable only through a diameter-to-weight "
          "regression, and the published one needed NDVI, NDRE, CIg, temperature "
          "and rainfall alongside diameter to reach R-squared 0.89 -- diameter "
          "alone was not sufficient.",
          "Most contracts are written in pounds (UGA: \"U.S. No. 1, two to four "
          "pounds\"); UAV yield study, CatBoost, MSE 0.025 kg/cabbage."),

    Blind("lower_head_gaps", "cabbage",
          "Are there open spaces between the leaves in the lower head?",
          "Interior. The lower head is occluded by the wrapper leaves from every "
          "angle this rig has.",
          "USDA \"reasonably firm\" (U.S. Commercial) permits \"considerable open "
          "spaces between the leaves in the lower portion of the head\"."),

    Blind("tipburn", "cabbage",
          "Is there tipburn on the inner leaf margins?",
          "Interior. Necrosis of inner leaf margins is invisible until the head "
          "is cut.",
          "UMass brassica physiological disorders; calcium shortage."),

    Blind("hollow_stem", "cabbage",
          "Is the stem hollow?",
          "Interior, revealed only at the cut face.",
          "USDA scores hollow stems among cabbage quality factors."),

    Blind("puffiness", "cabbage",
          "Is the head puffy rather than dense?",
          "A density defect with no reliable external signature.",
          "USDA scores \"seriously puffy\" heads."),

    Blind("split_risk", "cabbage",
          "Is this head likely to split before it is cut?",
          "Genotypic. Susceptibility traces to thinner epidermal cell walls, "
          "larger cells and loose cellulose microfibrils, and the anatomy paper "
          "found no external head trait that predicts it. Only a split that has "
          "already happened is observable, and that is the no_split gate.",
          "Anatomic Characteristics Associated with Head Splitting in Cabbage, "
          "PMC4633201."),
]


# ===========================================================================
# PEPPER -- written, not runnable
# ===========================================================================
# No reconstruction exists for pepper in this repo: original_footage/pepper/
# holds three clips, and nothing downstream of them has ever been run. These
# gates are here because the research behind them is the durable half of this
# work, and because the colour criterion below is the one place in all three
# crops where a camera measures the commercially decisive thing directly.

PEPPER_GATES = [
    Gate("colour_changed_fraction", "pepper",
         "Has enough of the fruit surface turned its final colour?",
         "colour_changed_fraction", "min",
         TARGETS["pepper"]["colour_fraction_min"], COLOUR,
         "UC Davis sets a 50% minimum for coloured peppers [VERIFY]; Alberta "
         "commercial practice harvests at 85-90% colour. Peppers are "
         "non-climacteric (ethylene 0.1-0.2 ul/kg/hr) and barely respond to "
         "ethylene, so the colour seen in the field is close to the colour the "
         "buyer gets -- this is a measurement, not a prediction. Under "
         "green_pack the sign inverts and any colour break is a defect.",
         cultivar_dependent=True, unit="fraction of surface",
         note="Ripening is non-uniform across the fruit surface, so a single "
              "viewpoint biases this badly. Harel et al. found one view detects "
              "40-60% of peppers and two views raise that to 85%, with accuracy "
              "up 25 points for red and 15 for yellow."),

    Gate("diameter_min", "pepper",
         "Is the fruit at least the minimum grade diameter?",
         "diameter_cm", "min", TARGETS["pepper"]["diameter_min_cm"], GEOM,
         "USDA U.S. No. 1 requires 2.5 in diameter, U.S. Fancy 3 in [VERIFY]. "
         "Alberta greenhouse grades run Extra Large 70-79 mm, Large 60-69, "
         "Medium 50-59. EU minima are type-dependent: 20 mm elongated, 40 mm "
         "square, 55 mm flat.",
         needs=("scale_known", "extents_trustworthy"),
         cultivar_dependent=True, unit="cm"),

    Gate("four_lobes", "pepper",
         "Does the fruit have the preferred four lobes?",
         "lobe_count", "min", TARGETS["pepper"]["preferred_lobes"], CUE,
         "UGA treats narrow blossom ends with three lobes instead of the "
         "preferred four as a defect. Meaningful only for blocky bell types.",
         decisive=False, cultivar_dependent=True, unit="lobes"),

    Gate("not_shrivelled", "pepper",
         "Is the fruit free of shrivelling?",
         "shrivel_fraction", "max", TARGETS["pepper"]["shrivel_damage_frac"],
         COLOUR,
         "USDA scores damage above 5% of surface shrivelled and serious damage "
         "above 15% [VERIFY]. An area fraction, so natively computable. Loss of "
         "gloss precedes visible wrinkling.",
         fail_means="over_mature", unit="fraction of surface"),

    Gate("no_sunscald", "pepper",
         "Is the fruit free of sunscald?",
         "cue_sunscald_visible", "false", None, CUE,
         "UGA: yellow to whitish skin on the sun-exposed side, from a small "
         "patch up to an entire side; scalded tissue invites secondary rot. "
         "Distinguishing rule worth encoding -- sunscald is on the sun-exposed "
         "side, blossom-end rot is always at the blossom end and can occur on "
         "shaded fruit.",
         needs=("cue_seen",)),

    Gate("no_blossom_end_rot", "pepper",
         "Is the blossom end sound?",
         "cue_blossom_end_rot", "false", None, CUE,
         "UGA: a lesion with very thin skin, or a hole into the fruit with dark "
         "dead tissue, at the blossom end. USDA scores damage above a 3/8 in "
         "circle and serious damage above 3/4 in [VERIFY].",
         needs=("cue_seen",)),

    Gate("glossy", "pepper",
         "Is the skin glossy rather than dull?",
         "gloss_fraction", "min", 0.02, COLOUR,
         "USDA firm means \"not soft, shrivelled, limp or pliable\". Gloss is a "
         "turgor proxy and the first visible step toward that failing -- a weak "
         "proxy, so support only.",
         decisive=False, unit="specular fraction"),
]

PEPPER_BLIND = [
    Blind("wall_thickness", "pepper",
          "Are the fruit walls thick?",
          "Interior, and not reliably inferable from diameter. This is the trait "
          "buyers actually pay for, and it is invisible.",
          "Purdue: \"peppers with thick, smooth walls command the highest market "
          "price\"; extension harvest advice is explicitly tactile -- \"gentle "
          "pressure reveals thickened walls\"."),

    Blind("firmness", "pepper",
          "Is the flesh crisp rather than flaccid?",
          "Requires touch. Gloss is a weak proxy and is scored separately as "
          "such.",
          "USDA firm: \"may yield to slight pressure\"; Purdue: flesh must be "
          "\"crisp, not flaccid\"."),

    Blind("shipping_robustness", "pepper",
          "Will the fruit withstand normal handling and shipping?",
          "A mechanical property. This is USDA's actual definition of mature for "
          "pepper, and like cabbage's firmness it is not optical.",
          "USDA defines mature as \"having reached the full stage of development "
          "that will withstand normal handling and shipping\" [VERIFY]."),

    Blind("sugar_content", "pepper",
          "Is the fruit sweet enough?",
          "Not optical. Colour fraction correlates with sugar and firmness, but "
          "a correlate is not a measurement and must not be reported as one.",
          "UC Davis bell pepper produce facts."),

    Blind("stip_and_internal_defects", "pepper",
          "Is there stip, blossom-end cracking between lobes, or stem-end "
          "Alternaria?",
          "Subsurface or occluded. UGA notes blossom-end cracking \"may go "
          "unnoticed until packing\" -- a known false-negative zone even for a "
          "human inspector with the fruit in hand.",
          "UGA C1306, common defects of bell peppers."),
]


# ===========================================================================
# BROCCOLI -- written, not runnable
# ===========================================================================
# The best camera fit of the three crops, and the one with no reconstruction.
# All three legs of the UC Davis maturity index are optical, and the yellowing
# standard is already published as surface-area percentages.

BROCCOLI_GATES = [
    Gate("beads_closed", "broccoli",
         "Are the flower buds still closed?",
         "cue_beads_closed", "true", None, CUE,
         "The primary gate. UC Davis: \"A broccoli head is an immature "
         "inflorescence, and all the individual florets (beads) should be "
         "closed.\" UMass phrases harvest as a visual limit -- cut \"before "
         "individual flower buds are distinguishable or yellow flowers can be "
         "seen\" -- which makes bead resolvability at a fixed working distance "
         "the measurement.",
         fail_means="over_mature", needs=("cue_seen",)),

    Gate("no_open_flowers", "broccoli",
         "Is the head free of open yellow flowers?",
         "cue_open_flowers", "false", None, CUE,
         "Terminal. USDA: \"an occasional overmature or open flower broccoli is "
         "materially affected by the presence of open flower buds.\"",
         fail_means="over_mature", needs=("cue_seen",)),

    Gate("yellow_bead_fraction", "broccoli",
         "Is the bead surface free of yellowing?",
         "yellow_bead_fraction", "max",
         TARGETS["broccoli"]["yellow_bead_frac_max"], COLOUR,
         "Published rubric (PMC7174615): Level 0 none, 1 under 1%, 2 under 5%, "
         "3 5-10%, 4 over 10% and of no commercial value. UC Davis is harsher -- "
         "a score of 2, meaning any yellow beads, ends storage life, and 3 or "
         "above is unmarketable [VERIFY]. Effectively zero tolerance.",
         fail_means="over_mature", unit="fraction of bead surface"),

    Gate("bud_hue_not_yellow", "broccoli",
         "Are the buds dark green to blue-green?",
         "hue_deg", "band", (90.0, 260.0), COLOUR,
         "UGA: the terminal head should be tight and blue-green. The band "
         "deliberately reaches into purple.",
         cultivar_dependent=True, unit="degrees",
         note="Purple is NOT over-maturity. Most cultivars' buds turn purple "
              "below about 50 F as a protective anthocyanin response, purple-"
              "budded cultivars exist, and a 43 bp deletion in F3'H keeps some "
              "lines green in the cold. Read hue as green or blue-green good, "
              "purple ambiguous (cold or cultivar), yellow reject. Brown bead -- "
              "buds aborting from disrupted calcium uptake -- is a separate "
              "class from yellowing, not a degree of it."),

    Gate("head_compact", "broccoli",
         "Is the head a compact dome rather than a loosening one?",
         "crown_rise", "min", 1.20, GEOM,
         "UC Davis names head compactness alongside bead closure and diameter. "
         "Loosening shows as flattening, gaps between floret clusters and an "
         "increasingly irregular boundary. UGA warns that large loose beads also "
         "collect water and lead to soft rots.",
         unit="inner/outer height ratio"),

    Gate("bead_uniformity", "broccoli",
         "Are the beads uniform in size?",
         "bead_size_uniformity", "min", 0.6, CUE,
         "Breeders score bead size and bead size uniformity on separate axes, "
         "and acceptable lots need both -- \"a bead size rating of 3.8 to 4.0 "
         "combined with a high bead size uniformity rating\". Non-uniformity "
         "reads as riced or unevenly developed.",
         decisive=False, cultivar_dependent=True, unit="uniformity index"),

    Gate("head_diameter_min", "broccoli",
         "Is the head at least the target diameter?",
         "head_diameter_cm", "min",
         TARGETS["broccoli"]["head_diameter_min_cm"], GEOM,
         "Sources do not agree and cannot be averaged: 3-6 in (UMass, Clemson), "
         "4-6 in with most harvests starting at 5 in (UGA), 6-12 in (Utah "
         "State). Market channel shifts it again. Literature precedent says the "
         "measurement itself is achievable -- Blok et al. report MAD 7.9 mm and "
         "RMSE 18.7 mm under occlusion.",
         needs=("scale_known", "extents_trustworthy"),
         cultivar_dependent=True, unit="cm"),
]

BROCCOLI_BLIND = [
    Blind("hollow_stem", "broccoli",
          "Is the stem hollow or pithy?",
          "Stem interior, revealed only at the cut face. UMass notes brown "
          "discoloration of heads may accompany it, which is the only external "
          "hint and a weak one.",
          "USDA scores hollow stem and pithiness for processing broccoli; UMass "
          "attributes it to boron deficiency or excess nitrogen with rapid "
          "growth."),

    Blind("head_density", "broccoli",
          "Is the head dense?",
          "Requires weighing. Externally only a compactness proxy, which is "
          "scored separately as such.",
          "UC Davis maturity index names compactness; density as mass is a "
          "different quantity."),

    Blind("internal_floret_rot", "broccoli",
          "Is there rot inside the head?",
          "Interior. Loose beads collect water and rot from within.",
          "UGA fresh market broccoli production, B1460."),
]


# ===========================================================================
# registry
# ===========================================================================
GATES = {"cabbage": CABBAGE_GATES, "pepper": PEPPER_GATES,
         "broccoli": BROCCOLI_GATES}
BLIND_SPOTS = {"cabbage": CABBAGE_BLIND, "pepper": PEPPER_BLIND,
               "broccoli": BROCCOLI_BLIND}

# Which crops this repo can actually run. Pepper and broccoli have footage and
# no reconstruction, so their gates above are specification rather than code
# that has ever executed. Saying so here keeps a future reader from assuming
# the tables were validated.
RUNNABLE = ("cabbage",)


def base_crop(crop: str) -> str:
    """'cabbage_360' -> 'cabbage'. Mirrors detect.py's tier-suffix handling."""
    name = crop.split("/")[-1]
    for known in GATES:
        if name == known or name.startswith(known + "_"):
            return known
    return name


# ===========================================================================
# evaluation
# ===========================================================================
@dataclass
class Result:
    """One gate's outcome on one plant, carrying enough to print a log line."""
    gate: Gate
    status: str
    value: object = None
    blocked_by: tuple = ()
    detail: str = ""

    @property
    def supports_ready(self) -> bool:
        return self.status == PASS

    @property
    def direction(self) -> str:
        if self.status == PASS:
            return "for"
        if self.status == FAIL:
            return "against"
        return "missing"

    def threshold_text(self) -> str:
        g = self.gate
        if g.kind == "min":
            return f">= {g.threshold:g}"
        if g.kind == "max":
            return f"<= {g.threshold:g}"
        if g.kind == "band":
            return f"in [{g.threshold[0]:g}, {g.threshold[1]:g}]"
        if g.kind == "true":
            return "must be present"
        if g.kind == "false":
            return "must be absent"
        return str(g.threshold)

    def value_text(self) -> str:
        v = self.value
        if v is None:
            return "--"
        if isinstance(v, bool):
            # A cue gate asks whether a feature is there, so report the feature
            # rather than the answer: "absent" against "must be absent" reads
            # as a pass, where "no" against "absent" reads as a double negative.
            if self.gate.kind in ("true", "false"):
                return "present" if v else "absent"
            return "yes" if v else "no"
        if isinstance(v, (int, float)):
            return f"{v:.3g}"
        return str(v)


def _compare(kind: str, value, threshold) -> bool:
    if kind == "min":
        return value >= threshold
    if kind == "max":
        return value <= threshold
    if kind == "band":
        return threshold[0] <= value <= threshold[1]
    if kind == "true":
        return bool(value)
    if kind == "false":
        return not bool(value)
    raise ValueError(f"unknown gate kind {kind!r}")


def evaluate(gate: Gate, features: dict, flags: dict) -> Result:
    """Run one gate. Never guesses: an unmet precondition or an unmeasured
    feature returns unassessable and names what was missing."""
    unmet = tuple(n for n in gate.needs if not flags.get(n))
    if unmet:
        return Result(gate, UNASSESSABLE, blocked_by=unmet)

    if gate.feature not in features or features[gate.feature] is None:
        return Result(gate, UNASSESSABLE, blocked_by=("not_measured",),
                      detail=f"{gate.feature} was not measured for this plant")

    value = features[gate.feature]
    status = PASS if _compare(gate.kind, value, gate.threshold) else FAIL
    return Result(gate, status, value=value)


def evaluate_all(crop: str, features: dict, flags: dict) -> list[Result]:
    return [evaluate(g, features, flags) for g in GATES[base_crop(crop)]]


# ===========================================================================
# rendering -- the same tables, for a reader rather than a comparator
# ===========================================================================
def render_criteria_md() -> str:
    """Emit the criteria tables as markdown, so the citations are readable
    without opening this file. One source of truth, two renderings."""
    out = ["# Harvest criteria",
           "",
           "Generated from `scripts/harvest_rules.py`. Every threshold carries "
           "its source. Figures marked `[VERIFY]` came from search-index "
           "excerpts of USDA and UC Davis documents whose domains blocked "
           "direct fetching, and should be read from the primary PDF before "
           "being treated as authoritative.",
           "",
           f"Crops with a reconstruction in this repo, and therefore runnable: "
           f"**{', '.join(RUNNABLE)}**. The others are specification -- the "
           "research is the durable half of the work, but their gates have "
           "never executed.",
           ""]

    for crop in GATES:
        tag = "runnable" if crop in RUNNABLE else "specification only"
        out += [f"## {crop} ({tag})", ""]

        out += ["### Targets -- cultivar and market, not physics", "",
                "| setting | value |", "|---|---|"]
        for k, v in TARGETS[crop].items():
            out.append(f"| `{k}` | {v} |")
        out.append("")

        out += ["### Gates the camera can evaluate", ""]
        for g in GATES[crop]:
            flags = []
            if not g.decisive:
                flags.append("support only")
            if g.cultivar_dependent:
                flags.append("cultivar-dependent")
            if g.fail_means == "over_mature":
                flags.append("failure means over-mature")
            if g.needs:
                flags.append("needs " + ", ".join(f"`{n}`" for n in g.needs))
            head = f"**`{g.key}`** -- {g.asks}"
            if flags:
                head += f"  \n*{'; '.join(flags)}*"
            out += [head, "",
                    f"- measured from: {g.source} (`{g.feature}`"
                    + (f", {g.unit}" if g.unit else "") + ")",
                    f"- threshold: {Result(g, PASS).threshold_text()}",
                    f"- source: {g.citation}"]
            if g.note:
                out.append(f"- note: {g.note}")
            out.append("")

        out += ["### What this sensor cannot assess", "",
                "Reported on every plant of this crop. These are the boundary "
                "of the system, not failures within it.", ""]
        for b in BLIND_SPOTS[crop]:
            out += [f"**`{b.key}`** -- {b.asks}", "",
                    f"- why not: {b.why}",
                    f"- source: {b.citation}", ""]

    out += ["## Preconditions", "",
            "A gate whose precondition is unmet returns `unassessable` and "
            "names what was missing.", ""]
    for k, v in PRECONDITIONS.items():
        out += [f"**`{k}`** -- {v}", ""]

    return "\n".join(out)


if __name__ == "__main__":
    print(render_criteria_md())
