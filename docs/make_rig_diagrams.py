"""Rig diagrams in the reference visual language (accurate diagram.png).

A camera is a solid black triangle whose apex points the way it looks. A
plant is a green circle. Labels are small and plain.

Every figure has two panels, because one view cannot show coverage:

  left  -- from above, robot travelling up the page. Each camera is drawn on
           the side of the plant it sees, apex at the plant. This is where the
           front (faces the oncoming robot) and back faces show up.
  right -- from the side, robot travelling to the right. This shows height
           and pitch: the top-down camera, and anything angled down.

Directions are measured, not assumed: cam1 and cam2 look at 92 deg to the
direction of travel (median, IQR 81-107 deg), from the camera-centre motion in
work/cabbage_360/cam*/frames.npz. Nothing on the current rig looks along
travel.

tri() heading: 0 = up the page, degrees clockwise.
"""

import math
import pathlib

OUT = pathlib.Path(__file__).parent
W, H = 1200, 600

# left panel (from above)
PA = (290, 290)
# right panel (from the side)
GROUND = 420
PS = (910, GROUND - 48)


def tri(x, y, heading, s=46):
    """Solid black triangle centred at (x, y), apex along `heading`."""
    pts = []
    for dx, dy in ((0.0, -1.30), (0.62, 0.45), (-0.62, 0.45)):
        a = math.radians(heading)
        rx = dx * math.cos(a) - dy * math.sin(a)
        ry = dx * math.sin(a) + dy * math.cos(a)
        pts.append(f"{x + rx * s:.1f},{y + ry * s:.1f}")
    return f'<polygon points="{" ".join(pts)}" fill="#000"/>'


def aim(x, y, tx, ty):
    """Heading that points a camera at (x, y) toward the target."""
    return math.degrees(math.atan2(tx - x, -(ty - y)))


def plant(x, y, r=48):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="#6aa84f"/>'


def label(x, y, s, anchor="middle", size=20, colour="#000"):
    return (
        f'<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" '
        f'font-size="{size}" fill="{colour}" text-anchor="{anchor}">{s}</text>'
    )


def arrow(x1, y1, x2, y2, text, tx, ty):
    a = math.atan2(y2 - y1, x2 - x1)
    h = [(x2, y2),
         (x2 - 16 * math.cos(a - 0.45), y2 - 16 * math.sin(a - 0.45)),
         (x2 - 16 * math.cos(a + 0.45), y2 - 16 * math.sin(a + 0.45))]
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#888" stroke-width="3"/>'
            f'<polygon points="{" ".join(f"{p:.1f},{q:.1f}" for p, q in h)}" fill="#888"/>'
            + label(tx, ty, text, size=17, colour="#666"))


def frame(above, side, sees):
    """Two panels plus the one-line coverage summary."""
    body = [
        f'<line x1="600" y1="40" x2="600" y2="500" stroke="#ccc" stroke-width="1.5"/>',
        label(290, 34, "from above", size=18, colour="#666"),
        label(910, 34, "from the side", size=18, colour="#666"),
        arrow(48, 360, 48, 220, "travel", 48, 390),
        f'<line x1="650" y1="{GROUND}" x2="1170" y2="{GROUND}" stroke="#000" stroke-width="2"/>',
        arrow(860, 470, 960, 470, "travel", 910, 498),
        plant(*PA), plant(*PS),
        label(600, 565, sees, size=21),
    ]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>'
            + "".join(body + above + side) + "</svg>")


# ------------------------------------------------------------- shared parts
def topdown_side():
    return [tri(PS[0], 130, 180), label(PS[0] + 40, 120, "top-down", "start")]


def cam1_cam2_above():
    """Current aim: sideways, one flank each."""
    return [tri(150, PA[1], 90), label(150, PA[1] + 62, "cam1"),
            tri(430, PA[1], 270), label(430, PA[1] + 62, "cam2")]


def pair_above(y, heading, text, ty):
    return [tri(PA[0] - 34, y, heading), tri(PA[0] + 34, y, heading),
            label(PA[0], ty, text)]


def pair_side(x, y, text, tx, anchor):
    return [tri(x, y, aim(x, y, *PS)), label(x, y - 58, text)]


FRONT_SIDE = (735, 200)   # ~45 deg above the plant, behind it in travel
REAR_SIDE = (1085, 200)   # ~45 deg above the plant, ahead of it in travel


# ------------------------------------------------------------------ figures
def fig_current():
    return frame(cam1_cam2_above(), topdown_side(),
                 "sees: top, left, right — nothing sees the front or back")


def fig_a():
    c1, c2 = (165, 415), (415, 165)
    above = [tri(*c1, aim(*c1, *PA)), label(c1[0] - 4, c1[1] + 60, "cam1"),
             tri(*c2, aim(*c2, *PA)), label(c2[0] + 4, c2[1] - 40, "cam2")]
    s1, s2 = (760, 240), (1060, 240)
    side = topdown_side() + [
        tri(*s1, aim(*s1, *PS)), label(s1[0] - 40, s1[1] - 30, "cam1", "end"),
        tri(*s2, aim(*s2, *PS)), label(s2[0] + 40, s2[1] - 30, "cam2", "start")]
    return frame(above, side,
                 "sees: top, front-left, back-right — still no metric depth")


def fig_b():
    above = cam1_cam2_above() + pair_above(450, 0, "front pair", 505)
    side = topdown_side() + pair_side(*FRONT_SIDE, "front pair", 700, "end")
    return frame(above, side,
                 "sees: top, left, right, front — metric depth on front and top")


def fig_c():
    above = (cam1_cam2_above() + pair_above(450, 0, "front pair", 505)
             + pair_above(130, 180, "rear pair", 80))
    side = (topdown_side() + pair_side(*FRONT_SIDE, "front pair", 700, "end")
            + pair_side(*REAR_SIDE, "rear pair", 1120, "start"))
    return frame(above, side,
                 "sees: every face — metric depth from two directions")


for name, fn in [("rig_current", fig_current), ("rig_option_a", fig_a),
                 ("rig_option_b", fig_b), ("rig_option_c", fig_c)]:
    (OUT / f"{name}.svg").write_text(fn())
print("ok")
