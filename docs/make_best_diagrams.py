"""Three research-based setups, seen from above. Triangles = cameras, circle = plant.

Every setup aims all cameras inward at the same plant (dome-style, Esser et al.
2023), tilts the side cameras ~45 deg down (Li et al. 2021), and covers every
side. They differ only in how many sides get a stereo pair (metric distance).
"""

import math
import pathlib

OUT = pathlib.Path(__file__).parent
W = H = 600
P = (300, 300)


def tri(x, y, heading, s=34):
    a = math.radians(heading)
    pts = [f"{x + (dx * math.cos(a) - dy * math.sin(a)) * s:.1f},"
           f"{y + (dx * math.sin(a) + dy * math.cos(a)) * s:.1f}"
           for dx, dy in ((0.0, -1.30), (0.62, 0.45), (-0.62, 0.45))]
    return f'<polygon points="{" ".join(pts)}" fill="#000"/>'


def text(*_args, **_kwargs):
    """Shapes only: no labels are drawn."""
    return ""


# side -> (centre x, centre y, heading pointing at the plant, label x, label y)
SIDES = {
    "front": (300, 470, 0, 300, 535),
    "back": (300, 130, 180, 300, 78),
    "left": (120, 300, 90, 120, 362),
    "right": (480, 300, 270, 480, 362),
}


def camera(side, pair):
    x, y, h, lx, ly = SIDES[side]
    name = side + (" pair" if pair else "")
    if not pair:
        return [tri(x, y, h), text(lx, ly, name)]
    if side in ("front", "back"):
        return [tri(x - 28, y, h), tri(x + 28, y, h), text(lx, ly, name)]
    return [tri(x, y - 28, h), tri(x, y + 28, h), text(lx, ly + 18, name)]


def svg(title, pairs):
    parts = [f'<circle cx="{P[0]}" cy="{P[1]}" r="45" fill="#6aa84f"/>',
             tri(P[0], P[1] + 4, 180, s=16),
             text(300, 32, title, 22),
             text(300, 562, "small triangle on the plant = top-down camera. Every other camera tilted ~45° down.", 13),
             text(300, 585, "robot drives up the page ↑", 14)]
    for side in SIDES:
        parts += camera(side, side in pairs)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>'
            + "".join(parts) + "</svg>")


SETUPS = [
    ("best_setup_1", "Setup 1 — 5 cameras, one per side", set()),
    ("best_setup_2", "Setup 2 — 7 cameras, front and back stereo", {"front", "back"}),
    ("best_setup_3", "Setup 3 — 9 cameras, stereo on every side", {"front", "back", "left", "right"}),
]

for name, title, pairs in SETUPS:
    (OUT / f"{name}.svg").write_text(svg(title, pairs))
print("ok")
