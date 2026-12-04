"""Plain 2D diagrams of Options A, B and C, seen from above.

Triangles are cameras (apex = the way the camera points), the circle is the
plant. Each camera sits on the side of the plant it sees. The robot drives up
the page, so the bottom of the plant is its front.
"""

import math
import pathlib

OUT = pathlib.Path(__file__).parent
W = H = 600
P = (300, 300)


def tri(x, y, heading, s=34):
    pts = []
    a = math.radians(heading)
    for dx, dy in ((0.0, -1.30), (0.62, 0.45), (-0.62, 0.45)):
        pts.append(f"{x + (dx * math.cos(a) - dy * math.sin(a)) * s:.1f},"
                   f"{y + (dx * math.sin(a) + dy * math.cos(a)) * s:.1f}")
    return f'<polygon points="{" ".join(pts)}" fill="#000"/>'


def at_plant(x, y):
    return math.degrees(math.atan2(P[0] - x, -(P[1] - y)))


def text(x, y, s, size=18, anchor="middle"):
    return (f'<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" '
            f'font-size="{size}" text-anchor="{anchor}">{s}</text>')


def svg(title, parts):
    body = [f'<circle cx="{P[0]}" cy="{P[1]}" r="45" fill="#6aa84f"/>',
            tri(P[0], P[1] + 4, 180, s=16),          # top-down, looking down on the plant
            text(P[0], P[1] + 68, "FRONT", 15),
            text(P[0], P[1] - 56, "BACK", 15),
            text(P[0] - 56, P[1] + 5, "LEFT", 15, "end"),
            text(P[0] + 56, P[1] + 5, "RIGHT", 15, "start"),
            text(300, 32, title, 22),
            text(300, 560, "small triangle on the plant = top-down camera, directly above, looking down", 13),
            text(300, 585, "robot drives up the page ↑", 15)] + parts
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#fff"/>'
            + "".join(body) + "</svg>")


def side_cams():
    return [tri(110, 300, 90), text(110, 350, "cam1"),
            tri(490, 300, 270), text(490, 350, "cam2")]


def front_pair():
    return [tri(272, 480, 0), tri(328, 480, 0), text(300, 540, "front pair")]


def rear_pair():
    return [tri(272, 120, 180), tri(328, 120, 180), text(300, 75, "rear pair")]


a = svg("Option A", [tri(150, 450, at_plant(150, 450)), text(150, 510, "cam1"),
                     tri(450, 150, at_plant(450, 150)), text(450, 100, "cam2")])
b = svg("Option B", side_cams() + front_pair())
c = svg("Option C", side_cams() + front_pair() + rear_pair())

for name, s in [("simple_option_a", a), ("simple_option_b", b), ("simple_option_c", c)]:
    (OUT / f"{name}.svg").write_text(s)
print("ok")
