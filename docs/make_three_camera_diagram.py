"""Three cameras, 120 deg apart around the plant, all tilted ~45 deg down and
aimed at it. Seen from above, robot driving up the page. Shapes only."""

import math
import pathlib

OUT = pathlib.Path(__file__).parent
W = H = 600
P = (300, 300)
R = 190


def tri(x, y, heading, s=34):
    a = math.radians(heading)
    pts = [f"{x + (dx * math.cos(a) - dy * math.sin(a)) * s:.1f},"
           f"{y + (dx * math.sin(a) + dy * math.cos(a)) * s:.1f}"
           for dx, dy in ((0.0, -1.30), (0.62, 0.45), (-0.62, 0.45))]
    return f'<polygon points="{" ".join(pts)}" fill="#000"/>'


parts = [f'<circle cx="{P[0]}" cy="{P[1]}" r="45" fill="#6aa84f"/>']
for bearing in (180, 300, 60):          # front, back-left, back-right (0 = up the page)
    b = math.radians(bearing)
    x, y = P[0] + R * math.sin(b), P[1] - R * math.cos(b)
    parts.append(tri(x, y, (bearing + 180) % 360))

(OUT / "three_camera_setup.svg").write_text(
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
    f'<rect width="{W}" height="{H}" fill="#fff"/>' + "".join(parts) + "</svg>")
print("ok")
