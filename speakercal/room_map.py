"""The room from above as an SVG drawing: seat, speakers, the walls that were found, and where on them the sound bounces."""
from __future__ import annotations

import html

SCREEN = {"ink": "#d6dde4", "ink2": "#9aa4ae", "line": "#3a4550", "Left": "#ffd400", "Right": "#00d8ff", "panel": "#6ee06e"}
PAGE = {"ink": "var(--ink)", "ink2": "var(--ink2)", "line": "var(--ink2)", "Left": "var(--s2)", "Right": "var(--s1)", "panel": "var(--good)"}
WALLS = ("left wall", "right wall", "wall behind the speakers", "wall behind the seat")


def draw(walls: dict, c: dict, width: int = 620, height: int = 430) -> str:
    """`walls` is what guided.run_walls puts into its outcome's data."""
    room = walls["room"]
    found = [v for v in walls["surfaces"] if v["name"] in WALLS]
    speakers = {"Left": (-room["left"] / 100.0, room["forward"] / 100.0), "Right": (room["right"] / 100.0, room["forward"] / 100.0)}
    # The room as far as it is known; a side without a wall is left open.
    at = {v["name"]: v["distance"] for v in found}
    x0, x1 = -at.get("left wall", speakers["Left"][0] * -1 + 0.6), at.get("right wall", speakers["Right"][0] + 0.6)
    y0, y1 = -at.get("wall behind the seat", 0.8), at.get("wall behind the speakers", speakers["Left"][1] + 0.6)
    points = [r["bounce"] for v in found for r in v["sides"].values()] + [[*p, 0] for p in speakers.values()]
    x0, x1 = min(x0, *(p[0] for p in points)), max(x1, *(p[0] for p in points))
    y0, y1 = min(y0, *(p[1] for p in points)), max(y1, *(p[1] for p in points))
    k = min((width - 150) / (x1 - x0), (height - 70) / (y1 - y0))
    ox, oy = (width - k * (x1 - x0)) / 2 - k * x0, (height + k * (y1 - y0)) / 2 + k * y0

    def xy(p):
        return ox + k * p[0], oy - k * p[1]

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="The room from above">']

    def line(a, b, colour, w=1.0, dash=""):
        (ax, ay), (bx, by) = xy(a), xy(b)
        out.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{colour}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")

    def text(p, words, dx=0.0, dy=0.0, anchor="middle"):
        x, y = xy(p)
        out.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" font-size="12" font-family="Segoe UI, sans-serif" style="fill:{c["ink2"]}" fill="{c["ink2"]}">{html.escape(words)}</text>')

    ends = {"left wall": ((x0, y0), (x0, y1)), "right wall": ((x1, y0), (x1, y1)), "wall behind the speakers": ((x0, y1), (x1, y1)),
            "wall behind the seat": ((x0, y0), (x1, y0))}
    for name, (a, b) in ends.items():
        v = next((v for v in found if v["name"] == name), None)
        if v is None:
            continue
        line(a, b, c["ink"], 3 if v["agreed"] else 1.5, "" if v["agreed"] else "6 5")
        words = f"{v['distance']:.2f} m" + ("" if v["agreed"] else " ?")
        if name in ("left wall", "right wall"):
            text((a[0], y0 + 0.12 * (y1 - y0)), words, -8 if name == "left wall" else 8, 0, "end" if name == "left wall" else "start")
        else:
            text((0.0, a[1]), words, 0, -8 if name == "wall behind the speakers" else 18)
    for v in found:
        for side, r in v["sides"].items():
            dash = "" if v["agreed"] else "4 4"
            line(speakers[side], r["bounce"], c[side], 1, dash)
            line(r["bounce"], (0, 0), c[side], 1, dash)
    for v in found:
        across = v["name"] in ("left wall", "right wall")
        for r in v["sides"].values():
            x, y = xy(r["bounce"])
            w, h = (6, 0.6 * k) if across else (0.6 * k, 6)  # a panel 60 cm wide
            out.append(f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" fill="{c["panel"]}"' + (' fill-opacity="0.45"' if not v["agreed"] else "") + "/>")
    for side, p in speakers.items():
        x, y = xy(p)
        out.append(f'<rect x="{x - 0.18 * k:.1f}" y="{y - 3:.1f}" width="{0.36 * k:.1f}" height="6" fill="{c[side]}"/>')
        text(p, side, 0, 20)
    x, y = xy((0, 0))
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="none" stroke="{c["ink"]}" stroke-width="2"/>')
    text((0, 0), "seat", 0, 22)
    out.append("</svg>")
    return "".join(out)


def where(v: dict, side: str, room: dict) -> str:
    """Where on a surface the middle of a panel would go, in words, for one speaker's reflection."""
    x, y, z = v["sides"][side]["bounce"]
    if v["name"] in ("left wall", "right wall"):
        place = f"{abs(y):.2f} m {'forward of' if y >= 0 else 'behind'} the seat"
    elif v["name"] in ("ceiling", "floor"):
        return f"{abs(y):.2f} m {'forward of' if y >= 0 else 'behind'} the seat, {abs(x):.2f} m {'right' if x >= 0 else 'left'} of its middle line"
    else:
        place = f"{abs(x):.2f} m {'right' if x >= 0 else 'left'} of the seat's middle line"
    tall = room["high"] - room["low"] > 50.0
    return place + (", centred at ear height" if tall else f", {room['ear'] / 100.0 + z:.2f} m above the floor")
