"""Shared vector-figure primitives for the three standalone plots."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import sys

import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import Rectangle

out = Path(sys.argv[1] if len(sys.argv) > 1 else "plots")
out.mkdir(exist_ok=True, parents=True)
ev = Path(__file__).resolve().parents[1]


def rows(s):
    with (ev / s).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


mpl.rcParams.update(
    {
        "svg.hashsalt": "joint-error",
        "font.family": "Times New Roman",
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
    }
)
findfont("Times New Roman", fallback_to_default=False)
ink = "#151E27"
navy = "#154F7B"
rule = "#46525B"
light = "#A8B6C1"
gray = "#445565"
cold = "#DDEFF6"
warm = "#FBE6CD"
red = "#8C4109"
W = 454


def canvas(h):
    global a, fig, H
    H = h
    fig = plt.figure(figsize=(W / 72, H / 72))
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    a.axis("off")
    return a


# Reserve the palette for marks and backgrounds. Keep all text pure black.
def t(x, y, s, sz=9, b=False, *, al="center", it=False):
    return a.text(
        x,
        y,
        str(s),
        fontsize=sz,
        fontfamily="Times New Roman",
        color="#000000",
        ha=al,
        va="center",
        fontweight="bold" if b else "normal",
        style="italic" if it else "normal",
    )


def line(x, y, u, v=None, w=0.52, c=rule):
    a.plot([x, u], [y, y if v is None else v], color=c, lw=w, solid_capstyle="butt", zorder=0.5)


def rect(x, y, w, h, col):
    a.add_patch(Rectangle((x, y), w, h, facecolor=col, lw=0, zorder=0))


def num(x):
    return ("%+.2f" % float(x)).replace("-", "−")


def interval(r):
    return ("[%.2f, %.2f]" % (float(r["p025"]), float(r["p975"]))).replace("-", "−")


def finish(name):
    assert all(
        mpl.colors.to_rgba(z.get_color()) == (0.0, 0.0, 0.0, 1.0)
        and z.get_fontfamily() == ["Times New Roman"]
        for z in a.texts
    )
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    for i, z in enumerate(a.texts):
        bb = z.get_window_extent(ren)
        if bb.x0 < -0.4 or bb.x1 > fig.bbox.x1 + 0.4 or bb.y0 < -0.4 or bb.y1 > fig.bbox.y1 + 0.4:
            raise ValueError(z.get_text())
        for p in a.texts[:i]:
            if bb.overlaps(p.get_window_extent(ren)):
                raise ValueError((p.get_text(), z.get_text()))
    fig.savefig(out / (name + ".svg"), metadata={"Date": None})
    fig.savefig(out / (name + ".png"), dpi=216, facecolor="white")
    fig.savefig(
        out / (name + ".pdf"), facecolor="white", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def heat(x, y, w, h, value, mx):
    ratio = min(1, max(0, value / mx))
    col = mpl.colors.LinearSegmentedColormap.from_list("seq", ["#EFF4F7", "#BDDBED", "#73AFD4"])(
        ratio
    )
    rect(x + 0.4, y + 0.4, w - 0.8, h - 0.8, col)
    t(x + w / 2, y + h / 2, f"{value:.2f}", 9.1, ratio > 0.75)
