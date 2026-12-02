"""Shared style and export helpers for redrawing the article's image plates (used by draw_plates.py).

All figures are drawn at their final placement width (6.5 in = \\linewidth of the JM3 manuscript class), so the
font sizes and line widths set here are the sizes at actual placement. Every figure is written as one white-background
PDF page with no caption, no figure number and no document metadata. The output folders are set by set_output().
PyMuPDF is optional: with it, the page is rewritten without an Info dictionary or XMP stream, as for the article.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None
import matplotlib
import matplotlib._mathtext as _mathtext

matplotlib.use("Agg")
# The journal asks for type of at least 8 pt at final size. Mathtext normally sets super- and subscripts (the
# exponent in 10^-4, the subscript in G_2) at 70% of the base size, i.e. 5.6 pt at an 8 pt base. Setting the
# shrink factor to 1 keeps them at the base size; they are still raised or lowered.
_mathtext.SHRINK_FACTOR = 1.0
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

FIG_DIR = DATA_DIR = CLIP_PATH = None   # set by set_output()


def set_output(out: Path) -> None:
    """Write figures to OUT/figures, figure data to OUT/figure_data and the clipping record to OUT/clip_check.json."""
    global FIG_DIR, DATA_DIR, CLIP_PATH
    FIG_DIR, DATA_DIR, CLIP_PATH = out / "figures", out / "figure_data", out / "clip_check.json"
    for _d in (FIG_DIR, DATA_DIR):
        _d.mkdir(parents=True, exist_ok=True)

TEXT_WIDTH_IN = 6.5          # \textwidth of spieman.cls (line 60)
MIN_FONT_PT = 8.0
MIN_LINE_PT = 0.5
RASTER_PPI_TARGET = 320      # embedded image arrays are nearest-upsampled to at least this at placement
RASTER_PPI_BAR = 450         # colour-bar rasters are sized to this on both axes at placement

FS = 8.0                     # base font size (pt) at placement
FS_TITLE = 8.5

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": FS,
    "axes.titlesize": FS_TITLE,
    "axes.labelsize": FS,
    "xtick.labelsize": FS,
    "ytick.labelsize": FS,
    "legend.fontsize": FS,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "lines.linewidth": 1.0,
    "lines.markersize": 4.5,
    "patch.linewidth": 0.7,
    "hatch.linewidth": 0.6,
    "axes.grid": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "image.interpolation": "nearest",
    "image.resample": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Okabe-Ito colours; every series also has its own marker and dash pattern.
C = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00", "purple": "#CC79A7", "grey": "#7F7F7F",
}

# Track A arms (residual detector) and their fixed encodings.
ARM = {
    "bicubic_reference": dict(label="Bicubic", color=C["black"], marker="o", ls="-"),
    "sr_lite": dict(label="SR-lite, original schedule", color=C["blue"], marker="s", ls="--"),
    "sr_lite_long": dict(label="SR-lite, longer fit", color=C["sky"], marker="D", ls="-."),
    "naf_refit": dict(label="NAF (refit), original schedule", color=C["verm"], marker="^", ls=":"),
    "naf_refit_long": dict(label="NAF (refit), longer fit", color=C["orange"], marker="v", ls=(0, (5, 1.5, 1, 1.5, 1, 1.5))),
    "true_hr": dict(label="True HR image (reference)", color=C["green"], marker="P", ls=(0, (1, 1))),
    "deeplabv3": dict(label="DeepLabV3 (direct)", color=C["purple"], marker="X", ls=(0, (3, 1, 1, 1))),
    "joint": dict(label="Joint model", color=C["grey"], marker="h", ls=(0, (6, 2))),
}

# Deterministic transforms (fidelity panel only).
DET = {
    "nearest": "Nearest", "bilinear": "Bilinear", "lanczos": "Lanczos", "denoise_lanczos": "Denoise+Lanczos",
    "wiener": "Wiener", "sharpened": "Sharpened", "naf_heuristic": "NAF heuristic",
}


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.02, **kw) -> None:
    """Bold lower-case part label (a), (b) ... placed above the top-left corner of an axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=FS_TITLE, fontweight="bold",
            ha="right", va="bottom", **kw)


def _chain(segs: list[tuple[tuple[int, int], tuple[int, int]]]) -> list[list[tuple[int, int]]]:
    """Join unit pixel-edge segments (integer corner coordinates) into continuous polylines.

    Continuous paths let a dash pattern run along the whole outline; drawn segment by segment, every one-pixel edge
    restarts the pattern and a dashed outline looks solid.
    """
    adj: dict[tuple[int, int], list[int]] = {}
    for i, (a, b) in enumerate(segs):
        adj.setdefault(a, []).append(i)
        adj.setdefault(b, []).append(i)
    used = [False] * len(segs)
    paths = []
    for i0 in range(len(segs)):
        if used[i0]:
            continue
        used[i0] = True
        a, b = segs[i0]
        path = [a, b]
        cur = b
        while True:
            nxt = next((j for j in adj[cur] if not used[j]), None)
            if nxt is None:
                break
            used[nxt] = True
            p, q = segs[nxt]
            cur = q if p == cur else p
            path.append(cur)
        paths.append(path)
    return paths


def mask_outline(ax, mask: np.ndarray, color: str, lw: float = 0.9, ls="-", scale: float = 1.0,
                 offset: float = -0.5) -> None:
    """Draw the exact pixel-edge outline of a binary mask as continuous vector polylines.

    Coordinates are in the axes' data units of the displayed array: pixel (r, c) spans
    [c*scale + offset, (c+1)*scale + offset]. With scale=0.5 an HR-grid mask is drawn registered on an LR panel.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return
    p = np.pad(m, 1)
    segs = []
    # vertical edges: between columns c-1 and c, from corner row r to r+1
    dv = p[1:-1, 1:] != p[1:-1, :-1]
    for r, c in zip(*np.nonzero(dv)):
        segs.append(((int(r), int(c)), (int(r) + 1, int(c))))
    # horizontal edges: between rows r-1 and r, from corner column c to c+1
    dh = p[1:, 1:-1] != p[:-1, 1:-1]
    for r, c in zip(*np.nonzero(dh)):
        segs.append(((int(r), int(c)), (int(r), int(c) + 1)))
    lines = [[(c * scale + offset, r * scale + offset) for r, c in path] for path in _chain(segs)]
    ax.add_collection(LineCollection(lines, colors=color, linewidths=lw, linestyles=ls, capstyle="butt",
                                     joinstyle="miter"))


def upsample_factor(n_px: int, width_in: float) -> int:
    """Integer nearest-neighbour factor so that n_px pixels shown at width_in reach RASTER_PPI_TARGET."""
    return max(1, math.ceil(RASTER_PPI_TARGET * width_in / n_px))


def show_array(ax, arr: np.ndarray, width_in: float, **kw):
    """imshow an array with exact pixel blocks, nearest-upsampled so its embedded raster reaches the ppi target.

    The extent keeps data coordinates in original pixel units, so outlines from mask_outline register exactly.
    """
    a = np.asarray(arr, dtype=np.float32)
    k = upsample_factor(a.shape[1], width_in)
    big = np.kron(a, np.ones((k, k), dtype=np.float32))
    h, w = a.shape
    im = ax.imshow(big, extent=(-0.5, w - 0.5, h - 0.5, -0.5), interpolation="none", **kw)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
    return im


def raster_px(length_in: float) -> int:
    """Pixel count that places an embedded raster of the given placed length at RASTER_PPI_BAR (within 300-600)."""
    return max(2, math.ceil(RASTER_PPI_BAR * length_in))


def axes_size_in(fig, cax) -> tuple[float, float]:
    pos = cax.get_position()
    w, h = fig.get_size_inches()
    return pos.width * w, pos.height * h


def colorbar(cax, cmap: str, vmin: float, vmax: float, label: str) -> None:
    """Vertical colour bar drawn as an embedded image sized to RASTER_PPI_BAR on both axes at placement.

    The default matplotlib colour bar embeds at 100 ppi; a fixed array size can exceed 600 ppi on a short bar.
    """
    w_in, h_in = axes_size_in(cax.figure, cax)
    grad = np.linspace(vmax, vmin, raster_px(h_in), dtype=np.float32)[:, None]
    cax.imshow(np.repeat(grad, raster_px(w_in), axis=1), aspect="auto", extent=(0, 1, vmin, vmax),
               interpolation="none", cmap=cmap, vmin=vmin, vmax=vmax)
    cax.set_xticks([])
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")
    cax.set_ylabel(label, fontsize=FS)
    for s in cax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)


def zero_floor(ax, frac: float = 0.05) -> None:
    """Linear y axis starting just below zero, so markers at y = 0 lie wholly inside the axes (clipped_data tests
    marker extents). Ticks below zero are not drawn; the data and the axis scale are unchanged."""
    top = ax.get_ylim()[1]
    ax.set_ylim(-frac * top, top)
    ax.set_yticks([t for t in ax.get_yticks() if -1e-9 <= t <= top])


def clipped_data(fig) -> list[dict]:
    """List data-coordinate line and marker data that falls outside its axes' view limits, or is non-positive on a
    log axis (matplotlib drops such points silently). Covers Line2D (plots, markers, error-bar caps) and
    LineCollection (error-bar whiskers, outlines)."""
    out = []
    for ax in fig.axes:
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        tx, ty = (1e-9 * max(1.0, abs(x1 - x0)), 1e-9 * max(1.0, abs(y1 - y0)))
        arrays = []
        for ln in ax.lines:
            if ln.get_transform() == ax.transData and ln.get_visible():
                arrays.append((ln.get_label(), np.asarray(ln.get_xydata(), dtype=float)))
        for coll in ax.collections:
            if isinstance(coll, LineCollection) and coll.get_transform() == ax.transData and coll.get_visible():
                for seg in coll.get_segments():
                    if len(seg):
                        arrays.append((coll.get_label(), np.asarray(seg, dtype=float)))
        for lab, xy in arrays:
            xy = xy[np.all(np.isfinite(xy), axis=1)]
            if not len(xy):
                continue
            bad = ((xy[:, 0] < x0 - tx) | (xy[:, 0] > x1 + tx) | (xy[:, 1] < y0 - ty) | (xy[:, 1] > y1 + ty))
            if ax.get_xscale() == "log":
                bad |= xy[:, 0] <= 0
            if ax.get_yscale() == "log":
                bad |= xy[:, 1] <= 0
            if bad.any():
                out.append(dict(axes_label=ax.get_label() or ax.get_title(), artist=str(lab),
                                points_outside=int(bad.sum()), example=[float(v) for v in xy[bad][0]],
                                xlim=[x0, x1], ylim=[y0, y1]))
        # Marker extents: a marker whose centre lies inside the view limits can still be cut by the axes edge.
        # Test the full marker (half the marker size plus half the edge width) against the axes box, for every
        # clipped, visible data-coordinate Line2D that draws markers.
        box = ax.get_window_extent()
        px_per_pt = fig.dpi / 72.0
        for ln in ax.lines:
            if (ln.get_transform() != ax.transData or not ln.get_visible() or not ln.get_clip_on()
                    or ln.get_marker() in (None, "", " ", "None", "none")):
                continue
            xy = np.asarray(ln.get_xydata(), dtype=float)
            me = ln.get_markevery()  # only the points that carry a marker
            if isinstance(me, (int, np.integer)) and not isinstance(me, bool):
                xy = xy[::int(me)]
            elif isinstance(me, tuple) and len(me) == 2 and all(isinstance(v, (int, np.integer)) for v in me):
                xy = xy[int(me[0])::int(me[1])]
            elif isinstance(me, slice):
                xy = xy[me]
            elif isinstance(me, (list, np.ndarray)) and len(me) and all(isinstance(v, (int, np.integer)) for v in me):
                xy = xy[np.asarray(me, dtype=int)]
            # None, True or float spacing: test every point (conservative)
            xy = xy[np.all(np.isfinite(xy), axis=1)]
            if not len(xy):
                continue
            d = ax.transData.transform(xy)
            r = (ln.get_markersize() / 2 + ln.get_markeredgewidth() / 2) * px_per_pt
            tol = 0.5  # display pixels
            cut = ((d[:, 0] - r < box.x0 - tol) | (d[:, 0] + r > box.x1 + tol)
                   | (d[:, 1] - r < box.y0 - tol) | (d[:, 1] + r > box.y1 + tol))
            if cut.any():
                out.append(dict(axes_label=ax.get_label() or ax.get_title(), artist=str(ln.get_label()),
                                kind="marker_extent_cut_by_axes", markers_cut=int(cut.sum()),
                                example=[float(v) for v in xy[cut][0]], xlim=[x0, x1], ylim=[y0, y1]))
    return out


def save_pdf(fig, name: str) -> Path:
    """Save one page, then strip the Info dictionary and any XMP stream."""
    path = FIG_DIR / f"{name}.pdf"
    tmp = FIG_DIR / f"{name}.tmp.pdf"
    # A patch with edgecolor 'none' makes matplotlib write an alpha-0 graphics state; white edges avoid any
    # transparency entry in the file.
    fig.patch.set_edgecolor("white")
    for ax in fig.axes:
        ax.patch.set_edgecolor("white")
    fig.canvas.draw()  # final layout, so the view limits are those of the saved page
    clip = clipped_data(fig)
    rec_path = CLIP_PATH
    rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
    rec[name] = clip
    rec_path.write_text(json.dumps(dict(sorted(rec.items())), indent=1), encoding="utf-8")
    if clip:
        plt.close(fig)
        raise AssertionError(f"{name}: plotted data outside the axes limits: {clip}")
    fig.savefig(tmp, format="pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None,
                                             "ModDate": None, "Title": None, "Author": None,
                                             "Subject": None, "Keywords": None})
    plt.close(fig)
    if fitz is None:
        tmp.replace(path)
        return path
    doc = fitz.open(tmp)
    doc.set_metadata({})
    doc.del_xml_metadata()
    doc.save(path, garbage=4, deflate=True, clean=True, no_new_id=True)
    doc.close()
    tmp.unlink()
    return path


def fmt_e(v: float, digits: int = 1) -> str:
    """Format v as m×10^k with mathtext."""
    if v == 0:
        return "0"
    k = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** k
    return rf"{m:.{digits}f}$\times$10$^{{{k}}}$"
