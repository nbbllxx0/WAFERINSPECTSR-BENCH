"""Redraw the before/after figure and the three galleries from the shipped image crops.

Inputs (all in the companion): artifacts/tables/illustrations/illustration_manifest.json (cases, cuts, calls and
outcomes, selected by a fixed rule; nothing is chosen here), illustration_data.npz (the image, residual, score
and call crops of every case) and illustration_manifest_core.json (the cases before the second-detector row was
added; the detector gallery checks that its other rows are unchanged). Run check_illustrations.py first: it checks
the crops against the generated benchmark and the score records.

The drawing code is the article's own; only the input and output folders, the build-phase switch and comments are
changed. The script writes the four figures to OUT/figures and their figure data to OUT/figure_data, then compares
every figure-data file with the shipped copy in artifacts/figure_data. Exit status 0 only if all five figure-data
files agree.

Usage:
    python companion/draw_plates.py --out outputs/plates

Display rules: native LR pixels are shown as blocks; LR, true HR and every reconstruction of a case share one grey
range; the truth mask is drawn as its exact pixel outline (registered on the LR grid at half scale); image-domain
residuals and detector scores are drawn in separate panels; calls are drawn only for the decision setting named for
that panel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figstyle as FSM  # noqa: E402
from figstyle import (ARM, C, FS, TEXT_WIDTH_IN, axes_size_in, colorbar, mask_outline,  # noqa: E402
                      panel_label, raster_px, save_pdf, show_array)

ROOT = Path(__file__).resolve().parents[1]
ILL = ROOT / "artifacts" / "tables" / "illustrations"
ILL_CORE_MANIFEST = ILL / "illustration_manifest_core.json"
SHIPPED_DATA = ROOT / "artifacts" / "figure_data"

TRUTH_C = "#00C0FF"   # truth outline: dashed
CALL_C = "#FF3B00"    # call outline: solid
RING_C = "#FFFFFF"    # clean ring: dotted
PROF_C = "#FFD000"    # profile row: dash-dot
# Outlines are told apart by dash pattern as well as colour (journal rule for coloured lines). Patterns are in
# multiples of the line width (matplotlib scales dashes by line width).
TRUTH_LS = (0, (2.0, 1.3))
CALL_LS = "-"
RING_LS = (0, (1.0, 1.6))
PROF_LS = (0, (5.0, 1.5, 1.0, 1.5))
assert len({str(TRUTH_LS), str(CALL_LS), str(RING_LS), str(PROF_LS)}) == 4
SCORE_CMAP = "viridis"
RES_CMAP = "cividis"

SETTING_TXT = {"r3e-4_strict_fewest": r"strict end, 3$\times$10$^{-4}$",
               "r3e-4_liberal_most": r"permissive end, 3$\times$10$^{-4}$",
               "frozen_policy": "frozen policy"}
SETTING_CODE = {"r3e-4_strict_fewest": "S", "r3e-4_liberal_most": "P", "frozen_policy": "F"}
ARM_TXT = {"bicubic_reference": "Bicubic", "sr_lite": "SR-lite, orig.", "sr_lite_long": "SR-lite, longer",
           "naf_refit_long": "NAF (refit), longer", "deeplabv3": "DeepLabV3", "joint": "Joint model",
           "true_hr": "True HR"}
SPLIT_TXT = {"test": "nominal", "weak_test": "weak", "ood_test": "residue"}
FAMILY_TXT = {"particle": "particle", "missing_pattern": "missing pattern", "residue": "residue", "bridge": "bridge",
              "gap": "gap", "scratch": "scratch"}
LAYOUT_TXT = {"line_space": "line/space", "contact_hole": "contact holes"}


def load():
    m = json.load(open(ILL / "illustration_manifest.json", encoding="utf-8"))
    d = np.load(ILL / "illustration_data.npz")
    assert m["checks"]["pass"] and not m["checks"]["illustrated_call_mismatches"]
    return m, d


def grey_limits(arrs) -> tuple[float, float]:
    v = np.concatenate([np.ravel(a) for a in arrs])
    return float(v.min()), float(v.max())


def outline_truth(ax, truth, lr=False):
    mask_outline(ax, truth, TRUTH_C, lw=0.9, ls=TRUTH_LS, scale=0.5 if lr else 1.0)


def outline_call(ax, call):
    mask_outline(ax, call, CALL_C, lw=1.1, ls=CALL_LS)


def outline_legend_handles(ring: bool = False, profile: bool = False) -> list:
    h = [Line2D([], [], color=TRUTH_C, lw=0.9, ls=TRUTH_LS, label="Defect mask"),
         Line2D([], [], color=CALL_C, lw=1.1, ls=CALL_LS, label="Call")]
    if ring:
        h.append(Line2D([], [], color="black", lw=0.7, ls=RING_LS, label="Clean ring"))
    if profile:
        h.append(Line2D([], [], color=PROF_C, lw=0.8, ls=PROF_LS, label="Profile row"))
    return h


def panel_title(ax, txt, size=FS):
    ax.set_title(txt, fontsize=size, pad=2.5)


def score_bar(fig, rect) -> None:
    """Horizontal 0-1 detector-score colour bar, embedded at RASTER_PPI_BAR on both axes at placement."""
    cax = fig.add_axes(rect)
    w_in, h_in = axes_size_in(fig, cax)
    grad = np.linspace(0.0, 1.0, raster_px(w_in), dtype=np.float32)[None, :]
    cax.imshow(np.repeat(grad, raster_px(h_in), axis=0), aspect="auto", extent=(0, 1, 0, 1), cmap=SCORE_CMAP,
               vmin=0, vmax=1, interpolation="none")
    cax.set_yticks([])
    cax.set_xticks([0, 0.5, 1])
    cax.set_xticklabels(["0", "0.5", "1"])
    cax.tick_params(axis="x", pad=1.5)
    for s in cax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.6)
    cax.text(-0.02, 0.5, "Detector score", transform=cax.transAxes, ha="right", va="center", fontsize=FS)


# ------------------------------------------------------------------------------------------------ main plate

def fig_before_after() -> None:
    m, d = load()
    case = m["cases"][0]
    assert case["category"] == "main_before_after"
    p = case["npz_prefix"]
    g = lambda k: d[f"{p}__{k}"]  # noqa: E731
    S = case["settings"]
    arms = [("true_hr", "True HR image", "r3e-4_strict_fewest"),
            ("bicubic", "Bicubic", "r3e-4_strict_fewest"),
            ("sr_lite_submitted", "SR-lite, orig.", "r3e-4_liberal_most"),
            ("sr_lite_rule", "SR-lite, longer", "r3e-4_liberal_most")]
    assert case["named_settings"] == {"bicubic": "r3e-4_strict_fewest", "sr_lite_rule": "r3e-4_liberal_most"}
    img = {"true_hr": g("hr"), "bicubic": g("bicubic__image"), "sr_lite_submitted": g("sr_lite_submitted__image"),
           "sr_lite_rule": g("sr_lite_rule__image")}
    lo, hi = grey_limits([g("lr"), g("hr"), g("hr_defect_free")] + list(img.values()))
    res = {a: g(f"{a}__residual_R") for a, _, _ in arms}
    rmax = max(float(np.max(v)) for v in res.values())
    truth, ring = g("truth"), g("ring")
    side = truth.shape[0]
    row = case["crop"]["profile_row_in_crop"]

    # Height chosen so that the plate and its double-spaced caption fit on one 9-in page.
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 5.3))
    left, right, cbw = 0.075, 0.885, 0.012
    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1, 1.0], hspace=0.36, wspace=0.07,
                          left=left, right=right, top=0.955, bottom=0.15)
    pw = 0.86
    records = []

    # row 1: images
    ax = fig.add_subplot(gs[0, 0])
    show_array(ax, g("lr"), pw, cmap="gray", vmin=lo, vmax=hi)
    outline_truth(ax, truth, lr=True)
    ax.axhline(row / 2 - 0.25, color=PROF_C, lw=0.8, ls=PROF_LS)
    panel_title(ax, "Native LR")
    panel_label(ax, "a", x=-0.06, y=1.0)
    for j, (a, lab, _) in enumerate(arms):
        ax = fig.add_subplot(gs[0, j + 1])
        show_array(ax, img[a], pw, cmap="gray", vmin=lo, vmax=hi)
        outline_truth(ax, truth)
        ax.axhline(row, color=PROF_C, lw=0.8, ls=PROF_LS)
        panel_title(ax, lab)
    cax = fig.add_axes([right + 0.012, gs[0, 4].get_position(fig).y0, cbw, gs[0, 4].get_position(fig).height])
    colorbar(cax, "gray", lo, hi, "Intensity")

    # row 2: residual |I - G2(I)|
    ax = fig.add_subplot(gs[1, 0])
    mk = np.zeros(truth.shape, dtype=np.float32)
    mk[ring.astype(bool)] = 0.45
    mk[truth.astype(bool)] = 1.0
    show_array(ax, mk, pw, cmap="gray_r", vmin=0, vmax=1)
    outline_truth(ax, truth)
    mask_outline(ax, ring, "black", lw=0.7, ls=RING_LS)
    panel_title(ax, "Truth, clean ring")
    panel_label(ax, "b", x=-0.06, y=1.0)
    for j, (a, lab, _) in enumerate(arms):
        ax = fig.add_subplot(gs[1, j + 1])
        show_array(ax, res[a], pw, cmap=RES_CMAP, vmin=0, vmax=rmax)
        outline_truth(ax, truth)
        mask_outline(ax, ring, RING_C, lw=0.7, ls=RING_LS)
        key = f"{a}|r3e-4_strict_fewest"
        rc = S[key]["raw_contrast"]
        panel_title(ax, f"contrast {rc:.4f}")
        records.append(dict(panel="b", arm=a, raw_contrast=rc))
    cax = fig.add_axes([right + 0.012, gs[1, 4].get_position(fig).y0, cbw, gs[1, 4].get_position(fig).height])
    colorbar(cax, RES_CMAP, 0, rmax, r"|I $-$ G$_2$(I)|")

    # row 3: detector score with calls
    ax = fig.add_subplot(gs[2, 0])
    ax.axis("off")
    ax.legend(handles=outline_legend_handles(ring=True, profile=True), loc="center", borderaxespad=0,
              handlelength=2.4, handletextpad=0.4, fontsize=FS, labelspacing=0.35)
    panel_label(ax, "c", x=-0.06, y=1.0)
    for j, (a, lab, setting) in enumerate(arms):
        ax = fig.add_subplot(gs[2, j + 1])
        sc = g(f"{a}__score")
        show_array(ax, sc, pw, cmap=SCORE_CMAP, vmin=0, vmax=1)
        call = g(f"{a}__call_{setting}")
        outline_call(ax, call)
        outline_truth(ax, truth)
        st = S[f"{a}|{setting}"]
        word = "touched" if st["touch"] else "missed"
        endtxt = "S" if setting == "r3e-4_strict_fewest" else "P"
        panel_title(ax, f"{endtxt}: {word}, {st['defect_score_median']:.2f}")
        records.append(dict(panel="c", arm=a, setting=setting, attained_rate=st["attained_rate"],
                            touch=st["touch"], hit=st["hit"], defect_score_median=st["defect_score_median"],
                            clean_p9997=st["clean_p9997"], call_pixels=int(call.sum()),
                            call_pixels_in_truth=int((call & truth.astype(bool)).sum())))
        assert bool((call & truth.astype(bool)).any()) == bool(st["touch"]), (a, setting)
    cax = fig.add_axes([right + 0.012, gs[2, 4].get_position(fig).y0, cbw, gs[2, 4].get_position(fig).height])
    colorbar(cax, SCORE_CMAP, 0, 1, "Detector score")

    # row 4: intensity profile along the marked row
    ax = fig.add_subplot(gs[3, :])
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.03, pos.y0, pos.width - 0.03, pos.height])
    x = np.arange(side)
    lr_row = g("lr")[row // 2]
    xl = np.arange(lr_row.size) * 2 + 0.5
    ax.plot(xl, lr_row, color=C["grey"], lw=0.9, drawstyle="steps-mid", ls="-", label="Native LR (2-pixel steps)")
    ax.plot(x, g("hr_defect_free")[row], color=C["green"], lw=0.9, ls=(0, (1, 1.2)), label="Defect-free HR render")
    prof = [("true_hr", g("hr")[row]), ("bicubic", img["bicubic"][row]),
            ("sr_lite_submitted", img["sr_lite_submitted"][row]), ("sr_lite_rule", img["sr_lite_rule"][row])]
    enc = {"true_hr": ARM["true_hr"] | {"label": "True HR image", "ls": "-"},
           "bicubic": ARM["bicubic_reference"],
           "sr_lite_submitted": ARM["sr_lite"] | {"label": "SR-lite, original schedule"},
           "sr_lite_rule": ARM["sr_lite_long"]}
    for a, yv in prof:
        e = enc[a]
        ax.plot(x, yv, color=e["color"], ls=e["ls"], lw=1.0, marker=e["marker"], ms=2.6, markevery=4,
                mfc=e["color"], mec=e["color"], label=e["label"])
    cols = np.nonzero(truth[row])[0]
    for xv in (cols.min() - 0.5, cols.max() + 0.5):
        ax.axvline(xv, color=TRUTH_C, lw=0.9, ls=TRUTH_LS)
    ax.set_xlim(-0.5, side - 0.5)
    # The profile axis spans the common grey limits plus a 4% margin, so markers at the limits are not cut
    # (figstyle.clipped_data tests marker extents). The image panels keep the limits lo, hi exactly.
    pad = 0.04 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Position along the profile row (HR pixels)", labelpad=1.5)
    ax.set_ylabel("Intensity")
    fig.legend(handles=ax.get_legend_handles_labels()[0], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
               fontsize=FS, handlelength=2.6, borderaxespad=0.15, columnspacing=1.2, labelspacing=0.3)
    panel_label(ax, "d", x=-0.035, y=1.0)
    for a, yv in prof:
        records.append(dict(panel="d", arm=a, row_min=float(yv.min()), row_max=float(yv.max())))
    records.append(dict(panel="all", grey_lo=lo, grey_hi=hi, residual_max=rmax, crop_side_hr=side,
                        family=case["field"]["family"], layout=case["field"]["layout"], area_px=case["field"]["area_px"],
                        candidates=case["n"], reduction_delta=case["reduction_delta"]))
    pd.DataFrame(records).to_csv(FSM.DATA_DIR / "fig_before_after.csv", index=False)
    # Descriptive intensities of this one case, as drawn in (a) and (d): mean inside the defect mask and maximum
    # inside the defect on the profile row.
    tb = truth.astype(bool)
    cols_row = np.nonzero(tb[row])[0]
    inten = {k: dict(mean_in_truth=float(v[tb].mean()), row_max_in_truth=float(v[row, cols_row].max()))
             for k, v in (("true_hr", g("hr")), ("defect_free_hr", g("hr_defect_free")), ("bicubic", img["bicubic"]),
                          ("sr_lite_original", img["sr_lite_submitted"]), ("sr_lite_longer", img["sr_lite_rule"]))}
    (FSM.DATA_DIR / "fig_before_after_intensity.json").write_text(json.dumps(
        dict(case="main_before_after", profile_row_in_crop=row,
             truth_columns_on_row=[int(cols_row.min()), int(cols_row.max())], values=inten), indent=1),
        encoding="utf-8")
    save_pdf(fig, "fig_before_after")


# ------------------------------------------------------------------------------------------------ gallery

def _setting_txt(st, setting) -> str:
    code = SETTING_CODE[setting]
    if setting == "frozen_policy":
        return f"{code}, {'feasible' if st['frozen_policy_feasible_heldout'] else 'infeasible'}"
    return code


def _gallery_reconstruction(cats: list[str], name: str) -> None:
    """Residual-detector gallery: one row per category, seven panels per row.

    The figure height follows the number of rows (fixed panel size), so that each gallery and its double-spaced
    caption fit on one page.
    """
    m, d = load()
    cases = {c["category"]: c for c in m["cases"]}
    nrow, ncol = len(cats), 7
    s_in, gap_in, head_in, foot_in, left_in = 0.62, 0.11, 0.42, 0.72, 1.45
    H = head_in + nrow * s_in + (nrow - 1) * gap_in + foot_in
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, H))
    left, right = left_in / TEXT_WIDTH_IN, 0.995
    gs = fig.add_gridspec(nrow, ncol, left=left, right=right, top=1 - head_in / H, bottom=foot_in / H,
                          hspace=gap_in / s_in, wspace=0.05)
    pw = s_in
    heads = ["Native LR", "True HR", "Bicubic", "Bicubic\nscore", "Learned\noutput", "Learned\n|I $-$ G$_2$(I)|",
             "Learned\nscore"]
    records = []
    for i, cat in enumerate(cats):
        c = cases[cat]
        p = c["npz_prefix"]
        g = lambda k: d[f"{p}__{k}"]  # noqa: E731
        truth = g("truth").astype(bool)
        named = list(c["named_settings"].items())
        learned = [(k, v) for k, v in named if "bicubic" not in k]
        bic_named = [(k, v) for k, v in named if "bicubic" in k]
        imgs = [g("lr"), g("hr"), g("hr_defect_free"), g("bicubic__image")]
        if learned:
            lk = learned[0][0].replace(":", "_")
            imgs.append(g(f"{lk}__image"))
        lo, hi = grey_limits(imgs)
        axs = [fig.add_subplot(gs[i, j]) for j in range(ncol)]
        show_array(axs[0], g("lr"), pw, cmap="gray", vmin=lo, vmax=hi)
        outline_truth(axs[0], truth, lr=True)
        show_array(axs[1], g("hr"), pw, cmap="gray", vmin=lo, vmax=hi)
        outline_truth(axs[1], truth)
        show_array(axs[2], g("bicubic__image"), pw, cmap="gray", vmin=lo, vmax=hi)
        outline_truth(axs[2], truth)
        show_array(axs[3], g("bicubic__score"), pw, cmap=SCORE_CMAP, vmin=0, vmax=1)
        if bic_named:
            bk, bset = bic_named[0]
            call = g(f"{bk.replace(':', '_')}__call_{bset}")
            outline_call(axs[3], call)
            st = c["settings"][f"{bk}|{bset}"]
            assert bool((call & truth).any()) == bool(st["touch"])
            axs[3].text(0.03, 0.03, f"{SETTING_CODE[bset]}: {'touch' if st['touch'] else 'miss'}",
                        transform=axs[3].transAxes, fontsize=FS, color="white", va="bottom", ha="left")
            records.append(dict(category=cat, arm="bicubic_reference", setting=bset, touch=st["touch"],
                                hit=st["hit"], attained_rate=st["attained_rate"]))
        outline_truth(axs[3], truth)
        if learned:
            lk, lset = learned[0]
            kk = lk.replace(":", "_")
            show_array(axs[4], g(f"{kk}__image"), pw, cmap="gray", vmin=lo, vmax=hi)
            outline_truth(axs[4], truth)
            r = g(f"{kk}__residual_R")
            show_array(axs[5], r, pw, cmap=RES_CMAP, vmin=0, vmax=float(r.max()))
            outline_truth(axs[5], truth)
            show_array(axs[6], g(f"{kk}__score"), pw, cmap=SCORE_CMAP, vmin=0, vmax=1)
            call = g(f"{kk}__call_{lset}")
            outline_call(axs[6], call)
            outline_truth(axs[6], truth)
            st = c["settings"][f"{lk}|{lset}"]
            assert bool((call & truth).any()) == bool(st["touch"])
            axs[6].text(0.03, 0.03, f"{SETTING_CODE[lset]}: {'touch' if st['touch'] else 'miss'}",
                        transform=axs[6].transAxes, fontsize=FS, color="white", va="bottom", ha="left")
            arm = lk.split(":")[1]
            # The bicubic score panel carries a call outline only where the category names a bicubic setting
            # (controls); for the misses it shows the score alone, with the call overlay omitted.
            records.append(dict(category=cat, arm=arm, setting=lset, touch=st["touch"], hit=st["hit"],
                                attained_rate=st["attained_rate"], raw_contrast=st["raw_contrast"],
                                feasible=st["frozen_policy_feasible_heldout"], candidates=c["n"],
                                bicubic_call_overlay="drawn" if bic_named else "omitted"))
        else:
            arm = "bicubic_reference"
            for ax in axs[4:]:
                ax.axis("off")
            axs[5].text(0.5, 0.5, "bicubic-only\ncategory", ha="center", va="center", fontsize=FS,
                        transform=axs[5].transAxes)
        kind = {"nominal": "Nominal miss", "weak": "Weak miss", "residue": "Residue miss"}
        if cat.startswith("learned_favouring"):
            k1 = "Learned-favouring"
        elif cat.startswith("detected_control"):
            k1 = "Detected control"
        else:
            k1 = kind[cat.split("_")[0]]
        f = c["field"]
        lay = "line/space" if f["layout"] == "line_space" else "holes"
        lines = [k1, ARM_TXT[arm], FAMILY_TXT[f["family"]], f"{f['area_px']} px, {lay}"]
        if learned and learned[0][1] == "frozen_policy":
            st = c["settings"][f"{learned[0][0]}|frozen_policy"]
            lines.append("F " + ("feasible" if st["frozen_policy_feasible_heldout"] else "infeasible"))
        axs[0].text(-0.08, 0.5, "\n".join(lines), transform=axs[0].transAxes, ha="right", va="center", fontsize=FS,
                    linespacing=1.1)
        if i == 0:
            for j, h in enumerate(heads):
                panel_title(axs[j], h)
    # footer, measured from the bottom in inches: score bar with ticks, outline legend, setting key
    score_bar(fig, [0.62, 0.36 / H, 0.30, 0.06 / H])
    fig.legend(handles=outline_legend_handles(), loc="lower left", bbox_to_anchor=(0.005, 0.30 / H), ncol=2,
               handlelength=2.4, columnspacing=1.0, borderaxespad=0.0)
    used = sorted({r["setting"] for r in records}, key=list(SETTING_CODE).index)
    ends = [SETTING_CODE[u] for u in used if u != "frozen_policy"]
    parts = []
    if ends:
        words = {"S": "strict end", "P": "permissive end"}
        what = "strict and permissive ends" if len(ends) == 2 else words[ends[0]]
        parts.append(f"{', '.join(ends)}: {what}" + r" of the 3$\times$10$^{-4}$ common-rate bracket")
    if "frozen_policy" in used:
        parts.append("F: frozen policy")
    fig.text(0.01, 0.04 / H, "; ".join(parts) + ".", fontsize=FS, ha="left", va="bottom")
    pd.DataFrame(records).to_csv(FSM.DATA_DIR / f"{name}.csv", index=False)
    save_pdf(fig, name)


def fig_gallery_reconstruction_misses() -> None:
    """Misses after the learned reconstructions (longer fits): nominal, weak and residue."""
    _gallery_reconstruction(["nominal_miss_sr_lite_long", "weak_miss_sr_lite_long", "residue_miss_sr_lite_long",
                             "nominal_miss_naf_refit_long", "weak_miss_naf_refit_long",
                             "residue_miss_naf_refit_long"], "fig_gallery_reconstruction_misses")


def fig_gallery_reconstruction_controls() -> None:
    """Learned-favouring cases and the bicubic detected control."""
    _gallery_reconstruction(["learned_favouring_sr_lite_long", "learned_favouring_naf_refit_long",
                             "detected_control_bicubic"], "fig_gallery_reconstruction_controls")


def fig_gallery_detectors() -> None:
    """DeepLabV3 and joint-model misses (fit_append, core manifest); the det2_addendum adds the second-detector row.

    The layout is fixed in inches, so the rows of the two versions have identical geometry.
    """
    m, d = load()
    cases = {c["category"]: c for c in m["cases"]}
    rows = [("deeplabv3", "DeepLabV3\n(direct, LR input)"), ("joint", "Joint model")]
    if True:   # the article's detector gallery includes the second-detector row
        # The core rows must be the cases of the core manifest: the addendum adds a row and changes nothing else.
        core = {c["category"]: c for c in json.load(open(ILL_CORE_MANIFEST,
                                                         encoding="utf-8"))["cases"]}
        for rk, _ in rows:
            for sk in ("nominal", "weak", "residue"):
                a, b = cases[f"{sk}_miss_{rk}"], core[f"{sk}_miss_{rk}"]
                assert (a["field"], a["named_settings"], a["settings"], a["n"]) == \
                       (b["field"], b["named_settings"], b["settings"], b["n"]), (sk, rk)
        rows.append(("det2_sr_lite_long", "Second detector\non SR-lite, longer"))
    splits = [("nominal", "Nominal miss"), ("weak", "Weak miss"), ("residue", "Residue miss")]
    head_in, foot_in, unit_in, hs = 0.552, 0.782, 0.7705, 0.62
    H = head_in + foot_in + unit_in * (len(rows) + hs * (len(rows) - 1))
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, H))
    left, right = 0.15, 0.995
    outer = fig.add_gridspec(len(rows), 3, left=left, right=right, top=1 - head_in / H, bottom=foot_in / H,
                             hspace=hs, wspace=0.12)
    pw = (right - left) * TEXT_WIDTH_IN / 9.4
    records = []
    for i, (rk, rlab) in enumerate(rows):
        for j, (sk, slab) in enumerate(splits):
            cat = f"{sk}_miss_{rk}"
            c = cases[cat]
            p = c["npz_prefix"]
            g = lambda k: d[f"{p}__{k}"]  # noqa: E731
            truth = g("truth").astype(bool)
            (nk, nset), = c["named_settings"].items()
            kk = nk.replace(":", "_")
            lo, hi = grey_limits([g("lr"), g("hr"), g("hr_defect_free")])
            inner = outer[i, j].subgridspec(1, 3, wspace=0.05)
            axs = [fig.add_subplot(inner[0, k]) for k in range(3)]
            show_array(axs[0], g("lr"), pw, cmap="gray", vmin=lo, vmax=hi)
            outline_truth(axs[0], truth, lr=True)
            show_array(axs[1], g("hr"), pw, cmap="gray", vmin=lo, vmax=hi)
            outline_truth(axs[1], truth)
            show_array(axs[2], g(f"{kk}__score"), pw, cmap=SCORE_CMAP, vmin=0, vmax=1)
            call = g(f"{kk}__call_{nset}")
            outline_call(axs[2], call)
            outline_truth(axs[2], truth)
            st = c["settings"][f"{nk}|{nset}"]
            assert not (call & truth).any() and st["touch"] == 0
            f = c["field"]
            axs[1].set_title(f"{slab}: {FAMILY_TXT[f['family']]}, {f['area_px']} px\n"
                             f"{LAYOUT_TXT[f['layout']]}; setting {_setting_txt(st, nset)}", fontsize=FS, pad=2.5)
            if j == 0:
                axs[0].text(-0.1, 0.5, rlab, transform=axs[0].transAxes, ha="right", va="center", fontsize=FS)
            records.append(dict(category=cat, detector=nk.split(":")[0], arm=nk.split(":")[1], setting=nset,
                                touch=st["touch"], hit=st["hit"], attained_rate=st["attained_rate"],
                                feasible=st["frozen_policy_feasible_heldout"],
                                outside_tolerance=st["outside_tolerance"], candidates=c["n"],
                                family=f["family"], layout=f["layout"], area_px=f["area_px"]))
    fig.text(0.5, 1 - 0.184 / H, "Each group: native LR  |  true HR  |  detector score with call", ha="center",
             fontsize=FS)
    score_bar(fig, [0.62, 0.391 / H, 0.30, 0.0552 / H])
    fig.legend(handles=outline_legend_handles(), loc="lower left", bbox_to_anchor=(0.005, 0.322 / H), ncol=2,
               handlelength=2.4, columnspacing=1.0, borderaxespad=0.0)
    fig.text(0.01, 0.069 / H, r"P: permissive end of the 3$\times$10$^{-4}$ common-rate bracket; F: frozen policy, "
             "with its held-out feasibility.", fontsize=FS, ha="left")
    pd.DataFrame(records).to_csv(FSM.DATA_DIR / "fig_gallery_detectors.csv", index=False)
    save_pdf(fig, "fig_gallery_detectors")


FIGURES = [fig_before_after, fig_gallery_reconstruction_misses, fig_gallery_reconstruction_controls,
           fig_gallery_detectors]
DATA_FILES = ["fig_before_after.csv", "fig_before_after_intensity.json", "fig_gallery_reconstruction_misses.csv",
              "fig_gallery_reconstruction_controls.csv", "fig_gallery_detectors.csv"]


def compare(name: str) -> dict:
    """Byte comparison with the shipped figure data; on a difference, a value comparison is also reported."""
    new, old = FSM.DATA_DIR / name, SHIPPED_DATA / name
    if new.read_bytes() == old.read_bytes():
        return {"file": name, "byte_identical": True, "values_equal": True}
    if name.endswith(".json"):
        eq = json.loads(new.read_text(encoding="utf-8")) == json.loads(old.read_text(encoding="utf-8"))
    else:
        a, b = pd.read_csv(new), pd.read_csv(old)
        eq = list(a.columns) == list(b.columns) and a.shape == b.shape and bool(
            ((a == b) | (a.isna() & b.isna())).all().all())
    return {"file": name, "byte_identical": False, "values_equal": bool(eq)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    FSM.set_output(out)
    for f in FIGURES:
        f()
    res = [compare(n) for n in DATA_FILES]
    ok = all(r["values_equal"] for r in res)
    (out / "plates_check.json").write_text(json.dumps({"figures": [f.__name__ for f in FIGURES], "figure_data": res,
                                                       "all_equal": ok}, indent=1), encoding="utf-8")
    for r in res:
        print(f"{r['file']:45s} byte-identical {r['byte_identical']}  values equal {r['values_equal']}")
    sys.exit(0 if ok else 1)
