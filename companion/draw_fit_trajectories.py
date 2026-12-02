"""Redraw the fit-trajectory figure from the staged trajectory rows and check every plotted point.

Input (in the companion): artifacts/tables/fit/trajectories.csv, one row per model, repetition and completed epoch
(validation L1 after that epoch, and a flag for the selected milestone). The drawing code is the article's own; only
the input and output folders and comments are changed.

Checks, written to OUT/fit_trajectories_check.json:
- every single-repetition line drawn in the figure holds exactly the trajectory rows of that repetition, epoch by
  epoch (x and y of the drawn line against the rows), and the drawn mean line equals the per-epoch mean of the ten
  repetitions. These two checks show that the figure draws every staged row; they are not an independent check of
  the losses, because the drawing reads the same rows;
- the drawn selected points equal the per-repetition table (an independent record);
- the redrawn figure data equal the shipped copy artifacts/figure_data/fig_fit_trajectories.csv.
verify_figure_data.py separately checks the milestone means and the selected-epoch counts against the fit record.
Losses at the other epochs have no independent record in the release: compare the redrawn page
OUT/figures/fig_fit_trajectories.pdf with the published figure.

Usage:
    python companion/draw_fit_trajectories.py --out outputs/fit_trajectories
Exit status 0 only if every check passes.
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
from figstyle import C, FS, TEXT_WIDTH_IN, panel_label, save_pdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIT = ROOT / "artifacts" / "tables" / "fit"
SHIPPED = ROOT / "artifacts" / "figure_data" / "fig_fit_trajectories.csv"
CHECKS: list[dict] = []
GREY = "#BBBBBB"


def flag(name, got, want, ok):
    CHECKS.append({"check": name, "drawn": str(got), "source": str(want), "ok": bool(ok)})


def fig_fit_trajectories() -> dict:
    t = pd.read_csv(FIT / "trajectories.csv")
    out = []
    drawn = {}
    fig, axs = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.5), constrained_layout=True)
    for ax, (model, lab, col, mk), letter in zip(axs, (("srlite", "SR-lite, longer fit", C["blue"], "D"),
                                                       ("naf_refit", "NAF (refit), longer fit", C["verm"], "v")), "ab"):
        d = t[t.model == model]
        assert d.repetition.nunique() == 10
        for rep, r in d.groupby("repetition"):
            r = r.sort_values("epochs_completed")
            ax.plot(r.epochs_completed, r.val_l1, color="#BBBBBB", lw=0.5, ls="-", zorder=1)
        m = d.groupby("epochs_completed").val_l1.mean()
        # The coloured mean line also carries open markers every 10 epochs, so it is not distinguished by colour alone.
        ax.plot(m.index, m.values, color=col, lw=1.3, ls="-", marker="o", markevery=list(range(9, len(m), 10)),
                ms=3.2, mfc="white", mec=col, mew=0.8, zorder=3, label="Mean of ten repetitions")
        sel = d[d.selected == 1]
        assert len(sel) == 10
        ax.plot(sel.epochs_completed, sel.val_l1, ls="none", marker=mk, ms=4.5, mfc=col, mec="black", mew=0.5,
                zorder=4, label="Selected milestone")
        for _, r in sel.iterrows():
            out.append(dict(figure="fig_fit_trajectories", model=model, selected_epoch=int(r.epochs_completed),
                            val_l1=r.val_l1))
        for ep, v in m.items():
            if ep in (5, 20, 40, 80, 120):
                out.append(dict(figure="fig_fit_trajectories", model=model, milestone_epoch=int(ep), mean_val_l1=v))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation L1")
        ax.set_title(lab, fontsize=FS, pad=3)
        ax.set_xlim(0, d.epochs_completed.max() + 2)
        ax.set_ylim(bottom=0)
        ax.legend(handles=[Line2D([], [], color="#BBBBBB", lw=0.5, label="Single repetition"),
                           Line2D([], [], color=col, lw=1.3, marker="o", ms=3.2, mfc="white", mec=col, mew=0.8,
                                  label="Mean of ten repetitions"),
                           Line2D([], [], ls="none", marker=mk, mfc=col, mec="black", mew=0.5, ms=4.5,
                                  label="Selected milestone")], loc="upper right")
        panel_label(ax, letter, x=-0.12)
        drawn[model] = [(ln.get_color(), np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float),
                         ln.get_linestyle()) for ln in ax.get_lines()]
    pd.DataFrame(out).to_csv(FSM.DATA_DIR / "fig_fit_trajectories.csv", index=False)
    save_pdf(fig, "fig_fit_trajectories")
    return drawn


def check_drawn(drawn: dict) -> None:
    """Compare the drawn lines (read back from the figure's line objects) with the staged rows."""
    t = pd.read_csv(FIT / "trajectories.csv")
    prep = pd.read_csv(FIT / "per_repetition.csv").set_index("repetition")
    for model, col in (("srlite", "srlite_long"), ("naf_refit", "naf_long")):
        d = t[t.model == model]
        grey = [(x, y) for c, x, y, ls in drawn[model] if c == GREY]
        flag(f"{model}: one single-repetition line per repetition", len(grey), d.repetition.nunique(),
             len(grey) == d.repetition.nunique() == 10)
        remaining = list(grey)
        for rep, r in d.groupby("repetition"):
            r = r.sort_values("epochs_completed")
            ex, ey = r.epochs_completed.to_numpy(float), r.val_l1.to_numpy(float)
            match = [i for i, (x, y) in enumerate(remaining) if x.shape == ex.shape and np.array_equal(x, ex)
                     and np.array_equal(y, ey)]
            flag(f"{model} rep {rep}: drawn line equals all {len(ex)} epoch rows", len(match), 1, len(match) == 1)
            if match:
                remaining.pop(match[0])
        m = d.groupby("epochs_completed").val_l1.mean()
        mean_lines = [(x, y) for c, x, y, ls in drawn[model] if c != GREY and ls == "-"]
        ok = len(mean_lines) == 1 and np.array_equal(mean_lines[0][0], m.index.to_numpy(float)) and \
            np.array_equal(mean_lines[0][1], m.to_numpy(float))
        flag(f"{model}: drawn mean line equals the per-epoch mean of the ten repetitions ({len(m)} epochs)",
             len(mean_lines), 1, ok)
        sel_lines = [(x, y) for c, x, y, ls in drawn[model] if c != GREY and ls == "None"]
        sel = d[d.selected == 1].set_index("repetition")
        want = np.array([[prep.loc[rp, f"{col}_selected_milestone"], prep.loc[rp, f"{col}_selected_val_l1"]]
                         for rp in sel.index], float)
        got = np.column_stack(sel_lines[0]) if len(sel_lines) == 1 else np.zeros((0, 2))
        ok = got.shape == want.shape and np.allclose(got[np.lexsort(got.T[::-1])], want[np.lexsort(want.T[::-1])],
                                                     rtol=0, atol=1e-15)
        flag(f"{model}: drawn selected points equal the per-repetition table (10 points)", got.shape[0], 10, ok)


def compare_data() -> dict:
    new = FSM.DATA_DIR / "fig_fit_trajectories.csv"
    if new.read_bytes() == SHIPPED.read_bytes():
        return {"file": SHIPPED.name, "byte_identical": True, "values_equal": True}
    a, b = pd.read_csv(new), pd.read_csv(SHIPPED)
    eq = list(a.columns) == list(b.columns) and a.shape == b.shape and bool(((a == b) | (a.isna() & b.isna())).all().all())
    return {"file": SHIPPED.name, "byte_identical": False, "values_equal": bool(eq)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    FSM.set_output(out)
    check_drawn(fig_fit_trajectories())
    cmp = compare_data()
    flag("redrawn figure data equal the shipped copy", cmp["values_equal"], True, cmp["values_equal"])
    n_failed = sum(not c["ok"] for c in CHECKS)
    (out / "fit_trajectories_check.json").write_text(json.dumps(
        {"n_checks": len(CHECKS), "n_failed": n_failed, "figure_data": cmp, "checks": CHECKS}, indent=1),
        encoding="utf-8")
    print(json.dumps({"n_checks": len(CHECKS), "n_failed": n_failed, "figure_data": cmp}))
    sys.exit(0 if n_failed == 0 else 1)
