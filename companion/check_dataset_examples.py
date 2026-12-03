"""Check and redraw the dataset-examples figure from the generated benchmark samples of the first repetition.

The figure shows, for each layout and defect family, the first field in archive order of the training split
(nominal families) or of the residue held-out split (residue): its HR image, its LR observation and its exact
defect mask. artifacts/figure_data/fig_dataset_examples.csv lists these fields by their position in the samples file.

The script
1. applies the selection rule to the generated samples and checks that it picks the listed fields;
2. checks each listed field's layout, defect family, split, defect-pixel count and image sizes;
2b. checks that the generated HR, LR and mask arrays of each listed field equal the archived arrays that the published
   figure was drawn from (artifacts/tables/dataset_examples/panel_reference.csv: dtype, shape and SHA-256 digest of
   the little-endian C-order bytes);
3. redraws the figure with the article's drawing code (only the input and output folders are changed) into
   PLOT_OUT/figures/fig_dataset_examples.pdf, and writes its figure data to PLOT_OUT/figure_data;
4. checks that every one of the 36 image panels shows exactly the generated HR, LR or mask array of its field
   (the drawn raster, reduced by its nearest-neighbour upsampling factor, equals the array) on the stated grey range;
5. compares the redrawn figure data with the shipped copy, byte for byte apart from line endings (CRLF and LF
   count as equal, so the result does not depend on the platform or on the git line-ending setting).
Compare the redrawn page with the published figure.

Usage:
    python companion/generate_benchmark.py --seeds 7 --out outputs/generated
    python companion/check_dataset_examples.py --samples outputs/generated/seed_7/samples.npz \
        --out outputs/dataset_examples_check.json --plot-out outputs/dataset_examples
Exit status 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figstyle as FSM  # noqa: E402
from figstyle import FS, TEXT_WIDTH_IN, save_pdf, show_array, upsample_factor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "artifacts" / "figure_data" / "fig_dataset_examples.csv"
PANEL_REF = ROOT / "artifacts" / "tables" / "dataset_examples" / "panel_reference.csv"


def digest(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()).hexdigest()

FAMILIES = ["bridge", "gap", "missing_pattern", "particle", "scratch", "residue"]
FAM_TXT = {"bridge": "Bridge", "gap": "Gap", "missing_pattern": "Missing pattern", "particle": "Particle",
           "scratch": "Scratch", "residue": "Residue"}
LAYOUTS = [("line_space", "Line/space"), ("contact_hole", "Contact holes")]


def select(d) -> dict:
    """The article's selection rule: first field in archive order of the stated split, per layout and family."""
    pt, dt, sp = d["pattern_type"], d["defect_type"], d["split"]
    pick = {}
    for lay, _ in LAYOUTS:
        for fam in FAMILIES:
            split = "ood_test" if fam == "residue" else "train"
            idx = np.nonzero((pt == lay) & (dt == fam) & (sp == split))[0]
            assert idx.size, (lay, fam)
            pick[(lay, fam)] = int(idx[0])
    return pick


def fig_dataset_examples(d, pick: dict) -> list[dict]:
    """The article's drawing code. Returns, per image panel, the array drawn and the expected array."""
    sp = d["split"]
    hr_all, lr_all, dm_all = d["hr"], d["lr"], d["defect_mask"]
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 7.0))
    left, right = 0.11, 0.995
    gs = fig.add_gridspec(6, 6, left=left, right=right, top=0.955, bottom=0.01, hspace=0.08, wspace=0.06)
    pw = (right - left) * TEXT_WIDTH_IN / 6.3
    rows, panels = [], []
    for li, (lay, ltxt) in enumerate(LAYOUTS):
        for j, fam in enumerate(FAMILIES):
            k = pick[(lay, fam)]
            hr, lr, dm = hr_all[k], lr_all[k], dm_all[k].astype(bool)
            lo, hi = float(min(hr.min(), lr.min())), float(max(hr.max(), lr.max()))
            for r, (arr, cm, vmin, vmax) in enumerate(((hr, "gray", lo, hi), (lr, "gray", lo, hi),
                                                       (np.where(dm, 1.0, 0.0), "gray_r", 0, 1))):
                ax = fig.add_subplot(gs[li * 3 + r, j])
                im = show_array(ax, arr, pw, cmap=cm, vmin=vmin, vmax=vmax)
                panels.append({"layout": lay, "family": fam, "row": ["HR", "LR", "Mask"][r], "field": k,
                               "image": im, "expected": np.asarray(arr, dtype=np.float32), "width_in": pw,
                               "vmin": vmin, "vmax": vmax})
                if li == 0 and r == 0:
                    ax.set_title(FAM_TXT[fam], fontsize=FS, pad=3)
                if j == 0:
                    ax.set_ylabel(["HR", "LR", "Mask"][r], fontsize=FS, rotation=0, ha="right", va="center",
                                  labelpad=4)
            rows.append(dict(layout=lay, family=fam, split=str(sp[k]), archive_order_index=k,
                             defect_px=int(dm.sum()), hr_shape=str(hr.shape), lr_shape=str(lr.shape)))
        fig.text(0.008, gs[li * 3 + 1, 0].get_position(fig).y0 + gs[li * 3 + 1, 0].get_position(fig).height / 2,
                 ltxt, rotation=90, ha="left", va="center", fontsize=FS, fontweight="bold")
    pd.DataFrame(rows).to_csv(FSM.DATA_DIR / "fig_dataset_examples.csv", index=False)
    # read back what each panel holds before the figure is closed by save_pdf
    for p in panels:
        drawn = np.asarray(p["image"].get_array(), dtype=np.float32)
        k = upsample_factor(p["expected"].shape[1], p["width_in"])
        p["drawn_reduced"] = drawn[::k, ::k]
        p["drawn_is_blockwise"] = bool(np.array_equal(drawn, np.kron(p["drawn_reduced"],
                                                                      np.ones((k, k), dtype=np.float32))))
        p["clim"] = tuple(float(x) for x in p["image"].get_clim())
        del p["image"]
    save_pdf(fig, "fig_dataset_examples")
    return panels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--figure-data", type=Path, default=SHIPPED)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plot-out", type=Path, required=True)
    a = ap.parse_args()
    with a.figure_data.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    checks = []

    def chk(name: str, got, want) -> None:
        checks.append({"check": name, "generated": str(got), "figure_data": str(want), "ok": got == want})

    FSM.set_output(a.plot_out)
    with np.load(a.samples, allow_pickle=False) as s:
        d = {k: s[k] for k in ("pattern_type", "defect_type", "split", "defect_mask", "hr", "lr")}
    pt, dt, sp = d["pattern_type"].astype(str), d["defect_type"].astype(str), d["split"].astype(str)
    # 1. selection rule
    pick = select(d)
    chk("selection rule: listed fields (layout, family, position)",
        [(lay, fam, i) for (lay, fam), i in pick.items()],
        [(r["layout"], r["family"], int(r["archive_order_index"])) for r in rows])
    # 2. field metadata
    for r in rows:
        i = int(r["archive_order_index"])
        got = {"layout": pt[i], "family": dt[i], "split": sp[i], "defect_px": str(int((d["defect_mask"][i] > 0).sum())),
               "hr_shape": str(tuple(d["hr"][i].shape)), "lr_shape": str(tuple(d["lr"][i].shape))}
        for k, v in got.items():
            chk(f"field {i} {k}", v, r[k])
    # 2b. generated arrays against the archived arrays of the published figure
    with PANEL_REF.open(encoding="utf-8", newline="") as fh:
        ref = list(csv.DictReader(fh))
    chk("panel reference rows", len(ref), 3 * len(rows))
    for r in ref:
        x = d[r["array"]][int(r["archive_order_index"])]
        tag = f"field {r['archive_order_index']} {r['panel']}"
        chk(f"{tag} dtype and shape equal the archived array", (x.dtype.str, "x".join(map(str, x.shape))),
            (r["dtype"], r["shape"]))
        chk(f"{tag} generated array equals the archived array (digest)", digest(x), r["sha256"])
    # 3-4. redraw and panel contents
    panels = fig_dataset_examples(d, pick)
    chk("image panels drawn", len(panels), 36)
    for p in panels:
        tag = f"panel {p['layout']}|{p['family']}|{p['row']} (field {p['field']})"
        chk(f"{tag} raster is exact pixel blocks", p["drawn_is_blockwise"], True)
        chk(f"{tag} drawn array equals the generated array", bool(np.array_equal(p["drawn_reduced"], p["expected"])),
            True)
        chk(f"{tag} grey range", p["clim"], (float(p["vmin"]), float(p["vmax"])))
    # 5. figure data
    new = (a.plot_out / "figure_data" / "fig_dataset_examples.csv").read_bytes()
    chk("redrawn figure data identical to the shipped copy apart from line endings",
        new.replace(b"\r\n", b"\n") == a.figure_data.read_bytes().replace(b"\r\n", b"\n"), True)
    bad = [c for c in checks if not c["ok"]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"n_checks": len(checks), "n_failed": len(bad), "redrawn_figure":
                                 "fig_dataset_examples.pdf in the plot output folder (compare with the published "
                                 "figure)", "failed": bad, "checks": checks}, indent=1), encoding="utf-8")
    print(f"dataset examples: {len(checks)} checks, {len(bad)} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
