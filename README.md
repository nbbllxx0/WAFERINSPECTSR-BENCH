# WaferInspectSR-Bench

WaferInspectSR-Bench is the code and evidence companion of the manuscript
"Does super-resolution preserve defect evidence? A low-false-call benchmark for semiconductor inspection"
(Shaoliang Yang and Jun Wang), prepared for the *Journal of Micro/Nanopatterning, Materials, and Metrology* (JM3).

Preprint: https://arxiv.org/abs/2607.17401

The repository holds:

- the benchmark package (`src/waferinspectsr/`): synthetic data generator, degradation model, reconstruction and
  detector models, metrics and operating-point protocol;
- the training and evaluation entry points (`scripts/`) and their configurations (`configs/`);
- the evidence companion of the revised manuscript (`companion/`, `artifacts/`, `data_display_manifest.csv`): the
  frozen scorer, the derived artifacts behind every table and figure of the revised manuscript and its supplement,
  and the commands that regenerate or verify each of them;
- deterministic tests (`tests/`).

## Install

Python 3.10 or newer.

```bash
python -m pip install -e ".[dev,companion]"      # add ,jm3 for the DeepLabV3 path (torchvision)
pytest
```

## Check the revised manuscript's tables and figures

Run from the repository root. The checks need no GPU and no checkpoint; together they take a few minutes on a CPU.

```bash
# every display except the Carinthia-S preparation check (no download needed)
python companion/check_displays.py --out outputs/display_check
# every display, including the Carinthia-S preparation check against your download (see docs/CARINTHIA_S.md)
python companion/check_displays.py --out outputs/display_check --carinthia-root <folder> --carinthia-zip <data.zip>
```

This runs every command of `data_display_manifest.csv` and reports each display as passed or failed. Without the
Carinthia-S download, the preparation check is skipped and the external-populations table is reported as
`passed_external_part_not_run`; its staged table values are still checked. The commands can also be run one at a time:

```bash
# all-cut localised-hit bounds and strict-cut counts, regenerated from the sparse score records
python companion/regenerate_bounds.py --records artifacts/score_records --tables artifacts/tables/common_rate --out outputs/regenerated
# plotted values of the figures, against the staged result tables (for the fit figure: milestone means and selected points)
python companion/verify_figure_data.py --artifacts artifacts --out outputs/figure_data_check.json
# fit figure redrawn from every staged trajectory row; compare the redrawn page with the published figure
python companion/draw_fit_trajectories.py --out outputs/fit_trajectories
# numeric table values recomputed from the per-repetition or per-defect rows the release holds, and decision
# labels re-derived with the frozen rules (CONTENTS.md names the columns not checked); the optional label-coverage
# file lists every denoising decision label with the rule used to re-derive it
python companion/verify_tables.py --artifacts artifacts --out outputs/table_check.json --label-coverage outputs/denoising_label_coverage.csv
# image crops of the before/after figure and the galleries, against the generated benchmark and the score records,
# then the four image figures redrawn from the crops (needs the generated samples of the ten repetitions)
python companion/generate_benchmark.py --seeds 7,11,13,17,19,23,29,31,37,41 --out outputs/generated
python companion/check_illustrations.py --generated outputs/generated --records artifacts/score_records --out outputs/illustration_check.json
python companion/draw_plates.py --out outputs/plates
# dataset-examples figure: panel arrays against the archived arrays, then the figure redrawn
python companion/check_dataset_examples.py --samples outputs/generated/seed_7/samples.npz --out outputs/dataset_examples_check.json --plot-out outputs/dataset_examples
```

`data_display_manifest.csv` maps each table and figure to its command, its source rows, its staged inputs or
documented external download, and the expected output. `CONTENTS.md` lists the files and states what is and is not
reproduced.

## Data

- **Synthetic benchmark.** The generator rebuilds the benchmark samples of every repetition exactly:
  `python companion/generate_benchmark.py --seeds 7 --out data/generated` (see `REPRODUCIBILITY.md`).
  Generated data are not stored in the repository.
- **Carinthia-S** (external stress test) is used under CC BY 4.0 and is not redistributed. `docs/CARINTHIA_S.md`
  gives the credit, the licence, the download, the preparation changes and a check of a fresh download against the
  audited field list.

## Licence

The code is released under the MIT License (`LICENSE`). Carinthia-S and its parent dataset remain under their own
licence (CC BY 4.0). The entries in `artifacts/` derived from Carinthia-S (`artifacts/external_inputs/` and the
external-test tables in `artifacts/tables/external/`) are adapted material: they carry the credit, licence link and
list of changes in `docs/CARINTHIA_S.md`.

## Citation

```bibtex
@misc{yang2026superresolution,
  title = {Does Super-Resolution Preserve Defect Evidence? A Low-False-Call Benchmark for Semiconductor Inspection},
  author = {Yang, Shaoliang and Wang, Jun},
  year = {2026},
  eprint = {2607.17401},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  doi = {10.48550/arXiv.2607.17401},
  url = {https://arxiv.org/abs/2607.17401}
}
```
