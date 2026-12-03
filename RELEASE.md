# Release notes

## 0.4.1-jm3

Adds the checks of two further analyses of the revised JM3 manuscript and makes one existing check independent of
line endings. No computation or staged result of 0.4.0-jm3 changed.

- **Second detector, pre-sigmoid rescoring (post hoc).** Ten derived per-repetition records and the three tables of
  the analysis (`artifacts/tables/second_detector_presigmoid/`), with a check that recomputes every table cell and
  decision label from the records and re-derives the sigmoid-score rows against the prespecified second-detector
  table (`companion/verify_presigmoid_rescore.py`; numpy and scipy only). `companion/check_displays.py` runs it as
  the display `par_second_detector_presigmoid`. The logits are not regenerated: the release distributes no detector
  weights or reconstructed images.
- **Supplementary signal table, all five parts.** Per-field normalizer rows, per-defect-component score rows and the
  printed values of the table (`artifacts/tables/signal_normalizer/`), with a check that recomputes every printed
  value from these rows and from the staged signal, fidelity and count rows (`companion/verify_signal_panels.py`;
  numpy and scipy only). `companion/check_displays.py` runs it under the display `tab_signal`. The per-field and
  per-component rows are derived data and are not regenerated: the release distributes no reconstructed images or
  full score maps.
- **Line endings.** The dataset-examples check compares the redrawn figure data with the shipped copy apart from line
  endings, so it gives the same result on every platform and git checkout setting.

## 0.4.0-jm3

Repository: https://github.com/nbbllxx0/WAFERINSPECTSR-BENCH

Companion release for the revised JM3 manuscript.

- **Labels.** Documentation, configuration and output-folder names now refer to the JM3 manuscript: the
  reproduction guide is `REPRODUCIBILITY.md`, the manuscript configuration is `configs/jm3_manuscript.yaml`
  (contents unchanged), the optional dependency group for the DeepLabV3 path is `jm3`, and the default run and output
  folders of `scripts/run_unified_protocol.py` and `scripts/run_external_transfer.py` are `experiments/runs/seed_sweep`,
  `outputs/unified_protocol` and `outputs/external_transfer`. No computation changed.
- **Evidence companion** (`companion/`, `artifacts/`, `data_display_manifest.csv`, `CONTENTS.md`):
  - the frozen scorer of the revised analysis (`companion/scoring.py`): image-macro clean-region false-positive rate,
    exact attainable rate levels with whole tie groups, the admissible cut set within ±10% of a target, one-to-one
    localised hits (IoU ≥ 0.10), touches, false alarms, and the paired decision rule;
  - sparse score records for the headline arms (bicubic, SR-lite archived and longer fit, NAF (refit) and its longer
    fit, true HR image), from which the all-cut localised-hit bounds and the strict-cut counts regenerate exactly;
  - the verified result tables and figure data behind every retained table and figure of the revised manuscript and
    supplement, with checks that recompute the numeric summary values of each table from the per-repetition or
    per-defect rows beneath it (the per-defect rows of the failure strata are in
    `artifacts/tables/strata/components.csv.gz`) and re-derive its decision and comparability labels with the frozen
    rules; `CONTENTS.md` names the columns that are not checked. The Track B frozen-policy table
    is recomputed column by column, and the Track B contrast labels by the frozen rule. The one-repetition PaDiM
    table is matched cell by cell to its rule and cut, with its qualifying clean-field counts recounted from the
    per-field record `artifacts/tables/track_b/padim_clean_fields.json`. The Carinthia-S population counts are
    recounted from the audited field list;
  - a table of the deterministic Track A baselines (nearest-neighbour, bilinear, Lanczos, Denoise+Lanczos, Wiener,
    sharpened, NAF heuristic) at both target rates (`artifacts/tables/common_rate/track_a_baselines_common_rate.csv`),
    recomputed cell by cell from the per-repetition count and localisation rows;
  - re-derivation of every decision label of the denoising table from its repetition rows with the rule that applies,
    including the Denoise+Lanczos minus Lanczos rows of the paired-bounds table and their hits-of-at-least-1-px
    sensitivity rows (`python companion/verify_tables.py ... --label-coverage <csv>` lists each label and its rule);
  - 95% limits compared on every summarised row, including rows whose ten repetition values are all equal;
  - the requested-subset pitch table is descriptive only: it carries estimates, 95% limits, sign counts and signs
    relative to the prespecified sets, and no verdict;
  - figure-data checks that compare the plotted values of each data figure with their source rows, including the
    level means and interval ends of the pitch figure's descriptive panels;
  - the image crops of the before/after figure and the three galleries (`artifacts/tables/illustrations/`), a check
    of the crops against the generated benchmark and the score records (`companion/check_illustrations.py`), and the
    article's drawing code to redraw those four figures from the crops (`companion/draw_plates.py`);
  - the article's drawing code to redraw the fit-trajectory figure from the staged trajectory rows
    (`companion/draw_fit_trajectories.py`); only its milestone means and selected points have an independent record;
  - a check that redraws the dataset-examples figure from the generated benchmark, after comparing its 36 panel
    arrays with reference digests of the archived arrays (`companion/check_dataset_examples.py`,
    `artifacts/tables/dataset_examples/panel_reference.csv`);
  - the audited Carinthia-S field list and a preparation script that checks a fresh download against it.
- **Guide.** `REPRODUCIBILITY.md` labels `scripts/run_external_transfer.py` as the submitted manuscript's historical
  external-test path; the revised external results are verified from the staged per-policy results.
- **Data.** The release still redistributes no third-party images and no model checkpoint. Carinthia-S is credited
  under CC BY 4.0 in `docs/CARINTHIA_S.md`.

## 0.3.0

Code release of the benchmark package, training and evaluation entry points, unified fixed-detector and
operating-policy evaluation, external SEM stress code and deterministic tests.
