# Contents and reproduction scope

## What the companion reproduces

| Display group | Route | Inputs in this repository |
|---|---|---|
| Common-rate localised hits and touches, all-cut paired hit bounds, two-schedule decisions (headline) | **Regenerated** from the sparse score records with the frozen scorer, then compared with the staged tables. In the common-rate figure, the touch bounds are recounted from the staged per-repetition localisation rows (whose strict-end values regenerate from the records), and the nine-target curves are verified against the staged per-repetition rows, not regenerated | `artifacts/score_records/`, `artifacts/tables/common_rate/` |
| Supplementary signal table, parts (a)-(e): residual contrast and PSNR, detector-score summaries, per-image normalizer, post hoc score decomposition, classical transforms with strict-cut localisations | **Verified from derived rows; printed values compared**: every printed value of the five parts (205 cells, transcribed in `table_s7_displayed.csv`) is recomputed and must equal the printed text after rounding to the printed decimals. Parts (a) and (b), and the score and contrast columns of the learned and true-HR rows of part (e), are recomputed from the per-repetition signal and fidelity rows. The normalizer (c), the decomposition (d) and the classical-transform columns of (e) are recomputed from per-field normalizers and per-defect-component score summaries (repetition medians, then means and paired 95% t-limits; the factor is the repetition mean of the median per-field ratio to bicubic). The localisations of (e) are summed from the per-repetition strict-cut count rows. The component rows are tied to the signal rows: for the six headline arms their repetition medians of the defect score, clean 99.97th percentile and ratio equal the signal rows. **Not regenerated**: the per-field normalizers, the per-component scores and the scores rescored with the bicubic normalizer of the same field are derived data. For the learned reconstructions they need the reconstructed images and full score maps, which the release does not distribute; for bicubic and the classical transforms the images can be rebuilt with the generator and `src/`, but this check does not rerun the detector on them. The check therefore establishes that the printed values follow from these rows, not that the rows follow from the images. The normalizer, decomposition and classical-transform analyses are descriptive (post hoc) | `artifacts/tables/signal_normalizer/`, `artifacts/tables/common_rate/` |
| Every other retained table of the main text and supplement | **Verified**: the summary values of each table are recomputed from the rows beneath them that the release holds and compared with the staged table: per-repetition rows (sums, means, population SDs, minima, maxima, 95% t-limits on every row, zero-variance rows included, sign counts) or, for the failure strata, the weak and residue rows and the joint-model alarms, per-defect rows (counts, repetition-cluster bootstrap 95% intervals with the analysis's fixed generator, attained rates). Decision and comparability labels are re-derived with the frozen rules (Track B contrast labels, pitch-study verdicts and robustness flags of the prespecified sets, strata report labels, and every decision label of the denoising table: 123 labels of its four display rules and its 10 further sensitivity and statement labels, each from its repetition rows with the paired-interval, admissible-hit-bound, touch-bound, rare-count, image-domain or statement rule that applies; and the ten Denoise+Lanczos minus Lanczos rows of the paired-bounds table, including the two hits-of-at-least-1-px sensitivity rows, each recomputed from its repetition rows with its label re-derived). The requested-subset pitch table is descriptive and carries no verdict: its means, 95% limits (every row), sign counts and signs relative to the primary and second sets are recomputed. The deterministic Track A baseline table is recomputed cell by cell from the per-repetition count and localisation rows. The Track B frozen-policy table is recomputed column by column (feasibility, selection fallbacks, nominal and clean-test FPR, hits, touches, eligible truths, crop calls). The one-repetition PaDiM table has no repetitions to summarise: each of its cells is matched to its own rule and cut in the one-repetition record and the repetition-7 count rows, and its qualifying clean-field counts are recounted from the per-field record of the same cut. Not checked: descriptive text and provenance columns (arm labels, notes, rule descriptions, source references), the blocks-per-repetition column of the requested-subset pitch table, for which the release holds no per-block rows, the undefined-component counts of the denoising score ratio, for which the release holds no per-component rows (the label rule for undefined values is checked), and the bracket-width count of the four weak-field Denoise+Lanczos minus Lanczos paired-bounds rows, for which the release holds no weak bracket widths (it enters no rule) | `artifacts/tables/` |
| Every data figure except the fit figure | **Verified**: the plotted values in each figure-data file are compared with their source rows, including every per-policy point of the external-transfer figure, the level means and interval ends of the pitch figure's descriptive panels, and the marker-fill flags of the common-rate curves; points drawn directly from a staged per-repetition table are those rows | `artifacts/figure_data/`, `artifacts/tables/` |
| Fit-trajectory figure | **Partly verified, redrawn**: the selected-epoch counts, the mean losses at the five milestone epochs and every selected point are checked against the fit record and the per-repetition table. The figure is redrawn from the staged trajectory rows with the article's drawing code, and every drawn line is shown to hold all of its rows. Losses at the other epochs have no independent record in the release; compare the redrawn page with the published figure | `artifacts/tables/fit/`, `artifacts/figure_data/fig_fit_trajectories.csv` |
| Before/after figure and the three galleries (image plates) | **Crops checked, figures redrawn**: native LR, true HR, defect-free HR, bicubic image, truth, clean-region and ring crops, and the bicubic and true-HR residuals, are recomputed from the generated benchmark; headline-arm score crops are compared with the score records, and touch and hit are recomputed from them; every call crop is compared with its cut applied to the score crop; the plates are then redrawn from the crops with the article's drawing code and their figure data compared with the shipped copies. Learned-reconstruction, DeepLabV3, joint-model and second-detector crops are shipped derived data (no checkpoints): their calls and printed values are checked against them | `artifacts/tables/illustrations/`, `artifacts/score_records/`, `configs/jm3_manuscript.yaml` |
| Dataset-examples figure; masks of the score records | **Regenerated and redrawn**: the deterministic benchmark generator rebuilds the fields and the masks of the score records; the HR, LR and mask arrays of the 36 figure panels are compared with reference digests of the archived arrays the published figure was drawn from; the figure is redrawn from the generated arrays with the article's drawing code, and its figure data are compared with the shipped copy | `configs/jm3_manuscript.yaml`, `artifacts/tables/dataset_examples/panel_reference.csv` |
| Second detector, pre-sigmoid rescoring (post hoc; supplementary paragraph) | **Verified from derived records**: every cell of the three tables (attained-rate comparability, paired bounds and two-schedule decisions for both score domains; strict-cut sums; ties and saturation) and every decision label is recomputed from the ten per-repetition records, and the sigmoid-score rows are re-derived against the prespecified second-detector table. The logits are not regenerated: that needs the trained second-detector weights and the reconstructed images, which the release does not distribute. The records state that the original run reproduced the stored sigmoid maps and the prespecified result; the check requires those statements and cannot re-establish them | `artifacts/tables/second_detector_presigmoid/`, `artifacts/tables/second_detector/det2_paired_bounds.csv` |
| Carinthia-S populations | **Verified, then checked** after the user downloads the deposit: every field and pixel count of the denominator table is recounted from the audited per-field list; after the download, every prepared field is checked against its audited digest and pixel counts, and the primary field and pixel counts summed from the measured masks are compared with the denominator table. The revised external results are verified from the staged per-policy results; they are not rescored here | `artifacts/external_inputs/carinthia_s_fields.csv`, download (`docs/CARINTHIA_S.md`) |
| Pipeline, calibration-protocol and architecture schematics | No data | none |

`data_display_manifest.csv` gives, for each display, its command, its source rows, its inputs and the expected output.
`python companion/check_displays.py --out outputs/display_check` runs all of them except the Carinthia-S preparation
check, which runs only when the download location is given (`--carinthia-root`, `--carinthia-zip`).

The staged tables are byte-identical copies of the verified analysis outputs, except that two external-test tables
omit the rows of an unreported sensitivity subset, the fit-analysis record keeps only its analysis
results (values unchanged), the requested-subset pitch table omits its verdict columns (values unchanged), the
deterministic Track A baseline table is an extract of the staged count and localisation rows, and the per-field and
per-component rows of the signal table (`artifacts/tables/signal_normalizer/`) keep only the columns that table uses
(values copied as text, unchanged); `table_s7_displayed.csv` transcribes the printed values of that table. Some tables carry a provenance column or field (for example
`source`) naming the analysis stage and plan section that produced a row; these names refer to the authors' internal
workflow and are kept so that the copies stay identical to the verified results.

## Score records (all-cut bounds)

For each headline arm (bicubic, SR-lite archived and longer fit, NAF (refit) and its longer fit, true HR image) and
each of the ten repetitions, `scores_<arm>_r<rep>.npz` holds every pixel of the 48 nominal and 24 clean test fields,
in any region including the three-pixel band excluded from the clean region, whose score is at or above the lowest
threshold of any cut the frozen rule uses at either target (3e-4 or 1e-4): bracket ends, every cut of the admissible
sweep and the exact-level ranges. Each pixel is stored with its field, row, column and exact native score, so tie
groups are preserved. `masks_r<rep>.npz` holds, per field, the defect mask, the eligible-truth components, the
valid clean-region mask and the clean-pixel denominator. `companion/regenerate_bounds.py` rebuilds every cut from
these records alone. `companion/export_score_records.py` documents how the records were cut from the full score
maps, which are not distributed.

## What is not included, and why

- **Model checkpoints and full detector score maps.** Not distributed. The headline bounds regenerate from the sparse
  score records; the other displays are verified from their per-repetition result rows or, for the failure strata
  and the signal table, from per-defect, per-component and per-field rows, which are not themselves regenerated.
- **Training replay.** The repository documents the training recipe of the submitted models (`REPRODUCIBILITY.md`),
  but rerunning it is not claimed to reproduce the manuscript's checkpoints. The refit of the NAF network and the
  longer fits of the revised manuscript are not replayed here.
- **Images.** Generated synthetic samples are rebuilt by the generator. Only the small crops drawn in the image
  plates are shipped (`artifacts/tables/illustrations/illustration_data.npz`). Carinthia-S images and masks are not
  redistributed; `docs/CARINTHIA_S.md` documents the download, credit, licence and preparation.
- **Carinthia-S rescoring.** The scoring code of the revised external analysis is not included; its results are
  verified from the staged per-policy rows. `scripts/run_external_transfer.py` is the submitted manuscript's
  historical path (`REPRODUCIBILITY.md`).
- **Manuscript sources, built manuscript files and figure files** are not part of the repository.

## Software

The checks were run with Python 3.12, NumPy 2.4, SciPy 1.17 and pandas 3.0 (CPU only). The generator was run with
Python 3.11 and NumPy 2.3. They need no GPU. The image plates were redrawn with matplotlib 3.10, PyMuPDF 1.28 and the
Arial font; with other versions or fonts the drawn pages can differ slightly, and the figure-data comparison of
`companion/draw_plates.py` remains the check.

## Size of the score artifact

- 60 score-record files and 10 mask files: 955,412 bytes in total (0.91 MiB).
- 190,889 recorded pixels over 6 arms, 10 repetitions and 72 fields each.

## File inventory

| Folder | Files | Bytes |
|---|---|---|
| `.gitignore` | 1 | 290 |
| `LICENSE` | 1 | 1,111 |
| `README.md` | 1 | 5,521 |
| `RELEASE.md` | 1 | 6,536 |
| `REPRODUCIBILITY.md` | 1 | 6,977 |
| `artifacts/external_inputs` | 1 | 732,034 |
| `artifacts/figure_data` | 13 | 42,566 |
| `artifacts/score_records` | 71 | 1,015,773 |
| `artifacts/tables` | 78 | 19,729,202 |
| `companion` | 15 | 325,037 |
| `configs` | 6 | 7,822 |
| `data_display_manifest.csv` | 1 | 34,236 |
| `docs` | 1 | 2,848 |
| `environment.yml` | 1 | 247 |
| `pyproject.toml` | 1 | 657 |
| `scripts` | 30 | 266,746 |
| `src` | 12 | 108,788 |
| `tests` | 5 | 14,315 |
| **total** | **240** | **22,300,706** |
