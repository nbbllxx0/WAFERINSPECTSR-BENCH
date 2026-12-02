# Reproduction guide (JM3 manuscript)

This guide covers the benchmark code path. The revised manuscript's tables and figures are regenerated or verified
by the evidence companion (`README.md`, `data_display_manifest.csv`); what that covers, and what it does not, is
stated in `CONTENTS.md`.

## Reference environment

- Python 3.11
- PyTorch 2.11.0 with CUDA 12.8
- torchvision compatible with the installed PyTorch build
- NVIDIA GeForce RTX 5090 for neural training and inference timings

Other CPU or CUDA environments can run the code; run times depend on the hardware.

## Install

```bash
python -m pip install -e ".[dev,jm3,companion]"
pytest
```

## Synthetic benchmark

The manuscript configuration is `configs/jm3_manuscript.yaml`. The ten repetitions use seeds 7, 11, 13, 17, 19, 23,
29, 31, 37 and 41; each repetition has 304 fields of 256×256 pixels in fixed split roles (128 train, 32 validation,
16 clean calibration, 48 nominal test, 24 clean test, 24 weak test, 24 residue test and 8 unused).

```bash
python companion/generate_benchmark.py --seeds 7,11,13,17,19,23,29,31,37,41 --out data/generated --check-records artifacts/score_records
```

The generator is deterministic: for every repetition, the generated samples equal the samples used in the manuscript
array for array, and the generated test-field masks equal those stored in the score records.

## Training recipe of the models

The commands below are the training recipe of the models compared in the manuscript. They are documented so that the
recipe can be inspected and rerun. The checkpoints used in the manuscript are not distributed, and a rerun of these
commands is not claimed to reproduce them bit for bit.

```bash
seeds="7 11 13 17 19 23 29 31 37 41"
run=experiments/runs/seed_sweep

# per repetition: data generation, the deterministic image transforms, then 5-epoch SR-lite, the compact U-Net
# direct detector (low-resolution input) and the joint model
python scripts/run_seed_sweep.py --config configs/jm3_manuscript.yaml --seeds 7,11,13,17,19,23,29,31,37,41 --epochs 5 --matched-fpr 0.0003 --calibration-splits val_calib,clean_calib --output-dir $run --device cuda --positive-weight 64 --hallucination-weight 2 --prior-fusion geometric --prior-weight 0.5 --mc-samples 4

for seed in $seeds; do
  # NAF-style reconstruction network, 20 epochs
  python scripts/train_srlite_baseline.py --input $run/seed_$seed/data/samples.npz --output $run/seed_$seed/naf_sr.pt --architecture naf --epochs 20 --batch-size 4 --seed $seed --matched-fpr 0.0003 --calibration-splits val_calib --device cuda
  # DeepLabV3 direct detector, 20 epochs
  python scripts/train_detector_baseline.py --input $run/seed_$seed/data/samples.npz --output $run/seed_$seed/deeplabv3_detector_e20.pt --architecture deeplabv3 --epochs 20 --batch-size 4 --seed $seed --matched-fpr 0.0003 --calibration-splits val_calib,clean_calib --device cuda --positive-weight 64 --clean-weight 1 --edge-weight 0.1
done
```

Notes on the models of the revised manuscript:

- The joint model is called DPU-WaferSR in the code (`scripts/train_dpu_wafersr.py`). Its prior weight is a fixed
  setting (0.5); no script fits it.
- **NAF (refit).** The original trained-NAF weights are not available. The revised manuscript reports a refit of the
  NAF network with the 20-epoch recipe above, in every repetition, and labels it NAF (refit). The deterministic NAF
  heuristic among the image transforms is a separate method and is not a refit.
- **Archived direct-detection references.** The compact ASPP detector (low-resolution input) was trained with
  `scripts/train_detector_baseline.py --architecture aspp`, and the one-repetition PaDiM-style anomaly baseline on
  bicubic-enlarged features was run with `scripts/evaluate_padim_anomaly.py`. Their checkpoints and exact run
  settings are not part of this repository.
- **Longer fits.** The revised manuscript also reports SR-lite and NAF (refit) trained on a longer schedule, with the
  checkpoint selected on validation reconstruction error. Their training is not part of this repository.
- None of these checkpoints is distributed. The revised tables and figures that depend on them are reproduced from the
  derived artifacts of the evidence companion (sparse score records and verified result tables), not by retraining.

## Submission-era evaluation entry points

These commands run the evaluation path of the submitted manuscript on a locally trained run folder. The revised
manuscript's endpoints (common-rate localisation, false alarms, frozen-policy transfer) are computed by the frozen
scorer in `companion/scoring.py`.

```bash
run=experiments/runs/seed_sweep
python scripts/run_unified_protocol.py --run-dir $run --naf-dir $run --output-dir outputs/unified_protocol --device cuda
python scripts/sweep_matched_fpr_offline.py --run-dir $run --output-dir outputs/joint_model_transfer --device cuda
```

## Carinthia-S

See `docs/CARINTHIA_S.md` for the credit, the licence, the download and the preparation. After the download, check
the prepared fields against the audited field list of the revised analysis:

```bash
python companion/prepare_carinthia_s.py --root <extracted folder> --zip <data.zip> --report outputs/carinthia_s_check.json
```

**Revised external results.** The revised manuscript's Carinthia-S results (primary populations, score paths A, B
and C, and the separately labelled legacy rows) are verified from the staged per-policy results, not by rescoring:

```bash
python companion/verify_tables.py --artifacts artifacts --out outputs/table_check.json
python companion/verify_figure_data.py --artifacts artifacts --out outputs/figure_data_check.json
```

The primary analysis resizes the DeepLabV3 logits before the sigmoid (path C), uses exact forward calibration, and
excludes the one class-6 field whose class label and mask disagree (4,590 fields enter the false-positive rate,
4,364 the recall and 226 are verified clean). The scoring code of that analysis is not part of this repository.

**Historical scoring command (submitted manuscript only).** The command below is the external-test path of the
submitted manuscript. It applies the sigmoid before resizing the DeepLabV3 output, uses the legacy inverse threshold
and counts the discordant class-6 field (4,591 / 4,365 / 227 fields). It does not produce the revised primary
results. The supplement reports values of this historical computation separately and labels them as legacy values.

```bash
python scripts/run_external_transfer.py --csv <extracted folder>/carinthia-s.csv --root <extracted folder> --run-dir experiments/runs/seed_sweep --naf-dir experiments/runs/seed_sweep --policy-dir outputs/unified_protocol --output-dir outputs/external_transfer --device cuda
```

It applies frozen synthetic policies unchanged to the external images; it trains, recalibrates and selects nothing
on Carinthia-S. It needs locally trained checkpoints. A nonzero `--max-per-class` is for smoke tests only.
