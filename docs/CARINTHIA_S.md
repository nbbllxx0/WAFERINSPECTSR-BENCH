# Carinthia-S: credit, licence, download and preparation

## Credit and licence

The external stress test uses **Carinthia-S** (Corinna Kofler and Vahidin Hasić, *Carinthia-S dataset*, Zenodo,
2025, https://doi.org/10.5281/zenodo.16895427), which is derived from the **Carinthia dataset** (Corinna Kofler,
Sabrina Strauß, Anja Zernig, Ernesto Lazaro Garcia, Michael Boxleitner, Beatrix Mayr, Isabell Dicillia-Kovatsch and
Claudia Anna Dohr, *Carinthia dataset*, version carinthia-v1.0.3, Zenodo, 2024, https://doi.org/10.5281/zenodo.10696644).

Both datasets are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/). This repository does not redistribute their images or masks.

## Changes made for the stress test

- Images were converted to 8-bit grayscale and resized to 256×256 pixels (bicubic).
- Masks were resized to 256×256 pixels (nearest neighbour) and binarised (> 0). The valid clean region of a field is
  the complement of its mask dilated by three pixels.
- The 128×128 low-resolution inputs were formed digitally from the 256×256 images (bicubic) and scaled to [0, 1]; they
  are not separate acquisitions.
- One field whose source class (no defect) disagrees with its non-empty mask is excluded from the primary endpoints.
  It is kept only in the labelled sensitivity analysis that uses the historical membership.
- No model was trained, recalibrated or tuned on Carinthia-S.

## Download

1. Download `data.zip` from https://zenodo.org/records/16895427 (139,225,942 bytes; MD5
   `3a41242574635cf1302fab15accb7730`, as listed on the record).
2. Extract it. The extracted folder that holds `carinthia-s.csv`, `images/` and `masks/` is the `--root` below.

## Prepare and check

```bash
python companion/prepare_carinthia_s.py --root <extracted folder> --zip <path to data.zip> --report outputs/carinthia_s_check.json
```

The script applies the preparation above to all 4,591 records and checks each one against
`artifacts/external_inputs/carinthia_s_fields.csv` (field identifier, source class, SHA-256 digest of the prepared
256×256 image, mask and clean-region pixel counts). It then reports the primary populations:

| Endpoint | Fields | Pixels |
|---|---|---|
| Clean-region false-positive rate | 4,590 | 290,309,576 clean-region pixels |
| Mask-positive image recall | 4,364 | 7,778,722 defect pixels |
| Verified-clean fields (crop calls, false alarms) | 226 | 14,811,136 pixels |
| Class-macro recall, classes 1–5 | 55 / 8 / 4,008 / 289 / 4 | |

Add `--out prepared.npz` to keep the prepared arrays. Scoring them needs the synthetic-trained
checkpoints, which are not distributed (`CONTENTS.md`). The external table and figure of the revised manuscript are
verified from their per-policy endpoint rows (`data_display_manifest.csv`).
