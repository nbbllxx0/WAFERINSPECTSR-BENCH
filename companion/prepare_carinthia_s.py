"""Prepare a downloaded copy of Carinthia-S as in the external test, and check it against the audited field list.

Carinthia-S is not redistributed here; see docs/CARINTHIA_S.md for the download. The preparation is the one in
scripts/run_external_transfer.py (load_arrays): each image is converted to 8-bit grayscale and resized to 256x256
(bicubic); each mask is resized to 256x256 (nearest neighbour) and thresholded at > 0; the valid clean region is the
complement of the mask dilated by three pixels; the 128x128 low-resolution input is formed digitally from the
256x256 image (bicubic) and scaled to [0, 1].

Every record of carinthia-s.csv is checked against artifacts/external_inputs/carinthia_s_fields.csv: field identifier,
source class, the SHA-256 digest of the prepared 256x256 image, and the mask and clean-region pixel counts. The
script then reports the primary and legacy memberships (field and pixel counts per endpoint) and compares the primary
field and pixel counts, summed from the pixel counts measured on the download, with the retained denominator table
(artifacts/tables/external/endpoint_denominators.csv).

Usage (ROOT is the extracted deposit folder holding carinthia-s.csv, images/ and masks/):
    python companion/prepare_carinthia_s.py --root ROOT [--zip DATA_ZIP] [--out prepared.npz] --report report.json
Exit status 0 only if every record matches.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waferinspectsr.image_ops import binary_dilation  # noqa: E402

HR = 256
ZENODO_MD5 = "3a41242574635cf1302fab15accb7730"      # data.zip of record 10.5281/zenodo.16895427
FIELDS = Path(__file__).resolve().parents[1] / "artifacts" / "external_inputs" / "carinthia_s_fields.csv"
DENOMINATORS = Path(__file__).resolve().parents[1] / "artifacts" / "tables" / "external" / "endpoint_denominators.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--zip", type=Path, default=None, help="optional: the downloaded data.zip, to check its MD5")
    ap.add_argument("--fields", type=Path, default=FIELDS)
    ap.add_argument("--denominators", type=Path, default=DENOMINATORS)
    ap.add_argument("--out", type=Path, default=None, help="optional: write the prepared arrays")
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args()
    rep: dict = {}
    if a.zip is not None:
        h = hashlib.md5()
        with a.zip.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        rep["zip_md5_matches_zenodo_record"] = h.hexdigest() == ZENODO_MD5
    with (a.root / "carinthia-s.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    with a.fields.open(encoding="utf-8", newline="") as fh:
        fields = list(csv.DictReader(fh))
    problems = []
    if len(rows) != len(fields):
        problems.append(f"{len(rows)} records in carinthia-s.csv, {len(fields)} in the field list")
    n = min(len(rows), len(fields))
    lr = np.zeros((n, HR // 2, HR // 2), np.float32) if a.out else None
    hr = np.zeros((n, HR, HR), np.uint8) if a.out else None
    dpk = np.zeros((n, HR, HR // 8), np.uint8) if a.out else None
    cpk = np.zeros((n, HR, HR // 8), np.uint8) if a.out else None
    measured: dict[int, tuple[int, int]] = {}     # record -> (mask pixels, clean-region pixels) measured on the download
    for i in range(n):
        r, f = rows[i], fields[i]
        if Path(r["image_path"]).stem != f["field_id"] or int(r["label"]) != int(f["source_class"]):
            problems.append(f"record {i}: identifier or class differs from the field list")
            continue
        image = Image.open(a.root / r["image_path"]).convert("L").resize((HR, HR), Image.Resampling.BICUBIC)
        mask = Image.open(a.root / r["mask_path"]).convert("L").resize((HR, HR), Image.Resampling.NEAREST)
        g = np.asarray(image, dtype=np.uint8)
        d = np.asarray(mask, dtype=np.uint8) > 0
        c = ~binary_dilation(d, iterations=3)
        measured[i] = (int(d.sum()), int(c.sum()))
        if hashlib.sha256(g.tobytes()).hexdigest() != f["image256_sha256"]:
            problems.append(f"record {i}: prepared image differs from the audited one")
        if int(d.sum()) != int(f["mask256_positive_px"]) or int(c.sum()) != int(f["clean256_px"]):
            problems.append(f"record {i}: mask or clean-region pixel count differs")
        if a.out:
            small = image.resize((HR // 2, HR // 2), Image.Resampling.BICUBIC)
            lr[i], hr[i] = np.asarray(small, dtype=np.float32) / 255.0, g
            dpk[i], cpk[i] = np.packbits(d, axis=-1), np.packbits(c, axis=-1)
    flag = lambda k: np.array([x[k] == "1" for x in fields])                       # noqa: E731
    px = lambda k, sel: int(sum(int(x[k]) for x, s in zip(fields, sel) if s))      # noqa: E731
    fpr, rec, vc = flag("primary_global_fpr"), flag("primary_image_recall"), flag("primary_verified_clean_calls_alarms")
    cls = {}
    for x in fields:
        if x["primary_class_macro_class"]:
            cls[x["primary_class_macro_class"]] = cls.get(x["primary_class_macro_class"], 0) + 1
    rep.update({
        "records": len(rows), "records_matching": n - len(problems), "problems": problems[:50],
        "n_problems": len(problems),
        "primary": {"fpr_fields": int(fpr.sum()), "fpr_clean_region_pixels": px("clean256_px", fpr),
                    "recall_fields": int(rec.sum()), "recall_defect_pixels": px("mask256_positive_px", rec),
                    "verified_clean_fields": int(vc.sum()), "verified_clean_pixels": px("clean256_px", vc),
                    "class_macro_fields_by_class": dict(sorted(cls.items()))},
        "excluded_from_primary": [{"field_id": x["field_id"], "source_class": x["source_class"],
                                   "reason": x["exclusion_reason"]} for x in fields if x["primary_role"].startswith("excluded")],
        "legacy": {"fpr_fields": int(flag("legacy_fpr").sum()), "recall_fields": int(flag("legacy_image_recall_mask_only").sum()),
                   "clean_fields": int(flag("legacy_clean_calls_class_only").sum())},
    })
    # primary populations from the measured pixel counts, against the retained denominator table
    with a.denominators.open(encoding="utf-8", newline="") as fh:
        den = {(x["endpoint"], x["membership"]): x for x in csv.DictReader(fh)}
    msum = lambda sel, j: sum(measured[i][j] for i in range(n) if sel[i] and i in measured)   # noqa: E731
    comp = {"global clean-region FPR": (int(fpr[:n].sum()), msum(fpr, 1)),
            "mask-positive image recall": (int(rec[:n].sum()), msum(rec, 0)),
            "verified-clean crop calls and false alarms": (int(vc[:n].sum()), msum(vc, 1))}
    for k, v in sorted(cls.items()):
        comp[f"class-macro recall, class {int(float(k))}"] = (v, None)
    den_cmp = {}
    for ep, (nf, npx) in comp.items():
        row = den.get((ep, "primary"))
        ok = row is not None and int(row["fields"]) == nf and (npx is None or int(row["pixels"]) == npx)
        den_cmp[ep] = {"fields": nf, "pixels_measured": npx, "table_fields": row and int(row["fields"]),
                       "table_pixels": row and (int(row["pixels"]) if row["pixels"] else None), "match": ok}
    rep["primary_vs_denominator_table"] = den_cmp
    rep["denominator_table_matches"] = all(v["match"] for v in den_cmp.values()) and len(measured) == len(fields)
    rep["all_match"] = (not problems and rep.get("zip_md5_matches_zenodo_record", True)
                        and rep["denominator_table_matches"])
    if a.out and not problems:
        np.savez_compressed(a.out, lr=lr, hr=hr, defect_packed=dpk, clean_packed=cpk,
                            field_id=np.array([x["field_id"] for x in fields[:n]]),
                            labels=np.array([int(x["source_class"]) for x in fields[:n]], np.int16))
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("records", "n_problems", "primary", "denominator_table_matches",
                                          "all_match")}))
    sys.exit(0 if rep["all_match"] else 1)


if __name__ == "__main__":
    main()
