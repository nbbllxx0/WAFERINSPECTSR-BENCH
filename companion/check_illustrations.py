"""Check the image crops behind the before/after figure and the three galleries.

The crops are shipped in artifacts/tables/illustrations/illustration_data.npz, with the case list and the cut,
call and outcome of every panel in illustration_manifest.json. This script checks every populated case against
inputs a reader can rebuild:

  generated benchmark (python companion/generate_benchmark.py ... --out outputs/generated):
    - layout, defect family and split of the field;
    - native LR, true HR, eligible-truth mask, valid clean region and clean ring crops (exact);
    - the defect-free HR render: the generator's random stream is replayed with and without the defect; the replay
      must reproduce the generated HR image and defect mask bit for bit (exact);
    - the bicubic reconstruction crop: release bicubic enlargement of the full generated LR field (exact);
    - the image residual |I - G2(I)| of bicubic and true HR (Gaussian sigma 2 on the full field; exact).
  shipped crops of the learned reconstructions (checkpoints are not distributed, so these images cannot be rebuilt):
    - their image residual is recomputed from the shipped image crop on the crop interior, 8 pixels from any crop
      edge that is not a field edge (the Gaussian support), and must agree to float32 rounding.
  sparse score records (artifacts/score_records; residual detector, nominal test fields, headline arms):
    - every crop pixel whose score is at or above the record floor is a record with the identical score, and no
      record inside the crop is missing (exact);
    - touch and localised hit of the panel's field at its strict or permissive cut, recomputed on the full field
      from the records with the frozen scorer.
  every panel:
    - the call crop equals the panel's cut applied to the shipped score crop (cut panels: score >= threshold;
      frozen-policy panels: release temperature then threshold);
    - the drawn call overlaps the drawn truth exactly when the panel is labelled as a touch.

Learned reconstructions, DeepLabV3, joint-model and second-detector score crops are shipped derived data: their
call and outcome labels are checked against them, but the scores themselves need the checkpoints.

Usage:
    python companion/check_illustrations.py --generated outputs/generated --records artifacts/score_records \
        --out outputs/illustration_check.json
Exit status 0 only if every check passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import scoring as S  # noqa: E402
from waferinspectsr import synthetic as SY  # noqa: E402
from waferinspectsr.degradation import upsample_lr  # noqa: E402
from waferinspectsr.image_ops import gaussian_filter as release_gaussian  # noqa: E402
from waferinspectsr.metrics import apply_temperature, threshold_mask  # noqa: E402

ILL = ROOT / "artifacts" / "tables" / "illustrations"
RECORD_ARMS = {"bicubic_reference", "sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long", "true_hr"}
CUT_SETTINGS = ("r3e-4_strict_fewest", "r3e-4_liberal_most")
FROZEN = "frozen_policy"
RING = (5.0, 12.0)            # clean ring: 5 to 12 pixels from the truth, inside the clean region
RES_SIGMA, RES_RADIUS = 2.0, 8  # image residual |I - G(I)|, Gaussian sigma 2 (scipy default truncation 4 sigma)
H = W = 256

checks: list[dict] = []


def chk(name: str, ok: bool, detail="") -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})


def residual_image(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32)
    return np.abs(a - ndimage.gaussian_filter(a, sigma=RES_SIGMA))


def ring_mask(truth: np.ndarray, clean: np.ndarray) -> np.ndarray:
    d = ndimage.distance_transform_edt(~truth)
    return (d >= RING[0]) & (d <= RING[1]) & clean


def replay_defect_free(pattern: str, defect: str, seed: int, split: str, severity: str) -> tuple:
    """Repeat the generator's random stream for one field, rendering it with and without its defect."""
    rng = np.random.default_rng(int(seed))
    if pattern == "line_space":
        image = SY._line_space_pattern(H, W, rng, split)
    elif pattern == "contact_hole":
        image = SY._contact_hole_pattern(H, W, rng, split)
    else:
        raise ValueError(pattern)
    before = image.copy()
    mask = np.zeros((H, W), dtype=bool)
    if defect not in {"none", "clean"}:
        SY._DEFECT_DRAWERS[defect](image, mask, rng)
        if severity == "weak":
            image[mask] = 0.72 * before[mask] + 0.28 * image[mask]
        elif severity == "ood":
            image[mask] = np.clip(0.55 * before[mask] + 0.45 * image[mask], 0.0, 1.0)
    noise = rng.normal(0.0, 0.01, (H, W)).astype(np.float32)
    hr = np.clip(release_gaussian(image, sigma=0.25).astype(np.float32) + noise, 0.0, 1.0)
    hr_clean = np.clip(release_gaussian(before, sigma=0.25).astype(np.float32) + noise, 0.0, 1.0)
    return hr, hr_clean, mask


def interior(crop: dict) -> tuple[slice, slice]:
    """Crop-interior window whose Gaussian support lies inside the crop (field edges need no margin)."""
    t, l, s = crop["top"], crop["left"], crop["side"]
    r0 = 0 if t == 0 else RES_RADIUS
    c0 = 0 if l == 0 else RES_RADIUS
    r1 = s if t + s == H else s - RES_RADIUS
    c1 = s if l + s == W else s - RES_RADIUS
    return slice(r0, r1), slice(c0, c1)


def load_records(records: Path, arm: str, rep: int):
    with np.load(records / f"scores_{arm}_r{rep}.npz") as z:
        rec = {k: z[k] for k in ("field", "y", "x", "score", "floor")}
    with np.load(records / f"masks_r{rep}.npz") as z:
        m = {k: z[k] for k in z.files}
    w = int(m["shape"][1])
    m["defect"] = np.unpackbits(m["defect_mask_packed"], axis=-1, count=w).astype(bool)
    m["clean"] = np.unpackbits(m["clean_mask_packed"], axis=-1, count=w).astype(bool)
    return rec, m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", type=Path, required=True, help="folder with seed_<rep>/samples.npz")
    ap.add_argument("--records", type=Path, default=ROOT / "artifacts" / "score_records")
    ap.add_argument("--illustrations", type=Path, default=ILL)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    man = json.loads((a.illustrations / "illustration_manifest.json").read_text(encoding="utf-8"))
    d = np.load(a.illustrations / "illustration_data.npz")
    keys_used: set[str] = set()
    samples: dict[int, dict] = {}
    n_cases = 0

    def g(prefix: str, k: str) -> np.ndarray:
        keys_used.add(f"{prefix}__{k}")
        return d[f"{prefix}__{k}"]

    for c in man["cases"]:
        if c.get("empty"):
            chk(f"{c['category']}: empty category has no crop", not any(k.startswith(c["case_id"] + "__") for k in d.files))
            continue
        n_cases += 1
        cid, p, rep, ai = c["case_id"], c["npz_prefix"], int(c["repetition"]), int(c["archive_index"])
        cr = c["crop"]
        sl = (slice(cr["top"], cr["top"] + cr["side"]), slice(cr["left"], cr["left"] + cr["side"]))
        lsl = (slice(cr["lr_top"], cr["lr_top"] + cr["lr_side"]), slice(cr["lr_left"], cr["lr_left"] + cr["lr_side"]))
        if rep not in samples:
            with np.load(a.generated / f"seed_{rep}" / "samples.npz", allow_pickle=False) as z:
                samples[rep] = {k: z[k] for k in ("hr", "lr", "defect_mask", "clean_mask", "pattern_type",
                                                  "defect_type", "split", "severity", "sample_seed")}
        s = samples[rep]
        f = c["field"]
        chk(f"{cid}: field layout, family and split", (str(s["pattern_type"][ai]), str(s["defect_type"][ai]),
                                                         str(s["split"][ai])) == (f["layout"], f["family"], f["split"]),
            [str(s["pattern_type"][ai]), str(s["defect_type"][ai]), str(s["split"][ai])])
        hr_full, lr_full = s["hr"][ai], s["lr"][ai]
        dm, cm = s["defect_mask"][ai], s["clean_mask"][ai] > 0
        truth = S.truth_labels(dm)[0] == 1
        chk(f"{cid}: native LR crop", np.array_equal(g(p, "lr"), lr_full[lsl]))
        chk(f"{cid}: true HR crop", np.array_equal(g(p, "hr"), hr_full[sl]))
        chk(f"{cid}: truth crop", np.array_equal(g(p, "truth"), truth[sl]))
        chk(f"{cid}: truth area equals the stated defect size", int(truth.sum()) == int(f["area_px"]),
            [int(truth.sum()), f["area_px"]])
        chk(f"{cid}: clean-region crop", np.array_equal(g(p, "clean_region"), cm[sl]))
        chk(f"{cid}: clean-ring crop", np.array_equal(g(p, "ring"), ring_mask(truth, cm)[sl]))
        hr_r, hr_clean, mask_r = replay_defect_free(str(s["pattern_type"][ai]), str(s["defect_type"][ai]),
                                                    int(s["sample_seed"][ai]), str(s["split"][ai]),
                                                    str(s["severity"][ai]))
        chk(f"{cid}: replay reproduces the generated HR image and mask",
            np.array_equal(hr_r, hr_full) and np.array_equal(mask_r, dm > 0))
        chk(f"{cid}: defect-free HR crop", np.array_equal(g(p, "hr_defect_free"), hr_clean[sl]))
        inner = interior(cr)
        need = dict(c["arms"])
        if c["category"] not in ("main_before_after", "counterexample_miss_without_attenuation"):
            need.setdefault("bicubic", ["residual", "bicubic_reference"])   # bicubic columns of the galleries
        for name, (det, arm) in need.items():
            tag = name.replace(":", "_")
            if det == "residual" and arm != "true_hr":
                img = g(p, f"{tag}__image")
                res = g(p, f"{tag}__residual_R")
                if arm == "bicubic_reference":
                    full = upsample_lr(lr_full, (H, W))
                    chk(f"{cid} {name}: bicubic crop from the generated LR", np.array_equal(img, full[sl]))
                    chk(f"{cid} {name}: image residual crop", np.array_equal(res, residual_image(full)[sl]))
                else:
                    diff = float(np.max(np.abs(res[inner] - residual_image(img)[inner])))
                    chk(f"{cid} {name}: image residual from the shipped reconstruction crop (interior)",
                        diff <= 1e-6, diff)
            elif det == "residual":
                chk(f"{cid} {name}: true-HR image residual crop",
                    np.array_equal(g(p, f"{tag}__residual_R"), residual_image(hr_full)[sl]))
            score = g(p, f"{tag}__score")
            in_records = det == "residual" and arm in RECORD_ARMS and f["split"] == "test"
            if in_records:
                rec, m = load_records(a.records, arm, rep)
                fi = int(np.nonzero(m["archive_index"] == ai)[0][0])
                sel = rec["field"].astype(int) == fi
                ry, rx, rs = rec["y"][sel].astype(int), rec["x"][sel].astype(int), rec["score"][sel]
                floor = np.float32(rec["floor"])
                win = (ry >= sl[0].start) & (ry < sl[0].stop) & (rx >= sl[1].start) & (rx < sl[1].stop)
                rebuilt = np.full(score.shape, -1.0, np.float32)
                rebuilt[ry[win] - sl[0].start, rx[win] - sl[1].start] = rs[win]
                above = score >= floor
                chk(f"{cid} {name}: score crop equals the score records above the floor",
                    np.array_equal(above, rebuilt >= 0) and np.array_equal(score[above], rebuilt[above]),
                    {"pixels_above_floor": int(above.sum()), "records_in_crop": int(win.sum())})
                full = np.zeros((H, W), np.float32)
                full[ry, rx] = rs
                fld = S.make_field(full, m["defect"][fi], m["clean"][fi])
                chk(f"{cid} {name}: records' defect and clean masks equal the generated field",
                    np.array_equal(m["defect"][fi], dm > 0) and np.array_equal(m["clean"][fi], cm))
            for st_name in (*CUT_SETTINGS, FROZEN):
                st = c["settings"].get(f"{name}|{st_name}")
                if st is None:
                    continue
                call = g(p, f"{tag}__call_{st_name}")
                if st_name == FROZEN:
                    expect = threshold_mask(apply_temperature(score, st["temperature"]), st["threshold_tempered"])
                elif st["tau_native"] is None:
                    expect = np.zeros(score.shape, bool)
                else:
                    expect = score >= np.float32(st["tau_native"])
                chk(f"{cid} {name} {st_name}: call crop equals the cut applied to the score crop",
                    np.array_equal(call, expect), int(np.sum(call != expect)))
                chk(f"{cid} {name} {st_name}: call overlaps the truth exactly when labelled a touch",
                    bool((call & g(p, "truth")).any()) == bool(st["touch"]))
                tc = g(p, "truth")
                if st.get("defect_score_median") is not None:
                    v = float(np.median(score[tc]))
                    chk(f"{cid} {name} {st_name}: printed defect-score median from the score crop",
                        v == st["defect_score_median"], [v, st["defect_score_median"]])
                if det == "residual" and st.get("raw_contrast") is not None:
                    res = g(p, f"{tag}__residual_R")
                    v = float(np.median(res[tc])) - float(np.median(res[g(p, "ring")]))
                    chk(f"{cid} {name} {st_name}: printed raw contrast from the residual and ring crops",
                        v == st["raw_contrast"], [v, st["raw_contrast"]])
                if in_records and st_name in CUT_SETTINGS and st["tau_native"] is not None:
                    tau = np.float32(st["tau_native"])
                    ev = S.evaluate_mask(fld, fld.score >= tau, S.PRED_MIN_AREA)
                    chk(f"{cid} {name} {st_name}: touch and hit recomputed on the full field from the records",
                        tau > floor and (ev.touches, ev.hits) == (st["touch"], st["hit"]),
                        {"recomputed": [ev.touches, ev.hits], "manifest": [st["touch"], st["hit"]],
                         "cut_above_floor": bool(tau > floor)})
    unused = sorted(set(d.files) - keys_used)
    chk("every shipped crop array is checked or drawn", not unused, unused[:20])
    bad = [x for x in checks if not x["ok"]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"cases": n_cases, "arrays": len(d.files), "n_checks": len(checks),
                                 "n_failed": len(bad), "failed": bad, "checks": checks}, indent=1, default=str),
                     encoding="utf-8")
    print(f"illustrations: {n_cases} cases, {len(checks)} checks, {len(bad)} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
