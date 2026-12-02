"""Write the sparse score records behind the all-cut localised-hit bounds.

Needs the full detector score maps and the archived benchmark samples, which this companion does not ship.
It is included so that the records can be rebuilt by anyone who holds those inputs. Readers who only want to
check the published bounds use regenerate_bounds.py on the shipped records.

For each arm and repetition, the records hold every pixel of the 48 nominal and 24 clean test fields, in any
region (defect, three-pixel excluded band or clean region), whose clipped score is at or above the floor

    floor = min over the two main targets (3e-4, 1e-4) of v[kmax + 1],

where v are the distinct clean-region values of the nominal fields (descending) and kmax is the last rate level
of the admissible set (scoring.bracket). Every cut the frozen rule uses at either target (strict and liberal
bracket ends, every cut of the admissible sweep, and the exact-level ranges of both levels) lies strictly above
this floor, and the floor level itself is kept so that the rate levels down to it are exact.

Each pixel is stored with its field, row, column and exact native float32 score, so tie groups are preserved.
Per repetition, one mask file holds the fields' split, archive index, defect mask, valid clean-region mask,
eligible-truth component labels and clean-pixel denominators.

Usage (paths are user-supplied):
    python companion/export_score_records.py --maps-dir <dir with ARM/r<REP>.npz> \
        --samples-dir <dir with seed_<REP>/data/samples.npz> --out artifacts/score_records
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring as S  # noqa: E402

ARMS = ("bicubic_reference", "sr_lite", "sr_lite_long", "naf_refit", "naf_refit_long", "true_hr")
SPLITS = ("test", "clean_test")          # nominal and clean test fields
TARGETS = (S.PRIMARY_TARGET, S.SENSITIVITY_TARGET)


def bracket_record(br: S.Bracket) -> dict:
    return {"target": br.target, "strict_rate": br.strict_rate, "strict_tau": br.strict_tau,
            "liberal_rate": br.liberal_rate, "liberal_tau": br.liberal_tau, "outside_tolerance": br.outside_tolerance,
            "tau_hi": br.tau_hi, "tau_lo_exclusive": br.tau_lo_exclusive, "zero_rate_admissible": br.zero_rate_admissible}


def load_rep_masks(samples_path: Path, ai: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(samples_path) as z:
        split = z["split"].astype(str)
        dm = z["defect_mask"][ai]
        cm = z["clean_mask"][ai]
    return split, dm, cm


def export_rep(rep: int, maps_dir: Path, samples_dir: Path, out: Path) -> dict:
    ref_ai = None
    rec: dict = {"repetition": rep, "arms": {}}
    split_s = dm = cm = None
    for arm in ARMS:
        with np.load(maps_dir / arm / f"r{rep}.npz") as z:
            sp = z["split"].astype(str)
            ai_all = z["archive_index"].astype(np.int64)
            sel = np.nonzero(np.isin(sp, SPLITS))[0]
            maps = z["maps"][sel]
        ai, sp = ai_all[sel], sp[sel]
        if ref_ai is None:
            ref_ai, ref_sp = ai, sp
            split_s, dm, cm = load_rep_masks(samples_dir / f"seed_{rep}" / "data" / "samples.npz", ai)
            if not np.array_equal(split_s[ai], sp):
                raise SystemExit(f"r{rep}: map split labels differ from the samples file")
            fields_m = [S.make_field(np.zeros(dm[i].shape, np.float32), dm[i], cm[i]) for i in range(ai.size)]
            n_clean = np.array([f.n_clean for f in fields_m], dtype=np.int64)
            tl_f, tl_y, tl_x, tl_l = [], [], [], []
            for i, f in enumerate(fields_m):
                yy, xx = np.nonzero(f.tlab)
                tl_f.append(np.full(yy.size, i, np.int16))
                tl_y.append(yy.astype(np.int16))
                tl_x.append(xx.astype(np.int16))
                tl_l.append(f.tlab[yy, xx].astype(np.int16))
            np.savez_compressed(
                out / f"masks_r{rep}.npz", repetition=np.int64(rep), archive_index=ai.astype(np.int64),
                is_nominal=(sp == "test"), shape=np.array(dm.shape[1:], np.int64),
                defect_mask_packed=np.packbits(dm > 0, axis=-1), clean_mask_packed=np.packbits(cm > 0, axis=-1),
                n_clean=n_clean, truth_field=np.concatenate(tl_f), truth_y=np.concatenate(tl_y),
                truth_x=np.concatenate(tl_x), truth_label=np.concatenate(tl_l),
                n_truth=np.array([f.n_truth for f in fields_m], np.int64))
        elif not (np.array_equal(ai, ref_ai) and np.array_equal(sp, ref_sp)):
            raise SystemExit(f"r{rep} {arm}: field order differs from the first arm")
        fields = [S.make_field(maps[i], dm[i], cm[i]) for i in range(ai.size)]
        nom = [fields[i] for i in range(ai.size) if sp[i] == "test"]
        lv = S.rate_levels(nom)
        brs = [S.bracket(lv, t) for t in TARGETS]
        lows = [br.tau_lo_exclusive for br in brs]
        floor = float(min(lows))
        if not np.isfinite(floor) or floor <= 0.0:
            raise SystemExit(f"r{rep} {arm}: floor {floor} is not a positive score; records would not be sparse-exact")
        fl = np.float32(floor)
        pf, py, px, ps = [], [], [], []
        for i, f in enumerate(fields):
            yy, xx = np.nonzero(f.score >= fl)
            pf.append(np.full(yy.size, i, np.uint8))
            py.append(yy.astype(np.uint8))
            px.append(xx.astype(np.uint8))
            ps.append(np.asarray(maps[i], np.float32)[yy, xx])     # exact native score (maps lie in [0, 1])
        score = np.concatenate(ps)
        np.savez_compressed(out / f"scores_{arm}_r{rep}.npz", repetition=np.int64(rep), arm=np.array(arm),
                            floor=fl, field=np.concatenate(pf), y=np.concatenate(py), x=np.concatenate(px),
                            score=score)
        rec["arms"][arm] = {"floor": floor, "n_records": int(score.size),
                            "native_min": float(np.min(maps)), "native_max": float(np.max(maps)),
                            "brackets_full_maps": {f"{t:.0e}": bracket_record(b) for t, b in zip(TARGETS, brs)}}
        print(f"r{rep} {arm}: floor {floor:.7g}, {score.size} records", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps-dir", type=Path, required=True)
    ap.add_argument("--samples-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", default=",".join(str(r) for r in S.REPETITIONS))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recs = [export_rep(int(r), a.maps_dir, a.samples_dir, a.out) for r in a.reps.split(",")]
    (a.out / "export_record.json").write_text(json.dumps({"arms": list(ARMS), "splits": list(SPLITS),
                                                         "targets": list(TARGETS), "repetitions": recs}, indent=1))


if __name__ == "__main__":
    main()
