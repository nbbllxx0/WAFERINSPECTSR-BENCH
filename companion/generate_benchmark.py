"""Generate the synthetic benchmark samples of one or more repetitions with the manuscript configuration.

The manuscript configuration (configs/jm3_manuscript.yaml) is used with each repetition's seed; nothing else changes.
The ten repetitions of the manuscript use seeds 7, 11, 13, 17, 19, 23, 29, 31, 37 and 41. Each repetition is written
to OUT/seed_<seed>/samples.npz (about 72 MB).

Usage:
    python companion/generate_benchmark.py --seeds 7 --out outputs/generated
    python companion/generate_benchmark.py --seeds 7,11,13,17,19,23,29,31,37,41 --out outputs/generated \
        --check-records artifacts/score_records
With --check-records, the generated masks of the nominal and clean test fields are compared with the score records'
mask file of the same seed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", required=True, help="comma-separated seeds")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-records", type=Path, default=None)
    a = ap.parse_args()
    base = yaml.safe_load((ROOT / "configs" / "jm3_manuscript.yaml").read_text(encoding="utf-8"))
    failed = []
    for seed in (int(s) for s in a.seeds.split(",")):
        out = a.out / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        cfg = {**base, "seed": seed, "output_dir": str(out.resolve())}
        cp = out / "config.yaml"
        cp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_sample_data.py"), "--config", str(cp)],
                       check=True)
        if a.check_records is not None:
            with np.load(out / "samples.npz", allow_pickle=False) as g:
                dm, cm = g["defect_mask"], g["clean_mask"]
            with np.load(a.check_records / f"masks_r{seed}.npz") as m:
                ai, w = m["archive_index"], int(m["shape"][1])
                d2 = np.unpackbits(m["defect_mask_packed"], axis=-1, count=w).astype(bool)
                c2 = np.unpackbits(m["clean_mask_packed"], axis=-1, count=w).astype(bool)
            ok = bool(np.array_equal(d2, dm[ai] > 0) and np.array_equal(c2, cm[ai] > 0))
            print(f"seed {seed}: generated test-field masks {'equal' if ok else 'DIFFER FROM'} the score records")
            if not ok:
                failed.append(seed)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
