"""Run every command of data_display_manifest.csv and report each table and figure as passed or failed.

Each distinct command runs once, from the repository root, with this Python interpreter (or --generator-python for
the benchmark generator, which needs pyyaml). The Carinthia-S preparation check runs only when --carinthia-root (and
optionally --carinthia-zip) are given. Without them, that check is skipped: the external-populations table is then
reported as passed_external_part_not_run, and every other display is checked in full.

Usage:
    python companion/check_displays.py --out outputs/display_check
    python companion/check_displays.py --out outputs/display_check --carinthia-root <folder> --carinthia-zip <data.zip>
Writes <out>/display_status.csv and <out>/summary.json. Exit status 0 only if no display failed.
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURE_SECTIONS = {
    "common_rate": ("common_rate ", "froc "),
    "fidelity": ("fidelity ",),
    "transfer": ("transfer ",),
    "pitch": ("pitch ",),
    "external": ("external ",),
    "fit": ("fit ",),
    "plate": ("plate ",),
    "detector": ("residual ", "second ", "det2 ", "det panel "),
}
GALLERIES = {"gallery_misses": "fig_gallery_reconstruction_misses.csv",
             "gallery_controls": "fig_gallery_reconstruction_controls.csv",
             "gallery_detectors": "fig_gallery_detectors.csv"}


def gallery_categories() -> dict[str, set]:
    out = {}
    for key, fname in GALLERIES.items():
        with (ROOT / "artifacts" / "figure_data" / fname).open(encoding="utf-8", newline="") as fh:
            out[key] = {r["category"] for r in csv.DictReader(fh)}
    return out


def figure_checks(report: dict, section: str) -> list[dict]:
    checks = report["checks"]
    if section in FIGURE_SECTIONS:
        return [c for c in checks if c["check"].startswith(FIGURE_SECTIONS[section])]
    cats = gallery_categories()[section]
    sel = [c for c in checks if c["check"].startswith("gallery ") and c["check"].split()[1] in cats]
    sel += [c for c in checks if c["check"].startswith(("gallery figures draw", "gallery empty categories"))]
    if section == "gallery_misses":
        sel += [c for c in checks if c["check"].startswith("misses gallery")]
    return sel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data_display_manifest.csv")
    ap.add_argument("--generator-python", default=sys.executable)
    ap.add_argument("--carinthia-root", default=None)
    ap.add_argument("--carinthia-zip", default=None)
    a = ap.parse_args()
    with a.manifest.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ran: dict[str, dict] = {}

    def run(cmd: str) -> dict:
        if cmd in ran:
            return ran[cmd]
        if "{CARINTHIA_S_ROOT}" in cmd and not a.carinthia_root:
            ran[cmd] = {"status": "not_run", "reason": "needs the Carinthia-S download (--carinthia-root)"}
            return ran[cmd]
        # placeholders are replaced after splitting, so user paths keep their separators and spaces
        args = [a.carinthia_root if x == "{CARINTHIA_S_ROOT}" else x for x in shlex.split(cmd)]
        if "{CARINTHIA_S_ZIP}" in args:
            i = args.index("{CARINTHIA_S_ZIP}")
            args = args[:i - 1] + args[i + 1:] if not a.carinthia_zip else args[:i] + [a.carinthia_zip] + args[i + 1:]
        assert args[0] == "python", cmd
        exe = a.generator_python if "generate_benchmark.py" in args[1] else sys.executable
        t0 = time.perf_counter()
        p = subprocess.run([exe] + args[1:], cwd=ROOT, capture_output=True, text=True)
        ran[cmd] = {"status": "ok" if p.returncode == 0 else "failed", "returncode": p.returncode,
                    "seconds": round(time.perf_counter() - t0, 1), "stdout_tail": p.stdout[-1500:],
                    "stderr_tail": p.stderr[-1500:]}
        print(f"[{ran[cmd]['status']}] {ran[cmd]['seconds']:7.1f} s  {cmd[:110]}", flush=True)
        return ran[cmd]

    def load(rel: str):
        f = ROOT / rel
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None

    status_rows = []
    for r in rows:
        cmds = [c.strip() for c in r["commands"].split("&&") if c.strip()]
        res = [run(c) for c in cmds]
        parts, detail = [], []
        for key in [k for k in r["result_key"].split(";") if k]:
            if key == "regeneration_report":
                rep = load("outputs/regenerated/regeneration_report.json")
                ok = bool(rep and rep["all_pass"])
                detail.append(f"bounds regenerated: {rep['cells_compared'] if rep else 0} cells, "
                              f"{len(rep['mismatches']) if rep else '?'} mismatches")
            elif key.startswith("figure_data:"):
                rep = load("outputs/figure_data_check.json")
                sel = figure_checks(rep, key.split(":", 1)[1]) if rep else []
                ok = bool(sel) and all(c["ok"] for c in sel)
                detail.append(f"figure data: {len(sel)} checks, {sum(not c['ok'] for c in sel)} failed")
            elif key.startswith("tables:"):
                rep = load("outputs/table_check.json")
                d = (rep or {}).get("by_display", {}).get(key.split(":", 1)[1])
                ok = bool(d) and d["checks"] > 0 and d["failed"] == 0
                detail.append(f"tables: {d['checks'] if d else 0} checks, {d['failed'] if d else '?'} failed")
            elif key == "generator":
                g = [x for c, x in zip(cmds, res) if "generate_benchmark.py" in c][0]
                ok = g["status"] == "ok"
                detail.append(f"generator: {g['status']}")
            elif key == "illustrations":
                rep = load("outputs/illustration_check.json")
                ok = bool(rep) and rep["n_checks"] > 0 and rep["n_failed"] == 0
                detail.append(f"image crops: {rep['n_checks'] if rep else 0} checks, "
                              f"{rep['n_failed'] if rep else '?'} failed")
            elif key == "plates":
                rep = load("outputs/plates/plates_check.json")
                ok = bool(rep) and rep["all_equal"]
                detail.append("redrawn figure data " + ("equal the shipped copies" if ok else "DIFFER"))
            elif key == "fit_redraw":
                rep = load("outputs/fit_trajectories/fit_trajectories_check.json")
                ok = bool(rep) and rep["n_checks"] > 0 and rep["n_failed"] == 0
                detail.append(f"fit figure redrawn from the trajectory rows: {rep['n_checks'] if rep else 0} checks, "
                              f"{rep['n_failed'] if rep else '?'} failed")
            elif key == "dataset_examples":
                rep = load("outputs/dataset_examples_check.json")
                ok = bool(rep) and rep["n_failed"] == 0
                detail.append(f"dataset examples (fields, panel arrays against the archived arrays, redraw): "
                              f"{rep['n_checks'] if rep else 0} checks, {rep['n_failed'] if rep else '?'} failed")
            elif key == "signal_panels":
                rep = load("outputs/signal_panels_check.json")
                ok = bool(rep) and rep["pass"] and rep["n_cells"] > 0
                detail.append(f"signal table printed values: {rep['n_cells'] if rep else 0} cells, "
                              f"{rep['n_cells_failed'] if rep else '?'} differ; "
                              f"{rep['n_checks'] if rep else 0} row checks, "
                              f"{rep['n_checks_failed'] if rep else '?'} failed")
            elif key == "presigmoid":
                rep = load("outputs/presigmoid_check.json")
                n = len(rep["checks"]) if rep else 0
                ok = bool(rep) and rep["pass"] and n > 0 and all(c["pass"] for c in rep["checks"])
                detail.append(f"pre-sigmoid rescoring: {n} checks, "
                              f"{sum(not c['pass'] for c in rep['checks']) if rep else '?'} failed")
            elif key == "carinthia":
                c = [x for cm, x in zip(cmds, res) if "prepare_carinthia_s.py" in cm][0]
                if c["status"] == "not_run":
                    parts.append("not_run")
                    detail.append("Carinthia-S check not run (download not supplied)")
                    continue
                rep = load("outputs/carinthia_s_check.json")
                ok = bool(rep) and rep["all_match"]
                detail.append(f"Carinthia-S: {rep['records_matching'] if rep else 0} of {rep['records'] if rep else '?'} "
                              "records match")
            else:
                raise SystemExit(f"unknown result key {key}")
            parts.append("passed" if ok else "failed")
        failed_cmd = [c for c, x in zip(cmds, res) if x["status"] == "failed"]
        if not cmds:
            st = "no_data_schematic"
        elif failed_cmd or "failed" in parts:
            st = "failed"
        elif "not_run" in parts:
            st = "passed_external_part_not_run"
        else:
            st = "passed"
        status_rows.append({"display_id": r["display_id"], "location": r["location"], "kind": r["kind"],
                            "route": r["route"], "status": st, "detail": "; ".join(detail)})
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "display_status.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(status_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(status_rows)
    counts = {}
    for s in status_rows:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    (a.out / "summary.json").write_text(json.dumps({"displays": len(status_rows), "by_status": counts,
                                                    "commands": ran}, indent=1), encoding="utf-8")
    for s in status_rows:
        print(f"{s['status']:30s} {s['display_id']:38s} {s['detail']}")
    print(json.dumps({"displays": len(status_rows), "by_status": counts}))
    sys.exit(1 if counts.get("failed") else 0)


if __name__ == "__main__":
    main()
