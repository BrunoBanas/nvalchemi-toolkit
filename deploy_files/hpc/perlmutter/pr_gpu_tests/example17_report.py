"""Check example 17's two GPU runs (dgl and pytorch MoLE layers) and write example17.md.

Reads <out>/stages.tsv and <out>/E17D.log, <out>/E17P.log written by
run_example17_gpu.sbatch, where E17D ran examples/advanced/17_uma_hybrid_sgc_npt.py with
NVALCHEMI_UMA_MOE_LAYER_TYPE=dgl and E17P with =pytorch.

FAIL (exit 1), per run:
  * the example did not finish (stage rc != 0);
  * the wrong MoLE layers were built (dgl: MOLEDGL layers present; pytorch: none);
  * no batch width was measured (no "width N: ... walker-blocks/s" line, no "Batch width").
WARN (reported, exit 0):
  * dgl not faster per block than pytorch (small 108-atom cells can be launch-bound);
  * x_B falls as mu_B - mu_A rises by more than 0.05 (the example's potentials are
    illustrative, so walkers near the ends may sit in a pure phase).

    python example17_report.py <out>    -> <out>/example17.md, <out>/example17.json
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

RUNS = {"E17D": "dgl", "E17P": "pytorch"}
MONOTONIC_TOL = 0.05


def stage_rc(out: Path) -> dict[str, int]:
    rcs: dict[str, int] = {}
    for line in (out / "stages.tsv").read_text().splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) >= 3 and fields[2].lstrip("-").isdigit():
            rcs[fields[0]] = int(fields[2])
    return rcs


def parse(log: str) -> dict:
    run: dict = {}
    m = re.search(r"UMA mixture-of-experts layers: (\S+) \((\{.*?\})\)", log)
    if m:
        run["built"] = m.group(1)
        run["layers"] = ast.literal_eval(m.group(2))
    run["widths"] = [
        {"width": int(w), "walker_blocks_per_s": float(r), "gib": float(g)}
        for w, r, g in re.findall(
            r"^width\s+(\d+):\s+([\d.]+) walker-blocks/s,\s+([\d.]+) GiB", log, re.M
        )
    ]
    run["oom_widths"] = [int(w) for w in re.findall(r"^width\s+(\d+): oom", log, re.M)]
    m = re.search(r"^Batch width: (\d+)", log, re.M)
    run["batch_width"] = int(m.group(1)) if m else None
    waves = re.findall(
        r"^wave (\d+): (\d+) walkers, ([\d.]+) s per block, SGC acceptance ([\d.]+)",
        log,
        re.M,
    )
    run["waves"] = [
        {
            "wave": int(a),
            "walkers": int(b),
            "s_per_block": float(c),
            "acceptance": float(d),
        }
        for a, b, c, d in waves
    ]
    run["s_per_block"] = (
        sum(w["s_per_block"] for w in run["waves"]) / len(run["waves"])
        if run["waves"]
        else None
    )
    table = log.split("mu_B - mu_A (eV)", 1)
    run["x_of_dmu"] = (
        [
            (float(a), float(b))
            for a, b in re.findall(r"^\s*(-?[\d.]+)\s+([\d.]+)\s*$", table[1], re.M)
        ]
        if len(table) == 2
        else []
    )
    run["traceback"] = "Traceback" in log
    return run


def main() -> int:
    out = Path(sys.argv[1])
    rcs = stage_rc(out)
    report: dict = {"runs": {}, "fail": [], "warn": []}
    for stage, kind in RUNS.items():
        log_path = out / f"{stage}.log"
        log = log_path.read_text(errors="replace") if log_path.exists() else ""
        run = parse(log)
        run["rc"] = rcs.get(stage)
        report["runs"][kind] = run
        if run["rc"] != 0 or run["traceback"]:
            report["fail"].append(
                f"{kind}: example did not finish (rc={run['rc']}), see {stage}.log"
            )
        moledgl = run.get("layers", {}).get("MOLEDGL", 0)
        if kind == "dgl" and (run.get("built") != "dgl" or moledgl == 0):
            report["fail"].append(
                f"dgl: built {run.get('built')} {run.get('layers')}, expected MOLEDGL layers"
            )
        if kind == "pytorch" and (run.get("built") != "pytorch" or moledgl):
            report["fail"].append(
                f"pytorch: built {run.get('built')} {run.get('layers')}, expected no MOLEDGL"
            )
        if not run["widths"] or run["batch_width"] is None:
            report["fail"].append(
                f"{kind}: no measured batch width (profiling lines missing)"
            )
        xs = [x for _, x in sorted(run["x_of_dmu"])]
        drops = [a - b for a, b in zip(xs, xs[1:]) if a - b > MONOTONIC_TOL]
        if drops:
            report["warn"].append(
                f"{kind}: x_B falls by up to {max(drops):.3f} as mu_B - mu_A rises"
            )

    d, p = (report["runs"][k]["s_per_block"] for k in ("dgl", "pytorch"))
    report["speedup_dgl_vs_pytorch"] = p / d if d and p else None
    if (
        report["speedup_dgl_vs_pytorch"] is not None
        and report["speedup_dgl_vs_pytorch"] <= 1.0
    ):
        report["warn"].append(
            f"dgl is not faster per block ({report['speedup_dgl_vs_pytorch']:.2f}x)"
        )

    lines = ["# Example 17 on GPU (dgl vs pytorch MoLE layers)", ""]
    shas = out / "shas.txt"
    if shas.exists():
        lines += ["```", shas.read_text().strip(), "```", ""]
    lines += ["| | dgl | pytorch |", "| --- | --- | --- |"]
    r = report["runs"]
    for label, key in (
        ("stage rc", "rc"),
        ("layers built", "layers"),
        ("batch width", "batch_width"),
    ):
        lines.append(f"| {label} | {r['dgl'].get(key)} | {r['pytorch'].get(key)} |")
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    lines.append(f"| s per block (mean over waves) | {fmt(d)} | {fmt(p)} |")
    lines.append("")
    s = report["speedup_dgl_vs_pytorch"]
    lines.append(
        f"**dgl speed-up per block: {s:.2f}x**" if s else "**dgl speed-up: n/a**"
    )
    for kind in ("dgl", "pytorch"):
        lines += [
            "",
            f"## {kind}",
            "",
            "| width | walker-blocks/s | GiB |",
            "| --- | --- | --- |",
        ]
        lines += [
            f"| {w['width']} | {w['walker_blocks_per_s']:.2f} | {w['gib']:.1f} |"
            for w in r[kind]["widths"]
        ]
        lines += [f"| {w} | oom | |" for w in r[kind]["oom_widths"]]
        lines += ["", "| mu_B - mu_A (eV) | x_B (2nd half) |", "| --- | --- |"]
        lines += [f"| {a:.2f} | {b:.3f} |" for a, b in r[kind]["x_of_dmu"]]
    lines += ["", "## Verdict", ""]
    lines += [f"- FAIL: {f}" for f in report["fail"]] + [
        f"- WARN: {w}" for w in report["warn"]
    ]
    lines.append("- PASS" if not report["fail"] else "")
    (out / "example17.md").write_text("\n".join(lines).rstrip() + "\n")
    (out / "example17.json").write_text(json.dumps(report, indent=1))
    print("\n".join(lines))
    return 1 if report["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
