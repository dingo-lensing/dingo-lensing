"""The review of XLALSimInspiralFDMultiPhase for the LALSuite merge request: Its output against one
XLALSimInspiralFD call per phase, point by point across the parameter space, as plots and a page.

    python -I review_multiphase.py run --lal-site DIR --dingo-draws N --wide-draws N --num-processes P \
        --seed S --output-dir DIR [--max-minutes M] [--max-tasks-per-worker T] [--memory-limit-gb G]
    python -I review_multiphase.py render --stress stress.json --records records.jsonl.gz --output-dir DIR

run is stress_multiphase.py with --records (its two kinds of parameter set, the same outcomes and
checks), then render. render writes, into DIR: summary.json, review.md, and the plots
differences.png, mismatches.png, parameters.png and speedups.png.

Exit code: run, stress_multiphase.py's (0 nothing failed, 3 something did, 1 broken), or 1 if render
broke; render, 0, or 1 if it broke.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Dict, List
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stress_multiphase  # noqa: E402

KINDS = ("dingo", "wide")
KIND_NAMES = {"dingo": "DINGO-like", "wide": "wide"}
# The reference palette's first two categorical slots, with a line style and marker each so that
# colour is never the only cue; text in the text inks.
STYLE = {
    "dingo": {"color": "#257de0", "linestyle": "-", "marker": "o"},
    "wide": {"color": "#f47230", "linestyle": "--", "marker": "^"}
}
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
OUTCOME_NAMES = {
    "within_rtol": "one call, within the tolerance",
    "exact": "one call per phase (identical)",
    "both_raise": "both refuse",
    "unstable": "unstable for both",
    "no_spins": "spins not convertible"
}
FAILURES = ("one_raises", "unstable_differs", "series_differs", "over_rtol")


def load_records(path: Path) -> List[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def setting(record: dict) -> str:
    """The LAL dictionary of a draw, in a few words."""
    spec = record.get("dictionary") or {}
    if not spec:
        return "default"
    if "modes" in spec:
        return "mode array " + " ".join(f"({ell},{emm})" for ell, emm in spec["modes"])
    key, value = next(iter(spec.items()))
    names = {"prec_version": "PrecVersion", "convention": "convention", "prec_threshold": "angle multibanding threshold", "mode_threshold": "mode multibanding threshold"}
    return f"{names.get(key, key)} {value:g}" if isinstance(value, float) else f"{names.get(key, key)} {value}"


def derived(record: dict) -> dict:
    """Total mass, mass ratio <= 1 and the effective precession spin of a draw."""
    m1, m2 = record["m1"], record["m2"]
    q = m2 / m1
    chi_p = max(record["a_1"] * math.sin(record["tilt_1"]), (4 * q + 3) / (4 + 3 * q) * q * record["a_2"] * math.sin(record["tilt_2"]))
    return {"total_mass": m1 + m2, "q": q, "chi_p": chi_p}


def quantiles(values: List[float], levels=(0.5, 0.99, 0.999)) -> Dict[str, float]:
    values = [value for value in values if value is not None and math.isfinite(value)]
    if not values:
        return {}
    array = np.array(values)
    result = {f"q{level * 100:g}": float(np.quantile(array, level)) for level in levels}
    result["max"] = float(array.max())
    result["n"] = len(values)
    return result


def summarise(records: List[dict], stress: dict) -> dict:
    kinds = {}
    for kind in KINDS:
        mine = [record for record in records if record["kind"] == kind]
        shared = [record for record in mine if record["outcome"] == "within_rtol"]
        outcomes: Dict[str, int] = {}
        for record in mine:
            outcomes[record["outcome"]] = outcomes.get(record["outcome"], 0) + 1
        settings: Dict[str, Dict[str, int]] = {}
        for record in mine:
            counts = settings.setdefault(setting(record), {})
            counts[record["outcome"]] = counts.get(record["outcome"], 0) + 1
        speedups = [record["single_seconds"] / record["multi_seconds"] for record in shared if record["multi_seconds"]]
        kinds[kind] = {
            "draws": len(mine),
            "outcomes": outcomes,
            "failures": sum(outcomes.get(name, 0) for name in FAILURES),
            "difference": quantiles([record["difference"] for record in shared]),
            "mismatch": quantiles([record["mismatch"] for record in shared]),
            "mismatch_zero": sum(1 for record in shared if record["mismatch"] == 0.0),
            "speedup": quantiles(speedups, (0.1, 0.5, 0.9)),
            "settings": settings
        }
    return {
        "host": stress.get("host"),
        "lal": stress.get("lal", {}),
        "inputs": stress.get("inputs", {}),
        "seconds": stress.get("seconds"),
        "chunks_missing": len(stress.get("chunks_missing") or []),
        "ok": stress.get("ok"),
        "kinds": kinds
    }


def style_axes(axes, xlabel: str, ylabel: str) -> None:
    axes.set_xlabel(xlabel, color=TEXT)
    axes.set_ylabel(ylabel, color=TEXT)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    axes.grid(True, color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(TEXT_SECONDARY)


def histogram(path: Path, values: Dict[str, np.ndarray], xlabel: str, title: str, marker_at: float = None, marker_label: str = "") -> None:
    figure, axes = plt.subplots(figsize=(6.4, 3.6))
    present = [values[kind] for kind in KINDS if len(values[kind])]
    if present:
        low, high = min(v.min() for v in present), max(v.max() for v in present)
        if marker_at is not None:
            low, high = min(low, marker_at), max(high, marker_at)
        bins = np.linspace(math.floor(low * 4) / 4, math.ceil(high * 4) / 4 + 0.25, 60)
        for kind in KINDS:
            if len(values[kind]):
                style = STYLE[kind]
                axes.hist(values[kind], bins=bins, histtype="step", linewidth=2, color=style["color"], linestyle=style["linestyle"], label=f"{KIND_NAMES[kind]} ({len(values[kind])})")
        if marker_at is not None:
            axes.axvline(marker_at, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
            axes.annotate(marker_label, (marker_at, 1), xycoords=("data", "axes fraction"), xytext=(-4, -4), textcoords="offset points", ha="right", va="top", color=TEXT_SECONDARY, fontsize=8)
        axes.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    style_axes(axes, xlabel, "draws")
    axes.set_title(title, color=TEXT, fontsize=10, loc="left")
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def render(stress_path: Path, records_path: Path, output_dir: Path) -> dict:
    stress = json.loads(stress_path.read_text(encoding="utf-8"))
    records = load_records(records_path) if records_path.is_file() else []
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarise(records, stress)
    rtol = float(stress.get("inputs", {}).get("rtol", 1e-10))

    shared = {kind: [record for record in records if record["kind"] == kind and record["outcome"] == "within_rtol"] for kind in KINDS}
    differences = {kind: np.log10([record["difference"] for record in shared[kind]]) for kind in KINDS}
    histogram(output_dir / "differences.png", differences, "log10 of max |dh| / max |h| over frequency (h+, hx, every phase)", "One SimInspiralFDMultiPhase call against one SimInspiralFD call per phase", math.log10(rtol), "tolerance")
    mismatches = {kind: np.log10([record["mismatch"] for record in shared[kind] if record["mismatch"] and math.isfinite(record["mismatch"]) and record["mismatch"] > 0]) for kind in KINDS}
    histogram(output_dir / "mismatches.png", mismatches, "log10 of the mismatch (aLIGO design PSD, worst phase and polarisation)", "Mismatch between the two routes")
    speedups = {kind: np.array([record["single_seconds"] / record["multi_seconds"] for record in shared[kind] if record["multi_seconds"]]) for kind in KINDS}
    histogram(output_dir / "speedups.png", {kind: np.log10(values) if len(values) else values for kind, values in speedups.items()}, "log10 of (time of the single calls / time of the one call)", "Speed-up")

    figure, grid = plt.subplots(2, 2, figsize=(8, 6), sharey=True)
    panels = (
        ("total_mass", "total mass (solar masses, log10)", True),
        ("q", "mass ratio m2 / m1", False),
        ("chi_p", "effective precession spin chi_p", False),
        ("theta_jn", "theta_JN (rad)", False)
    )
    for index, (axes, (key, label, logarithmic)) in enumerate(zip(grid.flat, panels)):
        for kind in KINDS:
            if not shared[kind]:
                continue
            x = np.array([derived(record)[key] if key in ("total_mass", "q", "chi_p") else record[key] for record in shared[kind]])
            style = STYLE[kind]
            axes.scatter(np.log10(x) if logarithmic else x, differences[kind], s=4, marker=style["marker"], color=style["color"], alpha=0.5, linewidths=0, label=KIND_NAMES[kind])
        axes.axhline(math.log10(rtol), color=TEXT_SECONDARY, linewidth=1, linestyle=":")
        style_axes(axes, label, "log10 relative difference" if index % 2 == 0 else "")
    grid[0, 0].legend(frameon=False, fontsize=8, labelcolor=TEXT, markerscale=3)
    figure.suptitle("Relative difference across the parameter space (dotted: the tolerance)", color=TEXT, fontsize=10, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(output_dir / "parameters.png", dpi=150, facecolor="white")
    plt.close(figure)

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "review.md").write_text(page(summary, rtol), encoding="utf-8")
    return summary


def number(value, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}e}" if abs(value) < 1e-3 or abs(value) >= 1e4 else f"{value:.{digits}f}"


def page(summary: dict, rtol: float) -> str:
    lal = summary.get("lal", {})
    inputs = summary.get("inputs", {})
    kinds = summary["kinds"]
    lines = [
        "# XLALSimInspiralFDMultiPhase against one XLALSimInspiralFD call per phase",
        "",
        f"LAL {lal.get('lal')}, LALSimulation {lal.get('lalsimulation')}, on {summary.get('host')}; seed {inputs.get('seed')}, "
        f"tolerance {rtol:g} on max |dh| / max |h| over frequency. Every draw is IMRPhenomXPHM, its spins converted as DINGO converts "
        "them, and is evaluated both ways: one XLALSimInspiralFDMultiPhase call at all its phases, and one XLALSimInspiralFD call per phase.",
        "",
        "* DINGO-like: The ranges of a DINGO model's prior (chirp mass 10 to 180, mass ratio 1/8 to 1, spins to 0.99, isotropic), "
        "20 to 448 Hz at 0.125 Hz, f_ref 20 Hz, nine phases on a DFT grid, default settings.",
        "* wide: Total mass 5 to 1000, mass ratio to 1/50, f_min 10 to 40 Hz, f_max 448 to 2048 Hz, delta_f 1/16 to 1 Hz, f_ref 0 or "
        "others, 1 to 11 phases, other mode arrays, and settings the function hands to one call per phase (other precession versions "
        "and conventions, multibanding off), with edge cases: aligned, zero and extreme spins, equal masses, face-on.",
        "",
        "## Outcomes",
        "",
        "| | draws | " + " | ".join(OUTCOME_NAMES.values()) + " | failures |",
        "|---|---:|" + "---:|" * (len(OUTCOME_NAMES) + 1)
    ]
    for kind in KINDS:
        tally = kinds[kind]
        cells = [str(tally["outcomes"].get(name, 0)) for name in OUTCOME_NAMES]
        lines.append(f"| {KIND_NAMES[kind]} | {tally['draws']} | " + " | ".join(cells) + f" | {tally['failures']} |")
    lines += [
        "",
        "Failures would be: only one route refusing, only one flagged unstable, a different first frequency series, or a difference "
        f"above the tolerance. {summary['chunks_missing']} chunks of draws did not run.",
        "",
        "## Agreement",
        "",
        "Over the draws the one call evaluates (within the tolerance):",
        "",
        "| | draws | relative difference: median | 99.9th percentile | largest | mismatch: median | largest |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]
    for kind in KINDS:
        difference, mismatch = kinds[kind]["difference"], kinds[kind]["mismatch"]
        lines.append(
            f"| {KIND_NAMES[kind]} | {difference.get('n', 0)} | {number(difference.get('q50'))} | {number(difference.get('q99.9'))} | "
            f"{number(difference.get('max'))} | {number(mismatch.get('q50'))} | {number(mismatch.get('max'))} |"
        )
    lines += [
        "",
        "The mismatch uses aLIGO's design sensitivity from f_min to f_max, is the worst over phases and polarisations, and is not "
        "maximised over time or phase; it is computed from the difference of the two waveforms, so it keeps its precision at round-off.",
        "",
        "![Relative differences](differences.png)",
        "",
        "![Mismatches](mismatches.png)",
        "",
        "![Across the parameter space](parameters.png)",
        "",
        "## Speed",
        "",
        "| | time of the single calls / time of the one call: 10th percentile | median | 90th percentile |",
        "|---|---:|---:|---:|"
    ]
    for kind in KINDS:
        speedup = kinds[kind]["speedup"]
        lines.append(f"| {KIND_NAMES[kind]} | {number(speedup.get('q10'))} | {number(speedup.get('q50'))} | {number(speedup.get('q90'))} |")
    lines += [
        "",
        "![Speed-up](speedups.png)",
        "",
        "## By setting",
        "",
        "Each setting's draws by outcome: The function shares the work between the phases for some (within the tolerance), "
        "and hands the others to one call per phase, whose draws agree exactly.",
        "",
        "| setting | draws | " + " | ".join(OUTCOME_NAMES.values()) + " | failures |",
        "|---|---:|" + "---:|" * (len(OUTCOME_NAMES) + 1)
    ]
    settings: Dict[str, Dict[str, int]] = {}
    for kind in KINDS:
        for name, counts in kinds[kind]["settings"].items():
            merged = settings.setdefault(name, {})
            for outcome, count in counts.items():
                merged[outcome] = merged.get(outcome, 0) + count
    for name in sorted(settings, key=lambda n: (n != "default", n)):
        counts = settings[name]
        cells = [str(counts.get(outcome, 0)) for outcome in OUTCOME_NAMES]
        lines.append(f"| {name} | {sum(counts.values())} | " + " | ".join(cells) + f" | {sum(counts.get(f, 0) for f in FAILURES)} |")
    lines += [
        "",
        "## Reproduce",
        "",
        "In an environment with this LALSuite build (numpy and matplotlib besides):",
        "",
        "```",
        f"python review_multiphase.py run --lal-site LALSITE --dingo-draws {inputs.get('dingo_draws')} --wide-draws {inputs.get('wide_draws')} "
        f"--num-processes {inputs.get('num_processes')} --seed {inputs.get('seed')} --output-dir OUT",
        "```",
        ""
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--lal-site", required=True)
    run.add_argument("--dingo-draws", type=int, required=True)
    run.add_argument("--wide-draws", type=int, required=True)
    run.add_argument("--num-processes", type=int, required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--max-minutes", type=float, default=240.0)
    run.add_argument("--max-tasks-per-worker", type=int, default=0)
    run.add_argument("--memory-limit-gb", type=float, default=0.0)
    run.add_argument("--output-dir", required=True, type=Path)
    render_parser = commands.add_parser("render")
    render_parser.add_argument("--stress", required=True, type=Path)
    render_parser.add_argument("--records", required=True, type=Path)
    render_parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.command == "render":
        render(args.stress, args.records, args.output_dir)
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stress_path, records_path = args.output_dir / "stress.json", args.output_dir / "records.jsonl.gz"
    code = stress_multiphase.main([
        "--lal-site",
        args.lal_site,
        "--dingo-draws",
        str(args.dingo_draws),
        "--wide-draws",
        str(args.wide_draws),
        "--num-processes",
        str(args.num_processes),
        "--seed",
        str(args.seed),
        "--max-minutes",
        str(args.max_minutes),
        "--max-tasks-per-worker",
        str(args.max_tasks_per_worker),
        "--memory-limit-gb",
        str(args.memory_limit_gb),
        "--output",
        str(stress_path),
        "--records",
        str(records_path)
    ])
    if code == 1 or not stress_path.is_file():
        return 1
    try:
        render(stress_path, records_path, args.output_dir / "page")
    except Exception:  # the stress report is kept; the page can be rendered again
        traceback.print_exc()
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
