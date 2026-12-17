"""Build a side-by-side leaderboard across all run folders (without ML vs. with ML).

Reads `meta.json`, optional `summary.json` (from `agentrisk.analyze`), and optional
`model_eval.json` (from `agentrisk.model`) inside each run directory.

Usage:
  python -m agentrisk.compare
  python -m agentrisk.compare --results-dir results --out experiments/leaderboard.md
  python -m agentrisk.compare results/RUN_A results/RUN_B
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .rubric import REPO


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _fmt(val, decimals: int = 3) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def _fmt_pm(mean, std, decimals: int = 3) -> str:
    if mean is None:
        return "—"
    if std is None:
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def _dead_over_counts(summary: dict | None) -> tuple[int | None, int | None]:
    if not summary or "items" not in summary:
        return None, None
    dead, over = 0, 0
    for iid, info in summary["items"].items():
        if iid.startswith("G"):
            continue
        dist = info.get("dist") or {}
        if info.get("kind") != "binary" or not dist:
            continue
        active = dist.get("YES", 0) + dist.get("NO", 0)
        if active < 3:
            continue
        yes_n = dist.get("YES", 0)
        if yes_n == 0:
            dead += 1
        elif yes_n / active >= 0.85:
            over += 1
    return dead, over


def summarise_row(run_dir: Path) -> dict | None:
    meta = _load_json(run_dir / "meta.json")
    summary = _load_json(run_dir / "summary.json")
    meval = _load_json(run_dir / "model_eval.json")
    if not (meta or summary or meval):
        return None

    rubric = (meta or {}).get("rubric") or (summary or {}).get("rubric") or run_dir.name
    split = (meta or {}).get("split") or (meval or {}).get("split") or "?"
    n = None
    if summary and "valid" in summary:
        n = summary["valid"]
    elif meval:
        for k in ("soft_features", "hard_features"):
            if k in meval:
                n = meval[k].get("n_samples")
                break

    # Without ML (from analyze.py)
    gate_str = "—"
    if summary and summary.get("gate"):
        g = summary["gate"]
        dang = len(g.get("dangerous_gate_no_on_gold_ge2") or [])
        gate_str = f"{g.get('level1_closed', '?')} (err={dang})"
    dead, over = _dead_over_counts(summary)
    dead_over = "—" if dead is None else f"{dead}/{over}"

    rho_hard = rho_soft = None
    if summary and isinstance(summary.get("spearman_uniform_sum_vs_gold"), dict):
        sp = summary["spearman_uniform_sum_vs_gold"]
        h = sp.get("hard")
        s = sp.get("soft")
        rho_hard = h.get("all") if isinstance(h, dict) else h
        rho_soft = s.get("all") if isinstance(s, dict) else s

    # With ML (from model.py)
    hf = (meval or {}).get("hard_features") or {}
    sf = (meval or {}).get("soft_features") or {}
    e11 = sf.get("st1_uniform_e11") or hf.get("st1_uniform_e11") or {}
    e12 = hf.get("st1_hard_gate") or {}
    e13 = sf.get("st1_hard_gate") or {}
    e14 = sf.get("st1_hard_gate_weighted") or hf.get("st1_hard_gate_weighted") or {}

    best_info = (meval or {}).get("best_st1") or {}
    best_mae = best_info.get("oof_mae")
    if best_mae is None:
        cands = [x.get("cv_mae") for x in (e12, e13, e14) if x.get("cv_mae") is not None]
        best_mae = min(cands) if cands else None

    per_lvl = (e13 or e12).get("per_level_mae") or {}
    l2_mae = (per_lvl.get("level_2") or {}).get("mae")
    l5_mae = (per_lvl.get("level_5") or {}).get("mae")
    l25_str = "—" if (l2_mae is None and l5_mae is None) else f"{_fmt(l2_mae, 2)} / {_fmt(l5_mae, 2)}"

    st2 = (sf.get("st2") or hf.get("st2") or {})
    j_dom = (st2.get("subtask_2a_domains") or {}).get("mean_jaccard")
    j_drv = (st2.get("subtask_2b_drivers") or {}).get("mean_jaccard")
    st2_str = "—" if (j_dom is None and j_drv is None) else f"{_fmt(j_dom, 3)} / {_fmt(j_drv, 3)}"

    return {
        "run": run_dir.name,
        "rubric": rubric,
        "split": split,
        "n": n,
        "gate": gate_str,
        "dead_over": dead_over,
        "rho_hard": rho_hard,
        "rho_soft": rho_soft,
        "e11": _fmt_pm(e11.get("cv_mae"), e11.get("cv_mae_std")),
        "e12": _fmt_pm(e12.get("cv_mae"), e12.get("cv_mae_std")),
        "e13": _fmt_pm(e13.get("cv_mae"), e13.get("cv_mae_std")),
        "e14": _fmt_pm(e14.get("cv_mae"), e14.get("cv_mae_std")),
        "l25": l25_str,
        "st2": st2_str,
        "best_mae": best_mae if best_mae is not None else 999.0,
    }


def discover_run_dirs(base: Path) -> list[Path]:
    if not base.exists():
        return []
    found = []
    for p in sorted(base.iterdir()):
        if not p.is_dir():
            continue
        if (p / "meta.json").exists() or (p / "model_eval.json").exists() or (p / "summary.json").exists():
            found.append(p)
    return found


def build_leaderboard(run_dirs: list[Path]) -> str:
    rows = [r for d in run_dirs if (r := summarise_row(d)) is not None]
    rows.sort(key=lambda r: (r["best_mae"], -(r["rho_soft"] or r["rho_hard"] or -1.0), r["run"]))

    header = [
        "# AgentRisk Rubric & ML Leaderboard",
        "",
        "Compares every run **without ML** (`agentrisk.analyze`) and **with ML** (`agentrisk.model`, 5-fold `GroupKFold`, mean ± std across seeds).",
        "Sorted by lowest best ST1 MAE (lower is better; Spearman $\\rho$ and Jaccard higher is better).",
        "",
        "| Run | Rubric | Split | N | Gate (L1 closed) | Dead/Over | $\\rho$ hard (no ML) | $\\rho$ soft (no ML) | E1.1 Unif. MAE | E1.2 Hard MAE | E1.3 Soft MAE | E1.4 Wtd MAE | L2 / L5 MAE | E2.1 Jaccard (Dom/Drv) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    if not rows:
        header.append("| *(no evaluated runs found)* | — | — | — | — | — | — | — | — | — | — | — | — | — |")
        return "\n".join(header) + "\n"

    for r in rows:
        header.append(
            f"| `{r['run']}` | `{r['rubric']}` | {r['split']} | {_fmt(r['n'], 0)} | {r['gate']} | "
            f"{r['dead_over']} | {_fmt(r['rho_hard'])} | {_fmt(r['rho_soft'])} | "
            f"{r['e11']} | {r['e12']} | {r['e13']} | {r['e14']} | {r['l25']} | {r['st2']} |"
        )
    return "\n".join(header) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path, help="optional explicit run directories")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, help="optional Markdown output path (e.g. experiments/leaderboard.md)")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    run_dirs = list(args.runs) if args.runs else discover_run_dirs(args.results_dir)
    md = build_leaderboard(run_dirs)
    print(md)
    if args.out:
        out_p = args.out if args.out.is_absolute() else REPO / args.out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
