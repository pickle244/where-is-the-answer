"""Re-score saved predictions, aggregate them with bootstrap CIs, and draw the report figures.

    python -m src.analysis.aggregate                       # all runs in results/predictions/
    python -m src.analysis.aggregate --metric em           # figures for another metric

Scoring is redone here from the saved outputs, so new metrics need no new inference:
  contains  any gold answer appears (whole words) in the raw output  [primary; Liu et al. 2024]
  em        SQuAD exact match on the cleaned prediction
  f1        SQuAD token-level F1 on the cleaned prediction

Confidence intervals are percentile bootstraps over questions. One set of resampled
question ids is shared by every cell and every run, so differences between positions,
lengths or models (e.g. the edge-minus-middle gap) are paired comparisons.

Outputs (results/metrics/):
  scored_predictions.csv  one row per (run, instance) with all metrics
  cells.csv               mean + 95% CI per run x condition x length x ratio x position
  by_length.csv           context cells averaged over positions, raw and / gold_only
  position_gap.csv        edge (0%, 100%) minus middle (50%) and first minus last, with CIs
Figures (results/figures/): position_curves, length_curves, position_normalized, position_gap.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.eval.metrics import contains_answer, exact_match, f1  # noqa: E402

METRICS = ["contains", "em", "f1"]
METRIC_LABEL = {"contains": "Accuracy (answer in output)", "em": "Exact match", "f1": "Token F1"}
POSITIONS = [0.0, 0.25, 0.5, 0.75, 1.0]
ALL = "all"  # distractor_ratio value for "averaged over ratios"

# Colors: the dataviz reference palette. Ordered variables use one hue, light -> dark.
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
MODEL_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4
LENGTH_COLORS = ["#9cc5f2", "#5d9fea", "#257de0", "#0f4c96"]  # 2K -> 16K
RATIO_COLORS = ["#f9b88f", "#f47230", "#a8431a"]            # 0 -> 1 distractors


# ----------------------------------------------------------------------------- scoring

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def cell_key(condition, length, ratio, pos):
    if condition != "context":
        return condition
    return f"L{int(length)}_r{float(ratio)}_p{float(pos)}"


def load_runs(pred_dir: Path, questions: dict, runs=None) -> pd.DataFrame:
    """Score every <run>.jsonl directly in pred_dir (subfolders such as smoke/ are ignored)."""
    frames = []
    for path in sorted(pred_dir.glob("*.jsonl")):
        run = path.stem
        if runs and run not in runs:
            continue
        meta_path = path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        model = meta.get("model", run)
        style = meta.get("prompt_style", "default")
        rows = read_jsonl(path)
        for r in rows:
            golds = questions[r["qid"]]["answers"]
            pred, raw = r.get("prediction") or "", r.get("raw_output") or ""
            r["em"] = exact_match(pred, golds)
            r["f1"] = f1(pred, golds)
            r["contains"] = contains_answer(raw, golds)
            r["truncated"] = float(r.get("finish_reason") == "length")
        df = pd.DataFrame(rows)
        df["run"] = run
        df["model_name"] = model.split("/")[-1] + ("" if style == "default" else f" ({style} prompt)")
        frames.append(df)
        print(f"loaded {run}: {len(df)} predictions ({model})")
    if not frames:
        raise SystemExit(f"no prediction files in {pred_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["cell"] = [cell_key(*t) for t in zip(df.condition, df.context_length,
                                            df.distractor_ratio, df.position)]
    return df


# --------------------------------------------------------------------------- bootstrap

class Boot:
    """Per-run, per-metric matrix of question x cell scores and its bootstrap draws.

    point[c] is the mean over questions of cell c; draws[b, c] the same on resample b.
    Any statistic built from cell means (averages, gaps, ratios) is computed on both,
    so it gets a paired CI for free.
    """

    def __init__(self, df_run, metric, qids, idx):
        M = df_run.pivot(index="qid", columns="cell", values=metric).reindex(qids)
        self.cells = list(M.columns)
        self.col = {c: i for i, c in enumerate(self.cells)}
        X = M.to_numpy(dtype=float)
        self.n = np.sum(~np.isnan(X), axis=0)
        with np.errstate(invalid="ignore"), _quiet():
            self.point = np.nanmean(X, axis=0)
            self.draws = np.nanmean(X[idx], axis=1)  # (B, C)

    def get(self, cells):
        """Mean over the given cells: (point, draws). Missing cells are skipped."""
        cols = [self.col[c] for c in cells if c in self.col]
        if not cols:
            return np.nan, np.full(self.draws.shape[0], np.nan)
        return self.point[cols].mean(), self.draws[:, cols].mean(axis=1)


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def ci(draws, alpha=0.05):
    d = draws[~np.isnan(draws)]
    if d.size == 0:
        return np.nan, np.nan
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def context_cells(length=None, ratio=None, pos=None, lengths=(), ratios=()):
    out = []
    for L in ([length] if length is not None else lengths):
        for r in (ratios if ratio in (None, ALL) else [ratio]):
            for p in (POSITIONS if pos is None else [pos]):
                out.append(cell_key("context", L, r, p))
    return out


# ------------------------------------------------------------------------------ tables

def build_tables(df, boots, lengths, ratios):
    runs = list(dict.fromkeys(df.run))
    names = df.drop_duplicates("run").set_index("run").model_name.to_dict()
    trunc = df.groupby(["run", "cell"]).truncated.mean()

    # cells.csv
    cell_info = df.drop_duplicates("cell").set_index("cell")[
        ["condition", "context_length", "distractor_ratio", "position"]]
    rows = []
    for run in runs:
        for c in boots[run]["contains"].cells:
            row = {"run": run, "model": names[run], **cell_info.loc[c].to_dict(),
                   "n": int(boots[run]["contains"].n[boots[run]["contains"].col[c]]),
                   "truncated_rate": trunc.get((run, c), np.nan)}
            for m in METRICS:
                p, d = boots[run][m].get([c])
                row[m], (row[f"{m}_lo"], row[f"{m}_hi"]) = p, ci(d)
            rows.append(row)
    cells = pd.DataFrame(rows)

    # by_length.csv and position_gap.csv
    blen, gaps = [], []
    for run in runs:
        for L in lengths:
            for r in list(ratios) + [ALL]:
                lrow = {"run": run, "model": names[run], "context_length": L, "distractor_ratio": r}
                grow = dict(lrow)
                for m in METRICS:
                    B = boots[run][m]
                    p, d = B.get(context_cells(L, r, ratios=ratios))
                    gp, gd = B.get(["gold_only"])
                    lrow[m], (lrow[f"{m}_lo"], lrow[f"{m}_hi"]) = p, ci(d)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        lrow[f"{m}_norm"] = p / gp
                        lo, hi = ci(d / gd)
                    lrow[f"{m}_norm_lo"], lrow[f"{m}_norm_hi"] = lo, hi

                    first, fd = B.get(context_cells(L, r, 0.0, ratios=ratios))
                    last, ld = B.get(context_cells(L, r, 1.0, ratios=ratios))
                    mid, md = B.get(context_cells(L, r, 0.5, ratios=ratios))
                    for name, gp_, gd_ in [("edge_minus_middle", (first + last) / 2 - mid,
                                            (fd + ld) / 2 - md),
                                           ("first_minus_last", first - last, fd - ld)]:
                        lo, hi = ci(gd_)
                        grow[f"{m}_{name}"], grow[f"{m}_{name}_lo"], grow[f"{m}_{name}_hi"] = gp_, lo, hi
                blen.append(lrow)
                gaps.append(grow)
    return cells, pd.DataFrame(blen), pd.DataFrame(gaps)


# ----------------------------------------------------------------------------- figures

def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def baseline_lines(ax, cells, run, metric, label=True):
    """Gold-only as a dashed line; the no-context score (far below the zoomed axis) as text."""
    sel = cells[cells.run == run].set_index("condition")[metric]
    if "gold_only" in sel.index:
        ax.axhline(sel["gold_only"], color=TEXT_2, linestyle="--", linewidth=1.2,
                   label="gold passage only" if label else None)
    if "closed_book" in sel.index:
        ax.text(0.02, 0.03, f"no context: {sel['closed_book']:.2f}", transform=ax.transAxes,
                fontsize=7, color=TEXT_2)


def zoomed_ylim(lows, top=1.0):
    """y-range from a little below the lowest CI bound, rounded down to 0.05, up to `top`."""
    lo = np.nanmin(lows)
    return max(0.0, np.floor((lo - 0.03) / 0.05) * 0.05), top


def pct(x):
    return [f"{int(round(v * 100))}%" for v in x]


def fig_position_curves(cells, runs, names, lengths, ratios, metric, path):
    fig, axes = plt.subplots(len(runs), len(ratios), figsize=(3.2 * len(ratios), 2.8 * len(runs)),
                             sharex=True, sharey=True, squeeze=False)
    ctx = cells[cells.condition == "context"]
    ylim = zoomed_ylim(ctx[f"{metric}_lo"])
    for i, run in enumerate(runs):
        for j, r in enumerate(ratios):
            ax = axes[i, j]
            style_axes(ax)
            for k, L in enumerate(lengths):
                s = ctx[(ctx.run == run) & (ctx.context_length == L) & (ctx.distractor_ratio == r)]
                s = s.sort_values("position")
                c = LENGTH_COLORS[k % len(LENGTH_COLORS)]
                ax.fill_between(s.position, s[f"{metric}_lo"], s[f"{metric}_hi"], color=c, alpha=0.15, lw=0)
                ax.plot(s.position, s[metric], color=c, lw=2, marker="o", ms=4, label=f"{L // 1024}K")
            baseline_lines(ax, cells, run, metric, label=(i == 0 and j == 0))
            ax.set_ylim(*ylim)
            ax.set_xticks(POSITIONS, pct(POSITIONS))
            if i == 0:
                ax.set_title(f"distractor ratio {r:g}", fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{names[run]}\n{METRIC_LABEL[metric]}", fontsize=8, color=TEXT)
            if i == len(runs) - 1:
                ax.set_xlabel("gold passage position", fontsize=8, color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, fontsize=8,
               title="context length", title_fontsize=8)
    fig.suptitle(f"{METRIC_LABEL[metric]} by gold passage position", fontsize=11, color=TEXT)
    fig.text(0.01, 0.005, "bands: 95% bootstrap CI over questions; y-axis does not start at 0", ha="left",
             fontsize=7, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_length_curves(cells, blen, runs, names, lengths, ratios, metric, path):
    fig, axes = plt.subplots(1, len(runs), figsize=(3.4 * len(runs), 3.0), sharey=True, squeeze=False)
    ylim = zoomed_ylim(blen[blen.distractor_ratio != ALL][f"{metric}_lo"])
    for j, run in enumerate(runs):
        ax = axes[0, j]
        style_axes(ax)
        for k, r in enumerate(ratios):
            s = blen[(blen.run == run) & (blen.distractor_ratio == r)].sort_values("context_length")
            c = RATIO_COLORS[k % len(RATIO_COLORS)]
            x = np.log2(s.context_length.astype(float))
            ax.fill_between(x, s[f"{metric}_lo"], s[f"{metric}_hi"], color=c, alpha=0.15, lw=0)
            ax.plot(x, s[metric], color=c, lw=2, marker="o", ms=4, label=f"{r:g}")
        baseline_lines(ax, cells, run, metric, label=(j == 0))
        ax.set_xticks(np.log2(lengths), [f"{L // 1024}K" for L in lengths])
        ax.set_ylim(*ylim)
        ax.set_title(names[run], fontsize=9, color=TEXT)
        ax.set_xlabel("context length (tokens)", fontsize=8, color=TEXT)
        if j == 0:
            ax.set_ylabel(METRIC_LABEL[metric], fontsize=8, color=TEXT)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(h), frameon=False, fontsize=8,
               title="distractor ratio (0 = filler text only)", title_fontsize=8)
    fig.suptitle(f"{METRIC_LABEL[metric]} by context length (mean over positions)",
                 fontsize=11, color=TEXT)
    fig.text(0.01, 0.005, "bands: 95% bootstrap CI over questions; y-axis does not start at 0",
             ha="left", fontsize=7, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.16, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_position_normalized(boots, runs, names, lengths, ratios, metric, path):
    fig, axes = plt.subplots(1, len(lengths), figsize=(2.6 * len(lengths), 2.9), sharey=True, squeeze=False)
    for j, L in enumerate(lengths):
        ax = axes[0, j]
        style_axes(ax)
        ax.axhline(1.0, color=TEXT_2, linestyle="--", linewidth=1.2,
                   label="gold passage only" if j == 0 else None)
        for k, run in enumerate(runs):
            B = boots[run][metric]
            gp, gd = B.get(["gold_only"])
            ys, los, his = [], [], []
            for p in POSITIONS:
                v, d = B.get(context_cells(L, ALL, p, ratios=ratios))
                with np.errstate(divide="ignore", invalid="ignore"):
                    lo, hi = ci(d / gd)
                ys.append(v / gp), los.append(lo), his.append(hi)
            c = MODEL_COLORS[k % len(MODEL_COLORS)]
            ax.fill_between(POSITIONS, los, his, color=c, alpha=0.15, lw=0)
            ax.plot(POSITIONS, ys, color=c, lw=2, marker="o", ms=4,
                    label=names[run] if j == 0 else None)
        ax.set_title(f"{L // 1024}K tokens", fontsize=9, color=TEXT)
        ax.set_xticks(POSITIONS, pct(POSITIONS))
        ax.set_xlabel("gold passage position", fontsize=8, color=TEXT)
        if j == 0:
            ax.set_ylabel(f"{METRIC_LABEL[metric]}\n/ gold-only score", fontsize=8, color=TEXT)
    fig.legend(*_collect_legend(axes), loc="lower center", ncol=len(runs) + 1, frameon=False, fontsize=8)
    fig.suptitle(f"{METRIC_LABEL[metric]} relative to the gold-passage-only score "
                 "(mean over distractor ratios)", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_position_gap(gaps, runs, names, lengths, metric, path):
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    style_axes(ax)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    s_all = gaps[gaps.distractor_ratio == ALL]
    width = 0.12
    for k, run in enumerate(runs):
        s = s_all[s_all.run == run].sort_values("context_length")
        x = np.log2(s.context_length.astype(float)) + (k - (len(runs) - 1) / 2) * width
        y = s[f"{metric}_edge_minus_middle"]
        err = [y - s[f"{metric}_edge_minus_middle_lo"], s[f"{metric}_edge_minus_middle_hi"] - y]
        c = MODEL_COLORS[k % len(MODEL_COLORS)]
        ax.errorbar(x, y, yerr=err, color=c, lw=2, marker="o", ms=5, capsize=3, label=names[run])
    ax.set_xticks(np.log2(lengths), [f"{L // 1024}K" for L in lengths])
    ax.set_xlabel("context length (tokens)", fontsize=8, color=TEXT)
    ax.set_ylabel("edge minus middle\n(mean of 0% and 100%, minus 50%)", fontsize=8, color=TEXT)
    ax.set_title(f"Position gap in {METRIC_LABEL[metric].lower()}\n"
                 "(> 0: middle is worse; bars: 95% paired bootstrap CI)", fontsize=9, color=TEXT)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _collect_legend(axes):
    hs, ls = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ls:
                hs.append(h), ls.append(l)
    return hs, ls


# -------------------------------------------------------------------------------- main

def print_summary(cells, blen, gaps, runs, names, metric):
    print(f"\n=== {METRIC_LABEL[metric]} (95% CI) ===")
    for run in runs:
        c = cells[cells.run == run].set_index("condition")
        print(f"\n{names[run]}")
        for cond in ("closed_book", "gold_only"):
            if cond in c.index:
                r = c.loc[cond]
                print(f"  {cond:<12} {r[metric]:.3f} [{r[f'{metric}_lo']:.3f}, {r[f'{metric}_hi']:.3f}]")
        b = blen[(blen.run == run) & (blen.distractor_ratio == ALL)]
        g = gaps[(gaps.run == run) & (gaps.distractor_ratio == ALL)].set_index("context_length")
        print(f"  {'length':>8} {'acc':>7} {'95% CI':>15} {'/gold':>6}   {'edge-mid':>8} {'95% CI':>17}")
        for _, r in b.sort_values("context_length").iterrows():
            L = r.context_length
            gm = f"{metric}_edge_minus_middle"
            print(f"  {L:>8} {r[metric]:>7.3f} [{r[f'{metric}_lo']:.3f},{r[f'{metric}_hi']:.3f}] "
                  f"{r[f'{metric}_norm']:>6.3f}   {g.loc[L, gm]:>+8.3f} "
                  f"[{g.loc[L, gm + '_lo']:+.3f},{g.loc[L, gm + '_hi']:+.3f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", default="results/predictions")
    ap.add_argument("--benchmark-dir", default="data/processed")
    ap.add_argument("--metrics-dir", default="results/metrics")
    ap.add_argument("--figures-dir", default="results/figures")
    ap.add_argument("--runs", nargs="*", help="run names (file stems) to include; default all")
    ap.add_argument("--metric", default="contains", choices=METRICS, help="metric for figures")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=153)
    args = ap.parse_args()

    questions = {q["qid"]: q for q in read_jsonl(Path(args.benchmark_dir) / "questions.jsonl")}
    df = load_runs(Path(args.pred_dir), questions, args.runs)
    runs = list(dict.fromkeys(df.run))
    names = df.drop_duplicates("run").set_index("run").model_name.to_dict()
    ctx = df[df.condition == "context"]
    lengths = sorted(int(x) for x in ctx.context_length.dropna().unique())
    ratios = sorted(float(x) for x in ctx.distractor_ratio.dropna().unique())

    for run in runs:
        n_cells = df[df.run == run].groupby("qid").size()
        if n_cells.nunique() != 1 or len(n_cells) != len(questions):
            print(f"WARNING: {run} is incomplete ({len(n_cells)} questions, "
                  f"{n_cells.min()}-{n_cells.max()} cells each); CIs use available data")

    qids = sorted(questions)
    idx = np.random.default_rng(args.seed).integers(0, len(qids), size=(args.n_boot, len(qids)))
    boots = {run: {m: Boot(df[df.run == run], m, qids, idx) for m in METRICS} for run in runs}

    cells, blen, gaps = build_tables(df, boots, lengths, ratios)

    mdir, fdir = Path(args.metrics_dir), Path(args.figures_dir)
    mdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)
    keep = ["run", "model_name", "id", "qid", "condition", "context_length", "distractor_ratio",
            "position", "gold_index", "n_docs", "prompt_tokens", "finish_reason", "truncated",
            "prediction", "raw_output", *METRICS]
    df[[c for c in keep if c in df.columns]].to_csv(mdir / "scored_predictions.csv", index=False)
    cells.to_csv(mdir / "cells.csv", index=False, float_format="%.4f")
    blen.to_csv(mdir / "by_length.csv", index=False, float_format="%.4f")
    gaps.to_csv(mdir / "position_gap.csv", index=False, float_format="%.4f")

    m = args.metric
    fig_position_curves(cells, runs, names, lengths, ratios, m, fdir / f"position_curves_{m}.png")
    fig_length_curves(cells, blen, runs, names, lengths, ratios, m, fdir / f"length_curves_{m}.png")
    fig_position_normalized(boots, runs, names, lengths, ratios, m, fdir / f"position_normalized_{m}.png")
    fig_position_gap(gaps, runs, names, lengths, m, fdir / f"position_gap_{m}.png")

    print_summary(cells, blen, gaps, runs, names, m)
    print(f"\nwrote tables to {mdir}/ and figures to {fdir}/")


if __name__ == "__main__":
    main()
