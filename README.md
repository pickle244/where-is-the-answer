# Where Is the Answer?

The effects of context length and evidence position on LLM question answering (CS153 final project).

Each example has a question, one passage that contains the answer (the gold passage), and irrelevant passages (distractors). The same question is tested with these settings varied:

- **Context length:** 2K, 4K, 8K and 16K tokens
- **Gold passage position:** 0%, 25%, 50%, 75% and 100%
- **Amount of distractor content**
- **No-context baseline**

Models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, and possibly a frontier API model. All runs use greedy decoding.
Metrics: exact match (EM) and token-level F1.

## Layout

```
final-project/
├── configs/              # Experiment configs: lengths, positions, distractor levels, models, prompt
├── data/
│   ├── raw/              # Source QA dataset (questions, answers, gold passages)
│   ├── distractors/      # Pool of irrelevant passages
│   └── processed/        # Built benchmark instances, one per (question, length, position, distractors)
├── src/
│   ├── data/             # Benchmark construction: token budgeting, gold passage placement
│   ├── models/           # Inference wrappers (local HF/vLLM models, API models)
│   ├── eval/             # Answer normalization, EM, token-level F1
│   └── analysis/         # Aggregation and plots (accuracy vs. length and position)
├── scripts/            # env.sh: shared cluster environment (scratch paths, conda env)
│   └── slurm/            # sbatch job scripts for GPU runs on the cluster
├── results/
│   ├── predictions/      # Raw model outputs (JSONL)
│   ├── metrics/          # Scored results (CSV)
│   └── figures/          # Plots for the report
├── notebooks/            # Exploration
├── logs/                 # Slurm and run logs
├── report/               # Final write-up
└── CS153_Final_Project_Proposal.pdf
```

## Benchmark

Built from the **SQuAD 1.1 dev set** with [src/data/build_benchmark.py](src/data/build_benchmark.py) and the settings in [configs/benchmark.yaml](configs/benchmark.yaml).

```bash
module load miniforge/25.3.0
source activate /cluster/tufts/c26fa1cs0153/shared/envs/assignment1
export HF_HOME=/cluster/tufts/c26fa1cs0153/$USER/hf_cache
python -m src.data.build_benchmark --config configs/benchmark.yaml   # ~2 min on CPU
```

**Design.** 200 questions, at most one per gold paragraph. Each question appears in 62 instances, 12,400 in total:

| Condition | Settings | Instances per question |
|---|---|---|
| `closed_book` | no documents | 1 |
| `gold_only` | gold paragraph alone | 1 |
| `context` | 4 lengths × 3 distractor ratios × 5 positions | 60 |

- **Context length** (2K/4K/8K/16K tokens) is the token budget for the documents block. A context is never over budget under either the Qwen2.5 or the Llama-3.1 tokenizer, and is usually within 1–2% of it.
- **Distractor ratio** (0, 0.5, 1) is the share of the non-gold budget filled with real SQuAD paragraphs. The rest is filler text ("The grass is green. The sky is blue. ..."). This separates the *amount* of distractor content from context length.
- **Position** (0, 0.25, 0.5, 0.75, 1) is the gold paragraph's slot among the documents. For a given question, length and ratio, the other documents and their order are the same at every position. `gold_token_offset` gives the position in tokens.
- **Distractors** come from *other* articles and never contain any gold answer string, which the build checks. Questions are dropped when an answer is not in the gold paragraph, appears in the filler text, or the gold paragraph is over 400 tokens.

**Files** (`data/processed/`). `passages.jsonl` holds the passage texts, `questions.jsonl` the questions and gold answers, `instances.jsonl` one line per condition (document ids, gold index, token counts), and `stats.json` the summary for each cell. Load them with:

```python
from src.data.benchmark import Benchmark
bench = Benchmark("data/processed")
for inst in bench.instances(condition="context", context_length=8192):
    prompt, answers = bench.prompt(inst), bench.answers(inst)  # apply the chat template to prompt
```

Scoring: `src/eval/metrics.py` (official SQuAD normalization, EM, F1).

## Inference (vLLM)

The vLLM conda env, model weights and caches live in personal scratch (`/cluster/scratch/$USER`), because the class volume is nearly full. Paths are set in [scripts/env.sh](scripts/env.sh). Predictions are written to `results/predictions/` in this project.

```bash
cd /cluster/tufts/c26fa1cs0153/$USER/final-project
export HF_TOKEN=hf_...                                      # needed for meta-llama (gated)
sbatch scripts/slurm/setup_vllm_env.sbatch                  # once: env + model download
SMOKE=1 sbatch --time=00:30:00 scripts/slurm/run_inference.sbatch   # 2 questions per model
sbatch scripts/slurm/run_inference.sbatch                   # full run, array task per model
```

- [src/models/run_vllm.py](src/models/run_vllm.py) applies each model's chat template, decodes greedily (temperature 0, 32 new tokens) and writes `results/predictions/<model>.jsonl`. Each line has the raw output, the cleaned prediction, EM and F1. Instances already in the output file are skipped, so you can resubmit a job that ran out of time.
- It prints a table of EM and F1 for each cell at the end. Run settings (vLLM version, GPU, sampling) go to `<model>.meta.json`.
- The full benchmark is about 93M prompt tokens per model. On a single A100 or L40S, expect a few hours per model.

## Analysis

```bash
python -m src.analysis.aggregate                 # ~10 s on CPU; figures for the primary metric
python -m src.analysis.aggregate --metric em     # same figures for exact match (or f1)
```

[src/analysis/aggregate.py](src/analysis/aggregate.py) re-scores every `results/predictions/<run>.jsonl` from the saved outputs, so adding a metric needs no new inference.

- **Primary metric: `contains`.** It counts an answer as correct when any gold answer appears, as whole words, in the raw output. Liu et al. (2024) use the same measure. Exact match undercounts verbose but correct answers: for example "2,249 yards." against the gold answer "2,249". This affects Llama-3.1 most, with gold-only EM 0.51 but `contains` 0.91. EM and F1 are still reported.
- **Confidence intervals** are 95% percentile bootstraps over questions (2,000 resamples). Every cell and run uses the same resamples, so gaps between positions, lengths and models are paired.
- **Tables** go to `results/metrics/`: `cells.csv` (each condition), `by_length.csv` (mean over positions, also divided by the gold-only score), `position_gap.csv` (edge minus middle, first minus last) and `scored_predictions.csv` (one row per instance).
- **Figures** go to `results/figures/`: `position_curves_*`, `length_curves_*`, `position_normalized_*` and `position_gap_*`.
