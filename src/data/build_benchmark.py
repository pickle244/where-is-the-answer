"""Build the controlled QA benchmark from SQuAD 1.1 dev.

Every sampled question appears under these conditions:
  * closed_book  - no documents
  * gold_only    - only the gold paragraph
  * context      - for each (context_length L, distractor_ratio r, position p): the gold paragraph
                   plus non-gold documents filling about L tokens. A share r of the non-gold
                   budget goes to real SQuAD paragraphs from *other* articles that do not contain
                   any gold answer string; the rest goes to low-information filler text.

For a fixed (question, L, r) the non-gold documents and their order are the same at every
position, so only the gold paragraph's slot changes. The distractor sequence for a question is
also fixed across L and r (a longer context takes a longer prefix of it).

Run from the project root:
    python -m src.data.build_benchmark --config configs/benchmark.yaml
"""
import argparse
import json
import random
import shutil
import statistics
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import yaml
from transformers import AutoTokenizer

from src.data.prompts import DOC_SEPARATOR, filler_text, format_document, render_context
from src.eval.metrics import normalize_answer

MAX_FILLER_SENTENCES = 200


def padded_norm(text: str) -> str:
    return f" {normalize_answer(text)} "


def contains_any(padded_text: str, padded_answers: list[str]) -> bool:
    return any(a in padded_text for a in padded_answers)


class TokenCounter:
    """Token counts under several tokenizers; budgets use the max across them."""

    def __init__(self, names: dict[str, str]):
        self.toks = {k: AutoTokenizer.from_pretrained(v) for k, v in names.items()}

    def counts(self, texts: list[str]) -> list[dict[str, int]]:
        out = [dict() for _ in texts]
        for k, tok in self.toks.items():
            ids = tok(texts, add_special_tokens=False).input_ids
            for o, x in zip(out, ids):
                o[k] = len(x)
        return out

    def max_counts(self, texts: list[str]) -> list[int]:
        return [max(c.values()) for c in self.counts(texts)]


def load_squad(cfg):
    path = Path(cfg["squad"]["path"])
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {cfg['squad']['url']} -> {path}")
        urllib.request.urlretrieve(cfg["squad"]["url"], path)
    data = json.loads(path.read_text())
    assert data["version"] == "1.1", data["version"]

    passages, questions = [], []
    for a_idx, art in enumerate(data["data"]):
        for p_idx, para in enumerate(art["paragraphs"]):
            pid = f"squad_{a_idx:02d}_{p_idx:03d}"
            passages.append(
                {"pid": pid, "source": "squad", "article": a_idx,
                 "title": art["title"], "text": " ".join(para["context"].split())}
            )
            for qa in para["qas"]:
                answers = list(dict.fromkeys(a["text"].strip() for a in qa["answers"]))
                questions.append(
                    {"qid": qa["id"], "question": qa["question"].strip(), "answers": answers,
                     "gold_pid": pid, "article": a_idx, "title": art["title"]}
                )
    return passages, questions


def pick_distractors(order, cost, budget, min_cost, max_misses=300):
    """First-fit over a fixed ordered list: take each passage that still fits."""
    chosen, used, misses = [], 0, 0
    for pid in order:
        if budget - used < min_cost or misses >= max_misses:
            break
        if used + cost[pid] <= budget:
            chosen.append(pid)
            used += cost[pid]
        else:
            misses += 1
    return chosen, used


def pick_filler(budget, filler_cost, chunk_target):
    """Filler chunks of about chunk_target tokens until the budget is used up.
    filler_cost[k] = cost of a filler doc with k sentences (index 0 unused)."""
    chosen, used = [], 0
    while True:
        cap = min(budget - used, chunk_target)
        k = 0
        while k + 1 < len(filler_cost) and filler_cost[k + 1] <= cap:
            k += 1
        if k == 0:
            break
        chosen.append(f"filler_{k:03d}")
        used += filler_cost[k]
    return chosen, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/benchmark.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    t0 = time.time()
    seed = cfg["seed"]
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    passages, questions = load_squad(cfg)
    by_pid = {p["pid"]: p for p in passages}
    print(f"SQuAD dev: {len(passages)} paragraphs, {len(questions)} questions")

    counter = TokenCounter(cfg["tokenizers"])

    # Each document's cost includes its "Document [i]: " header and separator. Use a
    # 3-digit index so the estimate is an upper bound (at most ~130 docs at 16K).
    header_cost = max(counter.max_counts([format_document(999, "x") + DOC_SEPARATOR])) - \
        max(counter.max_counts(["x"]))
    text_costs = counter.max_counts([p["text"] for p in passages])
    cost = {p["pid"]: c + header_cost for p, c in zip(passages, text_costs)}

    filler_passages = [
        {"pid": f"filler_{k:03d}", "source": "filler", "article": None, "title": None,
         "text": filler_text(k)}
        for k in range(1, MAX_FILLER_SENTENCES + 1)
    ]
    filler_cost = [0] + [c + header_cost for c in counter.max_counts([f["text"] for f in filler_passages])]
    for f, c in zip(filler_passages, filler_cost[1:]):
        cost[f["pid"]] = c
        by_pid[f["pid"]] = f
    filler_norm = padded_norm(filler_text(10))  # two full cycles, so answers spanning the wrap are caught

    squad_costs = [cost[p["pid"]] for p in passages]
    chunk_target = int(statistics.median(squad_costs))
    min_cost = min(squad_costs)
    print(f"Passage cost (tokens incl. header): median {chunk_target}, min {min_cost}, "
          f"max {max(squad_costs)}; header {header_cost}")

    squad_norm = {p["pid"]: padded_norm(p["text"]) for p in passages}

    # ---- sample questions: at most one per gold paragraph ----
    rng = random.Random(seed)
    by_para = defaultdict(list)
    n_dropped = defaultdict(int)
    for q in questions:
        norm = [padded_norm(a) for a in q["answers"] if normalize_answer(a)]
        if not norm:
            n_dropped["empty_answer"] += 1
            continue
        # Require every listed answer to appear (as whole words) in the gold paragraph,
        # so it is unambiguous that only the gold document holds the answer.
        if not all(contains_any(squad_norm[q["gold_pid"]], [a]) for a in norm):
            n_dropped["answer_not_in_gold"] += 1
            continue
        if contains_any(filler_norm, norm):
            n_dropped["answer_in_filler"] += 1
            continue
        if cost[q["gold_pid"]] > cfg["max_gold_tokens"]:
            n_dropped["gold_too_long"] += 1
            continue
        q["_norm"] = norm
        by_para[q["gold_pid"]].append(q)
    candidates = [rng.choice(qs) for _, qs in sorted(by_para.items())]
    sampled = sorted(rng.sample(candidates, cfg["num_questions"]), key=lambda q: q["qid"])
    print(f"Filtered questions: {dict(n_dropped)}; {len(candidates)} paragraphs eligible; "
          f"sampled {len(sampled)}")

    instances = []
    used_pids = set()
    for qi, q in enumerate(sampled):
        gold = q["gold_pid"]
        assert contains_any(squad_norm[gold], q["_norm"]), q["qid"]
        used_pids.add(gold)

        eligible = [p["pid"] for p in passages
                    if p["article"] != q["article"] and not contains_any(squad_norm[p["pid"]], q["_norm"])]
        order = sorted(eligible)
        random.Random(f"{seed}|{q['qid']}|distractors").shuffle(order)

        base = {"qid": q["qid"], "context_length": None, "distractor_ratio": None, "position": None}
        if "closed_book" in cfg["baselines"]:
            instances.append({**base, "id": f"{q['qid']}_closed_book", "condition": "closed_book",
                              "doc_ids": [], "gold_index": None})
        if "gold_only" in cfg["baselines"]:
            instances.append({**base, "id": f"{q['qid']}_gold_only", "condition": "gold_only",
                              "doc_ids": [gold], "gold_index": 0})

        for L in cfg["context_lengths"]:
            nongold_budget = L - cost[gold]
            for r in cfg["distractor_ratios"]:
                dist, dist_used = pick_distractors(order, cost, int(r * nongold_budget), min_cost)
                fill = []
                if r < 1.0:
                    fill, _ = pick_filler(nongold_budget - dist_used, filler_cost, chunk_target)
                others = dist + fill
                random.Random(f"{seed}|{q['qid']}|{L}|{r}").shuffle(others)

                # Check the true token count of the rendered context; trim if over budget.
                while True:
                    texts = [by_pid[pid]["text"] for pid in [gold] + others]
                    n_tok = counter.counts([render_context(texts)])[0]
                    if max(n_tok.values()) <= L:
                        break
                    drop = next((pid for pid in reversed(others) if pid.startswith("filler")), others[-1])
                    others.remove(drop)

                used_pids.update(pid for pid in others if pid.startswith("squad"))
                dist_tok = sum(cost[pid] for pid in others if pid.startswith("squad"))
                n = len(others)
                for p in cfg["positions"]:
                    k = round(p * n)
                    doc_ids = others[:k] + [gold] + others[k:]
                    before = sum(cost[pid] for pid in others[:k])
                    total = before + sum(cost[pid] for pid in [gold] + others[k:])
                    instances.append({
                        "id": f"{q['qid']}_L{L}_r{r}_p{p}",
                        "qid": q["qid"],
                        "condition": "context",
                        "context_length": L,
                        "distractor_ratio": r,
                        "position": p,
                        "gold_index": k,
                        "doc_ids": doc_ids,
                        "n_docs": n + 1,
                        "n_tokens": n_tok,
                        "distractor_token_frac": round(dist_tok / max(1, total - cost[gold]), 4),
                        "gold_token_offset": round(before / total, 4),
                    })
        if (qi + 1) % 25 == 0:
            print(f"  {qi + 1}/{len(sampled)} questions ({time.time() - t0:.0f}s)")

    # ---- sanity checks ----
    qnorm = {q["qid"]: q["_norm"] for q in sampled}
    gold_of = {q["qid"]: q["gold_pid"] for q in sampled}
    for inst in instances:
        if inst["condition"] == "closed_book":
            continue
        ids = inst["doc_ids"]
        assert ids[inst["gold_index"]] == gold_of[inst["qid"]]
        assert ids.count(gold_of[inst["qid"]]) == 1
        for i, pid in enumerate(ids):
            text_norm = squad_norm[pid] if pid in squad_norm else filler_norm
            has = contains_any(text_norm, qnorm[inst["qid"]])
            assert has == (i == inst["gold_index"]), (inst["id"], pid)

    # ---- write ----
    used_pids.update(f["pid"] for f in filler_passages
                     if any(f["pid"] in i["doc_ids"] for i in instances if i["condition"] == "context"
                            and i["distractor_ratio"] < 1.0))
    with open(out_dir / "passages.jsonl", "w") as f:
        for p in passages + filler_passages:
            if p["pid"] in used_pids:
                f.write(json.dumps({**p, "n_tokens_max": cost[p["pid"]] - header_cost}) + "\n")
    with open(out_dir / "questions.jsonl", "w") as f:
        for q in sampled:
            f.write(json.dumps({k: v for k, v in q.items() if not k.startswith("_")}) + "\n")
    with open(out_dir / "instances.jsonl", "w") as f:
        for inst in instances:
            f.write(json.dumps(inst) + "\n")
    shutil.copy(args.config, out_dir / "config_used.yaml")

    # ---- stats ----
    stats = {"num_questions": len(sampled), "num_instances": len(instances),
             "num_passages_written": len(used_pids), "by_condition": {}, "context_cells": {}}
    for c in ["closed_book", "gold_only", "context"]:
        stats["by_condition"][c] = sum(i["condition"] == c for i in instances)
    ctx = [i for i in instances if i["condition"] == "context"]
    for L in cfg["context_lengths"]:
        for r in cfg["distractor_ratios"]:
            cell = [i for i in ctx if i["context_length"] == L and i["distractor_ratio"] == r]
            toks = {k: [i["n_tokens"][k] for i in cell] for k in cfg["tokenizers"]}
            stats["context_cells"][f"L{L}_r{r}"] = {
                "n": len(cell),
                "n_docs_mean": round(statistics.mean(i["n_docs"] for i in cell), 1),
                "distractor_token_frac_mean": round(statistics.mean(i["distractor_token_frac"] for i in cell), 3),
                **{f"tokens_{k}_min": min(v) for k, v in toks.items()},
                **{f"tokens_{k}_max": max(v) for k, v in toks.items()},
            }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Wrote {out_dir}/ in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
