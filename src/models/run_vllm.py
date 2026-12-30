"""Run a model over the benchmark with vLLM (greedy decoding) and write one JSONL line per instance.

    python -m src.models.run_vllm --model qwen2.5-7b
    python -m src.models.run_vllm --model llama3.1-8b --limit-questions 2   # smoke test
    python -m src.models.run_vllm --model qwen2.5-7b --prompt-style repeat  # -> qwen2.5-7b_repeat.jsonl

Output: results/predictions/<model>.jsonl (+ <model>.meta.json). The run resumes: instances
already in the output file are skipped, so a job that hits its time limit can just be resubmitted.
Each line has the raw output, the cleaned prediction, and SQuAD EM / F1 against the gold answers.
"""
import argparse
import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

from src.data.benchmark import Benchmark
from src.data.prompts import PROMPT_STYLES
from src.eval.metrics import exact_match, f1

MODELS = {
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
}


def clean_prediction(text: str) -> str:
    """First non-empty line, without an 'Answer:' prefix, surrounding quotes or a trailing period."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return ""
    pred = re.sub(r"^(final\s+)?answer\s*:\s*", "", lines[0], flags=re.IGNORECASE)
    pred = pred.strip().strip('"\'*').strip()
    return pred[:-1] if pred.endswith(".") else pred


def select_instances(bench, args):
    insts = bench.instances()
    if args.conditions:
        insts = [i for i in insts if i["condition"] in args.conditions]
    if args.lengths:
        insts = [i for i in insts if i["condition"] != "context" or i["context_length"] in args.lengths]
    if args.limit_questions:
        keep = set(sorted(bench.questions)[: args.limit_questions])
        insts = [i for i in insts if i["qid"] in keep]
    # Short prompts first, so partial runs cover whole cells of the grid.
    return sorted(insts, key=lambda i: (i["context_length"] or 0, i["id"]))


def summarize(path):
    cells = defaultdict(list)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["condition"] == "context":
                cells[("context", r["context_length"], r["distractor_ratio"], r["position"])].append(r)
            else:
                cells[(r["condition"], None, None, None)].append(r)
    print(f"\n{'condition':<12}{'L':>7}{'ratio':>7}{'pos':>6}{'n':>6}{'EM':>8}{'F1':>8}")
    for key in sorted(cells, key=lambda k: tuple(-1 if x is None else x for x in k[1:]) + (k[0],)):
        rs = cells[key]
        em = sum(r["em"] for r in rs) / len(rs)
        f = sum(r["f1"] for r in rs) / len(rs)
        c, L, ratio, pos = (("-" if x is None else x) for x in key)
        print(f"{c:<12}{L:>7}{ratio:>7}{pos:>6}{len(rs):>6}{em:>8.3f}{f:>8.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=f"one of {list(MODELS)} or a Hugging Face model id")
    ap.add_argument("--benchmark-dir", default="data/processed")
    ap.add_argument("--output-dir", default="results/predictions")
    ap.add_argument("--conditions", nargs="+", choices=["closed_book", "gold_only", "context"])
    ap.add_argument("--lengths", nargs="+", type=int, help="only these context lengths")
    ap.add_argument("--limit-questions", type=int, help="only the first N questions (smoke test)")
    ap.add_argument("--prompt-style", default="default", choices=PROMPT_STYLES,
                    help="see src/data/prompts.py; non-default styles add a suffix to the run name")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=1000, help="instances per generate() call / save")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=153)
    args = ap.parse_args()

    model_id = MODELS.get(args.model, args.model)
    run_name = args.model.replace("/", "__")
    if args.prompt_style != "default":
        run_name += f"_{args.prompt_style}"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name}.jsonl"

    bench = Benchmark(args.benchmark_dir)
    insts = select_instances(bench, args)
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    todo = [i for i in insts if i["id"] not in done]
    print(f"{model_id}: {len(insts)} instances selected, {len(done)} already in {out_path}, {len(todo)} to run")
    if not todo:
        summarize(out_path)
        return

    # Build chat-formatted token ids ourselves, so the count is exact and no BOS is doubled.
    # Tokenize chunk by chunk (all 12K prompts at once would take GBs of Python ints).
    # max_model_len comes from the exact token length of every prompt: character count is a
    # poor proxy (token density varies), and an estimate from it crashed a run near the end.
    tok = AutoTokenizer.from_pretrained(model_id)

    def chat_text(inst):
        messages = [{"role": "user", "content": bench.prompt(inst, args.prompt_style)}]
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def encode_many(chunk):
        return tok([chat_text(i) for i in chunk], add_special_tokens=False).input_ids

    max_prompt = 0
    for s in range(0, len(todo), 500):
        max_prompt = max(max_prompt, max(len(p) for p in encode_many(todo[s: s + 500])))
    max_model_len = max_prompt + args.max_new_tokens + 16
    print(f"Longest prompt {max_prompt} tokens -> max_model_len {max_model_len}", flush=True)

    from vllm import LLM, SamplingParams  # imported late: slow, and needs a GPU
    import vllm

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_prefix_caching=True,  # the 5 positions of a cell share a document prefix
        seed=args.seed,
    )
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, seed=args.seed)

    meta = {
        "model": model_id, "run_name": run_name, "prompt_style": args.prompt_style,
        "vllm_version": vllm.__version__,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sampling": {"temperature": 0.0, "max_tokens": args.max_new_tokens, "seed": args.seed},
        "max_model_len": max_model_len, "args": vars(args),
    }
    try:
        import torch
        meta["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    (out_dir / f"{run_name}.meta.json").write_text(json.dumps(meta, indent=2))

    t0 = time.time()
    with open(out_path, "a") as fout:
        for start in range(0, len(todo), args.chunk_size):
            chunk = todo[start: start + args.chunk_size]
            ids = encode_many(chunk)
            too_long = [i["id"] for i, p in zip(chunk, ids) if len(p) + args.max_new_tokens > max_model_len]
            if too_long:
                raise RuntimeError(f"{len(too_long)} prompts exceed max_model_len, e.g. {too_long[0]}")
            outputs = llm.generate([{"prompt_token_ids": p} for p in ids], params, use_tqdm=False)
            for inst, p, out in zip(chunk, ids, outputs):
                raw = out.outputs[0].text
                pred = clean_prediction(raw)
                golds = bench.answers(inst)
                fout.write(json.dumps({
                    "id": inst["id"], "qid": inst["qid"], "model": model_id,
                    "prompt_style": args.prompt_style,
                    "condition": inst["condition"], "context_length": inst["context_length"],
                    "distractor_ratio": inst["distractor_ratio"], "position": inst["position"],
                    "gold_index": inst["gold_index"], "n_docs": inst.get("n_docs", len(inst["doc_ids"])),
                    "prompt_tokens": len(p), "raw_output": raw, "prediction": pred,
                    "finish_reason": out.outputs[0].finish_reason,
                    "em": exact_match(pred, golds), "f1": f1(pred, golds),
                }) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            n = start + len(chunk)
            el = time.time() - t0
            print(f"  {n}/{len(todo)} done ({el / 60:.1f} min, ~{el / n * (len(todo) - n) / 60:.0f} min left)",
                  flush=True)

    summarize(out_path)


if __name__ == "__main__":
    main()
