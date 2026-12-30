"""Load the built benchmark and turn instances into prompts.

    from src.data.benchmark import Benchmark
    bench = Benchmark("data/processed")
    for inst in bench.instances(condition="context", context_length=4096):
        prompt = bench.prompt(inst)
        answers = bench.answers(inst)
"""
import json
from pathlib import Path

from src.data.prompts import build_prompt


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


class Benchmark:
    def __init__(self, processed_dir="data/processed"):
        d = Path(processed_dir)
        self.passages = {p["pid"]: p for p in read_jsonl(d / "passages.jsonl")}
        self.questions = {q["qid"]: q for q in read_jsonl(d / "questions.jsonl")}
        self._instances = read_jsonl(d / "instances.jsonl")

    def instances(self, **filters):
        """Instances whose fields equal all given filters, e.g. condition="gold_only"."""
        return [i for i in self._instances if all(i.get(k) == v for k, v in filters.items())]

    def doc_texts(self, inst):
        return [self.passages[pid]["text"] for pid in inst["doc_ids"]]

    def prompt(self, inst, style="default"):
        q = self.questions[inst["qid"]]["question"]
        return build_prompt(q, self.doc_texts(inst), style)

    def answers(self, inst):
        return self.questions[inst["qid"]]["answers"]

    def __len__(self):
        return len(self._instances)
