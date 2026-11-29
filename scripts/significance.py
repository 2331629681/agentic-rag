"""配对 bootstrap：同一批题上两个方法的指标差及 95% 置信区间，判断提升是否超出 200 题的抽样噪声。"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_rag.config import RUNS  # noqa: E402

PAIRS = [
    ("full/naive_n200", "full/rerank_n200"),
    ("full/rerank_n200", "full/agentic_n200"),
    ("small/rerank_n200", "small/agentic_n200"),
    ("small/rerank_n200", "small/rerank_graph_n200"),
    ("small/agentic_n200", "small/agentic_graph_n200"),
]


def load(run: str) -> dict:
    with open(RUNS / run / "predictions.jsonl", encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def main(n_boot: int = 5000) -> None:
    rng = np.random.default_rng(0)
    lines = ["| A -> B | metric | diff | 95% CI |", "|---|---|---|---|"]
    for a, b in PAIRS:
        A, B = load(a), load(b)
        ids = sorted(A.keys() & B.keys())
        for m in ("recall@5", "f1"):
            d = np.array([B[i][m] - A[i][m] for i in ids])
            boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            lines.append(f"| {a} -> {b} | {m} | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    out = RUNS / "significance.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
