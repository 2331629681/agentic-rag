import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.metrics import f1_score, recall_at_k  # noqa: E402
from agentic_rag.retrieval.bm25 import BM25Retriever, tokenize  # noqa: E402
from agentic_rag.retrieval.fusion import rrf  # noqa: E402


def brute_bm25(query, texts, k1=1.5, b=0.75):
    """按公式逐篇直接计算，作为倒排实现的对照。"""
    docs = [tokenize(t) for t in texts]
    n, avgdl = len(docs), sum(map(len, docs)) / len(docs)
    out = []
    for d in docs:
        s = 0.0
        for t in set(tokenize(query)):
            df = sum(t in x for x in docs)
            if df == 0:
                continue
            tf = d.count(t)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avgdl))
        out.append(s)
    return out


def test_bm25_matches_formula():
    texts = ["Paris is the capital of France", "Berlin is in Germany",
             "France borders Germany and Spain", "Spain capital Madrid Madrid"]
    r = BM25Retriever([str(i) for i in range(4)], texts)
    expected = brute_bm25("capital of Spain", texts)
    got = dict(r.search("capital of Spain", k=3))
    for i, s in enumerate(expected):
        if s > 0 and str(i) in got:
            assert abs(got[str(i)] - s) < 1e-4
    assert r.search("capital of Spain", k=3)[0][0] == "3"


def test_rrf_prefers_consensus():
    # b 在两路都排第 2，a/c 各在一路排第 1、另一路缺席 → b 应胜出
    fused = rrf([["a", "b"], ["c", "b"]], k=60)
    assert fused[0][0] == "b"
    assert math.isclose(fused[0][1], 2 / 62)


def test_metrics():
    assert recall_at_k(["x", "a", "y"], ["a", "b"], 5) == 0.5
    assert f1_score("the Drummer", "drummer") == 1.0
    assert f1_score("yes", "no") == 0.0
