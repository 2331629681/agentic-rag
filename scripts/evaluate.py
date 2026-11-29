"""统一评测入口：每个 pipeline 跑同一批题，保存逐题原始输出(jsonl)与汇总指标(json)。

用法：python scripts/evaluate.py --pipeline naive --n 20 [--retrieval-only]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.config import RUNS  # noqa: E402
from agentic_rag.data import load_corpus, load_questions  # noqa: E402
from agentic_rag.metrics import all_hit_at_k, exact_match, f1_score, recall_at_k  # noqa: E402
from agentic_rag import obs  # noqa: E402


def build(name: str, corpus, llm):
    from agentic_rag.pipelines.single_shot import SingleShotRAG
    ids, texts = [d.doc_id for d in corpus], [d.text for d in corpus]

    def dense():
        from agentic_rag.retrieval.dense import DenseRetriever
        return DenseRetriever(ids, texts)

    def bm25():
        from agentic_rag.retrieval.bm25 import BM25Retriever
        return BM25Retriever(ids, texts)

    def hybrid():
        from agentic_rag.retrieval.fusion import HybridRetriever
        return HybridRetriever([bm25(), dense()])

    def rerank(extra=()):
        from agentic_rag.retrieval.fusion import HybridRetriever
        from agentic_rag.retrieval.rerank import RerankRetriever
        return RerankRetriever(HybridRetriever([bm25(), dense(), *extra]), dict(zip(ids, texts)))

    def graph():
        from agentic_rag.retrieval.graph import GraphRetriever
        return GraphRetriever(ids)

    retrievers = {"naive": dense, "bm25": bm25, "hybrid": hybrid, "rerank": rerank}
    # 图谱通道作为第三路召回并入 RRF，再统一重排（只在 small 语料上有图谱）
    if name in ("agentic", "agentic_graph"):
        from agentic_rag.pipelines.agentic import AgenticRAG
        return AgenticRAG(corpus, rerank([graph()] if name == "agentic_graph" else []), llm)
    if name == "rerank_graph":
        return SingleShotRAG(corpus, rerank([graph()]), llm)
    if name == "graph":
        return SingleShotRAG(corpus, graph(), llm)
    if name in retrievers:
        return SingleShotRAG(corpus, retrievers[name](), llm)
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--corpus", default="full", choices=["full", "small"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    llm = None
    if not args.retrieval_only:
        from agentic_rag.llm import LLM
        llm = LLM()
    corpus = load_corpus(args.corpus)
    qs = load_questions(args.n)
    pipe = build(args.pipeline, corpus, llm)

    @obs.observe(name="eval-item", as_type="chain", capture_output=False)
    def one(q):
        t0 = time.time()
        obs.annotate(qid=q["id"], qtype=q["type"], gold=q["answer"], gold_titles=q["gold_titles"], run=args.pipeline)
        try:
            out = pipe.run(q["question"])
        except Exception as e:  # 单题失败不中断整轮评测，记录错误便于排查
            out = {"retrieved": [], "answer": "", "error": repr(e)}
        out["latency_s"] = round(time.time() - t0, 2)
        rec = {"id": q["id"], "type": q["type"], "question": q["question"], "gold_answer": q["answer"],
               "gold_titles": q["gold_titles"], **out,
               "recall@5": recall_at_k(out["retrieved"], q["gold_titles"], 5),
               "all_hit@5": all_hit_at_k(out["retrieved"], q["gold_titles"], 5)}
        if "retrieved_all" in out:  # Agentic 多路检索的证据池（未截断），衡量“找到过”与“送进生成”之间的损失
            rec["pool_all_hit"] = all_hit_at_k(out["retrieved_all"], q["gold_titles"], len(out["retrieved_all"]))
            rec["pool_size"] = len(out["retrieved_all"])
        if out.get("answer") is not None:
            rec["em"] = exact_match(out["answer"], q["answer"])
            rec["f1"] = f1_score(out["answer"], q["answer"])
        # 评测分数挂到 trace 上：Langfuse 里按 f1=0 / all_hit=0 过滤即可批量定位失败用例
        tid = obs.current_trace_id()
        rec["trace_id"] = tid
        for name in ("f1", "all_hit@5", "recall@5"):
            if name in rec:
                obs.score(tid, name, rec[name])
        return rec

    # 检索阶段是 CPU 计算，线程并发收益来自 LLM 的网络 IO
    with ThreadPoolExecutor(args.workers if llm else 1) as ex:
        recs = list(ex.map(one, qs))

    obs.flush()
    name = f"{args.corpus}/{args.pipeline}{'_ret' if args.retrieval_only else ''}_n{len(qs)}{args.tag}"
    out_dir = RUNS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    mean = lambda key, rs=recs: round(sum(r[key] for r in rs) / len(rs), 4) if rs and key in rs[0] else None
    summary = {"pipeline": args.pipeline, "corpus": args.corpus, "n": len(qs), "recall@5": mean("recall@5"),
               "all_hit@5": mean("all_hit@5"), "em": mean("em"), "f1": mean("f1"),
               "pool_all_hit": mean("pool_all_hit"), "pool_size": mean("pool_size"),
               "errors": sum("error" in r for r in recs),
               "avg_latency_s": mean("latency_s")}
    for t in ("bridge", "comparison"):
        sub = [r for r in recs if r["type"] == t]
        summary[f"{t}_n"] = len(sub)
        summary[f"{t}_recall@5"] = mean("recall@5", sub)
        summary[f"{t}_f1"] = mean("f1", sub)
    if llm:
        u = llm.usage
        summary.update(llm_calls=u.calls, prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens)
    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
