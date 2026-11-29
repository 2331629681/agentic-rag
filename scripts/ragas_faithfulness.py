"""用 RAGAS Faithfulness 评估答案是否被检索上下文支撑（在 .venv-eval 环境运行）。

Faithfulness = 被上下文支撑的陈述数 / 答案拆出的陈述总数：
  ① LLM 把（问题, 答案）改写成原子陈述；② 逐条对上下文做 NLI 判断是否可推出。
它衡量“有没有幻觉”，不衡量“对不对”：答错但忠于检索到的错误段落，分数仍然高。

用法：.venv-eval/Scripts/python.exe scripts/ragas_faithfulness.py --run rerank_n200 --n 200
"""
import argparse
import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def load_texts(corpus: str) -> dict[str, str]:
    out = {}
    with open(ROOT / f"data/corpus_{corpus}.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["doc_id"]] = f"{d['title']}: {''.join(d['sentences'])}"
    return out


async def main(run: str, corpus: str, n: int, concurrency: int) -> None:
    run_dir = ROOT / "runs" / corpus / run
    recs = [json.loads(l) for l in open(run_dir / "predictions.jsonl", encoding="utf-8")][:n]
    texts = load_texts(corpus)
    client = AsyncOpenAI(base_url=os.getenv("LLM_BASE_URL"), api_key=os.getenv("LLM_API_KEY"), timeout=120, max_retries=3)
    # 评测用的裁判模型与被测模型相同（受限于可用 API），存在“自己评自己”的偏差，报告中需注明
    llm = llm_factory(os.getenv("LLM_MODEL"), client=client, extra_body={"thinking": {"type": "disabled"}})
    metric = Faithfulness(llm=llm)
    sem = asyncio.Semaphore(concurrency)

    async def one(r):
        async with sem:
            try:
                res = await metric.ascore(user_input=r["question"], response=r["answer"],
                                          retrieved_contexts=[texts[d] for d in r["retrieved"]])
                return {"id": r["id"], "faithfulness": res.value, "f1": r["f1"]}
            except Exception as e:
                return {"id": r["id"], "faithfulness": None, "f1": r["f1"], "error": repr(e)[:300]}

    rows = await asyncio.gather(*(one(r) for r in recs))
    with open(run_dir / "ragas.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    ok = [r for r in rows if r["faithfulness"] is not None]
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    summary = {"run": run, "n": len(rows), "scored": len(ok), "faithfulness": mean([r["faithfulness"] for r in ok]),
               # 答错题里的忠实度：区分“检索错了但照实回答”和“凭空编造”
               "faithfulness_when_wrong": mean([r["faithfulness"] for r in ok if r["f1"] == 0]),
               "faithfulness_when_right": mean([r["faithfulness"] for r in ok if r["f1"] > 0])}
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    m["faithfulness"] = summary["faithfulness"]
    if n >= len(recs) and len(recs) == m["n"]:
        (run_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print("errors:", [r["error"] for r in rows if "error" in r][:3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--corpus", default="full")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    asyncio.run(main(a.run, a.corpus, a.n, a.concurrency))
