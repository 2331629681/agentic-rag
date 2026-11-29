"""在 small 语料上构建 LightRAG 图谱。--limit 先小规模试跑估算成本。"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rag.config import RUNS  # noqa: E402
from agentic_rag.data import load_corpus  # noqa: E402
from agentic_rag.retrieval.graph import doc_key, make_rag  # noqa: E402


async def main(limit: int | None, retry_failed: bool = False) -> None:
    docs = load_corpus("small")[:limit] if limit else load_corpus("small")
    rag, meter = make_rag()
    await rag.initialize_storages()
    t0 = time.time()
    if retry_failed:
        # 同 id/同文件名重插会被判重跳过：先删掉失败文档（连同残留的部分 chunk/实体），再重插所有未 processed 的文档
        status = json.loads((Path(rag.working_dir) / "kv_store_doc_status.json").read_text(encoding="utf-8"))
        for k in sorted(k for k, v in status.items() if v.get("status") == "failed"):
            await rag.adelete_by_doc_id(k)
        done = {k for k, v in status.items() if v.get("status") == "processed"}
        docs = [d for d in docs if doc_key(d.title) not in done]
        print("retrying", len(docs))
    # 每个段落作为一个文档插入，id 由 title 派生（幂等，可断点续建），file_path=title 用于结果映射
    await rag.ainsert([d.text for d in docs], ids=[doc_key(d.title) for d in docs], file_paths=[d.title for d in docs])
    await rag.finalize_storages()
    stats = {"docs": len(docs), "llm_calls": meter.calls, "prompt_tokens": meter.prompt,
             "completion_tokens": meter.completion, "minutes": round((time.time() - t0) / 60, 1)}
    print(json.dumps(stats, ensure_ascii=False))
    out = RUNS / "small" / "lightrag_build.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # 断点续建会跑多次：每次追加一条记录，总成本 = 各次之和
    prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    runs = (prev if isinstance(prev, list) else [prev]) + [stats]
    out.write_text(json.dumps(runs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()
    asyncio.run(main(a.limit, a.retry_failed))
