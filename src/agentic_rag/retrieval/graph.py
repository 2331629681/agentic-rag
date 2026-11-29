"""LightRAG 图谱检索通道：LLM 从段落抽取实体/关系建图，查询时按实体（local）与主题（global）两级检索。

只在 small 语料（1990 段）上建图：全量 6.6 万段建图约需数亿 tokens。对比实验也只在 small 语料上做。
"""
import asyncio
import hashlib
from threading import Lock

import numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer

from ..config import CACHE, EMBED_MODEL, device, env
from ..obs import annotate, observe


class TokenMeter:
    def __init__(self):
        self.prompt = self.completion = self.calls = 0
        self._lock = Lock()

    def add(self, u) -> None:
        with self._lock:
            self.calls += 1
            if u:
                self.prompt += u.prompt_tokens
                self.completion += u.completion_tokens


def make_rag(working_dir=CACHE / "lightrag_small", max_async: int = 32) -> tuple[LightRAG, TokenMeter]:
    meter = TokenMeter()
    client = AsyncOpenAI(base_url=env("LLM_BASE_URL"), api_key=env("LLM_API_KEY"), timeout=120, max_retries=3)
    model = env("LLM_MODEL")

    async def llm_func(prompt, system_prompt=None, history_messages=None, keyword_extraction=False, **kw) -> str:
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
                   list(history_messages or []) + [{"role": "user", "content": prompt}]
        r = await client.chat.completions.create(model=model, messages=messages, temperature=0,
                                                 extra_body={"thinking": {"type": "disabled"}})
        meter.add(r.usage)
        return r.choices[0].message.content or ""

    st = SentenceTransformer(str(EMBED_MODEL), device=device())
    lock = Lock()

    async def embed(texts: list[str]) -> np.ndarray:
        def run():
            with lock:
                return st.encode(texts, normalize_embeddings=True, batch_size=64)
        return await asyncio.to_thread(run)

    working_dir.mkdir(parents=True, exist_ok=True)
    rag = LightRAG(working_dir=str(working_dir), llm_model_func=llm_func, llm_model_max_async=max_async,
                   embedding_func=EmbeddingFunc(embedding_dim=384, func=embed, max_token_size=512),
                   entity_extract_max_gleaning=0, max_parallel_insert=16)  # 关掉二次补抽：成本减半，召回略降
    return rag, meter


def doc_key(title: str) -> str:
    return "doc-" + hashlib.md5(title.encode()).hexdigest()


class GraphRetriever:
    """把 LightRAG 的检索结果映射回段落 title（插入时 file_path=title），以便和其他检索器同口径算 Recall。

    LightRAG 是 async 的且存储绑定在创建它的事件循环上：在后台线程常驻一个事件循环，
    同步调用方用 run_coroutine_threadsafe 提交查询，多个线程的查询可以在该循环里并发执行。
    每次查询会先调一次 LLM 抽取高/低层关键词，再分别检索实体（local）和关系/主题（global）。
    """

    def __init__(self, titles: list[str], mode: str = "hybrid"):
        import threading
        self.mode = mode
        # LightRAG 存 file_path 时只保留 "/" 之后的部分（当成路径取 basename），
        # 如 "Alliance 90/The Greens Hamburg" 存成 "The Greens Hamburg"，这里映射回完整 title
        self.by_name = {t.rsplit("/", 1)[-1]: t for t in titles}
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.rag, self.meter = make_rag()
        self._submit(self.rag.initialize_storages())

    def _submit(self, coro, timeout: float = 300):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    @observe(name="graph_retrieve", as_type="retriever", capture_output=False)
    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        param = QueryParam(mode=self.mode, chunk_top_k=k, top_k=20, enable_rerank=False)
        data = self._submit(self.rag.aquery_data(query, param=param))
        chunks = (data.get("data") or {}).get("chunks") or []
        names = (c.get("file_path") for c in chunks)
        titles = list(dict.fromkeys(self.by_name[n] for n in names if n in self.by_name))[:k]
        annotate(hits=titles)
        return [(t, 1.0 / (i + 1)) for i, t in enumerate(titles)]
