"""问答服务：POST /ask 一次性返回；POST /ask/stream 以 SSE 推送 Agent 中间步骤与答案 token。

启动：uvicorn agentic_rag.api:app --app-dir src --host 127.0.0.1 --port 8000
设置环境变量 API_TOKEN 后需带 Authorization: Bearer <token>；未设置时无鉴权，仅应绑定在本机回环地址。
"""
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager
from typing import Iterator, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .config import env
from .data import load_corpus
from .llm import LLM
from .pipelines.agentic import AgenticRAG
from .pipelines.single_shot import SingleShotRAG
from .retrieval.bm25 import BM25Retriever
from .retrieval.dense import DenseRetriever
from .retrieval.fusion import HybridRetriever
from .retrieval.rerank import RerankRetriever

log = logging.getLogger("agentic_rag.api")
S: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # 模型与索引只在启动时加载一次（BM25 建索引 + 向量缓存 + reranker 约 1 分钟）
    corpus = load_corpus(env("CORPUS", "full"))
    ids, texts = [d.doc_id for d in corpus], [d.text for d in corpus]
    rerank = RerankRetriever(HybridRetriever([BM25Retriever(ids, texts), DenseRetriever(ids, texts)]),
                             dict(zip(ids, texts)))
    llm = LLM(timeout=30, max_retries=2)
    S.update(docs={d.doc_id: d for d in corpus}, llm=llm,
             agentic=AgenticRAG(corpus, rerank, llm, stream_answer=True),
             single=SingleShotRAG(corpus, rerank, llm))
    yield
    S.clear()


app = FastAPI(title="Agentic RAG", lifespan=lifespan)


def auth(authorization: str | None = Header(default=None)) -> None:
    token = env("API_TOKEN")
    if token and not (authorization and secrets.compare_digest(authorization, f"Bearer {token}")):
        raise HTTPException(status_code=401, detail="invalid token")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    mode: Literal["agentic", "single"] = "agentic"


def titles(ids: list[str]) -> list[str]:
    return [S["docs"][d].title for d in ids]


@app.get("/health")
def health() -> dict:
    return {"ok": bool(S)}


@app.post("/ask", dependencies=[Depends(auth)])
def ask(req: AskRequest) -> dict:
    t0, degraded = time.time(), False
    try:
        out = (S["agentic"] if req.mode == "agentic" else S["single"]).run(req.question)
    except Exception as e:  # Agent 链路任一环节失败 → 降级为单轮检索问答，保证有答案
        if req.mode != "agentic":
            raise HTTPException(status_code=503, detail="LLM unavailable") from e
        log.exception("agentic failed, degrade to single-shot")
        out, degraded = S["single"].run(req.question), True
    return {"answer": out["answer"], "contexts": titles(out["retrieved"]), "trace": out.get("trace", []),
            "degraded": degraded, "latency_s": round(time.time() - t0, 2)}


def sse(event: str, data: dict) -> str:
    # SSE 帧格式：event 行 + data 行 + 空行；data 用 JSON，避免换行破坏帧边界
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


STEP_VIEW = {
    "route": lambda u: {"type": u["qtype"], "query": u["query"]},
    "decompose": lambda u: {"sub_questions": u["sub_questions"]},
    "sub_agent": lambda u: {k: u["findings"][0][k] for k in ("round", "query", "answer")},
    "judge": lambda u: {"next_queries": u["next_queries"]},
    "generate": lambda u: {"done": True},
}


def stream_single(question: str) -> Iterator[str]:
    t0 = time.time()
    try:
        out = S["single"].run(question)
    except Exception:
        log.exception("single-shot failed")
        yield sse("error", {"message": "LLM unavailable"})
        return
    yield sse("contexts", {"titles": titles(out["retrieved"])})
    yield sse("token", {"text": out["answer"]})
    yield sse("done", {"latency_s": round(time.time() - t0, 2)})


def stream_agentic(question: str) -> Iterator[str]:
    t0, sent_token = time.time(), False
    try:
        for mode, chunk in S["agentic"].graph.stream({"question": question, "findings": []},
                                                     stream_mode=["updates", "custom"]):
            if mode == "custom":
                if "token" in chunk:
                    sent_token = True
                    yield sse("token", {"text": chunk["token"]})
                else:
                    yield sse("contexts", {"titles": titles(chunk["context_ids"])})
            else:
                for node, update in chunk.items():
                    yield sse("step", {"node": node, **STEP_VIEW[node](update)})
    except Exception as e:
        log.exception("stream failed")
        if sent_token:  # 已经推出部分答案，无法撤回，只能告知客户端中断
            yield sse("error", {"message": "stream interrupted"})
            return
        yield sse("degraded", {"reason": type(e).__name__})
        try:
            out = S["single"].run(question)
            yield sse("contexts", {"titles": titles(out["retrieved"])})
            yield sse("token", {"text": out["answer"]})
        except Exception:
            yield sse("error", {"message": "LLM unavailable"})
            return
    yield sse("done", {"latency_s": round(time.time() - t0, 2)})


@app.post("/ask/stream", dependencies=[Depends(auth)])
def ask_stream(req: AskRequest) -> StreamingResponse:
    # 同步生成器由 Starlette 放到线程池里迭代，不阻塞事件循环
    gen = stream_agentic(req.question) if req.mode == "agentic" else stream_single(req.question)
    return StreamingResponse(gen, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
