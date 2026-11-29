"""可观测性：配置了 LANGFUSE_* 时启用 Langfuse 追踪，否则全部退化为 no-op，业务代码不感知。

一条 trace = 一次问答：
  rag-question (agent)
  ├─ route / decompose / judge / generate (chain)  ── 其中的 LLM 调用 (generation：模型、token、耗时)
  └─ sub_agent × N (agent) ── retrieve (retriever：query、命中段落) ── extract (generation)
"""
import openai

from .config import env

ENABLED = bool(env("LANGFUSE_PUBLIC_KEY") and env("LANGFUSE_SECRET_KEY")) and env("LANGFUSE_ENABLED", "1") != "0"

if ENABLED:
    from langfuse import get_client, observe
    from langfuse.openai import OpenAI  # 包装版 SDK：自动记录每次调用为 generation（含 usage 与延迟）
else:
    OpenAI = openai.OpenAI

    def observe(func=None, **_):
        return func if func is not None else (lambda f: f)

    get_client = None


def annotate(**metadata) -> None:
    """给当前 span 补充元数据（检索命中、轮次等），未启用时什么也不做。"""
    if ENABLED:
        get_client().update_current_span(metadata=metadata)


def current_trace_id() -> str | None:
    return get_client().get_current_trace_id() if ENABLED else None


def score(trace_id: str | None, name: str, value: float, comment: str | None = None) -> None:
    if ENABLED and trace_id:
        get_client().create_score(trace_id=trace_id, name=name, value=value, comment=comment)


def flush() -> None:
    if ENABLED:
        get_client().flush()
