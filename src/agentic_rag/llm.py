"""OpenAI 兼容 LLM 客户端：超时 + 指数退避重试（SDK 内置）→ 主模型失败后降级到备用模型。"""
import logging
from dataclasses import dataclass, field
from threading import Lock
from typing import Iterator

import openai

from .config import env
from .obs import OpenAI

log = logging.getLogger(__name__)

# 只对“换个模型可能就好了”的错误降级；参数错误(400)、鉴权错误(401)换模型也没用，直接抛出
RETRYABLE = (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError)


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    fallbacks: int = 0
    _lock: Lock = field(default_factory=Lock, repr=False)

    def add(self, u, fallback: bool = False) -> None:
        with self._lock:
            if u:
                self.prompt_tokens += u.prompt_tokens
                self.completion_tokens += u.completion_tokens
            self.calls += 1
            self.fallbacks += fallback


@dataclass
class Endpoint:
    name: str
    client: OpenAI
    model: str
    extra_body: dict


class LLM:
    def __init__(self, timeout: float = 60, max_retries: int = 3):
        if not env("LLM_API_KEY"):
            raise RuntimeError("LLM_API_KEY 未配置：请在项目根目录 .env 中设置")
        # DeepSeek V4 默认开推理模式：短答案场景推理 token 是纯成本且拖慢延迟，默认关闭
        thinking = {"thinking": {"type": env("LLM_THINKING", "disabled")}}
        self.endpoints = [Endpoint("primary", OpenAI(base_url=env("LLM_BASE_URL"), api_key=env("LLM_API_KEY"),
                                                     timeout=timeout, max_retries=max_retries),
                                   env("LLM_MODEL", "deepseek-v4-flash"), thinking)]
        if env("FALLBACK_API_KEY") and env("FALLBACK_MODEL"):
            # 备用模型少重试一次：走到这里说明主链路已经耗掉了重试预算，要尽快给用户结果
            self.endpoints.append(Endpoint("fallback", OpenAI(base_url=env("FALLBACK_BASE_URL"),
                                                              api_key=env("FALLBACK_API_KEY"),
                                                              timeout=timeout, max_retries=1),
                                           env("FALLBACK_MODEL"),
                                           # 备用模型若也是 DeepSeek V4 系列需同样关推理；其他厂商不认该参数，默认不传
                                           {"thinking": {"type": env("FALLBACK_THINKING")}} if env("FALLBACK_THINKING") else {}))
        self.model = self.endpoints[0].model
        self.usage = Usage()

    def _try(self, fn):
        last = None
        for i, ep in enumerate(self.endpoints):
            try:
                return fn(ep), i > 0
            except RETRYABLE as e:
                last = e
                log.warning("LLM endpoint %s failed after retries: %r", ep.name, e)
        raise last

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 512) -> str:
        def call(ep: Endpoint):
            return ep.client.chat.completions.create(model=ep.model, messages=messages, temperature=temperature,
                                                     max_tokens=max_tokens, extra_body=ep.extra_body)
        resp, fell_back = self._try(call)
        self.usage.add(resp.usage, fell_back)
        return (resp.choices[0].message.content or "").strip()

    def chat_stream(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 512) -> Iterator[str]:
        """流式输出。降级只发生在拿到第一个 token 之前：已经推给用户的内容无法撤回，中途断流只能报错。"""
        def open_stream(ep: Endpoint):
            stream = ep.client.chat.completions.create(model=ep.model, messages=messages, temperature=temperature,
                                                       max_tokens=max_tokens, extra_body=ep.extra_body, stream=True,
                                                       stream_options={"include_usage": True})
            it = iter(stream)
            return it, next(it)  # 预取首个 chunk：建连/首包失败都会在这里抛出，从而触发降级

        (it, first), fell_back = self._try(open_stream)
        usage = None
        for chunk in _chain(first, it):
            if chunk.usage:
                usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
        self.usage.add(usage, fell_back)


def _chain(first, rest):
    yield first
    yield from rest
