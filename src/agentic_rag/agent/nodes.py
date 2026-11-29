import json
import re

from langgraph.config import get_stream_writer

from ..obs import annotate, observe
from . import prompts as P
from .graph import State, SubState


def parse_json(text: str, default: dict) -> dict:
    """模型偶尔会在 JSON 外包 ```json 或多说一句；取第一个 {...}，解析失败回退默认值而不是让整题崩掉。"""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else default
    except json.JSONDecodeError:
        return default


class Nodes:
    def __init__(self, llm, retriever, docs: dict, k_sub: int = 5, k_final: int = 5, stream_answer: bool = False):
        self.llm, self.retriever, self.docs = llm, retriever, docs
        self.stream_answer = stream_answer  # 服务端 SSE 场景下逐 token 推送最终答案；评测时关闭
        self.k_sub, self.k_final = k_sub, k_final

    def _ask(self, prompt: str, default: dict, max_tokens: int = 256) -> dict:
        return parse_json(self.llm.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens), default)

    def _passages(self, ids: list[str]) -> str:
        return "\n\n".join(f"[{i + 1}] {self.docs[d].text}" for i, d in enumerate(ids))

    # ---- 节点 ----
    @observe(name="route", as_type="chain")
    def route(self, state: State) -> dict:
        out = self._ask(P.ROUTE.format(question=state["question"]), {"type": "bridge", "query": state["question"]})
        qtype = out.get("type") if out.get("type") in ("simple", "bridge", "comparison") else "bridge"
        return {"qtype": qtype, "query": out.get("query") or state["question"], "round": 1}

    @observe(name="decompose", as_type="chain")
    def decompose(self, state: State) -> dict:
        out = self._ask(P.DECOMPOSE.format(qtype=state["qtype"], question=state["question"]), {"sub_questions": []})
        subs = [s for s in out.get("sub_questions", []) if isinstance(s, str) and s.strip()][:3]
        # 原问题（改写后）也作为一路检索：拆解失败或拆偏时，至少不比单轮检索差
        # 去重（大小写/空白不敏感），避免同一查询重复检索、重复调用 LLM
        seen, uniq = set(), []
        for q in [state["query"], *subs]:
            key = " ".join(q.lower().split())
            if key not in seen:
                seen.add(key)
                uniq.append(q)
        return {"sub_questions": uniq}

    @observe(name="sub_agent", as_type="agent")
    def sub_agent(self, sub: SubState) -> dict:
        """子 Agent：只看到自己的子问题，检索 top-k_sub 并抽取子答案，回传结构化结果而非全部段落。"""
        ids = [d for d, _ in self.retriever.search(sub["sub_question"], k=self.k_sub)]
        out = self._ask(P.EXTRACT.format(passages=self._passages(ids), sub_question=sub["sub_question"]),
                        {"answer": "unknown", "evidence": []})
        ev = [ids[int(i) - 1] for i in out.get("evidence", []) if str(i).isdigit() and 1 <= int(i) <= len(ids)]
        return {"findings": [{"query": sub["sub_question"], "round": sub["round"], "doc_ids": ids,
                              "answer": str(out.get("answer", "unknown")), "evidence": ev}]}

    @observe(name="judge", as_type="chain", capture_input=False)
    def judge(self, state: State) -> dict:
        rnd = max(f["round"] for f in state["findings"])
        notes = "\n".join(f"- Q: {f['query']}\n  A: {f['answer']}" for f in state["findings"])
        out = self._ask(P.JUDGE.format(question=state["question"], findings=notes), {"sufficient": True})
        asked = {f["query"] for f in state["findings"]}
        queries = [] if out.get("sufficient", True) else [q for q in out.get("queries", []) if isinstance(q, str) and q not in asked][:2]
        annotate(round=rnd, sufficient=not queries)
        return {"round": rnd, "next_queries": queries}

    def select_context(self, question: str, findings: list) -> list[str]:
        """证据池（各路检索结果去重）→ 用 cross-encoder 按“原问题 + 已发现的中间实体”重排 → 取 k_final 段。

        只按原问题重排会压低第二跳段落（它和原问题字面相关性弱）；把子答案（如桥接实体名）拼进查询，
        第二跳段落就能拿到高分。最终仍截断到 k_final=5，与单轮基线的上下文预算一致，比较才公平。
        """
        pool = list(dict.fromkeys(d for f in findings for d in f["doc_ids"]))
        known = [f["answer"] for f in findings if f["answer"].strip().lower() not in ("", "unknown")]
        query = question + (" " + " ; ".join(dict.fromkeys(known)) if known else "")
        return [d for d, _ in self.retriever.rerank(query, pool, self.k_final)]

    @observe(name="generate", as_type="chain", capture_input=False)
    def generate(self, state: State) -> dict:
        ids = self.select_context(state["question"], state["findings"])
        notes = "\n".join(f"- {f['query']} -> {f['answer']}" for f in state["findings"])
        messages = [{"role": "user", "content": P.ANSWER.format(
            passages=self._passages(ids), findings=notes, question=state["question"])}]
        if not self.stream_answer:
            return {"context_ids": ids, "answer": self.llm.chat(messages, max_tokens=64)}
        writer = get_stream_writer()  # LangGraph custom 流：节点内部把 token 推给 graph.stream 的调用方
        writer({"context_ids": ids})
        parts = []
        for tok in self.llm.chat_stream(messages, max_tokens=64):
            parts.append(tok)
            writer({"token": tok})
        return {"context_ids": ids, "answer": "".join(parts).strip()}
