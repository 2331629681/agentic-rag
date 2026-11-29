"""Agentic RAG 的 LangGraph 图定义。

    route ─┬─ simple ─────────────┐
           └─ bridge/comparison → decompose
                                  │
               ┌──── Send × N ────┘            （Map：子问题并行检索）
               ▼
            sub_agent (检索 + 抽取子答案)
               │  （Reduce：findings 用 operator.add 合并）
               ▼
             judge ── 证据不足且 round < max ──→ Send × M 新查询 → sub_agent
               │
               ▼ 证据充分 / 达到上限
            generate → END
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


class Finding(TypedDict):
    query: str
    round: int
    doc_ids: list[str]   # 该子问题检索到的段落（已重排，按相关度降序）
    answer: str          # 子 Agent 抽取出的子答案，"unknown" 表示没找到
    evidence: list[str]  # 子 Agent 声明用到的段落


class State(TypedDict):
    question: str
    qtype: str
    query: str
    sub_questions: list[str]
    findings: Annotated[list[Finding], operator.add]  # 并行分支各自追加，由 reducer 合并
    round: int
    next_queries: list[str]
    context_ids: list[str]
    answer: str


class SubState(TypedDict):
    """Send 给子 Agent 的私有输入：只带它需要的字段，彼此隔离。"""
    question: str
    sub_question: str
    round: int


def build_graph(nodes, max_rounds: int = 2):
    g = StateGraph(State)
    g.add_node("route", nodes.route)
    g.add_node("decompose", nodes.decompose)
    g.add_node("sub_agent", nodes.sub_agent)
    g.add_node("judge", nodes.judge)
    g.add_node("generate", nodes.generate)

    def fan_out(queries: list[str], state: State, rnd: int) -> list[Send]:
        return [Send("sub_agent", {"question": state["question"], "sub_question": q, "round": rnd}) for q in queries]

    def after_route(state: State):
        if state["qtype"] == "simple":
            return fan_out([state["query"]], state, 1)
        return "decompose"

    def after_decompose(state: State):
        return fan_out(state["sub_questions"], state, 1)

    def after_judge(state: State):
        if state["next_queries"] and state["round"] < max_rounds:
            return fan_out(state["next_queries"], state, state["round"] + 1)
        return "generate"

    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, ["decompose", "sub_agent"])
    g.add_conditional_edges("decompose", after_decompose, ["sub_agent"])
    g.add_edge("sub_agent", "judge")  # 所有并行 sub_agent 完成后 judge 才执行一次（同一 superstep 汇合）
    g.add_conditional_edges("judge", after_judge, ["sub_agent", "generate"])
    g.add_edge("generate", END)
    return g.compile()
