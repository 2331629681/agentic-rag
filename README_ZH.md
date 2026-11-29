<div align="center">

# agentic-rag

**面向多跳问答的 Agentic RAG 系统：手写 BM25 + 向量 RRF 混合检索、重排、LangGraph 问题拆解与证据补检、FastAPI SSE 流式服务与 HotpotQA 消融评测。**

<p>
  <a href="README.md">English</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#hotpotqa-评测与消融取舍">评测与消融</a> ·
  <a href="#快速开始">快速开始</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Orchestration-LangGraph_%7C_FastAPI_SSE-0f766e?style=flat-square" alt="LangGraph" />
  <img src="https://img.shields.io/badge/Retrieval-BM25_%2B_BGE_RRF_%2B_Reranker-2563eb?style=flat-square" alt="Hybrid Retrieval" />
  <img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="MIT License" />
</p>

</div>

---

## 项目简介

针对朴素 RAG 在多跳推理问题中容易漏召回桥接实体证据的问题，**`agentic-rag`** 基于 **LangGraph** 构建了支持意图路由、问题拆解、子查询并发混合检索、证据完备性判断与补检的多跳问答系统，并通过 **FastAPI + SSE** 流式输出、接入 **Langfuse** 链路追踪。

---

## 系统架构

```mermaid
flowchart TB
    Q["用户多跳问题"] --> Route["意图路由与问题拆解<br/>(agent/nodes.py)"]
    Route --> SubQ["子问题并发检索"]

    subgraph Hybrid["混合检索与精排栈 (src/agentic_rag/retrieval/)"]
        direction LR
        BM["手写 BM25 倒排索引<br/>(bm25.py)"]
        DN["BGE 向量检索<br/>(dense.py)"]
        BM --> RRF["RRF 融合<br/>(fusion.py)"]
        DN --> RRF
        RRF --> RR["BGE Reranker 精排<br/>(rerank.py)"]
    end

    SubQ --> Hybrid
    Hybrid --> Judge{"证据完备性判断"}
    Judge -->|"证据不足 -> 触发补检"| SubQ
    Judge -->|"证据完备"| Gen["基于证据流式生成<br/>(FastAPI SSE + Langfuse Trace)"]
```

---

## HotpotQA 评测与消融取舍（200 题 · 约 6.6 万段语料）

| 链路阶段 | Recall@5 | 答案 F1 | RAGAS 忠实度 | 工程取舍结论 |
| :--- | :---: | :---: | :---: | :--- |
| 单路向量基线 | 0.785 | 0.624 | 0.732 | Baseline |
| 混合检索（BM25 + BGE RRF + BGE Reranker） | 0.875 | 0.675 | — | 采用 |
| **Agentic 多跳编排（LangGraph 拆解 + 完备性补检）** | **0.915** | **0.731** | **0.795** | **最终采用方案** |
| Agentic + GraphRAG（LightRAG 消融实验） | — | +0.002（差异不显著） | — | **理性放弃**（平均延迟增约 48%） |

对 84 道错题做系统归因后，定位到当前链路的主要瓶颈位于生成阶段而非召回阶段。

---

## 目录结构

```text
agentic-rag/
├── src/agentic_rag/
│   ├── retrieval/          # bm25.py / dense.py / fusion.py / rerank.py / graph.py
│   ├── agent/              # LangGraph 状态图（graph.py / nodes.py / prompts.py）
│   ├── pipelines/          # single_shot.py 对比 agentic.py
│   ├── api.py              # FastAPI + SSE 流式服务接口
│   ├── metrics.py          # Recall@k / EM / F1 评测指标
│   └── obs.py              # Langfuse 可观测追踪
├── scripts/                # 数据准备、全量评测、RAGAS 忠实度、错题归因、显著性检验、LightRAG 消融
└── tests/                  # 检索与 API 单元测试
```

---

## 快速开始

```bash
python -m pip install -r requirements.txt
cp .env.example .env   # 填入模型 API Key 与可选 Langfuse 配置

# 运行单元测试
python -m pytest -v

# 启动 FastAPI SSE 流式服务
uvicorn agentic_rag.api:app --reload --port 8000
```

## License

[MIT License](LICENSE)
