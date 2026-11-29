from ..agent.graph import build_graph
from ..agent.nodes import Nodes
from ..obs import observe


class AgenticRAG:
    def __init__(self, corpus, retriever, llm, max_rounds: int = 2, stream_answer: bool = False):
        self.nodes = Nodes(llm, retriever, {d.doc_id: d for d in corpus}, stream_answer=stream_answer)
        self.graph = build_graph(self.nodes, max_rounds=max_rounds)

    @observe(name="rag-question", as_type="agent")
    def run(self, question: str) -> dict:
        s = self.graph.invoke({"question": question, "findings": []})
        pool = list(dict.fromkeys(d for f in s["findings"] for d in f["doc_ids"]))
        return {"retrieved": s["context_ids"], "retrieved_all": pool, "answer": s["answer"],
                "qtype": s["qtype"], "rounds": s["round"],
                "trace": [{k: f[k] for k in ("round", "query", "answer")} for f in s["findings"]]}
