"""单轮 RAG：检索一次 top-k 段落 → 直接生成。naive / bm25 / hybrid / hybrid+rerank 共用，只换检索器。"""
from ..obs import observe
from ..prompts import answer_messages


class SingleShotRAG:
    def __init__(self, corpus, retriever, llm=None, k: int = 5):
        self.docs = {d.doc_id: d for d in corpus}
        self.retriever, self.llm, self.k = retriever, llm, k

    def retrieve(self, question: str) -> list[str]:
        return [doc_id for doc_id, _ in self.retriever.search(question, k=self.k)]

    @observe(name="rag-question-single", as_type="chain")
    def run(self, question: str) -> dict:
        ids = self.retrieve(question)
        answer = self.llm.chat(answer_messages(question, [self.docs[i] for i in ids])) if self.llm else None
        return {"retrieved": ids, "answer": answer}
