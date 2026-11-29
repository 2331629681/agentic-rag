from threading import Lock

from sentence_transformers import CrossEncoder

from ..config import RERANK_MODEL, device
from ..obs import annotate, observe


class RerankRetriever:
    """两阶段检索：召回器取 top-n 候选 → cross-encoder 对 (query, passage) 逐对打分重排。

    bi-encoder 把 query 和文档各自压成一个向量，交互只发生在最后的内积；
    cross-encoder 让两者在每层 attention 里充分交互，精度高但无法预计算，只能用于少量候选。
    """

    def __init__(self, base, texts_by_id: dict[str, str], candidates: int = 30, max_length: int = 512):
        self.base, self.texts, self.candidates = base, texts_by_id, candidates
        self._lock = Lock()  # 多个子 Agent 并发检索时共享同一个模型，GPU 推理串行化
        dev = device()
        # GPU 上用 fp16：显存减半、速度更快，排序结果与 fp32 基本一致（只关心相对顺序）
        self.model = CrossEncoder(str(RERANK_MODEL), device=dev, max_length=max_length,
                                  model_kwargs={"dtype": "float16"} if dev == "cuda" else {})

    def rerank(self, query: str, cand: list[str], k: int) -> list[tuple[str, float]]:
        with self._lock:
            scores = self.model.predict([(query, self.texts[d]) for d in cand],
                                        batch_size=16, show_progress_bar=False)
        ranked = sorted(zip(cand, scores), key=lambda x: -x[1])
        return [(d, float(s)) for d, s in ranked[:k]]

    @observe(name="retrieve", as_type="retriever", capture_output=False)
    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        out = self.rerank(query, [doc_id for doc_id, _ in self.base.search(query, self.candidates)], k)
        annotate(hits=[f"{d} ({s:.2f})" for d, s in out])  # 记录命中段落与重排分数，定位“没检索到”还是“检索到没用上”
        return out
