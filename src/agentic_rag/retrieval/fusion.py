def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion：score(d) = Σ_r 1 / (k + rank_r(d))，rank 从 1 开始。

    只用名次、不用原始分数，所以 BM25 分数（无上界）和余弦相似度（[-1,1]）不需要归一化就能融合。
    k=60 来自原论文（Cormack et al., 2009），作用是压平头部名次之间的差距，让多路都排得靠前的文档胜出。
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class HybridRetriever:
    """多路召回 + RRF 融合。每路各取 top-n 候选，融合后截断到 k。"""

    def __init__(self, retrievers: list, candidates: int = 50, rrf_k: int = 60):
        self.retrievers, self.candidates, self.rrf_k = retrievers, candidates, rrf_k

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        rankings = [[doc_id for doc_id, _ in r.search(query, self.candidates)] for r in self.retrievers]
        return rrf(rankings, self.rrf_k)[:k]
