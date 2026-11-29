import math
import re
from collections import Counter, defaultdict

import numpy as np

# 只去掉最高频的功能词；HotpotQA 问题里实体名是主要信号，不做词干化以免误合并专名
STOPWORDS = set("""a an the of in on at to for from by with and or is was are were be been which who whom
what when where why how that this these those it its as did does do has have had his her their""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    """倒排索引版 BM25（Okapi）。查询只遍历命中词的倒排表，复杂度与语料规模无关。

    score(q, d) = Σ_t IDF(t) · tf·(k1+1) / (tf + k1·(1 - b + b·|d|/avgdl))
    IDF(t) = ln(1 + (N - df + 0.5) / (df + 0.5))   （Lucene 变体，保证非负）
    """

    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.ids, self.k1, self.b = ids, k1, b
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(len(texts), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            lengths[i] = len(toks)
            for term, tf in Counter(toks).items():
                postings[term].append((i, tf))
        n = len(texts)
        norm = k1 * (1 - b + b * lengths / lengths.mean())  # 每篇文档的长度归一项，预先算好
        self.index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, plist in postings.items():
            doc_idx = np.fromiter((d for d, _ in plist), dtype=np.int32, count=len(plist))
            tf = np.fromiter((t for _, t in plist), dtype=np.float32, count=len(plist))
            idf = math.log(1 + (n - len(plist) + 0.5) / (len(plist) + 0.5))
            # 预计算每个 (term, doc) 的得分贡献，查询时只做累加
            self.index[term] = (doc_idx, idf * tf * (k1 + 1) / (tf + norm[doc_idx]))
        self.n = n

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            if term in self.index:
                doc_idx, contrib = self.index[term]
                scores[doc_idx] += contrib
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i])) for i in top if scores[i] > 0]
