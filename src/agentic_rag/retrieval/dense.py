import hashlib
from threading import Lock

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import BGE_QUERY_PREFIX, CACHE, EMBED_MODEL, device


class DenseRetriever:
    """向量检索：bge-small-en-v1.5，归一化后内积 = 余弦相似度。语料仅几千条，暴力检索即可，不需要 ANN 索引。"""

    def __init__(self, ids: list[str], texts: list[str], batch_size: int = 64):
        self.ids = ids
        self._lock = Lock()
        self.model = SentenceTransformer(str(EMBED_MODEL), device=device())
        key = hashlib.md5("\n".join(texts).encode()).hexdigest()[:12]
        path = CACHE / f"emb_{key}.npy"
        if path.exists():
            self.emb = np.load(path)
        else:
            CACHE.mkdir(exist_ok=True)
            self.emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                         show_progress_bar=True).astype(np.float32)
            np.save(path, self.emb)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        with self._lock:
            q = self.model.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]
