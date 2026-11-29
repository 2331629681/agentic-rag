import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = ROOT / "models"
CACHE = ROOT / ".cache"
RUNS = ROOT / "runs"

load_dotenv(ROOT / ".env")

EMBED_MODEL = MODELS / "bge-small-en-v1.5"
RERANK_MODEL = MODELS / "bge-reranker-base"
# bge v1.5 英文检索：query 端加指令，passage 端不加
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
