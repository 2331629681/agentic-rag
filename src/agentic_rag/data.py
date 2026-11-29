import json
from dataclasses import dataclass

from .config import DATA


@dataclass
class Doc:
    doc_id: str
    title: str
    sentences: list[str]

    @property
    def text(self) -> str:
        # 标题拼进正文：HotpotQA 很多问题靠实体名命中段落，标题是强信号
        return f"{self.title}: {''.join(self.sentences)}"


def load_corpus(name: str = "full") -> list[Doc]:
    with open(DATA / f"corpus_{name}.jsonl", encoding="utf-8") as f:
        return [Doc(**json.loads(line)) for line in f]


def load_questions(n: int | None = None) -> list[dict]:
    with open(DATA / "questions.jsonl", encoding="utf-8") as f:
        qs = [json.loads(line) for line in f]
    return qs[:n] if n else qs
