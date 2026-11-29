"""阶段①：从 HotpotQA dev (distractor) 抽样 N 题作为评测集，并构建两套检索语料。

输出：
  data/questions.jsonl     每行一题：id / question / answer / type / level / gold_titles
  data/corpus_small.jsonl  只含抽样题的候选段落（每题 2 金标 + 8 干扰，约 2k 段）
  data/corpus_full.jsonl   全部 7405 道 dev 题的候选段落（约 6.6 万段，默认评测语料，不入 git）

为什么默认用 full：small 语料下朴素向量检索 Recall@5 已达 0.89，后续优化没有区分度；
full 语料干扰段多 30 倍，更接近真实检索场景。
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def paragraphs(row):
    ctx = row["context"]
    return zip(ctx["title"], (list(s) for s in ctx["sentences"]))


def dump(path: Path, items) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(ROOT / "data/raw/hotpot_dev_distractor.parquet")
    idx = sorted(random.Random(args.seed).sample(range(len(df)), args.n))
    sub = df.iloc[idx]

    small: dict[str, list[str]] = {}
    questions = []
    for _, row in sub.iterrows():
        for title, sents in paragraphs(row):
            small.setdefault(title, sents)
        questions.append({
            "id": row["id"], "question": row["question"], "answer": row["answer"],
            "type": row["type"], "level": row["level"],
            "gold_titles": sorted(set(row["supporting_facts"]["title"])),
        })

    # 全量语料按 dev 顺序、title 去重。dev 中有 54 个 title 在不同题里内容不一致，
    # 以抽样题看到的版本为准，保证金标段落与题目标注一致。
    full: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        for title, sents in paragraphs(row):
            full.setdefault(title, small.get(title, sents))

    doc = lambda t, s: {"doc_id": t, "title": t, "sentences": s}
    dump(ROOT / "data/questions.jsonl", questions)
    dump(ROOT / "data/corpus_small.jsonl", (doc(t, s) for t, s in small.items()))
    dump(ROOT / "data/corpus_full.jsonl", (doc(t, s) for t, s in full.items()))
    types = pd.Series([q["type"] for q in questions]).value_counts().to_dict()
    print(f"dev={len(df)} sampled={len(questions)} seed={args.seed} small={len(small)} full={len(full)} types={types}")


if __name__ == "__main__":
    main()
