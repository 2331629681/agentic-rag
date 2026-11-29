"""失败用例归因：把 F1<1 的题按链路环节分类，附 Langfuse trace 链接便于逐条下钻。

  retrieval_miss : 证据池里就缺金标段落 → 检索/查询改写问题
  selection_drop : 证据池里有，但没进最终 top-5 上下文 → 证据选择（重排/截断）问题
  generation     : 金标段落都在上下文里，答案仍不对 → 生成/推理问题
  format_only    : 答案语义正确、只是与金标措辞不同（F1 在 (0,1) 且 EM=0）→ 评测口径问题
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_rag.config import RUNS, env  # noqa: E402


def classify(r: dict) -> str:
    gold = set(r["gold_titles"])
    pool = set(r.get("retrieved_all", r["retrieved"]))
    ctx = set(r["retrieved"])
    if not gold <= pool:
        return "retrieval_miss"
    if not gold <= ctx:
        return "selection_drop"
    return "partial_match" if r["f1"] > 0 else "generation"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--corpus", default="full")
    a = ap.parse_args()
    run_dir = RUNS / a.corpus / a.run
    recs = [json.loads(l) for l in open(run_dir / "predictions.jsonl", encoding="utf-8")]
    fails = [dict(r, category=classify(r)) for r in recs if r.get("f1", 0) < 1]
    host = env("LANGFUSE_HOST")
    lines = [f"# 失败用例归因：{a.run}", "", f"共 {len(recs)} 题，F1<1 的 {len(fails)} 题。", "",
             "| 类别 | 题数 | 占失败比例 |", "|---|---|---|"]
    cnt = Counter(f["category"] for f in fails)
    for c, n in cnt.most_common():
        lines.append(f"| {c} | {n} | {n / len(fails):.0%} |")
    lines += ["", "| 类别 | 问题 | 金标答案 | 模型答案 | F1 | 缺失的金标段落 | trace |", "|---|---|---|---|---|---|---|"]
    for f in sorted(fails, key=lambda x: x["category"]):
        missing = sorted(set(f["gold_titles"]) - set(f["retrieved"]))
        link = f"[trace]({host}/trace/{f['trace_id']})" if f.get("trace_id") and host else "-"
        q = f["question"].replace("|", "/")[:90]
        lines.append(f"| {f['category']} | {q} | {f['gold_answer']} | {f['answer']} | {f['f1']:.2f} | {', '.join(missing) or '-'} | {link} |")
    (run_dir / "failures.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:4 + len(cnt) + 2]))


if __name__ == "__main__":
    main()
