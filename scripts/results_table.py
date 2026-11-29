"""汇总 runs/<corpus>/<run>/metrics.json 为 Markdown 结果表 runs/results.md。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_rag.config import RUNS  # noqa: E402

COLS = ["recall@5", "all_hit@5", "em", "f1", "bridge_f1", "comparison_f1", "llm_calls", "prompt_tokens", "avg_latency_s", "errors"]


def fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main() -> None:
    lines = []
    for corpus_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        lines += [f"## corpus = {corpus_dir.name}", "", "| run | " + " | ".join(COLS) + " |",
                  "|" + "---|" * (len(COLS) + 1)]
        for m in sorted(corpus_dir.glob("*/metrics.json"), key=lambda p: p.stat().st_mtime):
            d = json.loads(m.read_text(encoding="utf-8"))
            lines.append(f"| {m.parent.name} | " + " | ".join(fmt(d.get(c)) for c in COLS) + " |")
        lines.append("")
    (RUNS / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
