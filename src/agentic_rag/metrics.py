"""答案 EM/F1 沿用 HotpotQA 官方评测脚本的归一化方式；检索指标按段落（title）计算。"""
import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    # 官方脚本：yes/no/noanswer 必须完全一致，否则 F1=0
    if p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer"):
        if p != g:
            return 0.0
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    """金标段落中出现在 top-k 的比例（每题 2 个金标段落）。"""
    top = set(retrieved[:k])
    return sum(t in top for t in gold) / len(gold)


def all_hit_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    """多跳问题需要两段证据同时召回才可能答对，单独统计“全部命中”。"""
    top = set(retrieved[:k])
    return float(all(t in top for t in gold))
