ANSWER_SYSTEM = (
    "You answer questions using only the given passages. "
    "Reply with the shortest possible answer: an entity, number, date, short phrase, or yes/no. "
    "No explanation, no full sentence. If the passages are insufficient, give your best guess."
)


def format_passages(docs) -> str:
    return "\n\n".join(f"[{i + 1}] {d.text}" for i, d in enumerate(docs))


def answer_messages(question: str, docs) -> list[dict]:
    return [
        {"role": "system", "content": ANSWER_SYSTEM},
        {"role": "user", "content": f"Passages:\n{format_passages(docs)}\n\nQuestion: {question}\nAnswer:"},
    ]
