ROUTE = """You are the query router of a multi-hop QA system over Wikipedia paragraphs.
Classify the question and rewrite it into a clean search query.

Types:
- "simple": answerable from one paragraph about one entity.
- "bridge": needs a chain, e.g. first find entity X described in the question, then a fact about X.
- "comparison": compares two or more named entities (which is older, are both ..., etc.).

Return JSON only: {{"type": "simple|bridge|comparison", "query": "<rewritten search query>"}}

Question: {question}"""

DECOMPOSE = """Break the question into the minimal sub-questions needed to answer it, for retrieval over Wikipedia.
- comparison: one sub-question per entity, each fully self-contained.
- bridge: ONLY the first hop, i.e. the question(s) that identify the intermediate entity and can be searched now.
  Do NOT include later hops that depend on an unknown entity ("that film ..."); they are issued in the next round
  once the entity is known.
Every sub-question must be searchable on its own. At most 3, no duplicates. Return JSON only: {{"sub_questions": ["...", "..."]}}

Question type: {qtype}
Question: {question}"""

EXTRACT = """Using only the passages, answer the sub-question briefly (entity / number / date / short phrase).
If the passages do not contain the answer, say "unknown".
Return JSON only: {{"answer": "...", "evidence": [<passage numbers you used>]}}

Passages:
{passages}

Sub-question: {sub_question}"""

JUDGE = """You check whether the collected evidence is sufficient to answer a multi-hop question.
Main question: {question}

Sub-question results:
{findings}

If sufficient, return {{"sufficient": true}}.
Otherwise return {{"sufficient": false, "queries": ["<new search query>", ...]}} with 1-2 NEW queries that fill the gap.
Use entity names discovered so far (e.g. replace "that film" with the actual film title). Return JSON only."""

ANSWER = """Answer the question using only the passages and sub-question notes.
Reply with the shortest possible answer: an entity, number, date, short phrase, or yes/no.
Copy the wording from the passage when possible. If the question asks for one thing, give exactly one.
Never answer "unknown": if evidence is incomplete, give your best guess. No explanation.

Passages:
{passages}

Notes:
{findings}

Question: {question}
Answer:"""
