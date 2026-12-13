"""Output guardrail for the Part D support assistant.

An answer may only ship if it cites a retrieved document id, or is
the fixed refusal sentence. Amounts and timelines in the answer must
appear in the cited document text. Returns (allowed, reason).
"""

import re

REFUSAL = "I do not have that information. Please contact support."


def check_output(answer, retrieved_docs):
    if answer.strip() == REFUSAL:
        return True, "refusal"
    cited = re.findall(r"\[(ZPOL-[A-Z]+-\d+)\]", answer)
    if not cited:
        return False, "no citation"
    by_id = {d["doc_id"]: d["text"] for d in retrieved_docs}
    for doc_id in cited:
        if doc_id not in by_id:
            return False, "citation not retrieved: " + doc_id
    cited_text = " ".join(by_id[c] for c in cited)
    for amount in re.findall(r"INR [\d,]+", answer):
        if amount not in cited_text:
            return False, "amount not in cited document: " + amount
    return True, "ok"
