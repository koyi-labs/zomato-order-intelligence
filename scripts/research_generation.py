"""Experiment E7: quoting a policy compared with generating an answer with a local model.

Run from the repository root (requires the policy index and about 1 GB of free memory):
    PYTHONPATH=. python scripts/research_generation.py

Both systems use the same guards and the same three retrieved policies. The decision rule was
written before the results were known. The decision is based on the development questions. The
golden and out-of-scope questions are used only to report results. The deployed assistant is not
changed.

Two properties are measured separately. "Right policy" means that the first cited policy is the
expected one. "Correct answer" means that the text states the fact that answers the question and
does not begin with the opposite (FACTS below). FACTS was added after the first run, so it is
reported but is not part of the rule. The rows for E7 in experiments/betterment_experiments.csv are
replaced, and all other rows are kept.
"""

import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from src.runtime import preload  # noqa: E402

preload(with_model=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.llm import LocalLLM  # noqa: E402
from src.support_pipeline import answer_question, build_prompt  # noqa: E402

RULE = ("Recommend generation only if, on the development questions, it cites the "
        "right policy at least as often as quoting, refuses more of the unanswerable "
        "questions, and states no number that is absent from its context.")
ID = re.compile(r"ZPOL-[A-Z]{2}-\d{2}")
UNKNOWN = re.compile(r"(do not|don't|does not|doesn't|cannot|can't) (know|contain|provide|"
                     r"have|find|answer)|not (mentioned|specified|provided|in the context)"
                     r"|no information", re.I)


# The fact that answers each question, taken from the expected policy.
FACTS = {
    "My refund has not arrived after a week, what is the timeline?": r"5 to 7 working days",
    "The rider left my food outside without telling me": r"contactless|at the door",
    "Money left my account but I see no order": r"3 working days",
    "Can I use two discount vouchers together?": r"only one|not allowed|cannot",
    "How do I delete my account permanently?": r"30 days",
    "My gift card expired, can I still use the balance?": r"12 months",
    "How do restaurants challenge a cancelled order?": r"ZF-330",
    "Why did the rider phone me for a late night order?": r"confirm (the|your) address",
    "Is there a free delivery benefit for members?": r"INR 199",
    "The order took far longer than the promised time": r"INR 75",
    "I never received the paneer roll I paid for, can I get compensated?": r"24 hours",
    "How long until my cancelled order's money comes back?": r"5 to 7 working days",
    "The restaurant already started cooking and I cancelled, what do I get back?":
        r"50 ?(percent|%)",
    "My food came 40 minutes later than promised, do I get anything?": r"INR 75",
    "The delivery partner is not picking up calls": r"re-?assign",
    "UPI debited my bank but there is no order in the app": r"3 working days",
    "Can I pay cash for a 4,500 rupee party order?": r"not available",
    "I want all my personal data erased": r"30 days",
    "How can I change the mobile number linked to my profile?": r"OTP",
    "The dal was spoiled, until when can I complain?": r"2 hours",
    "I am allergic to peanuts, can the kitchen be told?": r"notified|at checkout",
    "I have two coupon codes, can both be applied to one order?":
        r"only one|not allowed|cannot",
    "What does ZPOL-GC-04 say?": r"12 months",
    "Which form is used for ZF-330 disputes?": r"ZF-330",
    "On which weekday do partners receive payouts?": r"Tuesday",
    "Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?":
        r"free delivery|^no\b",
}
# The correct answer to these questions is no, so "yes" is incorrect.
ANSWER_IS_NO = {
    "Can I use two discount vouchers together?",
    "My gift card expired, can I still use the balance?",
    "Can I pay cash for a 4,500 rupee party order?",
    "I have two coupon codes, can both be applied to one order?",
    "Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?",
}


def correct(question, text):
    if question in ANSWER_IS_NO and re.match(r"\W*yes\b", text, re.I):
        return False
    return bool(re.search(FACTS[question], text, re.I))


def numbers(text):
    """Return the numbers in a text without policy identifiers or list numbering."""
    text = re.sub(r"(?m)^\s*\d+\.\s", "", text)
    return set(re.findall(r"\d+", ID.sub("", text).replace(",", "")))


def generate(llm, prompt):
    inputs = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True,
        return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = llm.model.generate(**inputs, max_new_tokens=100, do_sample=False,
                                 pad_token_id=llm.tokenizer.eos_token_id)
    return llm.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True).strip()


def main():
    print("RULE:", RULE)
    read = lambda f: json.loads((ROOT / "data" / f).read_text(encoding="utf-8"))
    dev, oos = read("dev_questions.json"), read("oos_questions.json")
    sets = {
        "development, answerable": [(i["question"], i["expected_doc_id"]) for i in dev["in_domain"]],
        "development, unanswerable": [(q, None) for q in dev["unanswerable"]],
        "golden": [(i["question"], i["expected_doc_id"]) for i in read("golden_set.json")],
        "out of scope": [(q, None) for q in oos["near_domain"] + oos["far_domain"]],
    }
    answer_question("warm up the retrieval models")
    llm = LocalLLM()
    print("model:", llm.describe())
    rows = []
    for name, items in sets.items():
        for q, want in items:
            t = time.perf_counter()
            base = answer_question(q)
            t_base = time.perf_counter() - t
            if base.refused:                 # both systems use the same guards
                text, gen_refused, t_gen, invented = "", True, t_base, set()
            else:
                prompt = build_prompt(q, base.sources)
                t = time.perf_counter()
                text = generate(llm, prompt)
                t_gen = t_base + time.perf_counter() - t
                gen_refused = bool(UNKNOWN.search(text))
                invented = numbers(text) - numbers(prompt)
            cited = ID.findall(text)
            q_cited = ID.findall(base.answer)
            rows.append(dict(set=name, question=q, want=want,
                             quote_refused=base.refused, gen_refused=gen_refused,
                             quote_right=bool(want) and not base.refused and q_cited[:1] == [want],
                             gen_right=bool(want) and not gen_refused and cited[:1] == [want],
                             gen_cites=bool(cited), invented=sorted(invented),
                             t_quote=t_base, t_gen=t_gen, quote=base.answer, gen=text))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    report(rows, sets)


def report(rows, sets):
    for x in rows:
        for system in ("quote", "gen"):
            x[f"{system}_correct"] = (bool(x["want"]) and not x[f"{system}_refused"]
                                      and correct(x["question"], x[system]))
    print("\n| questions | count | right policy, quoted | right policy, generated | "
          "correct answer, quoted | correct answer, generated | both, generated | "
          "refused, quoted | refused, generated | invented a number | seconds, quoted | "
          "seconds, generated |\n| --- |" + " ---: |" * 11)
    log, got = [], {}
    for name in sets:
        r = [x for x in rows if x["set"] == name]
        total = lambda k: sum(bool(x[k]) for x in r)
        got[name] = {"right policy, quoted": total("quote_right"),
                     "right policy, generated": total("gen_right"),
                     "correct answer, quoted": total("quote_correct"),
                     "correct answer, generated": total("gen_correct"),
                     "both, generated": sum(x["gen_right"] and x["gen_correct"]
                                            for x in r),
                     "refused, quoted": total("quote_refused"),
                     "refused, generated": total("gen_refused"),
                     "invented a number": total("invented")}
        seconds = [float(np.median([x[k] for x in r])) for k in ("t_quote", "t_gen")]
        print(f"| {name} | {len(r)} | " + " | ".join(str(v) for v in got[name].values())
              + " | " + " | ".join(f"{t:.2f}" for t in seconds) + " |")
        log += [["E7", name, m, v] for m, v in got[name].items()]
        log += [["E7", name, f"median seconds, {m}", round(t, 2)]
                for m, t in zip(("quoted", "generated"), seconds)]
    a, u = got["development, answerable"], got["development, unanswerable"]
    met = (a["right policy, generated"] >= a["right policy, quoted"]
           and u["refused, generated"] > u["refused, quoted"]
           and a["invented a number"] + u["invented a number"] == 0)
    print(f"\nRule met: {'yes' if met else 'no'}.")
    path = ROOT / "experiments" / "betterment_experiments.csv"
    with open(path, newline="", encoding="utf-8") as fh:
        kept = [r for r in csv.reader(fh) if r and r[0] != "E7"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, lineterminator="\n").writerows(kept + log)


if __name__ == "__main__":
    main()
