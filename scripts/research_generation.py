"""Experiment E7: quoting a policy against generating an answer with a local model.

Run from the repository root (the policy index must exist; about 1 GB of free memory):
    PYTHONPATH=. python scripts/research_generation.py

Both systems share the same guards and the same three retrieved policies. The rule
was written before any result was seen. Development questions decide; the golden and
out-of-scope questions only report. The served assistant is not changed. Rows E7 of
experiments/betterment_experiments.csv are rewritten; other rows are kept.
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


def numbers(text):
    """Figures stated in a text, without policy ids or list numbering."""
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
            if base.refused:                 # both systems share the earlier guards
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
    print("\n| questions | count | right policy, quoted | right policy, generated | "
          "refused, quoted | refused, generated | invented a number | seconds, quoted | "
          "seconds, generated |\n| --- |" + " ---: |" * 8)
    log, got = [], {}
    for name in sets:
        r = [x for x in rows if x["set"] == name]
        total = lambda k: sum(bool(x[k]) for x in r)
        got[name] = {"right policy, quoted": total("quote_right"),
                     "right policy, generated": total("gen_right"),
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
