"""Three-stage controlled repair experiment; trusted fixtures only."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from statistics import median
from evaluate import build, options, assess
from model import Note, choice
from repair import test

def select(lab, state):
    if not state["passing"]:
        return "ABSTAIN", []
    diagnosis, trace = lab.ask(state, "Diagnosis", "Identify the broken invariant using the failure and retrieved evidence.",
        {**lab.common(state), "evidence": state["retrieval"]["evidence"]}, Note, {"text": ""})
    candidates = state["passing"]
    ids = [c["id"] for c in candidates]
    proposal, trace = lab.ask({**state,"trace":trace}, "Patch generator",
        "Choose the minimal semantically correct AST repair from these public-test-passing candidates.",
        {**lab.common(state),"diagnosis":diagnosis["text"],"candidates":candidates},
        choice(ids), {"id":"ABSTAIN"})
    if proposal["id"] not in ids:
        return "ABSTAIN", trace
    verdict, trace = lab.ask({**state,"trace":trace}, "Verification",
        "Independently review the contract and candidate changes. Select the correct repair or ABSTAIN if uncertain.",
        {**lab.common(state),"diagnosis":diagnosis["text"],"proposal":proposal["id"],"candidates":candidates},
        choice(ids+["ABSTAIN"]), {"id":"ABSTAIN"})
    selected = verdict["id"]
    if selected not in ids or any("error" in e for e in trace):
        return "ABSTAIN", trace
    candidate = lab.pool[selected]
    if not all(r["passed"] for r in test(candidate.source,state["case"],state["case"]["public"])):
        return "ABSTAIN", trace
    return selected, trace

def evaluate_v2(lab, fixtures, output):
    rows=[]
    for fixture in fixtures:
        start=perf_counter()
        state,count,passing=lab.prepare(fixture)
        preparation=perf_counter()-start
        calls,tokens=lab.model.calls,lab.model.tokens
        start=perf_counter()
        selected,trace=select(lab,state)
        result=assess(lab,fixture,selected,trace,perf_counter()-start,
                      lab.model.calls-calls,lab.model.tokens-tokens)
        rows.append({"case":fixture["name"],"candidates":count,"public_passing_candidates":passing,
                     "preparation_seconds":preparation,**result})
        summary={"cases":len(rows),"heldout_correct":sum(r["heldout_correct"] for r in rows),
                 "public_adequate":sum(r["public_adequate"] for r in rows),
                 "holdout_passed":sum(r.get("holdout_passed",0) for r in rows),
                 "holdout_total":sum(len(f["holdout"]) for f in fixtures[:len(rows)]),
                 "median_selection_seconds":median(r["seconds"] for r in rows),
                 "model_calls":sum(r["model_calls"] for r in rows),
                 "tokens":sum(r["tokens"] for r in rows),
                 "abstentions":sum(r["abstained"] for r in rows)}
        output.write_text(json.dumps({"summary":summary,"runs":rows},indent=2)+"\n")
    return summary

if __name__=="__main__":
    parser=options(argparse.ArgumentParser())
    parser.add_argument("--output",type=Path,default=Path("results_v2.json"))
    args=parser.parse_args()
    fixtures,lab=build(args)
    with lab.model:
        print(json.dumps(evaluate_v2(lab,fixtures,args.output),indent=2))
