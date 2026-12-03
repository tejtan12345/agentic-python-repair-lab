import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from agents import RepairLab
from model import LocalModel
from repair import ROOT,load_fixtures,test,patch_diff
from retrieval import Embedder,Search


def assess(lab,fixture,selected,trace,seconds,calls,tokens):
    candidate=lab.pool.get(selected)
    if not candidate:
        return {"selected":selected,"public_adequate":False,"heldout_correct":False,
                "abstained":True,"seconds":round(seconds,3),"model_calls":calls,"tokens":tokens,
                "trace":trace,"diff":""}
    visible=test(candidate.source,fixture,fixture["public"])
    public_ok=all(r["passed"] for r in visible)
    # Held-out cases are first used here, after all agents have finished.
    unseen=test(candidate.source,fixture,fixture["holdout"])
    return {"selected":selected,"public_adequate":public_ok,
            "heldout_correct":public_ok and all(r["passed"] for r in unseen),
            "abstained":False,"public_passed":sum(r["passed"] for r in visible),
            "holdout_passed":sum(r["passed"] for r in unseen),"holdout_total":len(unseen),
            "seconds":round(seconds,3),"model_calls":calls,"tokens":tokens,
            "trace":trace,"diff":patch_diff(fixture["source"],candidate)}


def summary(runs):
    result={}
    for mode in ("test_first","single","team"):
        rows=[r[mode] for r in runs]
        result[mode]={"cases":len(rows),"public_adequate":sum(r["public_adequate"] for r in rows),
                      "heldout_correct":sum(r["heldout_correct"] for r in rows),
                      "abstentions":sum(r["abstained"] for r in rows),
                      "median_selection_seconds":median(r["seconds"] for r in rows),
                      "model_calls":sum(r["model_calls"] for r in rows),"tokens":sum(r["tokens"] for r in rows)}
    return result


def evaluate(lab,fixtures,output):
    runs=[]
    for fixture in fixtures:
        start=perf_counter()
        state,count,pass_count=lab.prepare(fixture)
        preparation=perf_counter()-start
        first=state["passing"][0]["id"] if state["passing"] else "ABSTAIN"
        call_before=lab.model.calls
        token_before=lab.model.tokens
        start=perf_counter()
        single,trace=lab.single(state)
        single_result=assess(lab,fixture,single,trace,perf_counter()-start,
                             lab.model.calls-call_before,lab.model.tokens-token_before)
        call_before=lab.model.calls
        token_before=lab.model.tokens
        start=perf_counter()
        team=lab.team(state)
        team_result=assess(lab,fixture,team["selected"],team["trace"],perf_counter()-start,
                           lab.model.calls-call_before,lab.model.tokens-token_before)
        runs.append({"case":fixture["name"],"public_cases":len(fixture["public"]),
                     "heldout_cases":len(fixture["holdout"]),"candidates":count,"public_passing_candidates":pass_count,
                     "preparation_seconds":round(preparation,3),"retrieval":{k:v for k,v in state["retrieval"].items() if k!="evidence"},
                     "test_first":assess(lab,fixture,first,[],0,0,0),"single":single_result,"team":team_result})
        output.write_text(json.dumps({"summary":summary(runs),"runs":runs},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
        print(f"{fixture['name']}: {count} candidates, {pass_count} pass public; "
              f"single={single_result['heldout_correct']}; team={team_result['heldout_correct']}",flush=True)
    return {"summary":summary(runs),"runs":runs}


def options(parser):
    parser.add_argument("--exe",required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--embeddings",required=True)
    parser.add_argument("--index",default=None)
    return parser


def build(args):
    fixtures=load_fixtures()
    search=Search(fixtures,Embedder(args.embeddings),args.index)
    model=LocalModel(args.exe,args.model)
    return fixtures,RepairLab(search,model)


if __name__=="__main__":
    parser=options(argparse.ArgumentParser())
    parser.add_argument("--output",type=Path,default=Path("results.json"))
    args=parser.parse_args()
    fixtures,lab=build(args)
    with lab.model:
        results=evaluate(lab,fixtures,args.output)
    print(json.dumps(results["summary"],indent=2),flush=True)
