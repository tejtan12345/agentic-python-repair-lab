import argparse
import json
from pathlib import Path
import requests
from repair import run_case

REVISION="4257f44b0ff1181dedaedee6a447e133219fcebf"
NAMES=("bitcount","gcd","levenshtein","next_permutation","pascal","to_base","find_in_sorted","quicksort")
BASE=f"https://raw.githubusercontent.com/jkoppel/QuixBugs/{REVISION}/"


def fetch(cache, name):
    local=cache/Path(name).name
    if local.exists():
        return local.read_text(encoding="utf-8")
    response=requests.get(BASE+name,timeout=20)
    response.raise_for_status()
    cache.mkdir(parents=True,exist_ok=True)
    local.write_bytes(response.content)
    return response.text


def prepare(cache, output):
    fixtures=[]
    for name in NAMES:
        source=fetch(cache,f"python_programs/{name}.py")
        cases=[json.loads(line) for line in fetch(cache,f"json_testcases/{name}.json").splitlines() if line.strip()]
        if name=="levenshtein":
            cases=[case for case in cases if sum(map(len,case[0]))<=16]
        budget=200000 if name=="levenshtein" else 30000
        # Choose the earliest failing official test, then the earliest other test.
        # Remaining official tests are held out of all model prompts.
        failed=[i for i,(args,expected) in enumerate(cases)
                if not run_case(source,name,args,expected,budget)["passed"]]
        if not failed:
            raise ValueError(f"{name} has no locally reproduced failing test")
        index=failed[0]
        second=next(i for i in range(len(cases)) if i!=index)
        public=[cases[i] for i in (index,second)]
        private=[case for i,case in enumerate(cases) if i not in (index,second)]
        fixtures.append({"name":name,"source":source,"public":public,"holdout":private,
                        "budget":budget,"provenance":f"QuixBugs:{REVISION}"})
    output.write_text(json.dumps(fixtures,indent=2)+"\n",encoding="utf-8")
    (output.parent/"QUIXBUGS_LICENSE.txt").write_text(fetch(cache,"LICENSE"),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=Path("quixbugs_cache"))
    parser.add_argument("--output",type=Path,default=Path("fixtures.json"))
    args=parser.parse_args()
    prepare(args.cache,args.output)
