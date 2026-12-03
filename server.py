import argparse
import threading
from fastapi import FastAPI,HTTPException
from evaluate import options,build
from repair import patch_diff,test


def create_app(fixtures,lab):
    app=FastAPI(title="Agentic Python Repair Lab")
    lookup={f["name"]:f for f in fixtures}
    lock=threading.Lock()

    @app.get("/cases")
    def cases():
        return [{"name":f["name"],"public_tests":len(f["public"])} for f in fixtures]

    @app.post("/repair/{name}")
    def repair(name:str):
        if name not in lookup:
            raise HTTPException(404,"Unknown trusted benchmark fixture")
        fixture=lookup[name]
        with lock:
            state,count,passing=lab.prepare(fixture)
            result=lab.team(state)
            candidate=lab.pool.get(result["selected"])
            return {"case":name,"candidate_count":count,"public_passing_candidates":passing,
                    "selected":result["selected"],"trace":result["trace"],
                    "diff":patch_diff(fixture["source"],candidate) if candidate else "",
                    "public_tests":test(candidate.source,fixture,fixture["public"]) if candidate else [],
                    "retrieval":state["retrieval"]}

    return app


if __name__=="__main__":
    import uvicorn
    parser=options(argparse.ArgumentParser())
    parser.add_argument("--port",type=int,default=8000)
    args=parser.parse_args()
    fixtures,lab=build(args)
    with lab.model:
        uvicorn.run(create_app(fixtures,lab),host="127.0.0.1",port=args.port)
