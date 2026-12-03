import unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from repair import generate,test,run_case
from agents import RepairLab,ROLES
from model import choice
from server import create_app


FIXTURE={"name":"f","source":"def f(x):\n    return x + 1\n","public":[[[2],1]],"holdout":[[[7],6]],"budget":1000}


class FakeSearch:
    def search(self,*_):
        return {"bm25":["f.code"],"faiss":["f.code"],"chroma":["f.code"],
                "hybrid":["f.code"],"evidence":[{"id":"f.code","text":"return x + 1"}]}


class FakeModel:
    def __init__(self):
        self.calls=0
        self.tokens=0

    def ask(self,instruction,payload,schema):
        self.calls+=1
        # Enforce that test suite holdout is never included in an agent payload.
        assert "holdout" not in payload
        fields=schema.model_json_schema()["properties"]
        if "text" in fields:
            return {"text":"review"}
        options=fields["id"].get("enum",[fields["id"].get("const")])
        return {"id":options[0]}


class Tests(unittest.TestCase):
    def test_real_mutation_passes_public_and_holdout(self):
        candidates=generate(FIXTURE["source"])
        self.assertTrue(any(all(row["passed"] for row in test(c.source,FIXTURE,FIXTURE["public"]+FIXTURE["holdout"]))
                            for c in candidates))

    def test_budget_limits_infinite_loop(self):
        result=run_case("def f(x):\n    while x:\n        x += 1\n","f",[1],0,budget=20)
        self.assertFalse(result["passed"])
        self.assertIn("BudgetExceeded",result["error"])

    def test_mutation_candidates_only_derived_from_ast(self):
        for c in generate(FIXTURE["source"]):
            self.assertNotIn("import ",c.source)
            self.assertEqual(c.line,2)

    def test_enum_restricts_selection(self):
        with self.assertRaises(ValueError):
            choice(["A","B"]).model_validate({"id":"C"})

    def test_all_ten_roles_and_hidden_isolation(self):
        lab=RepairLab(FakeSearch(),FakeModel())
        state,_,_=lab.prepare(FIXTURE)
        self.assertNotIn("holdout",state["case"])
        final=lab.team(state)
        self.assertEqual([e["agent"] for e in final["trace"]],list(ROLES))
        self.assertEqual(lab.model.calls,10)

    def test_api_exposes_only_trusted_cases(self):
        app=create_app([FIXTURE],RepairLab(FakeSearch(),FakeModel()))
        cases=next(r.endpoint for r in app.routes if r.path=="/cases")
        self.assertEqual(cases(),[{"name":"f","public_tests":1}])
        run=next(r.endpoint for r in app.routes if r.path=="/repair/{name}")
        result=run("f")
        self.assertEqual(len(result["trace"]),10)
        self.assertNotIn("holdout",result)

    def test_streamlit_displays_patch_and_agent_trace(self):
        result={"case":"f","candidate_count":3,"public_passing_candidates":1,"selected":"P001",
                "trace":[{"agent":"Issue triage","output":{"text":"off by one"}}],
                "diff":"-return x+1\n+return x-1","public_tests":[{"passed":True}],
                "retrieval":{}}
        with patch("requests.get") as get, patch("requests.post") as post:
            get.return_value.json.return_value=[{"name":"f","public_tests":1}]
            post.return_value.json.return_value=result
            app=AppTest.from_file(str(Path(__file__).with_name("app.py")))
            app.run(timeout=30)
            self.assertEqual(app.selectbox[0].value,"f")
            app.button[0].click().run(timeout=45)
            self.assertEqual(len(app.exception),0)
            self.assertIn("return x-1",app.code[0].value)
