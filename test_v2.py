import unittest
from types import SimpleNamespace
from unittest.mock import patch
from evaluate_v2 import select

class Lab:
    def __init__(self, answers):
        self.answers=iter(answers)
        self.pool={"P001":SimpleNamespace(source="def f(): return 1")}
    def common(self,s): return {}
    def ask(self,s,role,instruction,payload,schema,fallback):
        a=next(self.answers)
        return a,s["trace"]+[{"agent":role,"output":a}]

def state():
    return {"passing":[{"id":"P001"}],"retrieval":{"evidence":[]},"trace":[],
            "case":{"name":"f","public":[[[],1]]}}

class V2Tests(unittest.TestCase):
    def test_three_stages(self):
        lab=Lab([{"text":"bug"},{"id":"P001"},{"id":"P001"}])
        selected,trace=select(lab,state())
        self.assertEqual(selected,"P001")
        self.assertEqual(len(trace),3)
    def test_abstention(self):
        lab=Lab([{"text":"bug"},{"id":"P001"},{"id":"ABSTAIN"}])
        self.assertEqual(select(lab,state())[0],"ABSTAIN")
    def test_no_candidates(self):
        self.assertEqual(select(Lab([]),{**state(),"passing":[]}),("ABSTAIN",[]))
    def test_regression_failure(self):
        lab=Lab([{"text":"bug"},{"id":"P001"},{"id":"P001"}])
        with patch("evaluate_v2.test",return_value=[{"passed":False}]):
            self.assertEqual(select(lab,state())[0],"ABSTAIN")
if __name__=="__main__": unittest.main()
