import ast
from dataclasses import dataclass
import copy
import difflib
import json
import math
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
ARITHMETIC=(ast.Add,ast.Sub,ast.Div,ast.FloorDiv,ast.Mod)
BITWISE=(ast.BitAnd,ast.BitOr,ast.BitXor)
COMPARE=(ast.Lt,ast.LtE,ast.Gt,ast.GtE,ast.Eq,ast.NotEq)
BOOL=(ast.And,ast.Or)


@dataclass(frozen=True)
class Candidate:
    id:str
    line:int
    before:str
    after:str
    source:str

    def description(self):
        return {"id":self.id,"line":self.line,"before":self.before,"after":self.after}


def variants(node):
    if isinstance(node,(ast.BinOp,ast.AugAssign)):
        # Avoid introducing multiplication into loops or recursive updates: a small
        # iteration budget cannot constrain exponential intermediate integer growth.
        family=BITWISE if type(node.op) in BITWISE else ARITHMETIC
        for op in family:
            if type(node.op)!=op:
                new=copy.deepcopy(node)
                new.op=op()
                yield new
        if isinstance(node,ast.BinOp):
            yield ast.BinOp(left=copy.deepcopy(node.right),op=copy.deepcopy(node.op),
                            right=copy.deepcopy(node.left))
            yield copy.deepcopy(node.left)
            yield copy.deepcopy(node.right)
    elif isinstance(node,ast.Compare):
        for i,old in enumerate(node.ops):
            for op in COMPARE:
                if type(old)!=op:
                    new=copy.deepcopy(node)
                    new.ops[i]=op()
                    yield new
    elif isinstance(node,ast.BoolOp):
        for op in BOOL:
            if type(node.op)!=op:
                new=copy.deepcopy(node)
                new.op=op()
                yield new
    elif isinstance(node,ast.Call):
        for i in range(len(node.args)):
            for j in range(i+1,len(node.args)):
                new=copy.deepcopy(node)
                new.args[i],new.args[j]=new.args[j],new.args[i]
                yield new
            arg=node.args[i]
            if isinstance(arg,(ast.Name,ast.Constant,ast.BinOp)) and not (
                isinstance(arg,ast.Constant) and not isinstance(arg.value,int)):
                for op in (ast.Add,ast.Sub):
                    new=copy.deepcopy(node)
                    new.args[i]=ast.BinOp(left=copy.deepcopy(arg),op=op(),right=ast.Constant(1))
                    yield new
    elif isinstance(node,ast.Constant) and type(node.value) is int and -1<=node.value<=3:
        for delta in (-1,1):
            yield ast.Constant(node.value+delta)


def generate(source, limit=240):
    # Only existing AST expressions and statements are altered; no model-written source runs.
    lines=source.splitlines(keepends=True)
    starts=[0]
    for line in lines:
        starts.append(starts[-1]+len(line))
    candidates=[]
    seen={source}
    for node in ast.walk(ast.parse(source)):
        if not hasattr(node,"lineno") or node.lineno!=node.end_lineno:
            continue
        # QuixBugs fixtures contain ASCII source, so AST byte offsets are character offsets.
        lo=starts[node.lineno-1]+node.col_offset
        hi=starts[node.end_lineno-1]+node.end_col_offset
        original=source[lo:hi]
        for variant in variants(node):
            replacement=ast.unparse(ast.fix_missing_locations(variant))
            if isinstance(node,ast.expr) and isinstance(variant,(ast.BinOp,ast.Compare,ast.BoolOp)):
                replacement="("+replacement+")"
            patched=source[:lo]+replacement+source[hi:]
            if patched in seen:
                continue
            try:
                compile(patched,"<candidate>","exec")
            except SyntaxError:
                continue
            seen.add(patched)
            candidates.append(Candidate(f"P{len(candidates)+1:03}",node.lineno,original,
                                        replacement,patched))
            if len(candidates)>=limit:
                return candidates
    return candidates


class BudgetExceeded(Exception):
    pass


class Instrument(ast.NodeTransformer):
    def tick(self):
        return ast.Expr(value=ast.Call(func=ast.Name(id="_tick",ctx=ast.Load()),args=[],keywords=[]))

    def visit_FunctionDef(self,node):
        self.generic_visit(node)
        node.body.insert(0,self.tick())
        return node

    def visit_For(self,node):
        self.generic_visit(node)
        node.body.insert(0,self.tick())
        return node

    def visit_While(self,node):
        self.generic_visit(node)
        node.body.insert(0,self.tick())
        return node

    def visit_Import(self,node):
        if len(node.names)!=1 or node.names[0].name!="string" or node.names[0].asname:
            raise ValueError("Only the original fixture's string import is allowed")
        return None


BUILTINS={name:__builtins__[name] if isinstance(__builtins__,dict) else getattr(__builtins__,name)
          for name in ("len","range","enumerate","min","max","sum","list","dict","set","abs","int",
                       "float","bool","str","zip","sorted","reversed","any","all","tuple","isinstance")}


def run_case(source, function, args, expected, budget=50000):
    steps=0
    def tick():
        nonlocal steps
        steps+=1
        if steps>budget:
            raise BudgetExceeded("Execution budget exceeded")
    namespace={"__builtins__":BUILTINS,"_tick":tick,
               "string":SimpleNamespace(digits="0123456789",ascii_uppercase="ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
    try:
        tree=ast.parse(source)
        if any(isinstance(node,(ast.ImportFrom,ast.Global,ast.Nonlocal,ast.ClassDef,ast.Lambda,
                                ast.With,ast.AsyncFunctionDef)) for node in ast.walk(tree)):
            raise ValueError("Unsupported syntax in trusted benchmark fixture")
        tree=Instrument().visit(tree)
        exec(compile(ast.fix_missing_locations(tree),"<fixture>","exec"),namespace)
        actual=namespace[function](*copy.deepcopy(args))
        equal=(math.isclose(actual,expected,rel_tol=1e-9,abs_tol=1e-9)
               if isinstance(expected,float) and isinstance(actual,(int,float)) else actual==expected)
        return {"passed":bool(equal),"actual":actual,"steps":steps}
    except (Exception,RecursionError) as error:
        return {"passed":False,"error":type(error).__name__+": "+str(error)[:120],"steps":steps}


def test(source, fixture, cases):
    return [{"id":f"T{i+1}",**run_case(source,fixture["name"],args,expected,
                                      fixture.get("budget",50000))}
            for i,(args,expected) in enumerate(cases)]


def patch_diff(source, candidate):
    return "".join(difflib.unified_diff(source.splitlines(keepends=True),
                     candidate.source.splitlines(keepends=True),fromfile="before.py",tofile="after.py"))


def load_fixtures(path=ROOT/"fixtures.json"):
    return json.loads(Path(path).read_text(encoding="utf-8"))
