import ast
from pathlib import Path
import re
import chromadb
import faiss
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document


PLAYBOOK=[
 ("guide.bounds","Boundary conditions: compare strict versus inclusive boundaries; check empty and singleton input."),
 ("guide.recursion","Recursive algorithms: verify base case, argument order, and strictly decreasing subproblem."),
 ("guide.duplicates","Sorting and partitions: preserve duplicate values and ensure every element enters exactly one partition."),
 ("guide.arithmetic","Arithmetic: distinguish integer and real division, bitwise operators, and operand order."),
 ("guide.sequence","Sequence construction: verify append versus prepend order and loop endpoint coverage."),
 ("guide.tests","A public test passing does not prove semantic correctness. Hold out additional tests and report overfitting."),
]


def tokens(text):
    return re.findall(r"[a-z0-9_]+",text.lower())


class Embedder:
    def __init__(self,directory):
        directory=Path(directory)
        self.tokenizer=Tokenizer.from_file(str(directory/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        options=ort.SessionOptions()
        options.intra_op_num_threads=2
        self.session=ort.InferenceSession(str(directory/"model.onnx"),options,
                                          providers=["CPUExecutionProvider"])

    def embed(self,texts):
        batch=self.tokenizer.encode_batch(texts)
        ids=np.array([x.ids for x in batch],dtype=np.int64)
        mask=np.array([x.attention_mask for x in batch],dtype=np.int64)
        types=np.array([x.type_ids for x in batch],dtype=np.int64)
        values={"input_ids":ids,"attention_mask":mask,"token_type_ids":types}
        output=self.session.run(None,{i.name:values[i.name] for i in self.session.get_inputs()})[0]
        vectors=np.ascontiguousarray((output*mask[:,:,None]).sum(axis=1)/
                                     np.maximum(mask.sum(axis=1,keepdims=True),1),dtype=np.float32)
        faiss.normalize_L2(vectors)
        return vectors


class Search:
    def __init__(self,fixtures,embedder,index=None):
        self.embedder=embedder
        docs=[]
        for fixture in fixtures:
            name=fixture["name"]
            source=fixture["source"]
            for node in ast.parse(source).body:
                if isinstance(node,ast.FunctionDef):
                    docs.append(Document(page_content=name+"\n"+ast.get_source_segment(source,node),
                                         metadata={"id":name+".code","case":name}))
                elif isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
                    docs.append(Document(page_content=name+"\n"+node.value.value,
                                         metadata={"id":name+".contract","case":name}))
        docs.extend(Document(page_content=text,metadata={"id":key,"case":"guide"}) for key,text in PLAYBOOK)
        self.docs=docs
        self.ids=[d.metadata["id"] for d in docs]
        self.by_id={d.metadata["id"]:d for d in docs}
        vectors=embedder.embed([d.page_content for d in docs])
        self.lexical=BM25Okapi([tokens(d.page_content) for d in docs])
        self.faiss=faiss.IndexFlatIP(vectors.shape[1])
        self.faiss.add(vectors)
        settings=chromadb.Settings(anonymized_telemetry=False)
        self.client=chromadb.PersistentClient(path=str(index),settings=settings) if index else chromadb.EphemeralClient(settings=settings)
        self.collection=self.client.get_or_create_collection("repair_lab_v1",configuration={"hnsw":{"space":"cosine"}})
        self.collection.upsert(ids=self.ids,documents=[d.page_content for d in docs],
                               embeddings=vectors.tolist(),metadatas=[d.metadata for d in docs])

    def search(self,question,k=4):
        k=min(k,len(self.ids))
        v=self.embedder.embed([question])
        _,position=self.faiss.search(v,k)
        exact=[self.ids[i] for i in position[0]]
        dense=self.collection.query(query_embeddings=v.tolist(),n_results=k)["ids"][0]
        sparse=[self.ids[i] for i in np.argsort(-self.lexical.get_scores(tokens(question)),kind="stable")[:k]]
        fused={}
        for ranking in (sparse,dense):
            for i,id in enumerate(ranking,1):
                fused[id]=fused.get(id,0)+1/(10+i)
        hybrid=sorted(fused,key=lambda id:(-fused[id],id))[:k]
        return {"bm25":sparse,"faiss":exact,"chroma":dense,"hybrid":hybrid,
                "evidence":[{"id":id,"text":self.by_id[id].page_content} for id in hybrid]}
