import json
from pathlib import Path
import socket
import subprocess
from time import monotonic,sleep
from typing import Literal
import requests
from pydantic import BaseModel,Field,create_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


class Note(BaseModel):
    text:str=Field(max_length=300)


def choice(ids):
    return create_model("Selection",id=(Literal[tuple(ids)],...))


class LocalModel:
    def __init__(self,exe,weights):
        self.exe=Path(exe).resolve()
        self.weights=Path(weights).resolve()
        self.calls=0
        self.tokens=0
        self.process=None
        self.prompt=ChatPromptTemplate.from_messages([("system","{instruction}"),("human","{payload}")])

    def __enter__(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        self.url=f"http://127.0.0.1:{port}"
        self.process=subprocess.Popen([str(self.exe),"-m",str(self.weights),"-t","4","-c","4096",
                         "--host","127.0.0.1","--port",str(port)],stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        deadline=monotonic()+40
        while monotonic()<deadline:
            if self.process.poll() is not None:
                break
            try:
                if requests.get(self.url+"/health",timeout=1).status_code==200:
                    return self
            except requests.RequestException:
                pass
            sleep(.25)
        self.__exit__()
        raise RuntimeError("Local model server did not start")

    def __exit__(self,*_):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)

    def ask(self,instruction,payload,schema):
        def completion(messages):
            system,human=messages.to_messages()
            request={"model":"local","messages":[{"role":"system","content":system.content},
                       {"role":"user","content":human.content}],"temperature":0,"max_tokens":110,
                     "response_format":{"type":"json_schema","json_schema":{
                       "name":"result","schema":schema.model_json_schema()}}}
            self.calls+=1
            response=requests.post(self.url+"/v1/chat/completions",json=request,timeout=45)
            response.raise_for_status()
            body=response.json()
            self.tokens+=body.get("usage",{}).get("total_tokens",0)
            return schema.model_validate_json(body["choices"][0]["message"]["content"]).model_dump()
        return (self.prompt|RunnableLambda(completion)).invoke({"instruction":instruction+" Return the JSON only.",
                            "payload":json.dumps(payload,ensure_ascii=False)})
