"""Run from repository root with python -m experiments.lab3.run."""
import asyncio,json,re
from pathlib import Path
from uuid import uuid4
from time import perf_counter
import httpx
from ml.models import baseline
from ml.tracing.local import ROOT,tracer_for
from backend.routers.ai import create_app

async def run():
    folder=ROOT/"experiments/lab3/runs"/uuid4().hex
    folder.mkdir(parents=True)
    trace=folder/"traces.jsonl"
    baseline.TRACE=tracer_for(trace)
    src=json.loads((ROOT/"experiments/lab2/source_cases.json").read_text(encoding="utf-8"))
    rows=[]
    async with httpx.AsyncClient(trust_env=False) as local:
        tags=(await local.get("http://127.0.0.1:11434/api/tags")).json()["models"]
        model=next(m for m in tags if m["name"]==baseline.MODEL)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(demo=True)),base_url="http://test") as client:
        for case in src[:3]:
            payload=dict(task=case["task"],topic=case["topic"],steps=[dict(step=i,text=t) for i,t in enumerate(case["student_steps"],1)])
            start=perf_counter()
            response=await client.post("/ai/feedback",json=payload)
            ms=1000*(perf_counter()-start)
            response.raise_for_status()
            feedback=response.json()
            spans=[s for line in trace.read_text(encoding="utf-8").splitlines() if (s:=json.loads(line))["attributes"]["request_id"]==feedback["request_id"]]
            tokens=lambda key:sum(s["attributes"][key] for s in spans) if all(key in s["attributes"] for s in spans) else None
            rows.append(dict(case=case["id"],request=payload,response=feedback,api_ms=ms,
                             stages_ms=dict(re.findall(r"(math|llm);dur=([0-9.]+)",response.headers["server-timing"])),
                             calls=len(spans),input_tokens=tokens("prompt_eval_count"),output_tokens=tokens("eval_count")))
    (folder/"results.json").write_text(json.dumps(dict(model=model["name"],digest=model["digest"],rows=rows),ensure_ascii=False,indent=2),encoding="utf-8")
    print(folder)
    for r in rows: print(r["case"],r["response"]["verification_status"],r["response"]["degraded"],r["api_ms"],r["stages_ms"],r["input_tokens"],r["output_tokens"])
    return folder

if __name__=="__main__":asyncio.run(run())
