"""One local D2 diagnostic, with a separate 60-second timeout."""
import argparse
import asyncio
import json
from uuid import uuid4

import httpx
from ml.models import baseline
from ml.tracing.local import ROOT, tracer_for


async def run():
    base = ROOT / "experiments/lab3"
    cases = json.loads((ROOT / "experiments/lab2/source_cases.json").read_text(encoding="utf-8"))
    case = next(case for case in cases if case["id"] == "D2")
    attempt = {"topic": case["topic"], "task": case["task"],
               "steps": [{"step": i, "text": t} for i, t in enumerate(case["student_steps"], 1)]}
    if baseline.check(attempt)["error_type"] != "arithmetic":
        raise RuntimeError("D2 no longer selects the arithmetic explanation route")
    async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", trust_env=False) as client:
        response = await client.get("/api/tags")
        response.raise_for_status()
        model = next((m for m in response.json()["models"] if m["name"] == baseline.MODEL), None)
        if not model or model.get("remote_model") or model.get("remote_host"):
            raise RuntimeError("Local qwen3:8b is required")
    folder = base / "diagnostics" / uuid4().hex
    folder.mkdir(parents=True)
    trace = folder / "traces.jsonl"
    baseline.TRACE = tracer_for(trace)
    hint, reason, seconds = await baseline.explain(folder.name, demo=True, diagnostic=True)
    attrs = json.loads(trace.read_text(encoding="utf-8"))["attributes"]
    result = dict(case="D2", input=attempt, digest=model["digest"], timeout_s=60,
                  seconds=seconds, hint=hint, reason=reason, metrics=attrs)
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(folder)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    asyncio.run(run())
