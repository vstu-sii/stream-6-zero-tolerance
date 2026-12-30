"""Local single-user HTTP MVP. Validation uses the published OpenAPI schemas."""
import asyncio
import json
from time import perf_counter
from uuid import uuid4, UUID
from collections import OrderedDict
import yaml
from jsonschema import Draft202012Validator, FormatChecker, ValidationError
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from ml.models import baseline
from ml.tracing.local import ROOT

CONTRACT = yaml.safe_load((ROOT/"api/openapi.yaml").read_text(encoding="utf-8"))
def validate(name, value):
    Draft202012Validator({"components":CONTRACT["components"],"$ref":"#/components/schemas/"+name},format_checker=FormatChecker()).validate(value)

class Problem(Exception):
    def __init__(self,status,code):
        self.status,self.code=status,code

def put(store,key,value):
    store[key]=value
    if len(store)>256: store.popitem(last=False)

def create_app(transport=None, demo=False):
    app=FastAPI()
    app.openapi=lambda: CONTRACT
    contexts,exercises=OrderedDict(),OrderedDict()

    @app.middleware("http")
    async def budget(request,call_next):
        request.state.rid=str(uuid4())
        try:
            async with asyncio.timeout(9):
                return await call_next(request)
        except TimeoutError:
            return error(request,504,"processing_timeout")

        except Exception:
            return JSONResponse(dict(request_id=request.state.rid, code="internal_error",
                                     message="Не удалось обработать запрос."), status_code=500)

    def error(req,status,code):
        return JSONResponse(dict(request_id=req.state.rid,code=code,message="Запрос не выполнен: "+code),status_code=status)

    @app.exception_handler(Problem)
    async def problem(req,exc):
        return error(req,exc.status,exc.code)

    async def body(req,name):
        raw=bytearray()
        async for part in req.stream():
            if len(raw)+len(part)>16384: raise Problem(413,"payload_too_large")
            raw.extend(part)
        try: value=json.loads(raw)
        except (ValueError,UnicodeError,RecursionError): raise Problem(400,"invalid_json")
        try: validate(name,value)
        except (ValidationError,RecursionError): raise Problem(422,"validation_failed")
        if "steps" in value:
            nums=[s["step"] for s in value["steps"]]
            if nums[0]!=1 or sorted(set(nums))!=nums or len(nums)>32 or any(not s["text"].strip() for s in value["steps"]):
                raise Problem(422,"validation_failed")
        return value

    async def evaluate(req,attempt,independent=False):
        rid=req.state.rid
        start=perf_counter()
        result=await asyncio.to_thread(baseline.check,attempt)
        math_ms=1000*(perf_counter()-start)
        steps=[{"step":s["step"],"status":s["status"]} for s in result["steps"]]
        limitations=[dict(code="task_link_unverified",message="Связь записи с задачей и полнота решения не подтверждены.")]
        if result["coverage"]<1: limitations.append(dict(code="partial_coverage",message="Часть записи вне поддерживаемой грамматики."))
        reason=None
        seconds=0
        message=result["student_message"]
        if independent:
            limitations.append(dict(code="independence_unverified",message="Самостоятельность требует наблюдения."))
            message="Попытка принята. Проверка относится только к записанным утверждениям."
        elif result["error_type"]=="arithmetic":
            hint,reason,seconds=await baseline.explain(rid,transport,demo)
            if hint: message += " "+hint
            if reason: limitations.append(dict(code=reason,message="Использована проверенная шаблонная подсказка."))
        checked=sum(s["status"]!="unverified" for s in steps)
        out=dict(request_id=rid,verification_scope="submitted_claims",solution_status="unverified",
                 verification_status=result["status"],first_error_step=result["first_error_step"],error_type=result["error_type"],
                 student_message=message,limitations=limitations,degraded=bool(reason),steps=steps,
                 coverage=dict(checked_steps=checked,total_steps=len(steps),ratio=result["coverage"]))
        validate("Feedback",out)
        if not independent: put(contexts,rid,result["error_type"]=="arithmetic" and attempt["task"]!="Найти производную (2*x+5)^2.")
        return JSONResponse(out,headers={"Server-Timing":f"math;dur={math_ms:.3f}, llm;dur={seconds*1000:.3f}"})

    @app.post("/ai/feedback")
    async def feedback(request:Request):
        return await evaluate(request,await body(request,"Attempt"))

    @app.post("/ai/exercises/next")
    async def next_exercise(request:Request):
        source=(await body(request,"NextExerciseRequest"))["source_request_id"]
        if source not in contexts: raise Problem(404,"context_not_found")
        if not contexts[source]: raise Problem(409,"exercise_unavailable")
        ex=dict(request_id=request.state.rid,source_request_id=source,exercise_id=str(uuid4()),topic="derivatives",
                task="Найти производную (2*x+5)^2.",skill="Раскрытие скобок после дифференцирования",student_message="Решите упражнение самостоятельно.")
        validate("Exercise",ex)
        put(exercises,ex["exercise_id"],ex)
        return ex

    @app.post("/ai/exercises/{exercise_id}/attempts")
    async def submit(exercise_id:str,request:Request):
        try: UUID(exercise_id)
        except ValueError: raise Problem(422,"validation_failed")
        attempt=await body(request,"IndependentAttempt")
        if exercise_id not in exercises: raise Problem(404,"exercise_not_found")
        ex=exercises[exercise_id]
        return await evaluate(request,{**attempt,"task":ex["task"],"topic":ex["topic"]},True)
    return app

app=create_app()
