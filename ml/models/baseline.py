"""Bounded derivative notation; math facts originate only from the Lab 2 verifier."""
import asyncio
import json
import re
from time import perf_counter
import httpx
from opentelemetry.trace import Status, StatusCode
from experiments.lab2.verifier import verify
from ml.tracing.local import ROOT, tracer_for

MODEL = "qwen3:8b"
# Small polynomial grammar: no division, variable exponents, function calls or nesting.
ATOM = r"(?:[0-9]{1,2}|x)(?:\^[1-4])?"
LINEAR = r"\([0-9]\*x[+-][0-9]\)(?:\^[1-4])?"
TERM = rf"(?:{ATOM}|{LINEAR})"
FORM = rf"-?{TERM}(?:[+*\-]{TERM}){{0,5}}"
def expr(s):
    return s.replace("^","**")

def check(attempt):
    task = re.fullmatch(rf"Найти производную ({FORM})\.", attempt["task"])
    supported = task and attempt["topic"] == "derivatives" and not attempt.get("assumptions")
    steps = []
    previous = None
    final = False
    for step in attempt["steps"]:
        text = step["text"].strip().removesuffix(".")
        claim = {"op":"natural_language"}
        if supported:
            sub = re.fullmatch(rf"Производная ({FORM}) равна ({FORM})", text)
            whole = re.fullmatch(rf"(?:Производная равна |Ответ: )({FORM})", text)
            rewrite = re.fullmatch(rf"Раскрывая скобки, получаю ({FORM})", text)
            if sub or whole:
                function, result = sub.groups() if sub else (task[1],whole[1])
                claim = dict(op="derivative", function=expr(function), result=expr(result))
                final = function == task[1]
            elif rewrite and previous:
                claim = dict(op="equal",left=previous[1],right=expr(rewrite[1]),basis=[previous[0],1])
            else:
                final = False
        previous = (step["step"],claim["result"]) if claim["op"]=="derivative" else None
        steps.append(dict(step=step["step"],claims=[claim]))
    return verify(dict(steps=steps,final_claim=final))

HINTS = {"expand":"Сравните коэффициенты после раскрытия скобок.",
         "recalculate":"Повторите вычисление в отмеченном шаге."}
TRACE = None

async def explain(rid, transport=None, demo=False, *, diagnostic=False):
    global TRACE
    if TRACE is None:
        TRACE = tracer_for(ROOT/".venv"/"lab3-traces.jsonl")
    messages = [{"role":"system","content":"Выберите одну подсказку для проверенной вычислительной ошибки при раскрытии скобок. Верните только JSON с ключом hint и значением expand или recalculate."},
                {"role":"user","content":"Метод проверен. При раскрытии скобок доказано расхождение."}]
    schema = {"type":"object","properties":{"hint":{"type":"string","enum":list(HINTS)}},"required":["hint"],"additionalProperties":False}
    elapsed = perf_counter()
    async with httpx.AsyncClient(transport=transport,trust_env=False,timeout=60 if diagnostic else 7.5) as client:
        for attempt in ((1,) if diagnostic else (1,2)):
            attrs = {"request_id":rid,"role":"explanation","model":MODEL,"attempt":attempt}
            with TRACE.start_as_current_span("ollama.chat",attributes=attrs,record_exception=False) as span:
                if demo: span.set_attribute("prompt",json.dumps(messages,ensure_ascii=False))
                reason = "llm_unavailable"
                retry = False
                try:
                    async with asyncio.timeout(60 if diagnostic else 7.8):
                        response = await client.post("http://127.0.0.1:11434/api/chat",json=dict(model=MODEL,stream=False,think=False,format=schema,messages=messages,options=dict(seed=42,temperature=0,num_predict=50)))
                    response.raise_for_status()
                    data = response.json()
                    # Ollama durations are nanoseconds. Missing provider metrics stay absent.
                    if isinstance(data.get("done_reason"), str):
                        span.set_attribute("done_reason", data["done_reason"])
                    for key in ("prompt_eval_count","eval_count","total_duration",
                                "load_duration","prompt_eval_duration","eval_duration"):
                        if type(data.get(key)) is int: span.set_attribute(key,data[key])
                    reason = "llm_invalid_output"
                    raw = data["message"]["content"]
                    if demo: span.set_attribute("response",raw)
                    value = json.loads(raw)
                    if data.get("done") is not True or set(value)!={"hint"} or value["hint"] not in HINTS:
                        raise ValueError("invalid hint")
                    span.set_attribute("fallback",False)
                    span.set_status(Status(StatusCode.OK))
                    return HINTS[value["hint"]],None,perf_counter()-elapsed
                except (TimeoutError,httpx.TimeoutException):
                    reason = "time_budget_exhausted"
                except httpx.ConnectError:
                    retry = True
                except httpx.HTTPStatusError as exc:
                    retry = exc.response.status_code in (502,503) and perf_counter()-elapsed < 0.4
                except (ValueError,TypeError,KeyError,httpx.HTTPError):
                    pass
                retry = retry and not diagnostic
                span.set_status(Status(StatusCode.ERROR,reason))
                span.set_attribute("fallback",not (retry and attempt==1))
                if not retry or attempt==2:
                    return None,reason,perf_counter()-elapsed


