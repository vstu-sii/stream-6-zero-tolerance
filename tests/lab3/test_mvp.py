import json,unittest,tempfile
from unittest.mock import patch
from pathlib import Path
import httpx
from backend.routers.ai import create_app,validate
from ml.models import baseline
from ml.tracing.local import ROOT,tracer_for

class MVP(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder=tempfile.TemporaryDirectory(dir=ROOT/".venv")
        self.addCleanup(self.folder.cleanup)
        self.trace=Path(self.folder.name)/"trace.jsonl"
        self.old=baseline.TRACE
        baseline.TRACE=tracer_for(self.trace)
        self.mode="ok"
        def model(req):
            if self.mode=="down":return httpx.Response(503)
            if self.mode=="timeout":raise httpx.ReadTimeout("timeout")
            raw='{"hint":"expand"}' if self.mode=="ok" else '{"hint":"secret"}'
            return httpx.Response(200,json={"message":{"content":raw},"done":True,"prompt_eval_count":17,"eval_count":4,"eval_duration":12345,"done_reason":"stop"})
        app=create_app(httpx.MockTransport(model))
        self.client=httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url="http://test")
        self.payload=dict(topic="derivatives",task="Найти производную (3*x+1)^2.",steps=[
            dict(step=1,text="Производная равна 2*(3*x+1)*3."),dict(step=8,text="Раскрывая скобки, получаю 18*x+3.")])

    async def asyncTearDown(self):
        await self.client.aclose()
        baseline.TRACE= self.old
        # The exporter owns a file for the duration of a process.
        import gc
        gc.collect()
    def spans(self):return [json.loads(line) for line in self.trace.read_text().splitlines()]
    async def feedback(self):
        r=await self.client.post("/ai/feedback",json=self.payload)
        self.assertEqual(r.status_code,200);validate("Feedback",r.json())
        return r.json()
    async def test_cycle(self):
        r=await self.feedback()
        self.assertEqual((r["first_error_step"],r["error_type"],r["degraded"]),(8,"arithmetic",False))
        span=self.spans()[0];self.assertEqual(span["attributes"]["eval_count"],4)
        self.assertEqual(span["attributes"]["eval_duration"],12345)
        self.assertEqual(span["attributes"]["done_reason"],"stop")
        self.assertNotIn("load_duration",span["attributes"])
        self.assertNotIn("prompt",span["attributes"])
        ex=(await self.client.post("/ai/exercises/next",json={"source_request_id":r["request_id"]})).json()
        validate("Exercise",ex)
        attempt=await self.client.post("/ai/exercises/"+ex["exercise_id"]+"/attempts",json={"steps":[dict(step=1,text="Ответ: 4*x.")],"independence_reported":True})
        validate("Feedback",attempt.json());self.assertEqual(attempt.json()["solution_status"],"unverified")
    async def test_retry(self):
        self.mode="down";self.assertTrue((await self.feedback())["degraded"])
        self.assertEqual([s["attributes"]["attempt"] for s in self.spans()],[1,2])
    async def test_reject_output(self):
        self.mode="invalid";r=await self.feedback()
        self.assertTrue(r["degraded"]);self.assertNotIn("secret",str(r));self.assertEqual(len(self.spans()),1)
    async def test_timeout(self):
        self.mode="timeout";r=await self.feedback()
        self.assertEqual(r["limitations"][-1]["code"],"time_budget_exhausted")
        self.assertEqual(self.spans()[0]["status"]["status_code"],"ERROR")
    async def test_uncertainty(self):
        self.payload["steps"]=[dict(step=1,text="1=1")]
        r=await self.feedback();self.assertEqual(r["verification_status"],"unverified")
        self.assertIsNone(r["first_error_step"]);self.assertEqual(self.spans(),[])
    async def test_validation(self):
        self.payload["steps"][1]["step"]=1
        for response,code in [(await self.client.post("/ai/feedback",json=self.payload),422),
                              (await self.client.post("/ai/feedback",content=b"{"),400),
                              (await self.client.post("/ai/feedback",content=b"x"*17000),413)]:
            self.assertEqual(response.status_code,code);validate("ApiError",response.json())
        self.assertEqual(self.spans(),[])

    async def test_internal_error(self):
        with patch.object(baseline, "check", side_effect=RuntimeError("private checker detail")):
            response = await self.client.post("/ai/feedback", json=self.payload)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.headers["content-type"], "application/json")
        error = response.json()
        validate("ApiError", error)
        self.assertEqual(error["code"], "internal_error")
        self.assertEqual(error["message"], "Не удалось обработать запрос.")
        self.assertNotIn("private checker detail", response.text)
        self.assertEqual(self.spans(), [])
