"""Regression tests for issue #194: the run-progress SSE endpoint must send
anti-buffering / no-transform headers so reverse proxies (nginx, Next.js rewrites)
deliver progress events live instead of in one burst at the end of the run.

The web-app backend dependencies (fastapi, sqlalchemy) are not installed in the
test environment, so the router module is loaded with lightweight stand-ins for
its imports; the production module under test is loaded unmodified from source.
"""

import asyncio
import importlib.util
import json
import sys
import types
import unittest
from pathlib import Path

_RUNS_PY = (Path(__file__).resolve().parents[1]
            / "apps" / "web-app" / "backend" / "app" / "routers" / "runs.py")


def _stub_module(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


class _RecordingStreamingResponse:
    """Stand-in for fastapi.responses.StreamingResponse that records its arguments."""

    def __init__(self, body, media_type=None, headers=None, **kwargs):
        self.body = body
        self.media_type = media_type
        self.headers = dict(headers or {})
        self.kwargs = kwargs


def _install_stubs(study_status):
    """Register the minimal sys.modules entries runs.py imports, then return them."""

    class APIRouter:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs

        def _register(self, _path):
            def decorator(fn):
                return fn
            return decorator

        get = post = put = delete = _register

    class HTTPException(Exception):
        def __init__(self, status_code, detail=None):
            super().__init__(detail)
            self.status_code = status_code

    def Depends(_dependency):
        return None

    class _FakeDB:
        async def get(self, _model, _id):
            return types.SimpleNamespace(status=study_status)

    class SessionLocal:
        def __init__(self):
            pass

        async def __aenter__(self):
            return _FakeDB()

        async def __aexit__(self, *_exc):
            return False

    def get_session():  # pragma: no cover - never invoked by the router under test
        raise AssertionError("get_session should not be called directly")

    stubs = {
        "fastapi": _stub_module("fastapi", APIRouter=APIRouter, Depends=Depends,
                                HTTPException=HTTPException),
        "fastapi.responses": _stub_module("fastapi.responses",
                                          StreamingResponse=_RecordingStreamingResponse),
        "sqlalchemy": _stub_module("sqlalchemy", select=lambda *a, **k: None,
                                   update=lambda *a, **k: None),
        "sqlalchemy.ext": _stub_module("sqlalchemy.ext"),
        "sqlalchemy.ext.asyncio": _stub_module("sqlalchemy.ext.asyncio",
                                               AsyncSession=object),
        "app": _stub_module("app"),
        "app.models": _stub_module("app.models", Study=object, StudyResult=object,
                                   Dataset=object),
        "app.runner": _stub_module("app.runner", PROGRESS={}),
        "app.db": _stub_module("app.db", SessionLocal=SessionLocal,
                               get_session=get_session),
    }
    sys.modules["app"].models = stubs["app.models"]
    sys.modules["app"].runner = stubs["app.runner"]
    sys.modules["app"].db = stubs["app.db"]
    return stubs


def _load_runs_module(study_status):
    _install_stubs(study_status)
    spec = importlib.util.spec_from_file_location("runs_under_test", _RUNS_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _collect(response):
    async def drain():
        return [chunk async for chunk in response.body]
    return asyncio.run(drain())


class SSEStreamHeadersTest(unittest.TestCase):
    def setUp(self):
        saved = {name: sys.modules.get(name) for name in list(sys.modules)
                 if name == "app" or name.startswith(("app.", "fastapi", "sqlalchemy"))}
        self._saved = saved
        self.addCleanup(self._restore)

    def _restore(self):
        for name in [n for n in sys.modules
                     if n == "app" or n.startswith(("app.", "fastapi", "sqlalchemy"))]:
            del sys.modules[name]
        sys.modules.update({k: v for k, v in self._saved.items() if v is not None})

    def test_stream_response_sends_no_transform_and_no_buffering_headers(self):
        runs = _load_runs_module("idle")
        response = asyncio.run(runs.stream_progress(1))
        self.assertEqual(response.media_type, "text/event-stream")
        self.assertEqual(response.headers.get("Cache-Control"), "no-cache, no-transform")
        self.assertEqual(response.headers.get("X-Accel-Buffering"), "no")

    def test_stream_still_emits_idle_event(self):
        runs = _load_runs_module("idle")
        response = asyncio.run(runs.stream_progress(1))
        chunks = _collect(response)
        self.assertEqual(len(chunks), 1)
        self.assertTrue(chunks[0].startswith("data: "))
        payload = json.loads(chunks[0][len("data: "):])
        self.assertEqual(payload, {"phase": "idle", "status": "idle"})

    def test_stream_emits_live_progress_and_stops_when_run_finishes(self):
        runs = _load_runs_module("running")
        runs.runner.PROGRESS[1] = {"phase": "judging", "status": "running", "progress": 5}
        self.addCleanup(runs.runner.PROGRESS.pop, 1, None)

        async def scenario():
            response = await runs.stream_progress(1)
            first = await response.body.__anext__()  # first live event, before completion
            runs.runner.PROGRESS[1] = {"phase": "done", "status": "done", "progress": 100}
            rest = [chunk async for chunk in response.body]
            return first, rest

        first, rest = asyncio.run(scenario())
        chunks = [first, *rest]
        self.assertTrue(all(c.startswith("data: ") for c in chunks))
        first_payload = json.loads(first[len("data: "):])
        last = json.loads(chunks[-1][len("data: "):])
        self.assertEqual(first_payload["status"], "running")
        self.assertEqual(last["status"], "done")


if __name__ == "__main__":
    unittest.main()