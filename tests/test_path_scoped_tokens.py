"""A path-scoped API key: it may make exactly the calls it lists, nothing else.

The case it exists for: a monitor that polls GET /v1/runpod/status once a
minute. The narrowest key before this was one that could also call every model
and, through the control paths, scale pools. A scoped key is refused wherever a
general key is checked (verify_token), is never admin, and is accepted only by
the auth gates that ask about the exact request (token_allows).
"""

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from codai.admin import auth as A                                   # noqa: E402


def _sm(monkeypatch, tokens):
    sm = A.SessionManager.__new__(A.SessionManager)
    data = {"users": [], "sessions": {}, "tokens": tokens}
    monkeypatch.setattr(sm, "_load_auth_data", lambda: data, raising=False)
    return sm


TOKENS = [
    {"id": 1, "name": "plain", "token": "sk-plain", "provider": "openai"},
    {"id": 2, "name": "status", "token": "sk-status", "provider": "openai",
     "paths": ["GET /v1/runpod/status"]},
    {"id": 3, "name": "scoped-but-flagged", "token": "sk-flag", "provider": "openai",
     "admin": True, "paths": ["GET /v1/runpod/status"]},
    {"id": 4, "name": "broken", "token": "sk-broken", "provider": "openai",
     "paths": ["/v1/*"]},
]


def test_a_scoped_key_is_not_a_general_key(monkeypatch):
    sm = _sm(monkeypatch, TOKENS)
    assert sm.verify_token("sk-plain") is True
    assert sm.verify_token("sk-status") is False


def test_it_makes_exactly_the_listed_call(monkeypatch):
    sm = _sm(monkeypatch, TOKENS)
    assert sm.token_allows("sk-status", "GET", "/v1/runpod/status") is True
    assert sm.token_allows("sk-status", "get", "/v1/runpod/status") is True
    # Not another method, not another path, not a prefix of / below it.
    assert sm.token_allows("sk-status", "POST", "/v1/runpod/status") is False
    assert sm.token_allows("sk-status", "GET", "/v1/runpod/spend") is False
    assert sm.token_allows("sk-status", "POST", "/v1/runpod/scale") is False
    assert sm.token_allows("sk-status", "POST", "/v1/chat/completions") is False
    assert sm.token_allows("sk-status", "GET", "/v1/runpod/status/x") is False


def test_a_general_key_is_not_answered_by_token_allows(monkeypatch):
    sm = _sm(monkeypatch, TOKENS)
    assert sm.token_allows("sk-plain", "GET", "/v1/runpod/status") is False
    assert sm.token_allows("sk-nope", "GET", "/v1/runpod/status") is False
    assert sm.token_allows("", "GET", "/v1/runpod/status") is False


def test_a_scoped_key_is_never_admin(monkeypatch):
    sm = _sm(monkeypatch, TOKENS)
    assert sm.token_is_admin("sk-flag") is False
    assert sm.verify_token("sk-flag") is False


def test_a_malformed_list_opens_nothing(monkeypatch):
    sm = _sm(monkeypatch, TOKENS)
    assert sm.verify_token("sk-broken") is False
    assert sm.token_allows("sk-broken", "GET", "/v1/models") is False


@pytest.mark.parametrize("raw,want", [
    (["/v1/runpod/status"], ["GET /v1/runpod/status"]),
    ("GET /v1/runpod/status\nget /v1/runpod/spend/", ["GET /v1/runpod/status",
                                                      "GET /v1/runpod/spend"]),
    (["GET /a", "GET /a"], ["GET /a"]),
])
def test_paths_are_normalised(raw, want):
    assert A.normalise_token_paths(raw) == want


@pytest.mark.parametrize("raw", [[], "", ["v1/no-slash"], ["GET /v1/*"],
                                 ["FETCH /x"], ["GET /x extra"], 5])
def test_bad_paths_are_refused(raw):
    with pytest.raises(ValueError):
        A.normalise_token_paths(raw)


def test_every_auth_gate_asks_about_the_exact_request():
    """The engine middleware, the front's gate and the status route's admin
    check each accept a scoped key only through token_allows on THIS request."""
    eng = (ROOT / "codai/api/ratelimit.py").read_text()
    assert "sm.token_allows(token, request.method, request.url.path)" in eng
    front = (ROOT / "codai/frontproxy/app.py").read_text()
    assert "sm.token_allows(tok, request.method, request.url.path)" in front
    app = (ROOT / "codai/api/app.py").read_text()
    body = app.split("def _admin_scoped_token")[1].split("\n@app.")[0]
    assert "token_allows(token, request.method, request.url.path)" in body


def test_the_admin_api_and_page_can_mint_one():
    src = (ROOT / "codai/frontproxy/admin_data.py").read_text()
    assert "normalise_token_paths(data.get(\"paths\"))" in src
    assert 'new_token["paths"] = paths' in src
    html = (ROOT / "codai/admin/templates/tokens.html").read_text()
    assert 'id="t-paths"' in html
    assert "paths: document.getElementById('t-paths').value.trim() || null" in html


def test_the_engine_middleware_lets_it_through_only_to_its_path(monkeypatch):
    """Through the real BearerAuthMiddleware, not a reading of its source."""
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from codai.api.ratelimit import BearerAuthMiddleware
    from codai.admin import routes as R

    monkeypatch.delenv("CODERAI_API_TOKEN", raising=False)
    monkeypatch.delenv("CODERAI_CLUSTER_TOKEN", raising=False)
    monkeypatch.setattr(R, "session_manager", _sm(monkeypatch, TOKENS), raising=False)

    async def ok(request):
        return PlainTextResponse("ok")
    app = Starlette(routes=[Route("/v1/runpod/status", ok, methods=["GET", "POST"]),
                            Route("/v1/chat/completions", ok, methods=["POST"]),
                            Route("/v1/runpod/scale", ok, methods=["POST"])])
    app.add_middleware(BearerAuthMiddleware)
    c = TestClient(app)
    h = {"Authorization": "Bearer sk-status"}
    assert c.get("/v1/runpod/status", headers=h).status_code == 200
    assert c.post("/v1/runpod/status", headers=h).status_code == 401
    assert c.post("/v1/chat/completions", headers=h).status_code == 401
    assert c.post("/v1/runpod/scale", headers=h).status_code == 401
    assert c.post("/v1/chat/completions",
                  headers={"Authorization": "Bearer sk-plain"}).status_code == 200
