from fastapi.testclient import TestClient
from app.main import app
from app.schemas import DiscoveryResponse
from app.services.search_service import DiscoveryUnavailable


def test_422_error_contract():
    with TestClient(app) as client:
        response = client.post("/prospect-discovery", json={"query": ""})
    assert response.status_code == 422
    assert set(response.json()) == {"success", "error"}
    assert response.json()["success"] is False


def test_success_contract(monkeypatch):
    async def fake(request, settings, client, audit=None):
        return DiscoveryResponse(query=request.query, total_prospects=0, prospects=[])
    monkeypatch.setattr("app.main.run_discovery", fake)
    with TestClient(app) as client:
        response = client.post("/prospect-discovery", json={"query": "Startup founders in London UK"})
    assert response.status_code == 200
    assert response.json() == {"success": True, "query": "Startup founders in London UK", "total_prospects": 0, "prospects": []}


def test_all_providers_down_returns_503(monkeypatch):
    async def fail(request, settings, client, audit=None):
        raise DiscoveryUnavailable("No discovery source is currently available")
    monkeypatch.setattr("app.main.run_discovery", fail)
    with TestClient(app) as client:
        response = client.post("/prospect-discovery", json={"query": "Startup founders in London UK"})
    assert response.status_code == 503
    assert response.json()["success"] is False


def test_per_process_rate_limiter(monkeypatch):
    async def fake(request, settings, client, audit=None):
        return DiscoveryResponse(query=request.query, total_prospects=0, prospects=[])
    monkeypatch.setattr("app.main.run_discovery", fake)
    with TestClient(app) as client:
        app.state.settings = app.state.settings.__class__(rate_limit_per_minute=1)
        assert client.post("/prospect-discovery", json={"query": "Startup founders London"}).status_code == 200
        limited = client.post("/prospect-discovery", json={"query": "Startup founders London"})
    assert limited.status_code == 429
    assert limited.json() == {"success": False, "error": "Rate limit exceeded."}
