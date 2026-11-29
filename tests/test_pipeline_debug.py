"""End-to-end checks for candidates first found outside social profiles."""
import json

import httpx
import pytest

from app.config import Settings
from app.schemas import DiscoveryRequest
from app.services.prospect_service import run_discovery
from app.services.evidence_service import classify_source, collect_evidence_candidates
from app.schemas import Assertion, Candidate, QueryIntent, SourceHit
from app.services.usage import Usage
from app.services.query_service import identity_enrichment_queries, make_queries
from app.services.search_service import identity_search_ready
from app.services.relevance_service import targeted_profile_decision


def _llm(intent):
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(intent)}}]}


def test_generic_llm_audience_keeps_role_from_search_terms_in_planner():
    intent = QueryIntent(audience="individual", search_terms=["startup founder"],
        location={"city": "Oslo"})
    searches = make_queries(intent)
    assert [stage for stage, _ in searches] == ["Biography", "LinkedIn"]
    assert "(founder OR cofounder)" in searches[0][1]


def test_profile_query_includes_only_a_spacing_variant_for_compound_surnames():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
        location={"city": "Dubai", "country": "UAE"})
    query = identity_enrichment_queries("Amal Al Marri", intent, set(), company="SALT")[0][1]
    assert query == '("Amal Al Marri" OR "Amal AlMarri") "SALT" site:linkedin.com/in/'
    assert "instagram.com" not in query and "@" not in query


def test_source_backed_pending_owner_can_start_bounded_profile_verification():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
        location={"city": "Dubai"})
    candidate = Candidate(name="Nadia Saleh", kind="individual", state="POTENTIAL",
        anchor_url="https://news.example/article/nadia", source_type="article",
        audience_evidence="Nadia Saleh founded a Dubai-based restaurant.", source_name="fixture",
        assertions=[
            Assertion(subject="nadia", relationship="owns", object="restaurant owner",
                evidence_span="Nadia Saleh founded a Dubai-based restaurant.",
                source_url="https://news.example/article/nadia", confidence="independent"),
            Assertion(subject="nadia", relationship="business_operates_in", object="Dubai",
                evidence_span="Nadia Saleh founded a Dubai-based restaurant.",
                source_url="https://news.example/article/nadia", confidence="independent"),
        ])
    profile = SourceHit(url="https://www.linkedin.com/in/nadia-saleh",
        title="Nadia Saleh - Founder of Dubai Restaurant | LinkedIn",
        snippet="Nadia Saleh founded a Dubai-based restaurant.", provider="fixture")
    evidence, reason = targeted_profile_decision(profile, candidate, intent)
    assert identity_search_ready(candidate)
    assert reason == "accepted"
    assert evidence and evidence.url == "https://www.linkedin.com/in/nadia-saleh"


def test_social_post_team_and_employee_do_not_enter_owner_or_fan_verification():
    owner = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
        location={"city": "Dubai"})
    post = SourceHit(url="https://www.instagram.com/reel/ABC123",
        title="Omar Saideh, founder of Orange Holding", snippet="A restaurant event in Dubai.",
        provider="fixture")
    assert classify_source(post).source_type == "social_post"
    candidates, _ = collect_evidence_candidates([post], owner)
    assert not any(c.state == "QUALIFIED" for c in candidates)
    employee = SourceHit(url="https://www.linkedin.com/in/lily-employee",
        title="Lily Employee - Restaurant General Manager",
        snippet="Restaurant manager in Dubai", provider="fixture")
    usage = Usage(max_search_calls=8)
    candidates, _ = collect_evidence_candidates([employee], owner, usage)
    assert candidates == []
    assert usage.rejected_candidates["employee_without_ownership"] == 1
    fan = QueryIntent(audience="football fans", search_terms=["football fans"])
    team = SourceHit(url="https://x.com/CityDefenders", title="DC Defenders (@CityDefenders)",
        snippet="Football team account", provider="fixture")
    candidates, _ = collect_evidence_candidates([team], fan)
    assert candidates == []


def test_named_restaurant_founder_inside_public_video_becomes_potential_evidence():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
        location={"city": "Dubai"})
    video = SourceHit(url="https://www.youtube.com/watch?v=abc123",
        title="Meet Middle Child, Dubai's newest restaurant",
        snippet="The restaurant was founded by cook and host Lynn Hazim.", provider="fixture")
    candidates, documents = collect_evidence_candidates([video], intent)
    assert documents[0].source_type == "social_post"
    assert [(c.name, c.state, c.profiles) for c in candidates] == [("Lynn Hazim", "POTENTIAL", [])]
    assert candidates[0].assertions[0].relationship == "owns"


@pytest.mark.asyncio
async def test_named_owner_biography_reaches_attributed_profile_search():
    intent = {"audience": "restaurant owners", "interest": None,
        "location": {"city": "Dubai", "state": None, "country": "UAE"},
        "target_type": "individual", "search_terms": ["restaurant owner"], "strict_location": False}
    def respond(request):
        if request.url.host == "api.openai.com":
            return httpx.Response(200, json=_llm(intent))
        q = json.loads(request.content)["q"]
        if '"Lily Perez"' in q and "site:linkedin.com/in/" in q:
            organic = [{"title": "Lily Perez - Owner of Cedar Restaurant | LinkedIn",
                "link": "https://www.linkedin.com/in/lily-perez",
                "snippet": "Lily Perez owns Cedar Restaurant, operating in Dubai."}]
        elif "site:" not in q and '"Lily Perez"' not in q:
            organic = [{"title": "Lily Perez - Owner of Cedar Restaurant",
                "link": "https://cedar.example/bio/lily-perez",
                "snippet": "Lily Perez owns Cedar Restaurant. Cedar Restaurant operates in Dubai."}]
        else:
            organic = []
        return httpx.Response(200, json={"organic": organic})
    settings = Settings(openai_api_key="fixture", serper_api_key="fixture",
        max_search_calls=8, max_site_fetches=0)
    audit = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_discovery(DiscoveryRequest(query="Restaurant owners in Dubai UAE"), settings, client, audit)
    assert result.total_prospects == 1
    assert result.prospects[0].location is None  # business operations are not residence
    assert result.prospects[0].social_link[0].link == "https://www.linkedin.com/in/lily-perez"
    assert any(a["stage"] == "profile" and '"Lily Perez"' in a["query"]
               for a in audit["search_attempts"])
    assert audit["stages"]["accounts_accepted"] == 1
    assert audit["metrics"]["search_calls"] <= 8


@pytest.mark.asyncio
async def test_interest_article_gets_profile_without_company_and_rejects_wrong_account():
    intent = {"audience": "football fans", "interest": "football",
        "location": {"city": "Seattle", "state": None, "country": "USA"},
        "target_type": "individual", "search_terms": ["football fans"], "strict_location": False}
    def respond(request):
        if request.url.host == "api.openai.com":
            return httpx.Response(200, json=_llm(intent))
        q = json.loads(request.content)["q"]
        if '"Nina Vale"' in q and "site:x.com/" in q:
            organic = [{"title": "Nina Vale (@ninavale)", "link": "https://x.com/ninavale",
                "snippet": "Nina Vale is a football fan based in Seattle."},
                {"title": "Nina Vale (@othernina)", "link": "https://x.com/othernina",
                 "snippet": "Nina Vale follows football from Boston."}]
        elif "site:" not in q and '"Nina Vale"' not in q:
            organic = [{"title": "Nina Vale shares her football story",
                "link": "https://news.example/article/nina-vale",
                "snippet": "Nina Vale is a football fan based in Seattle."}]
        else:
            organic = []
        return httpx.Response(200, json={"organic": organic})
    settings = Settings(openai_api_key="fixture", serper_api_key="fixture",
        max_search_calls=8, max_site_fetches=0)
    audit = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_discovery(DiscoveryRequest(query="Football fans in Seattle USA"), settings, client, audit)
    assert result.total_prospects == 1
    assert [s.link for s in result.prospects[0].social_link] == ["https://x.com/ninavale"]
    assert audit["stages"]["profile_search_candidates"] == 1
    assert any(d["decision"] == "accepted" for d in audit["profile_decisions"])
    assert any(d["url"] == "https://x.com/othernina" and d["decision"] != "accepted"
               for d in audit["profile_decisions"])
    assert audit["metrics"]["search_calls"] <= 8


@pytest.mark.asyncio
async def test_pending_biography_fetch_can_supply_missing_business_evidence(monkeypatch):
    intent = {"audience": "bakery owners", "interest": None,
        "location": {"city": "Paris", "state": None, "country": "France"},
        "target_type": "individual", "search_terms": ["bakery owner"], "strict_location": False}
    async def public_html(url, client, timeout):
        return ('<main><h1>Lily Perez</h1><p>Lily Perez owns Cedar Bakery. '
                'Cedar Bakery operates in Paris.</p>'
                '<a href="https://www.linkedin.com/in/lily-perez">LinkedIn</a></main>')
    monkeypatch.setattr("app.services.search_service.fetch_public_html", public_html)
    def respond(request):
        if request.url.host == "api.openai.com":
            return httpx.Response(200, json=_llm(intent))
        q = json.loads(request.content)["q"]
        organic = ([{"title": "Lily Perez - Owner of Cedar Bakery",
                    "link": "https://cedar.example/bio/lily-perez",
                    "snippet": "Lily Perez owns Cedar Bakery."}]
                   if "site:" not in q and '"Lily Perez"' not in q else [])
        return httpx.Response(200, json={"organic": organic})
    settings = Settings(openai_api_key="fixture", serper_api_key="fixture",
        max_search_calls=8, max_site_fetches=1)
    audit = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_discovery(DiscoveryRequest(query="Bakery owners in Paris France"), settings, client, audit)
    assert result.total_prospects == 1
    assert result.prospects[0].social_link[0].link == "https://www.linkedin.com/in/lily-perez"
    assert result.prospects[0].location is None
    assert audit["metrics"]["website_fetches"] == 1
    assert audit["website_fetches"][0]["status"] == "fetched"


@pytest.mark.asyncio
async def test_pending_biography_accepts_matching_profile_as_verification_evidence():
    intent = {"audience": "restaurant owners", "interest": None,
        "location": {"city": "Dubai", "state": None, "country": "UAE"},
        "target_type": "individual", "search_terms": ["restaurant owner"], "strict_location": False}
    def respond(request):
        if request.url.host == "api.openai.com":
            return httpx.Response(200, json=_llm(intent))
        q = json.loads(request.content)["q"]
        if '"Lily Perez"' in q:
            organic = [{"title": "Lily Perez - Owner of Cedar Restaurant | LinkedIn",
                "link": "https://www.linkedin.com/in/lily-perez",
                "snippet": "Lily Perez owns Cedar Restaurant. Cedar Restaurant operates in Dubai."}]
        elif "site:" not in q:
            organic = [{"title": "Lily Perez - Owner of Cedar Restaurant",
                "link": "https://cedar.example/bio/lily-perez",
                "snippet": "Lily Perez owns Cedar Restaurant."}]
        else:
            organic = []
        return httpx.Response(200, json={"organic": organic})
    settings = Settings(openai_api_key="fixture", serper_api_key="fixture",
        max_search_calls=8, max_site_fetches=0)
    audit = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_discovery(DiscoveryRequest(query="Restaurant owners in Dubai UAE"), settings, client, audit)
    assert result.total_prospects == 1
    assert result.prospects[0].social_link[0].link == "https://www.linkedin.com/in/lily-perez"
    assert any(d["decision"] == "qualified" for d in audit["verification_decisions"])
    assert audit["metrics"]["search_calls"] <= 8
