"""Offline checks for the simplified, source-grounded MVP pipeline."""
import json

import httpx
import pytest

from app.config import Settings
from app.schemas import DiscoveryRequest, Platform, QueryIntent, SocialLink
from app.services.mvp_pipeline import (
    EXTRACTION_PROMPT,
    EXTRACTION_SCHEMA,
    EvidenceSource,
    ExtractedPerson,
    FinalPeople,
    _analysis_sources,
    _finalize,
    _json_call,
    _profile_queries,
    _sources_payload,
    discovery_queries,
    run_mvp_discovery,
)
from app.services.usage import Usage


def _intent():
    return {"audience": "startup founders", "interest": "startups", "location": {"city": "London", "state": None, "country": "UK"}, "target_type": "individual", "search_terms": ["startup founder"], "strict_location": False, "required_relationships": ["founded"], "mandatory_terms": [], "optional_preferences": [], "preferred_platforms": [], "exclusions": [], "search_expansions": [], "research_question": None}


def test_planner_uses_short_nonduplicative_general_contextual_and_people_queries():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Example City", "country": "Example Country"})
    queries = discovery_queries(intent)
    assert queries == ["restaurant owners Example City Example Country",
                       "restaurant owners Example City Example Country biography interview",
                       "restaurant owners Example City Example Country site:linkedin.com/in/"]
    assert all('"' not in query for query in queries)


def test_interest_planner_uses_a_personal_social_index_not_linkedin_by_default():
    intent = QueryIntent(audience="hiking enthusiasts", interest="hiking", search_terms=["hiking fan"],
                         required_relationships=["interested_in"], location={"city": "Example City", "country": "Example Country"})
    assert discovery_queries(intent)[-1] == "hiking enthusiasts Example City Example Country site:instagram.com/"


def test_enrichment_allocates_its_existing_three_calls_to_distinct_supported_platforms():
    candidates = [ExtractedPerson(name=f"Person {number}", source_ids=[f"S{number}"]) for number in range(1, 5)]
    queries = _profile_queries(candidates, QueryIntent(audience="startup founders", search_terms=["startup founder"]))
    assert len(queries) == 3
    assert [query.rsplit("site:", 1)[1] for query in queries] == ["instagram.com/", "x.com/", "facebook.com/"]


@pytest.mark.asyncio
async def test_source_grounded_extraction_and_cross_source_profile_association():
    calls = 0
    def respond(request):
        nonlocal calls
        if request.url.host == "api.openai.com":
            calls += 1
            content = (_intent() if calls == 1 else {"people": [{"name": "Nadia Salim", "role": "founder", "organization": "Beacon Labs", "interest": None, "location": "London", "source_ids": ["S1"]}]} if calls == 2 else {"people": [{"name": "Nadia Salim", "relevant": True, "location": "London", "location_status": "supported", "evidence_source_ids": ["S1"], "accounts": [{"url": "https://www.linkedin.com/in/nadia-salim", "source_id": "S2"}]}]})
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}]})
        query = json.loads(request.content)["q"]
        if '"Nadia Salim"' in query:
            data = [{"title": "Nadia Salim - Founder at Beacon Labs | LinkedIn", "link": "https://www.linkedin.com/in/nadia-salim", "snippet": "Nadia Salim is founder of Beacon Labs."}]
        else:
            data = [{"title": "Nadia Salim founded Beacon Labs", "link": "https://news.example/nadia", "snippet": "Nadia Salim founded Beacon Labs in London."}]
        return httpx.Response(200, json={"organic": data})
    settings = Settings(openai_api_key="fixture", serper_api_key="fixture", max_search_calls=8, max_site_fetches=0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_mvp_discovery(DiscoveryRequest(query="Startup founders in London UK"), settings, client, Usage(8))
    assert result.model_dump() == {"success": True, "query": "Startup founders in London UK", "total_prospects": 1, "prospects": [{"name": "Nadia Salim", "location": "London", "social_link": [{"platform": "LinkedIn", "link": "https://www.linkedin.com/in/nadia-salim"}]}]}
    assert calls == 3


def test_rejects_fabricated_urls_and_same_name_unretrieved_accounts():
    intent = QueryIntent(audience="startup founders", search_terms=["startup founder"])
    candidate = ExtractedPerson(name="Nadia Salim", source_ids=["S1"])
    sources = [EvidenceSource("S1", "https://news.example/nadia", "Nadia Salim", "Nadia Salim founded Beacon Labs.", "fixture"), EvidenceSource("S2", "https://www.linkedin.com/in/nadia-salim", "Nadia Salim", "Founder", "fixture", {"https://www.linkedin.com/in/nadia-salim"})]
    model = FinalPeople.model_validate({"people": [{"name": "Nadia Salim", "relevant": True, "evidence_source_ids": ["S1"], "accounts": [{"url": "https://x.com/nadiasalim", "source_id": "S2"}]}]})
    assert _finalize(model, [candidate], sources, intent, 6) == []


def test_unknown_location_is_not_copied_from_request_and_duplicates_consolidate():
    intent = QueryIntent(audience="startup founders", search_terms=["startup founder"], location={"city": "London", "country": "UK"})
    candidate = ExtractedPerson(name="Nadia Salim", source_ids=["S1"])
    sources = [EvidenceSource("S1", "https://news.example/nadia", "Nadia Salim", "Founder", "fixture"), EvidenceSource("S2", "https://www.linkedin.com/in/nadia-salim", "Nadia Salim", "Founder", "fixture", {"https://www.linkedin.com/in/nadia-salim"})]
    model = FinalPeople.model_validate({"people": [{"name": "Nadia Salim", "relevant": True, "location_status": "unknown", "evidence_source_ids": ["S1"], "accounts": [{"url": "https://www.linkedin.com/in/nadia-salim", "source_id": "S2"}]}, {"name": "Nadia Salim", "relevant": True, "evidence_source_ids": ["S1"], "accounts": [{"url": "https://www.linkedin.com/in/nadia-salim", "source_id": "S2"}]}]})
    prospects = _finalize(model, [candidate], sources, intent, 6)
    assert len(prospects) == 1 and prospects[0].location is None


def test_final_evidence_selection_keeps_matched_enrichment_profile_not_biography_or_unrelated_account():
    """A candidate's retrieved account stays in the bounded final LLM context."""
    candidate = ExtractedPerson(name="Avery Rivera", role="Owner", organization="Harbor Table", source_ids=["S1"])
    biography = EvidenceSource("S1", "https://news.example/people/avery-rivera", "Avery Rivera", "Avery Rivera owns Harbor Table in Example City.", "fixture")
    profile_url = "https://www.linkedin.com/in/avery-rivera"
    profile = EvidenceSource("S2", profile_url, "Avery Rivera - Owner at Harbor Table | LinkedIn",
                             "Avery Rivera is Owner at Harbor Table in Example City.", "fixture", {profile_url})
    unrelated_url = "https://www.linkedin.com/in/other-person"
    unrelated = EvidenceSource("S3", unrelated_url, "Other Person - Designer | LinkedIn",
                               "Other Person is a designer.", "fixture", {unrelated_url})
    instagram_post = EvidenceSource("S4", "https://www.instagram.com/p/abc123", "Harbor Table celebrates Avery Rivera",
                                    "Avery Rivera opened Harbor Table.", "fixture")

    selected = _analysis_sources([biography, profile, unrelated, instagram_post], {"S1"}, [candidate])
    assert [source.source_id for source in selected[:2]] == ["S1", "S2"]
    assert "S4" not in {source.source_id for source in selected if source.profiles}

    model = FinalPeople.model_validate({"people": [{"name": "Avery Rivera", "relevant": True,
                                                       "location": "Example City", "location_status": "supported",
                                                       "evidence_source_ids": ["S1"],
                                                       "accounts": [
                                                           {"url": biography.url, "source_id": "S1"},
                                                           {"url": profile_url, "source_id": "S2"},
                                                           {"url": profile_url, "source_id": "S2"},
                                                           {"url": unrelated_url, "source_id": "S3"},
                                                       ]}]})
    prospects = _finalize(model, [candidate], selected,
                           QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"]), 6)
    assert [link.model_dump() for link in prospects[0].social_link] == [
        {"platform": "LinkedIn", "link": profile_url}
    ]


def test_finalization_rejects_business_accounts_interest_by_employment_and_conflicting_profile_location():
    interest_intent = QueryIntent(audience="football lovers", interest="football", search_terms=["football fan"],
                                  required_relationships=["interested_in"])
    candidate = ExtractedPerson(name="Alex Rivera", location="Dubai", source_ids=["S1"])
    profile_url = "https://www.linkedin.com/in/alex-rivera"
    employment = EvidenceSource("S1", profile_url, "Alex Rivera - Data Analyst", "Works for a football organization.",
                                "fixture", {profile_url})
    model = FinalPeople.model_validate({"people": [{"name": "Alex Rivera", "relevant": True,
                                                       "location_status": "unknown", "evidence_source_ids": ["S1"],
                                                       "accounts": [{"url": profile_url, "source_id": "S1"}]}]})
    assert _finalize(model, [candidate], [employment], interest_intent, 6) == []

    owner_intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"])
    business_url = "https://www.instagram.com/rivera_restaurants"
    business = EvidenceSource("S2", business_url, "Rivera Restaurants (@rivera_restaurants)",
                              "Founder Alex Rivera welcomes you.", "fixture", {business_url})
    account_model = FinalPeople.model_validate({"people": [{"name": "Alex Rivera", "relevant": True,
                                                               "location_status": "unknown", "evidence_source_ids": ["S1"],
                                                               "accounts": [{"url": business_url, "source_id": "S2"}]}]})
    grounding = EvidenceSource("S1", "https://news.example/people/alex", "Alex Rivera", "Alex Rivera owns Rivera Restaurants.", "fixture")
    assert _finalize(account_model, [candidate], [grounding, business], owner_intent, 6) == []

    contradiction = EvidenceSource("S3", profile_url, "Alex Rivera - Owner", "Location: Mumbai. Owner of Rivera Restaurants.",
                                   "fixture", {profile_url})
    location_model = FinalPeople.model_validate({"people": [{"name": "Alex Rivera", "relevant": True,
                                                                "location_status": "supported", "location": "Dubai",
                                                                "evidence_source_ids": ["S1"],
                                                                "accounts": [{"url": profile_url, "source_id": "S3"}]}]})
    assert _finalize(location_model, [candidate], [grounding, contradiction], owner_intent, 6) == []


def test_finalization_accepts_explicit_person_bio_contacts_only_from_retrieved_contact_evidence():
    candidate = ExtractedPerson(name="Avery Rivera", source_ids=["S1"])
    email = SocialLink(platform=Platform.email, link="mailto:avery@example.org")
    source = EvidenceSource("S1", "https://example.org/people/avery", "Avery Rivera", "Avery Rivera founded Harbor Table.",
                            "fixture", contacts={email.link: email})
    assert _sources_payload([source])[0]["contacts"] == [{"platform": "Email", "link": email.link}]
    model = FinalPeople.model_validate({"people": [{"name": "Avery Rivera", "relevant": True,
                                                       "location_status": "unknown", "evidence_source_ids": ["S1"],
                                                       "accounts": [{"url": email.link, "source_id": "S1"}]}]})
    prospects = _finalize(model, [candidate], [source], QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"]), 6)
    assert prospects[0].social_link == [email]


@pytest.mark.asyncio
async def test_genuine_zero_search_results_skip_analysis_calls():
    calls = []
    def respond(request):
        calls.append(request.url.host)
        if request.url.host == "api.openai.com":
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(_intent())}}]})
        return httpx.Response(200, json={"organic": []})
    settings = Settings(openai_api_key="fixture", serper_api_key="fixture", max_site_fetches=0)
    audit = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_mvp_discovery(DiscoveryRequest(query="Startup founders in London UK"), settings, client, Usage(8), audit)
    assert result.total_prospects == 0
    assert calls.count("api.openai.com") == 1
    assert [item["status"] for item in audit["search_attempts"]] == ["completed"] * 3
    assert audit["source_filtering"] == {"provider_hits": 0, "accepted_sources": 0,
                                          "discarded": {"invalid_url": 0, "duplicate_url": 0}}


@pytest.mark.asyncio
async def test_groq_analysis_uses_strict_schema_and_records_sanitized_http_failure():
    captured = {}
    def respond(request):
        captured.update(json.loads(request.content))
        return httpx.Response(400, json={"error": {"code": "json_validate_failed", "message": "invalid schema"}})
    settings = Settings(llm_provider="groq", groq_api_key="fixture")
    audit = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await _json_call("candidate_extraction", EXTRACTION_PROMPT, EXTRACTION_SCHEMA, {"sources": []}, settings, client, Usage(8), audit)
    assert result is None
    assert captured["response_format"] == {"type": "json_schema", "json_schema": EXTRACTION_SCHEMA}
    assert audit["llm_failures"] == [{"stage": "candidate_extraction", "http_status": 400,
                                       "provider_error": "json_validate_failed"}]
