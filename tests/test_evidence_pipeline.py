import json
from pathlib import Path

import pytest
import httpx

from app.config import Settings
from app.schemas import DiscoveryRequest, QueryIntent, SourceHit
from app.services.evidence_service import collect_evidence_candidates
from app.services.deduplication_service import consolidate
from app.services.prospect_service import run_discovery
from app.services.relevance_service import location_quality
from app.services.query_service import make_queries
from app.utils.urls import canonical_url, platform_for_url

CASES = json.loads((Path(__file__).parent / "fixtures" / "unseen_audiences.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[case["query"] for case in CASES])
def test_unseen_audience_evidence(case):
    intent = QueryIntent.model_validate(case["intent"])
    hits = [SourceHit.model_validate({**hit, "provider": "fixture"}) for hit in case["hits"]]
    candidates, documents = collect_evidence_candidates(hits, intent)
    assert [c.name for c in candidates if c.state == "QUALIFIED"] == case["qualified"]
    assert len(documents) == len(hits)
    for candidate in candidates:
        for claim in candidate.assertions:
            source = next(d for d in documents if d.url == claim.source_url)
            assert claim.evidence_span in (source.title, *source.text.split(". ")) or claim.evidence_span in source.text


def test_business_location_does_not_become_person_location():
    case = CASES[1]
    candidates, _ = collect_evidence_candidates(
        [SourceHit.model_validate({**case["hits"][0], "provider": "fixture"})],
        QueryIntent.model_validate(case["intent"]))
    owner = candidates[0]
    assert owner.location is None
    assert owner.location_bucket == "B"
    assert {claim.relationship for claim in owner.assertions} == {"owns", "business_operates_in"}
    assert {entity.kind for entity in owner.entities} == {"person", "business"}


def test_company_site_can_supply_owner_even_if_business_fallback_is_present():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
        location={"city": "Paris", "country": "France"})
    hit = SourceHit(url="https://cedarrestaurant.example/about",
        title="Cedar Restaurant | About",
        snippet="Owned by Lily Perez. Cedar Restaurant operates in Paris.", provider="fixture")
    candidates, _ = collect_evidence_candidates([hit], intent)
    assert any(c.name == "Lily Perez" and c.kind == "individual" and c.state == "QUALIFIED" for c in candidates)


def test_article_can_support_person_without_becoming_social_account():
    case = CASES[-1]
    candidates, documents = collect_evidence_candidates(
        [SourceHit.model_validate({**case["hits"][0], "provider": "fixture"})],
        QueryIntent.model_validate(case["intent"]))
    assert documents[0].source_type == "biography" or documents[0].source_type == "article"
    assert candidates[0].state == "QUALIFIED"
    assert candidates[0].profiles == []
    assert consolidate(candidates, 6)[0] == []


def test_article_extracts_explicit_founder_relationship():
    intent = QueryIntent(audience="startup founders", search_terms=["startup founder"])
    hit = SourceHit(url="https://editorial.example/article/venture-story",
        title="A new venture opens", snippet="Anika Rao founded Beacon Labs, a startup. The company serves local clients.",
        provider="fixture")
    candidates, documents = collect_evidence_candidates([hit], intent)
    assert documents[0].source_type == "article"
    assert len(candidates) == 1
    assert candidates[0].name == "Anika Rao"
    assert candidates[0].company == "Beacon Labs"
    assert candidates[0].profiles == []
    assert candidates[0].assertions[0].source_url == hit.url


def test_inverse_owner_and_founder_article_phrases_create_unverified_source_backed_people():
    """AI lead text is not evidence; independently indexed inverse wording is."""
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Dubai", "country": "UAE"})
    hits = [
        SourceHit(url="https://news.example/article/gaia", title="Gaia expansion story",
                  snippet="Gaia restaurant owner Jordan Example discussed the venue.", provider="fixture"),
        SourceHit(url="https://news.example/article/group", title="Hospitality group profile",
                  snippet="Harbor Hospitality, founded by chairman Alex Sample, operates restaurants in Dubai.", provider="fixture"),
    ]
    candidates, _ = collect_evidence_candidates(hits, intent)
    assert {candidate.name for candidate in candidates} == {"Jordan Example", "Alex Sample"}
    assert all(any(claim.relationship in {"owns", "founded"} for claim in candidate.assertions)
               for candidate in candidates)
    assert all(candidate.profiles == [] for candidate in candidates)


def test_saved_dubai_ai_lead_verification_hits_create_pending_candidates():
    """Recorded AI-lead searches must feed evidence extraction, not disappear."""
    path = Path("docs/private_endpoint_diagnostic.json")
    if not path.exists():
        pytest.skip("private endpoint diagnostic is not available")
    diagnostic = json.loads(path.read_text(encoding="utf-8"))
    if "source_hits" not in diagnostic or not diagnostic.get("ai_lead_selection"):
        pytest.skip("AI-lead verification hits are not in current MVP diagnostic")
    intent = QueryIntent.model_validate(diagnostic["intent"])
    selected_names = [item["candidate"] for item in diagnostic.get("ai_lead_selection", [])[:2]]
    hits = [SourceHit.model_validate(hit) for hit in diagnostic["source_hits"]
            if any(name in hit.get("search_query", "") for name in selected_names)]
    candidates, _ = collect_evidence_candidates(hits, intent)
    selected = {candidate.name: candidate for candidate in candidates if candidate.name in set(selected_names)}
    assert set(selected) == set(selected_names)
    assert all(candidate.state == "POTENTIAL" and not candidate.profiles for candidate in selected.values())
    assert all(any(claim.relationship == "founded" for claim in candidate.assertions)
               for candidate in selected.values())


def test_biography_slug_mismatch_and_heading_prefix_do_not_create_people():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Dubai", "country": "UAE"})
    hits = [
        SourceHit(url="https://example.org/team/john-smith-4", title="Omar Saideh - Example",
                  snippet="Founded by Omar Saideh, Orange Hospitality operates restaurants in Dubai.", provider="fixture"),
        SourceHit(url="https://example.org/magazine/omar-saideh", title="Introducing Omar Saideh",
                  snippet="Introducing Omar Saideh, founder of Orange Hospitality.", provider="fixture"),
    ]
    candidates, _ = collect_evidence_candidates(hits, intent)
    assert not candidates


def test_chairman_founder_and_company_name_are_extracted_without_narrative_suffix():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Dubai", "country": "UAE"})
    hits = [
        SourceHit(url="https://example.org/article/evgeny", title="Hospitality profile",
                  snippet="Evgeny Kuzin, Chairman and Founder of Fundamental Hospitality, has redefined luxury dining in Dubai.", provider="fixture"),
        SourceHit(url="https://example.org/article/omar", title="Omar Saideh profile",
                  snippet="Founded by Omar Saideh, Orange Hospitality burst onto the scene with the opening of Il Borro Tuscan Bistro Dubai.", provider="fixture"),
    ]
    candidates, _ = collect_evidence_candidates(hits, intent)
    companies = {candidate.name: candidate.company for candidate in candidates}
    assert companies == {"Evgeny Kuzin": "Fundamental Hospitality", "Omar Saideh": "Orange Hospitality"}


def test_title_bound_pronoun_and_multi_person_launch_keep_provenance_and_strength_distinct():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Dubai", "country": "UAE"})
    biography = SourceHit(
        url="https://manhom.com/en/profiles/deem-al-bassam/", title="Who is Deem Al Bassam? | Profile",
        snippet="Deem Al Bassam ... she founded Salt Restaurant with her partner Amal Al Marri, as the first authorized food bus in Dubai ...",
        provider="fixture")
    launch = SourceHit(
        url="https://www.instagram.com/p/example/", title="Food-truck story",
        snippet="Amal Al Marri and Deem Al Bassam launched SALT in Dubai in 2014.", provider="fixture")
    candidates, documents = collect_evidence_candidates([biography, launch], intent)
    deem = next(candidate for candidate in candidates if candidate.name == "Deem Al Bassam")
    assert deem.company == "Salt Restaurant"
    assert {(claim.relationship, claim.object) for claim in deem.assertions} >= {
        ("founded", "Salt Restaurant"), ("business_operates_in", "Dubai")}
    launch_document = next(document for document in documents if document.url == "https://www.instagram.com/p/example")
    from app.services.evidence_service import extract_assertions
    launch_claims = {entity.name: claims for entity, claims in extract_assertions(launch_document, intent)}
    assert {name for name in launch_claims} == {"Amal Al Marri", "Deem Al Bassam"}
    assert all([(claim.relationship, claim.object) for claim in claims] == [("launched", "SALT")]
               for claims in launch_claims.values())
    assert not any(candidate.name == "Amal Al Marri" for candidate in candidates)


def test_same_name_documents_remain_distinct_without_account_link():
    intent = QueryIntent(audience="startup founders", search_terms=["startup founder"])
    hits = [SourceHit(url=f"https://source-{n}.example/bio/alex-river",
        title="Alex River - Founder of Harbor Labs", snippet="Alex River founded Harbor Labs.",
        provider="fixture") for n in (1, 2)]
    candidates, _ = collect_evidence_candidates(hits, intent)
    assert len(candidates) == 2
    assert candidates[0].identity != candidates[1].identity
    assert consolidate(candidates, 6)[0] == []


def test_role_missing_remains_unqualified():
    intent = QueryIntent(audience="architects", search_terms=["architect"])
    hit = SourceHit(url="https://example.org/bio/jane-vale", title="Jane Vale - Biography",
        snippet="Jane Vale lives in Berlin and enjoys travel.", provider="fixture")
    candidates, _ = collect_evidence_candidates([hit], intent)
    assert not any(c.state == "QUALIFIED" for c in candidates)


def test_country_linkedin_hosts_are_exactly_bounded():
    assert canonical_url("https://ae.linkedin.com/in/example-person") == "https://www.linkedin.com/in/example-person"
    assert canonical_url("https://sa.linkedin.com/in/example-person") == "https://www.linkedin.com/in/example-person"
    assert platform_for_url("https://pk.linkedin.com/in/example-person") is not None
    assert platform_for_url("https://ae.linkedin.com.evil.example/in/example-person") is None


def test_regional_place_does_not_confirm_same_named_city_on_profile():
    intent = QueryIntent(audience="architects", search_terms=["architect"],
        location={"city": "New York", "country": "USA"})
    assert location_quality("Mira Shaw is an architect based in New York State", intent) == (None, "C")


@pytest.mark.asyncio
async def test_biography_candidate_requires_attributed_account_for_public_json():
    calls = []
    llm_calls = 0
    def respond(request):
        nonlocal llm_calls
        if request.url.host == "api.openai.com":
            llm_calls += 1
            if llm_calls == 1:
                content = {"audience": "startup founders", "interest": None,
                    "location": {"city": "Toronto", "state": None, "country": "Canada"},
                    "target_type": "individual", "search_terms": ["startup founder"],
                    "strict_location": False, "required_relationships": ["founded"],
                    "mandatory_terms": [], "optional_preferences": [], "preferred_platforms": [],
                    "exclusions": [], "search_expansions": [], "research_question": None}
            elif llm_calls == 2:
                content = {"people": [{"name": "Anika Rao", "role": "founder", "organization": "Beacon Labs",
                    "interest": None, "location": "Toronto", "source_ids": ["S1"]}]}
            else:
                content = {"people": [{"name": "Anika Rao", "relevant": True, "location": None,
                    "location_status": "unknown", "evidence_source_ids": ["S1"],
                    "accounts": [{"url": "https://www.linkedin.com/in/anika-rao", "source_id": "S2"}]}]}
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                "message": {"content": json.dumps(content)}}]})
        assert request.url.host == "google.serper.dev"
        q = json.loads(request.content)["q"]
        calls.append(q)
        if '"Anika Rao"' in q:
            organic = [{"title": "Anika Rao - founder of Beacon Labs | LinkedIn",
                "link": "https://www.linkedin.com/in/anika-rao",
                "snippet": "Anika Rao is founder of Beacon Labs, a startup."}]
        elif "site:" not in q:
            organic = [{"title": "A new venture opens",
                "link": "https://editorial.example/article/venture-story",
                "snippet": "Anika Rao founded Beacon Labs, a startup."}]
        else:
            organic = []
        return httpx.Response(200, json={"organic": organic})

    settings = Settings(openai_api_key="fixture", serper_api_key="fixture",
        max_search_calls=5, max_site_fetches=0)
    audit = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_discovery(DiscoveryRequest(query="Startup founders in Toronto Canada"), settings, client, audit)
    assert len(calls) <= 5
    assert result.model_dump() == {"success": True, "query": "Startup founders in Toronto Canada",
        "total_prospects": 1, "prospects": [{"name": "Anika Rao", "location": None,
        "social_link": [{"platform": "LinkedIn", "link": "https://www.linkedin.com/in/anika-rao"}]}]}
    candidate = next(c for c in audit["candidates"] if c["name"] == "Anika Rao")
    assert "S1" in candidate["source_ids"]
    assert any(s["url"] == "https://editorial.example/article/venture-story" for s in audit["sources"])
    assert any(s["url"] == "https://www.linkedin.com/in/anika-rao" for s in audit["sources"])


@pytest.mark.parametrize("audience,terms,expected", [
    ("dentist owners", ["dentist owner"], "biography interview"),
    ("birdwatching enthusiasts", ["birdwatching enthusiasts"], "personal profile"),
    ("dentists", ["dentist"], "biography professional"),
    ("video creators", ["video creator"], "creator biography"),
])
def test_planner_uses_audience_type_not_assessment_query(audience, terms, expected):
    searches = make_queries(QueryIntent(audience=audience, search_terms=terms,
        location={"city": "Oslo"}))
    assert len(searches) == 2
    assert expected in searches[0][1]
    assert "Oslo" in searches[0][1]


def test_directory_person_remains_pending_and_team_is_not_fan():
    founder = QueryIntent(audience="startup founders", search_terms=["startup founder"])
    directory = SourceHit(url="https://list.example/top-20/startups",
        title="Top 20 startups", snippet="Nadia Salim founded Beacon Labs, a startup.", provider="fixture")
    candidates, docs = collect_evidence_candidates([directory], founder)
    assert docs[0].source_type == "directory"
    assert [(c.name, c.state, c.profiles) for c in candidates] == [("Nadia Salim", "POTENTIAL", [])]
    fan = QueryIntent(audience="basketball fans", search_terms=["basketball fans"])
    team = SourceHit(url="https://teams.example/about", title="Beacon Basketball Club",
        snippet="Beacon Basketball Club is a team of basketball fans in Oslo.", provider="fixture")
    team_candidates, _ = collect_evidence_candidates([team], fan)
    assert not any(c.state == "QUALIFIED" for c in team_candidates)


def test_company_name_containing_startup_does_not_prove_startup_founder():
    intent = QueryIntent(audience="startup founders", search_terms=["startup founder"])
    hit = SourceHit(url="https://www.linkedin.com/in/john-example",
        title="John Example - Founder of StartupList | Events company",
        snippet="John Example founded StartupList, an events business.", provider="fixture")
    candidates, _ = collect_evidence_candidates([hit], intent)
    assert not any(c.state == "QUALIFIED" for c in candidates)


@pytest.mark.asyncio
async def test_biography_cross_link_is_attributed_and_wrong_company_profile_is_omitted():
    intent = {"audience": "startup founders", "interest": None,
        "location": {"city": "Oslo", "state": None, "country": "Norway"},
        "target_type": "individual", "search_terms": ["startup founder"],
        "strict_location": False, "required_relationships": ["founded"],
        "mandatory_terms": [], "optional_preferences": [], "preferred_platforms": [],
        "exclusions": [], "search_expansions": [], "research_question": None}
    queries = []
    llm_calls = 0
    def respond(request):
        nonlocal llm_calls
        if request.url.host == "api.openai.com":
            llm_calls += 1
            if llm_calls == 1:
                content = intent
            elif llm_calls == 2:
                content = {"people": [{"name": "Nadia Salim", "role": "founder", "organization": "Beacon Labs",
                    "interest": None, "location": "Oslo", "source_ids": ["S1"]}]}
            else:
                content = {"people": [{"name": "Nadia Salim", "relevant": True, "location": None,
                    "location_status": "unknown", "evidence_source_ids": ["S1"],
                    "accounts": [{"url": "https://x.com/nadiasalim", "source_id": "S1"}]}]}
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                "message": {"content": json.dumps(content)}}]})
        q = json.loads(request.content)["q"]
        queries.append(q)
        if '"Nadia Salim"' in q:
            organic = [{"title": "Nadia Salim - founder of Other Labs | LinkedIn",
                "link": "https://www.linkedin.com/in/nadia-other",
                "snippet": "Nadia Salim founded Other Labs, a startup."}]
        elif "site:" not in q:
            organic = [{"title": "Nadia Salim - founder of Beacon Labs",
                "link": "https://beacon.example/bio/nadia",
                "snippet": "Nadia Salim founded Beacon Labs, a startup based in Oslo. "
                           "Nadia Salim: https://x.com/nadiasalim"}]
        else:
            organic = []
        return httpx.Response(200, json={"organic": organic})
    settings = Settings(openai_api_key="fixture", serper_api_key="fixture",
        max_search_calls=5, max_site_fetches=0)
    audit = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_discovery(DiscoveryRequest(query="Startup founders in Oslo Norway"), settings, client, audit)
    assert result.total_prospects == 1
    assert result.prospects[0].name == "Nadia Salim"
    assert [link.link for link in result.prospects[0].social_link] == ["https://x.com/nadiasalim"]
    assert "nadia-other" not in str(result.model_dump())
    assert audit["metrics"]["search_calls"] <= 5
    candidate = next(c for c in audit["candidates"] if c["name"] == "Nadia Salim")
    assert any(s["url"] == "https://beacon.example/bio/nadia" and "https://x.com/nadiasalim" in s["profiles"]
               for s in audit["sources"])
