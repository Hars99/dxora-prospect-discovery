from app.schemas import QueryIntent, SourceHit
from app.services.evidence_service import (attach_business_location_hits, business_location_assertion, collect_evidence_candidates,
                                           qualification_outcomes, qualifies)
from app.services.relevance_service import supports_candidate, targeted_profile_decision
from app.services.relevance_service import identity_text, person_name
from app.services.profile_extractor import extract_first_party_links
from app.services.deduplication_service import consolidate
from app.schemas import Assertion, Candidate, ProfileEvidence, Platform
from app.services.llm_service import understand
from app.services.relevance_service import has_audience_evidence, location_quality
from app.services.usage import Usage
from app.config import Settings
import httpx
import json
import pytest
from pathlib import Path


def _owner_intent():
    return QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
        location={"city": "Dubai", "country": "UAE"})


def test_restaurant_software_founder_is_not_restaurant_owner():
    hit = SourceHit(url="https://example.com/about", title="About TableFlow",
        snippet="Founded by Sam Lee, TableFlow is a Dubai-based restaurant reservation and management software platform.",
        provider="fixture")
    candidates, _ = collect_evidence_candidates([hit], _owner_intent())
    assert not any(candidate.state == "QUALIFIED" for candidate in candidates)
    assert not any(claim.relationship == "business_operates_in" for candidate in candidates for claim in candidate.assertions)


def test_truncated_restaurant_result_cannot_create_an_unnamed_owner_business():
    hit = SourceHit(url="https://example.com/post", title="Founded by Sam Lee Dubai-based restaurant ...",
        snippet="Founded by Sam Lee Dubai-based restaurant ...", provider="fixture")
    candidates, _ = collect_evidence_candidates([hit], _owner_intent())
    assert not any(candidate.state == "QUALIFIED" for candidate in candidates)
    assert not any(claim.relationship == "business_operates_in" for candidate in candidates for claim in candidate.assertions)


def test_business_page_and_matching_profile_support_named_restaurant_founder():
    intent = _owner_intent()
    business = SourceHit(url="https://example.com/about", title="Iran Zamin Restaurants | About",
        snippet=("Founded by Masoud Shahidzadeh, Iran Zamin was created to offer Persian dining. "
                 "Iran Zamin operates four restaurants in Dubai."), provider="fixture")
    candidates, _ = collect_evidence_candidates([business], intent)
    candidate = next(candidate for candidate in candidates if candidate.name == "Masoud Shahidzadeh")
    assert candidate.state == "QUALIFIED"
    assert candidate.company == "Iran Zamin"
    assert any(claim.relationship == "business_operates_in" for claim in candidate.assertions)
    verification = SourceHit(url="https://example.com/about", title="Iran Zamin Restaurants | About",
        snippet="Founded by Masoud Shahidzadeh, Iran Zamin operates restaurants in Dubai.", provider="fixture")
    assert supports_candidate(verification, candidate, intent)
    profile = SourceHit(url="https://www.linkedin.com/in/masoud-shahidzadeh-116444163",
        title="Masoud Shahidzadeh - Founder at Iran Zamin | LinkedIn",
        snippet="Masoud Shahidzadeh is founder of Iran Zamin restaurants in Dubai.", provider="fixture")
    evidence, reason = targeted_profile_decision(profile, candidate, intent)
    assert reason == "accepted"
    assert evidence and evidence.url == profile.url


def test_interest_post_mentioning_a_city_does_not_establish_person_location():
    intent = QueryIntent(audience="football lovers", interest="football", search_terms=["football"],
        location={"city": "Washington DC", "country": "USA"})
    profile = SourceHit(url="https://x.com/laura-example", title="Laura Example (@lauraexample) / X",
        snippet="Bringing our football team back to Washington, DC, says this fan who grew up in NOVA.",
        provider="fixture")
    candidates, _ = collect_evidence_candidates([profile], intent)
    candidate = next(candidate for candidate in candidates if candidate.name == "Laura Example")
    assert candidate.state == "POTENTIAL"
    assert candidate.location is None
    assert not any(claim.relationship == "person_based_in" for claim in candidate.assertions)


def test_unicode_controls_and_multilingual_names_in_titles():
    assert person_name("\u200fMasoud Shahidzadeh\u200f - \u200fRestaurant Owner at Iran Zamin Restaurant\u200f") == "Masoud Shahidzadeh"
    assert person_name("\u202aJosé Álvarez\u202c – Founder") == "José Álvarez"
    assert person_name("\u2066Мария Иванова\u2069 — Founder") == "Мария Иванова"
    assert identity_text("Zoë\u200e Dvořák") == "Zoë Dvořák"
    assert person_name("Alibaba Group - Restaurant Owner") is None


def test_saved_serper_hit_requires_name_role_and_company():
    candidate = Candidate(name="Masoud Shahidzadeh", kind="individual", anchor_url="https://www.iranzaminonline.com/about",
        company="Iran Zamin", audience_evidence="Founded by Masoud Shahidzadeh, Iran Zamin was created.",
        source_name="fixture", source_type="company_website", state="QUALIFIED")
    title = "\u200fMasoud Shahidzadeh\u200f - \u200fRestaurant Owner at Iran Zamin Restaurant\u200f"
    good = SourceHit(url="https://ae.linkedin.com/in/masoud-shahidzadeh-116444163", title=title,
        snippet="Masoud Shahidzadeh. Restaurant Owner at Iran Zamin Restaurant.", provider="fixture")
    evidence, reason = targeted_profile_decision(good, candidate, _owner_intent())
    assert reason == "accepted"
    assert evidence.url == "https://www.linkedin.com/in/masoud-shahidzadeh-116444163"
    for bad_title, bad_snippet in [
        ("\u200fOther Person\u200f - Restaurant Owner at Iran Zamin", "Other Person owns Iran Zamin Restaurant"),
        ("\u200fMasoud Shahidzadeh\u200f - Restaurant Owner at Other Restaurant", "Masoud Shahidzadeh owns Other Restaurant in Dubai"),
    ]:
        _, reason = targeted_profile_decision(SourceHit(url="https://ae.linkedin.com/in/other-person",
            title=bad_title, snippet=bad_snippet, provider="fixture"), candidate, _owner_intent())
        assert reason != "accepted"


def test_handle_only_profile_is_not_accepted_as_a_display_name_match():
    candidate = Candidate(name="Masoud Shahidzadeh", kind="individual", anchor_url="https://example.org/about",
        company="Iran Zamin", audience_evidence="Founded by Masoud Shahidzadeh.", source_name="fixture",
        source_type="company_website", state="QUALIFIED")
    hit = SourceHit(url="https://www.instagram.com/masoud.shahidzadeh/", title="masoud.shahidzadeh",
        snippet="Founder of Iran Zamin Restaurants Dubai, UAE.", provider="fixture")
    evidence, reason = targeted_profile_decision(hit, candidate, _owner_intent())
    assert evidence is None and reason == "profile_display_name_missing"


def test_compact_surname_linkedin_display_name_needs_independent_company_anchor():
    """Regional LinkedIn profiles may display a compound surname without a space."""
    candidate = Candidate(name="Amal Al Marri", kind="individual", anchor_url="https://source.example/profile/amal",
        company="SALT", audience_evidence="Amal Al Marri co-founded SALT.", source_name="fixture",
        source_type="article", state="POTENTIAL", assertions=[
            Assertion(subject="amal", relationship="founded", object="SALT",
                evidence_span="Amal Al Marri co-founded SALT.", source_url="https://source.example/profile/amal",
                confidence="independent")])
    hit = SourceHit(url="https://ae.linkedin.com/in/amal-almarri-946041110",
        title="Amal Almarri - Co-Founder at SALT | LinkedIn",
        snippet="Amal Almarri is co-founder at SALT.", provider="fixture")
    evidence, reason = targeted_profile_decision(hit, candidate, _owner_intent())
    assert reason == "accepted"
    assert evidence and evidence.url == "https://www.linkedin.com/in/amal-almarri-946041110"

    unrelated = SourceHit(url="https://ae.linkedin.com/in/amal-almarri-other",
        title="Amal Almarri - Co-Founder at Other Hospitality | LinkedIn",
        snippet="Amal Almarri is co-founder at Other Hospitality.", provider="fixture")
    assert targeted_profile_decision(unrelated, candidate, _owner_intent())[1] == "company_mismatch"

    unsupported = candidate.model_copy(update={"assertions": []})
    assert targeted_profile_decision(hit, unsupported, _owner_intent())[1] == "profile_compact_name_unverified"


def test_compact_surname_venue_suffix_is_not_a_username_match():
    candidate = Candidate(name="Deem Al Bassam", kind="individual", anchor_url="https://source.example/profile/deem",
        company="SALT Restaurant", audience_evidence="Deem Al Bassam founded SALT Restaurant.", source_name="fixture",
        source_type="biography", state="POTENTIAL", assertions=[
            Assertion(subject="deem", relationship="founded", object="SALT Restaurant",
                evidence_span="Deem Al Bassam founded SALT Restaurant.", source_url="https://source.example/profile/deem",
                confidence="independent")])
    hit = SourceHit(url="https://sa.linkedin.com/in/deem-albassam-195b577",
        title="Deem Albassam - Co-Founder at SALT | LinkedIn",
        snippet="Deem Albassam is co-founder at SALT.", provider="fixture")
    evidence, reason = targeted_profile_decision(hit, candidate, _owner_intent())
    assert reason == "accepted"
    assert evidence and evidence.url == "https://www.linkedin.com/in/deem-albassam-195b577"


def test_saved_amal_evidence_keeps_an_accepted_profile_pending_without_restaurant_operation():
    """Recorded sources prove identity/founder/profile, not restaurant operation."""
    path = Path("docs/private_endpoint_diagnostic.json")
    if not path.exists():
        pytest.skip("private endpoint diagnostic is not available")
    diagnostic = json.loads(path.read_text(encoding="utf-8"))
    intent = QueryIntent.model_validate(diagnostic["intent"])
    hits = [SourceHit.model_validate(hit) for hit in diagnostic["source_hits"]
            if '"Amal Al Marri" "Salt" "Dubai"' == hit.get("search_query")]
    candidates, _ = collect_evidence_candidates(hits, intent)
    amal = next(candidate for candidate in candidates if candidate.name == "Amal Al Marri")
    profile = next(SourceHit.model_validate(hit) for hit in diagnostic["enrichment_hits"]
                   if hit["url"].endswith("amal-almarri-44944343"))
    evidence, reason = targeted_profile_decision(profile, amal, intent)
    assert reason == "accepted" and evidence
    amal.profiles.append(evidence)
    outcome = qualification_outcomes(amal, intent)
    assert outcome["person_identity"]["passed"]
    assert outcome["founder_or_ownership_evidence"]["passed"]
    assert outcome["attributable_personal_social_profile"]["passed"]
    assert not outcome["restaurant_operation_in_requested_location"]["passed"]
    assert not outcome["final_qualified"]
    assert "missing_restaurant_operation_in_requested_location" in outcome["final_rejection_reason"]


def test_founder_restaurant_outside_requested_city_remains_unqualified():
    candidate = Candidate(name="Rina Patel", kind="individual", identity="rina", anchor_url="https://example.org/rina",
        company="Cedar Restaurant", audience_evidence="Rina Patel founded Cedar Restaurant.",
        source_name="fixture", state="POTENTIAL", assertions=[
            Assertion(subject="rina", relationship="founded", object="Cedar Restaurant",
                evidence_span="Rina Patel founded Cedar Restaurant.", source_url="https://example.org/rina",
                confidence="independent"),
            Assertion(subject="cedar", relationship="business_operates_in", object="Abu Dhabi",
                evidence_span="Cedar Restaurant operates in Abu Dhabi.", source_url="https://example.org/cedar",
                confidence="independent")])
    assert not qualifies(candidate, _owner_intent())
    outcome = qualification_outcomes(candidate, _owner_intent())
    assert not outcome["restaurant_operation_in_requested_location"]["passed"]


def test_documented_restaurant_cofounder_qualifies_when_business_operates_in_requested_city():
    candidate = Candidate(name="Rina Patel", kind="individual", identity="rina", anchor_url="https://example.org/rina",
        company="Cedar Restaurant", audience_evidence="Rina Patel co-founded Cedar Restaurant.",
        source_name="fixture", state="POTENTIAL", assertions=[
            Assertion(subject="rina", relationship="founded", object="Cedar Restaurant",
                evidence_span="Rina Patel co-founded Cedar Restaurant.", source_url="https://example.org/rina",
                confidence="independent"),
            Assertion(subject="cedar", relationship="business_operates_in", object="Dubai",
                evidence_span="Cedar Restaurant operates in Dubai.", source_url="https://example.org/cedar",
                confidence="independent")])
    assert qualifies(candidate, _owner_intent())


def test_official_and_tourism_business_location_evidence_completes_saved_amal_candidate():
    """Business documents may complete a person candidate without becoming a profile."""
    path = Path("docs/private_endpoint_diagnostic.json")
    if not path.exists():
        pytest.skip("private endpoint diagnostic is not available")
    diagnostic = json.loads(path.read_text(encoding="utf-8"))
    intent = QueryIntent.model_validate(diagnostic["intent"])
    hits = [SourceHit.model_validate(hit) for hit in diagnostic["source_hits"]
            if 'Amal Al Marri' in hit.get("search_query", "")]
    amal = next(candidate for candidate in collect_evidence_candidates(hits, intent)[0]
                if candidate.name == "Amal Al Marri")
    profile = next(SourceHit.model_validate(hit) for hit in diagnostic["enrichment_hits"]
                   if hit["url"].endswith("amal-almarri-44944343"))
    evidence, reason = targeted_profile_decision(profile, amal, intent)
    assert reason == "accepted" and evidence
    amal.profiles.append(evidence)

    official = SourceHit(url="https://findsalt.com/dubai-location-salt/",
        title="SALT Dubai locations | Find Salt",
        snippet="Our locations include SALT Kite Beach and SALT Downtown in Dubai. Restaurant locations.",
        provider="fixture")
    listing = SourceHit(url="https://www.visitdubai.com/en/restaurants/salt",
        title="SALT: Food truck by the beach in Dubai | Visit Dubai",
        snippet="SALT is a Dubai-born food and drink hotspot.", provider="fixture")
    assertion = business_location_assertion(official, amal, intent)
    assert assertion and assertion.relationship == "business_operates_in"
    assert assertion.source_url == "https://findsalt.com/dubai-location-salt"
    assert business_location_assertion(listing, amal, intent)
    amal.assertions.append(assertion)
    assert qualifies(amal, intent)
    outcome = qualification_outcomes(amal, intent)
    assert all(outcome[gate]["passed"] for gate in (
        "person_identity", "founder_or_ownership_evidence",
        "restaurant_operation_in_requested_location", "attributable_personal_social_profile"))
    assert outcome["final_qualified"]


@pytest.mark.parametrize("title,snippet", [
    ("SALT restaurant locations in Abu Dhabi", "SALT restaurant operates in Abu Dhabi."),
    ("SALT restaurant locations in Dubai", "SALT restaurant permanently closed in Dubai."),
    ("SALT Salon locations in Dubai", "SALT Salon operates in Dubai."),
])
def test_business_location_rejects_wrong_city_closed_and_same_name_other_industry(title, snippet):
    candidate = Candidate(name="Rina Patel", kind="individual", identity="rina", anchor_url="https://example.org/rina",
        company="SALT", audience_evidence="Rina Patel founded SALT.", source_name="fixture", state="POTENTIAL")
    hit = SourceHit(url="https://example.org/locations", title=title, snippet=snippet, provider="fixture")
    assert business_location_assertion(hit, candidate, _owner_intent()) is None


def test_business_location_cannot_qualify_unsupported_founder_relationship():
    candidate = Candidate(name="Rina Patel", kind="individual", identity="rina", anchor_url="https://example.org/rina",
        company="SALT", audience_evidence="Rina Patel is in hospitality.", source_name="fixture", state="POTENTIAL")
    hit = SourceHit(url="https://findsalt.example/dubai", title="SALT Dubai locations",
        snippet="Restaurant locations in Dubai include SALT Kite Beach.", provider="fixture")
    assertion = business_location_assertion(hit, candidate, _owner_intent())
    assert assertion
    candidate.assertions.append(assertion)
    assert not qualifies(candidate, _owner_intent())


def test_saved_business_location_provider_hits_complete_amal_production_evidence_handoff():
    """Saved provider hits must attach through the same helper used by search_service."""
    path = Path("docs/private_endpoint_diagnostic.json")
    if not path.exists():
        pytest.skip("private endpoint diagnostic is not available")
    diagnostic = json.loads(path.read_text(encoding="utf-8"))
    intent = QueryIntent.model_validate(diagnostic["intent"])
    person_hits = [SourceHit.model_validate(hit) for hit in diagnostic["source_hits"]
                   if 'Amal Al Marri' in hit.get("search_query", "")]
    amal = next(candidate for candidate in collect_evidence_candidates(person_hits, intent)[0]
                if candidate.name == "Amal Al Marri")
    profile = next(SourceHit.model_validate(hit) for hit in diagnostic["enrichment_hits"]
                   if hit["url"].endswith("amal-almarri-44944343"))
    evidence, reason = targeted_profile_decision(profile, amal, intent)
    assert reason == "accepted" and evidence
    amal.profiles.append(evidence)
    accepted = attach_business_location_hits(
        amal, [SourceHit.model_validate(hit) for hit in diagnostic["business_location_hits"]], intent)
    assert "https://www.nadalshebamall.ae/directory/salt" in accepted
    assert "https://www.visitdubai.com/en/restaurants/salt" in accepted
    assert qualifies(amal, intent)
    outcome = qualification_outcomes(amal, intent)
    assert outcome["person_identity"]["passed"]
    assert outcome["founder_or_ownership_evidence"]["passed"]
    assert outcome["restaurant_operation_in_requested_location"]["passed"]
    assert outcome["attributable_personal_social_profile"]["passed"]
    assert outcome["final_qualified"]


def test_person_biography_cross_links_and_business_page_separation():
    candidate = Candidate(name="Sam Lee", kind="individual", anchor_url="https://example.org/people/sam",
        audience_evidence="Sam Lee founded a restaurant", source_name="fixture", state="QUALIFIED")
    html = '''<html><head><link rel="me" href="https://x.com/samlee"></head><body><main>
      <h1>Sam Lee</h1><a href="https://www.linkedin.com/in/sam-lee">LinkedIn</a>
      <script type="application/ld+json">{"@type":"Person","name":"Sam Lee","sameAs":["https://www.instagram.com/sam.lee"]}</script>
      <a href="mailto:sam@example.org">Email</a><a href="tel:+12025550100">Phone</a>
      <a href="https://wa.me/12025550100">WhatsApp</a></main></body></html>'''
    evidence = extract_first_party_links(html, candidate.anchor_url, candidate)
    assert {p.platform for p in evidence.profiles} == {Platform.linkedin, Platform.x, Platform.instagram}
    assert {c.platform for c in evidence.contacts} == {Platform.email, Platform.phone, Platform.whatsapp}
    business = extract_first_party_links(html.replace("<h1>Sam Lee</h1>", "<h1>Example Restaurant</h1>"),
        "https://example.org/about", candidate)
    assert not business.profiles and not business.contacts
    candidate.profiles = [evidence.profiles[0]]
    prospects, _ = consolidate([candidate], 6)
    assert len(prospects) == 1 and len(prospects[0].social_link) == 1


@pytest.mark.asyncio
async def test_incomplete_llm_output_recovers_then_uses_structured_result():
    attempts = 0
    def respond(request):
        nonlocal attempts
        attempts += 1
        content = '{"audience":"digital marketing agency owners"' if attempts == 1 else json.dumps({
            "audience": "digital marketing agency owners", "interest": None,
            "location": {"city": "New York", "state": None, "country": "USA"},
            "target_type": "individual", "search_terms": ["digital marketing agency owner"], "strict_location": False})
        return httpx.Response(200, json={"choices": [{"finish_reason": "length" if attempts == 1 else "stop",
            "message": {"content": content}}]})
    settings = Settings(llm_provider="openai", openai_api_key="fixture")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        intent = await understand("Digital marketing agency owners in New York USA", settings, client, Usage(8))
    assert attempts == 2 and intent.location.city == "New York" and intent.required_relationships == ["owns"]


@pytest.mark.asyncio
async def test_llm_provider_failure_uses_deterministic_query_fallback():
    settings = Settings(llm_provider="openai", openai_api_key="fixture")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(503))) as client:
        intent = await understand("Digital marketing agency owners in New York USA", settings, client, Usage(8))
    assert intent.audience == "Digital marketing agency owners"
    assert intent.location.city == "New York" and intent.location.country == "USA"
    assert intent.required_relationships == ["owns"]


@pytest.mark.asyncio
async def test_non_transient_llm_http_failure_does_not_repeat_request():
    attempts = 0
    def respond(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(401)
    settings = Settings(llm_provider="openai", openai_api_key="fixture")
    usage = Usage(8)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        intent = await understand("Restaurant owners in Dubai UAE", settings, client, usage)
    assert attempts == 1 and intent.location.city == "Dubai"
    assert usage.errors == ["llm:http_401"]


@pytest.mark.asyncio
async def test_groq_uses_one_user_message_and_strict_json_schema():
    captured = {}
    def respond(request):
        captured.update(json.loads(request.content))
        content = json.dumps({"audience": "restaurant owners", "interest": None,
            "location": {"city": "Dubai", "state": None, "country": "UAE"},
            "target_type": "individual", "search_terms": ["restaurant owner"], "strict_location": False,
            "required_relationships": ["owns"], "mandatory_terms": [], "optional_preferences": [],
            "preferred_platforms": [], "exclusions": [], "search_expansions": [],
            "research_question": "Identify restaurant owners in Dubai UAE with ownership evidence and sources."})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
    settings = Settings(llm_provider="groq", groq_api_key="fixture", groq_model="openai/gpt-oss-20b")
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        intent = await understand("Restaurant owners in Dubai UAE", settings, client, Usage(8))
    assert intent.research_question
    assert [message["role"] for message in captured["messages"]] == ["user"]
    assert captured["response_format"]["type"] == "json_schema"
    assert captured["response_format"]["json_schema"]["strict"] is True
    assert captured["max_completion_tokens"] == 1600


def test_founder_and_location_require_person_specific_evidence():
    intent = QueryIntent(audience="startup founders", search_terms=["startup founder"], location={"city": "London", "country": "UK"})
    assert not has_audience_evidence("Jordan Example is CEO of a startup in London", intent, "individual", "Jordan Example")
    assert has_audience_evidence("Jordan Example is a startup founder and CEO based in London", intent, "individual", "Jordan Example")
    assert location_quality("Jordan Example spoke at a London conference", intent) == (None, "C")
    assert location_quality("Jordan Example is based in New York", intent) == (None, "X")
