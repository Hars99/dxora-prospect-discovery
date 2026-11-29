import json
from pathlib import Path

import pytest
import httpx

from app.platforms.serpapi_ai import build_research_question, extract_ai_candidates, reference_hits, safe_http_failure, safe_text_blocks, select_research_question
from app.config import Settings
from app.schemas import DiscoveryRequest, QueryIntent
from app.services.prospect_service import run_discovery
from app.services.llm_service import parse_intent_content
from app.services.usage import Usage
from app.services.search_service import _ai_lead_context, _ai_lead_verification_queries, _broader_ai_lead_query
from app.platforms.serpapi_ai import AICandidate


def test_saved_dubai_ai_response_extracts_numbered_people_and_public_reference():
    path = Path("docs/private_serpapi_ai_mode_prompt_experiment.json")
    if not path.exists():
        pytest.skip("private Dubai AI Mode diagnostic is not available")
    payload = json.loads(path.read_text(encoding="utf-8"))["ai_mode"]["full_ai_response"]
    candidates = extract_ai_candidates(payload)
    assert [candidate.name for candidate in candidates[:2]] == ["Mohamad Orfali", "Wassim Orfali"]
    hits = reference_hits(payload, "restaurant owners in Dubai")
    assert hits and all("google.com/searchviewer" not in hit.url for hit in hits)


def test_washington_shaped_ai_response_keeps_people_and_excludes_google_intermediary():
    payload = {
        "text_blocks": [
            {"type": "heading", "snippet": "1. Jordan Example"},
            {"type": "list", "list": [{"snippet": "Personal football fan community organizer in Washington DC."}]},
        ],
        "references": [
            {"title": "Interview", "link": "https://example.org/interview", "snippet": "Jordan Example is a football fan."},
            {"title": "Google", "link": "https://www.google.com/searchviewer/1", "snippet": "Ignore."},
        ],
    }
    assert [candidate.name for candidate in extract_ai_candidates(payload)] == ["Jordan Example"]
    assert [hit.url for hit in reference_hits(payload, "football fans")] == ["https://example.org/interview"]


def test_ai_budget_is_strictly_one_call():
    usage = Usage(8)
    assert usage.reserve_serpapi() is True
    assert usage.reserve_serpapi() is False


def test_ai_provider_failure_reports_only_safe_http_status_category():
    assert safe_http_failure(429) == "http_429"
    assert safe_http_failure(999) == "http_error"


def test_fabricated_ai_name_without_public_reference_is_not_source_evidence():
    payload = {"text_blocks": [
        {"type": "heading", "snippet": "1. Invented Person"},
        {"type": "list", "list": [{"snippet": "Claims to own a restaurant."}]},
    ], "references": []}
    assert [candidate.name for candidate in extract_ai_candidates(payload)] == ["Invented Person"]
    assert reference_hits(payload, "restaurant owners") == []


def test_owner_question_keeps_industry_relationship_and_geography():
    intent = QueryIntent(audience="independent restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Dubai", "country": "UAE"})
    question = build_research_question("Independent restaurant owners in Dubai UAE", intent)
    assert "independent restaurant owners" in question.casefold()
    assert "own or co-founded restaurants operating in Dubai" in question


def test_interest_question_requires_personal_interest_not_professional_involvement():
    intent = QueryIntent(audience="football lovers", interest="football", search_terms=["football fans"],
                         location={"city": "Washington DC", "country": "USA"})
    question = build_research_question("Football lovers in Washington DC in USA", intent)
    assert "publicly demonstrated an interest in football" in question and "exclude teams, clubs, businesses, and events" in question
    assert "Washington DC" in question


def test_missing_parsed_location_preserves_original_geographic_constraint():
    intent = QueryIntent(audience="bakery owners", search_terms=["bakery owner"])
    question = build_research_question("Bakery owners in Marseille France", intent)
    assert "Marseille France" in question and "location stated in the original request" in question


def test_multi_in_geography_keeps_city_and_country_when_fallback_parser_loses_city():
    intent = QueryIntent(audience="football lovers in Washington DC", search_terms=["football lovers"],
                         location={"country": "USA"})
    question = build_research_question("Football lovers in Washington DC in USA", intent)
    assert "Washington DC in USA" in question


def test_valid_groq_research_question_is_selected():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         required_relationships=["owns"], location={"city": "Dubai", "country": "UAE"},
                         research_question="Identify up to five named restaurant owners in Dubai UAE with ownership evidence and public source URLs.")
    selected = select_research_question("Restaurant owners in Dubai UAE", intent)
    assert selected.source == "groq" and selected.actual == intent.research_question


def test_invalid_groq_research_question_uses_constraint_preserving_fallback():
    intent = QueryIntent(audience="football lovers", search_terms=["football fans"], required_relationships=["interested_in"],
                         location={"country": "USA"}, research_question="How can I find football lovers in USA?")
    selected = select_research_question("Football lovers in Washington DC in USA", intent)
    question = selected.actual
    assert selected.source == "fallback"
    assert "Washington DC in USA" in question


def test_groq_rewrite_requesting_contact_information_falls_back_to_public_sources():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         required_relationships=["owns"], location={"city": "Dubai", "country": "UAE"},
                         research_question="Identify restaurant owners in Dubai UAE with publicly available contact info and social media profiles.")
    question = build_research_question("Restaurant owners in Dubai UAE", intent)
    assert "own or co-founded restaurants operating in Dubai" in question
    assert "public source URLs" in question


def test_groq_research_question_enters_parsed_intent_as_a_proposal_only():
    raw = json.dumps({
        "audience": "restaurant owners",
        "interest": None,
        "location": {"city": "Dubai", "state": None, "country": "UAE"},
        "target_type": "individual",
        "search_terms": ["restaurant owner"],
        "strict_location": False,
        "required_relationships": ["owns"],
        "mandatory_terms": [], "optional_preferences": [], "preferred_platforms": [],
        "exclusions": [], "search_expansions": [],
        "research_question": "Identify up to five named restaurant owners in Dubai UAE, their businesses, ownership evidence, public source URLs, and attributable social profiles.",
    })
    intent = parse_intent_content(raw, "Restaurant owners in Dubai UAE")
    assert intent.research_question
    assert select_research_question("Restaurant owners in Dubai UAE", intent).source == "groq"


def test_private_ai_text_blocks_preserve_structure_but_redact_contacts():
    blocks = safe_text_blocks({"text_blocks": [{"type": "paragraph", "snippet": "Email jane@example.com or +1 202 555 0100"}]})
    assert blocks == [{"type": "paragraph", "snippet": "Email [redacted-email] or [redacted-phone]"}]


def test_table_ai_response_extracts_named_people_as_unverified_leads():
    payload = {"text_blocks": [{"type": "table", "headers": ["Name", "Restaurant", "Relationship"], "rows": [
        ["Jordan Example", "Cedar Restaurant", "Co-founder"],
        ["Alex Sample", "Harbor Kitchen", "Owner"],
    ]}]}
    leads = extract_ai_candidates(payload)
    assert [lead.name for lead in leads] == ["Jordan Example", "Alex Sample"]
    assert "Cedar Restaurant" in leads[0].discovery_text


def test_documented_array_of_arrays_table_extracts_named_people():
    payload = {"text_blocks": [{"type": "table", "table": [
        ["Name", "Restaurant"], ["Jordan Example", "Cedar Restaurant"], ["Alex Sample", "Harbor Kitchen"],
    ]}]}
    assert [lead.name for lead in extract_ai_candidates(payload)] == ["Jordan Example", "Alex Sample"]


def test_formatted_markdown_table_extracts_named_people():
    payload = {"text_blocks": [{"type": "table", "formatted": "| Name | Restaurant |\n| --- | --- |\n| Jordan Example | Cedar Restaurant |"}]}
    assert [lead.name for lead in extract_ai_candidates(payload)] == ["Jordan Example"]


def test_empty_table_has_no_candidates():
    assert extract_ai_candidates({"text_blocks": [{"type": "table", "table": [["Name", "Restaurant"]]}]}) == []


def test_table_ai_response_never_treats_non_name_cells_as_people():
    payload = {"text_blocks": [{"type": "table", "columns": ["Restaurant", "Relationship"],
        "data": [["Cedar Restaurant", "Founder"], ["Harbor Kitchen", "Owner"]]}]}
    assert extract_ai_candidates(payload) == []


def test_saved_endpoint_nested_list_extracts_unverified_named_leads():
    """The real AI Mode record shape is a list of outer person records."""
    path = Path("docs/private_endpoint_diagnostic.json")
    if not path.exists():
        pytest.skip("private endpoint diagnostic is not available")
    payload = {"text_blocks": json.loads(path.read_text(encoding="utf-8"))["ai_mode"]["text_block_content"]}
    leads = extract_ai_candidates(payload)
    assert len(leads) == 5 and all(lead.name and lead.discovery_text for lead in leads)
    assert "Restaurant" in leads[0].discovery_text
    assert "Ownership" in leads[0].discovery_text


def test_nested_ai_list_leads_are_ready_for_production_verification_handoff():
    """The shared AICandidate type carries the raw lead into search_service."""
    payload = {"text_blocks": [{"type": "list", "list": [
        {"snippet": "Jordan Example", "list": [{"snippet": "Restaurant(s): Cedar Restaurant"},
                                                  {"snippet": "Ownership: founder"}]},
        {"snippet": "Alex Sample", "list": [{"snippet": "Restaurant(s): Harbor Kitchen"},
                                                {"snippet": "Ownership: owner"}]},
    ]}]}
    leads = extract_ai_candidates(payload)
    assert [(lead.name, "Ownership: founder" in lead.discovery_text) for lead in leads] == [
        ("Jordan Example", True), ("Alex Sample", False),
    ]
    # search_service.discover forwards this list to verify_ai_leads. The
    # mocked endpoint integration test below covers that actual handoff.


@pytest.mark.parametrize(("detail", "expected_business", "expected_location"), [
    ("Restaurant: SALT (Kite Beach and multiple Dubai locations)", "SALT", "Kite Beach and multiple Dubai locations"),
    ("Restaurant: The Good Kitchen", "The Good Kitchen", None),
    ("Restaurant: BrightLabs (Startup Studio)", "BrightLabs (Startup Studio)", None),
    ("Restaurant: ", None, None),
])
def test_ai_lead_context_separates_location_parentheses_without_damaging_names(detail, expected_business, expected_location):
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Dubai", "country": "UAE"})
    business, location, relationship = _ai_lead_context(
        AICandidate("Jordan Example", detail + " Explicit Ownership/Founding Evidence: Co-founder."), intent)
    assert (business, location) == (expected_business, expected_location)
    assert relationship == "co-founder"


def test_broader_ai_lead_query_drops_role_and_over_specific_business_context():
    assert _broader_ai_lead_query("Deem Al Bassam", "restaurant owner", "Dubai") == (
        '"Deem Al Bassam" "restaurant" "Dubai"')


def test_zero_hit_ai_lead_search_has_one_budgeted_broader_fallback_plan():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Dubai", "country": "UAE"})
    targeted, fallback, business, location, relationship = _ai_lead_verification_queries(
        AICandidate("Deem Al Bassam", "Restaurant: SALT (Kite Beach and multiple Dubai locations) Ownership: Co-founder"), intent)
    assert (targeted, fallback, business, location) == (
        '"Deem Al Bassam" "SALT" "Dubai"', '"Deem Al Bassam" "restaurant" "Dubai"',
        "SALT", "Kite Beach and multiple Dubai locations")
    assert relationship == "co-founder"


def test_wrong_parsed_audience_never_replaces_original_request():
    intent = QueryIntent(audience="hospitality leaders", search_terms=["hospitality leader"],
                         location={"city": "Dubai", "country": "UAE"},
                         research_question="Identify hospitality leaders in Dubai UAE with sources.")
    question = build_research_question("Independent restaurant owners in Dubai UAE", intent)
    assert "Independent restaurant owners in Dubai UAE" in question


def test_unknown_audience_question_preserves_complete_original_request():
    intent = QueryIntent(audience="individual", search_terms=["specialist"])
    original = "Independent circular-economy packaging specialists in Helsinki Finland"
    question = build_research_question(original, intent)
    assert original in question and "original user query" in question.casefold()


@pytest.mark.asyncio
async def test_saved_ai_leads_reach_independent_verification_before_qualification():
    """AI Mode headings are leads; a cited/verified profile must still qualify the person."""
    path = Path("docs/private_serpapi_ai_mode_prompt_experiment.json")
    if not path.exists():
        pytest.skip("private Dubai AI Mode diagnostic is not available")
    payload = json.loads(path.read_text(encoding="utf-8"))["ai_mode"]["full_ai_response"]

    def respond(request):
        if request.url.host == "api.openai.com":
            intent = {"audience": "restaurant owners", "interest": "restaurants",
                "location": {"city": "Dubai", "state": None, "country": "UAE"},
                "target_type": "individual", "search_terms": ["restaurant owner"],
                "strict_location": False, "required_relationships": ["owns"],
                "mandatory_terms": [], "optional_preferences": [], "preferred_platforms": [],
                "exclusions": [], "search_expansions": [],
                "research_question": "Identify up to five named restaurant owners in Dubai UAE with ownership evidence and public source URLs."}
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(intent)}}]})
        if request.url.host == "serpapi.com":
            assert request.url.params["q"] == "Identify up to five named restaurant owners in Dubai UAE with ownership evidence and public source URLs."
            return httpx.Response(200, json=payload)
        if request.url.host == "google.serper.dev":
            query = json.loads(request.content)["q"]
            assert '"Mohamad Orfali"' in query or '"Wassim Orfali"' in query
            return httpx.Response(200, json={"organic": [{
                "title": "Mohamad Orfali - Co-founder of Orfali Bros | LinkedIn",
                "link": "https://www.linkedin.com/in/mohamad-orfali",
                "snippet": "Mohamad Orfali co-founded Orfali Bros, a restaurant operating in Dubai UAE.",
            }]})
        raise AssertionError(f"Unexpected host {request.url.host}")

    settings = Settings(openai_api_key="fixture", serpapi_api_key="fixture", serper_api_key="fixture",
                        max_site_fetches=0, max_search_calls=4)
    audit: dict = {}
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        response = await run_discovery(DiscoveryRequest(query="Restaurant owners in Dubai UAE"), settings, client, audit)
    assert audit["ai_mode"]["leads"][0]["name"] == "Mohamad Orfali"
    assert audit["ai_mode"]["question_source"] == "groq"
    assert any(item["stage"] == "ai_lead_verification" and item["candidate"] == "Mohamad Orfali"
               for item in audit["search_attempts"])
    assert response.total_prospects == 1
    assert response.prospects[0].name == "Mohamad Orfali"
