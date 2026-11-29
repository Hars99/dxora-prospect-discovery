from app.schemas import Assertion, Candidate, QueryIntent
from app.services.controller_service import choose_next_action, evidence_strength, has_named_owner_business, investigation_priority
from app.services.profile_extractor import extract_first_party_links
from app.services.query_service import discovery_routes, make_queries
from app.config import Settings


def _candidate(**changes):
    base = dict(name="Mara Chen", kind="individual", anchor_url="https://mara.example/bio",
                audience_evidence="Mara Chen owns a design studio.", source_name="fixture",
                source_type="biography", state="POTENTIAL")
    base.update(changes)
    return Candidate(**base)


def test_v3_routes_preserve_business_and_requested_platform():
    intent = QueryIntent(audience="independent restaurant owners", search_terms=["restaurant owner"],
        location={"city": "Oslo"}, preferred_platforms=["Instagram"],
        mandatory_terms=["restaurant"], optional_preferences=["active"])
    assert discovery_routes(intent) == ["business_first", "person_first"]
    queries = make_queries(intent)
    assert queries[1][0] == "Instagram"
    assert "restaurant" in queries[0][1]


def test_v3_priority_chooses_verification_before_more_discovery():
    intent = QueryIntent(audience="architects", search_terms=["architect"])
    candidate = _candidate()
    candidate.score = investigation_priority(candidate, intent)
    step = choose_next_action([candidate], remaining_calls=3)
    assert step.action == "VERIFY_RELATIONSHIP"
    assert step.candidate_identity is None or "mara" in step.candidate_identity


def test_evidence_strength_only_promotes_observable_relationships():
    weak = _candidate(profiles=[])
    assert evidence_strength(weak) == "WEAK"
    potential = _candidate(profiles=[])
    potential.assertions = [Assertion(subject="mara", relationship="owns", object="Studio",
        evidence_span="Mara Chen owns Studio", source_url="https://mara.example/bio", confidence="self_declared")]
    assert evidence_strength(potential) == "POTENTIAL"
    strong = _candidate(state="QUALIFIED", profiles=[])
    strong.assertions = [Assertion(subject="mara", relationship="owns", object="Studio",
        evidence_span="Mara Chen owns Studio", source_url="https://mara.example/bio", confidence="independent")]
    assert evidence_strength(strong) == "STRONG"


def test_owner_priority_requires_a_named_business_not_an_industry_label():
    intent = QueryIntent(audience="restaurant owners", search_terms=["restaurant owner"],
                         location={"city": "Dubai", "country": "UAE"})
    generic = _candidate(profiles=[])
    generic.assertions = [Assertion(subject="mara", relationship="owns", object="restaurant owner",
        evidence_span="Mara founded a restaurant technology platform", source_url="https://example.test/story",
        confidence="independent")]
    named = _candidate(profiles=[])
    named.assertions = [Assertion(subject="mara", relationship="owns", object="Cedar Restaurant",
        evidence_span="Mara owns Cedar Restaurant", source_url="https://example.test/about", confidence="independent")]
    assert not has_named_owner_business(generic, intent)
    assert has_named_owner_business(named, intent)


def test_schema_same_as_and_rel_me_are_explicit_first_party_links():
    candidate = _candidate(state="QUALIFIED")
    html = '''<html><head><link rel="me" href="https://x.com/marachen">
    <script type="application/ld+json">{"@type":"Person","sameAs":["https://www.instagram.com/marachen"]}</script>
    </head><body><main><h1>Mara Chen</h1><p>Designer</p></main></body></html>'''
    evidence = extract_first_party_links(html, "https://mara.example/bio", candidate)
    assert {profile.url for profile in evidence.profiles} == {
        "https://x.com/marachen", "https://www.instagram.com/marachen"}


def test_search_terms_cannot_add_search_operators_or_site_filters():
    intent = QueryIntent(audience="founders", search_terms=['startup" site:evil.example'],
        location={"city": "New York\x00"})
    queries = make_queries(intent)
    assert "evil.example" in queries[0][1]  # treated as literal words, not a site operator
    assert '" site:evil.example"' not in queries[0][1]
    assert "\x00" not in queries[0][1]


def test_environment_search_call_setting_is_capped_at_eight(monkeypatch):
    monkeypatch.setenv("MAX_SEARCH_CALLS", "99")
    assert Settings.from_env().max_search_calls == 8


def test_default_request_budget_allows_bounded_full_verification(monkeypatch):
    monkeypatch.delenv("REQUEST_BUDGET_SECONDS", raising=False)
    assert Settings.from_env().request_budget_seconds == 60
