from app.schemas import SourceHit, QueryIntent, Location
from app.schemas import Candidate, Platform
from app.services.relevance_service import build_candidates, collect_candidates, has_audience_evidence, location_quality, supports_candidate, targeted_profile_evidence
from app.services.query_service import make_queries, should_search_youtube
from app.utils.urls import platform_for_url


def hit(url, title, snippet):
    return SourceHit(url=url, title=title, snippet=snippet, provider="fixture")


def test_location_buckets_a_b_c(london_intent):
    assert location_quality("Founder and CEO in London, UK", london_intent) == ("London", "A")
    assert location_quality("UK-based startup founder", london_intent) == ("UK", "B")
    assert location_quality("Founder at ExampleStartup", london_intent) == (None, "C")


def test_candidate_with_unknown_location_is_not_falsely_london(london_intent):
    records = build_candidates([hit("https://www.linkedin.com/in/jane-doe",
        "Jane Doe - LinkedIn", "Startup founder and CEO of RocketExample")], london_intent)
    assert len(records) == 1
    assert records[0].location is None
    assert records[0].location_bucket == "C"


def test_wrong_audience_rejected(london_intent):
    records = build_candidates([hit("https://www.linkedin.com/in/jane-doe",
        "Jane Doe - LinkedIn", "Works as a yoga instructor")], london_intent)
    assert records == []


def test_location_strict_filter(london_intent):
    london_intent.strict_location = True
    records = build_candidates([hit("https://www.linkedin.com/in/jane-doe",
        "Jane Doe - LinkedIn", "Startup founder with clients worldwide")], london_intent)
    assert records == []


def test_owner_requires_owner_evidence():
    intent = QueryIntent(audience="digital marketing agency owners", interest="digital marketing",
        location=Location(city="New York", country="USA"), target_type="individual",
        search_terms=["digital marketing agency owner"])
    hits = [
        hit("https://www.linkedin.com/in/alex-staff", "Alex Staff - LinkedIn",
            "Digital marketing specialist in New York at a marketing agency"),
        hit("https://www.linkedin.com/in/alex-owner", "Alex Owner - LinkedIn",
            "Founder and owner of a digital marketing agency in New York"),
    ]
    results = build_candidates(hits, intent)
    assert len(results) == 1 and results[0].name == "Alex Owner"


def test_business_fallback_not_person():
    intent = QueryIntent(audience="restaurant owners", interest="restaurants",
        location=Location(city="Dubai", country="UAE"), target_type="individual",
        search_terms=["restaurant owners"])
    results = build_candidates([hit("https://www.facebook.com/saffroncafedubai",
        "Saffron Cafe Dubai - Facebook", "Restaurant and cafe based in Dubai UAE")], intent)
    assert len(results) == 1
    assert results[0].kind == "business"
    assert results[0].name == "Saffron Cafe Dubai"


def test_business_fallback_rejects_generic_pages_and_unrelated_domains():
    intent = QueryIntent(audience="restaurant owners", interest="restaurants",
        location=Location(city="Dubai", country="UAE"), target_type="individual",
        search_terms=["restaurant owners"])
    hits = [
        hit("https://jobs.example.org/jobs/restaurant-owner-dubai",
            "Restaurant Owner Jobs in Dubai", "Restaurant owner vacancies in Dubai"),
        hit("https://news.example.org/article/restaurant-owner",
            "From Graduate to Restaurant Owner", "An article about a Dubai restaurant owner"),
        hit("https://unrelated.example.org/random",
            "Saffron Restaurant Dubai", "Restaurant in Dubai"),
        hit("https://www.linkedin.com/in/tsampa-dubai-51899424a",
            "Restaurant Owner at Tsampa Dubai", "Restaurant in Dubai"),
    ]
    assert collect_candidates(hits, intent) == []
    assert platform_for_url(hits[-1].url, "business") is None


def test_sports_venue_is_not_individual_fan():
    intent = QueryIntent(audience="cricket lovers", interest="cricket",
        location=Location(city="Ahmedabad", country="India"),
        search_terms=["cricket lovers"])
    assert collect_candidates([hit("https://www.instagram.com/stallions_sports_boxcricket",
        "Stallions Box Cricket - Instagram", "Ahmedabad cricket fans and sports venue")], intent) == []


def test_football_requires_interest_context():
    intent = QueryIntent(audience="football lovers", interest="football",
        location=Location(city="Washington DC", country="USA"),
        search_terms=["football fans", "football enthusiasts"])
    assert has_audience_evidence("Jane Doe is a football fan based in Washington DC", intent, name="Jane Doe")
    assert not has_audience_evidence("football statistics and 2024 scoreboards", intent)
    assert build_candidates([hit("https://www.instagram.com/dcfootballcommunity",
        "DC Football Community - Instagram", "Football fans community in Washington DC")], intent) == []

def test_explicit_wrong_base_location_rejected(london_intent):
    records = build_candidates([hit("https://www.linkedin.com/in/jane-doe",
        "Jane Doe - LinkedIn", "Startup founder based in Los Angeles")], london_intent)
    assert records == []

def test_generic_directory_url_not_returned_as_business():
    intent = QueryIntent(audience="restaurant owners", interest="restaurants",
        location=Location(city="Dubai", country="UAE"), target_type="individual",
        search_terms=["restaurant owners"])
    hits = [hit("https://www.tripadvisor.com/Restaurants-g295424-Dubai.html",
        "Saffron Restaurant Dubai - TripAdvisor", "Restaurant and cafe in Dubai UAE")]
    assert build_candidates(hits, intent) == []


def test_real_london_bad_results_are_not_individual_founders(london_intent):
    hits = [
        hit("https://www.instagram.com/virginstartup", "Virgin StartUp - Instagram", "Supporting startup founders in London"),
        hit("https://x.com/ldnfounderhouse", "london founder house (@ldnfounderhouse)", "A community for founders in London"),
        hit("https://foundersnetwork.com/mentoring-programs/london-startup-community", "London Startup Community and Founder Mentorship", "Meet startup founders in London"),
        hit("https://topstartups.io/", "Top 43 London Startups", "A list of the best London startups and founders"),
    ]
    assert build_candidates(hits, london_intent) == []


def test_named_founder_with_identity_and_role_evidence_is_accepted(london_intent):
    records = build_candidates([hit("https://www.linkedin.com/in/jane-doe",
        "Jane Doe - LinkedIn", "Jane Doe is founder and CEO of Rocket Labs, based in London UK")], london_intent)
    assert len(records) == 1
    assert records[0].name == "Jane Doe"
    assert records[0].location == "London"
    assert records[0].location_bucket == "A"


def test_linkedin_founder_with_london_area_qualifies(london_intent):
    records = build_candidates([hit("https://uk.linkedin.com/in/hector-campbell",
        "Hector Campbell - Software | Startup Founder | Designer & Builder",
        "Hector Campbell. Software | Startup Founder | Designer & Builder. London Area, United Kingdom.")], london_intent)
    assert len(records) == 1
    assert records[0].name == "Hector Campbell"
    assert records[0].location == "London"


def test_founder_event_mention_does_not_qualify_x_account(london_intent):
    records = build_candidates([hit("https://x.com/kerryjj", "Kerry Jones (@kerryjj) / X",
        "London. Come and meet other founders building their businesses using AI.")], london_intent)
    assert records == []


def test_regional_linkedin_profile_is_a_qualified_founder(london_intent):
    records = build_candidates([hit("https://uk.linkedin.com/in/hector-campbell",
        "Hector Campbell - Software | Startup Founder | Designer & Builder",
        "Hector Campbell. Software | Startup Founder | London Area, United Kingdom.")], london_intent)
    assert len(records) == 1
    assert records[0].name == "Hector Campbell"


def test_x_founder_has_to_be_a_direct_role_assertion(london_intent):
    records = build_candidates([hit("https://x.com/kerryjj", "Kerry Jones (@kerryjj) / X",
        "London. Come and meet other founders building their businesses using AI.")], london_intent)
    assert records == []
    assert build_candidates([hit("https://x.com/janedoe", "Jane Doe, founder of Rocket Labs (@janedoe) / X",
        "Jane Doe is a startup founder based in London.")], london_intent)


def test_acronym_organisation_is_not_a_person(london_intent):
    assert build_candidates([hit("https://x.com/TheGENUK", "GEN UK (@TheGENUK) / X",
        "London startup founder community and events.")], london_intent) == []


def test_city_mentioned_without_person_association_stays_unknown(london_intent):
    records = build_candidates([hit("https://www.linkedin.com/in/jane-doe",
        "Jane Doe - LinkedIn", "Jane Doe is founder of Rocket Labs. London startup event speaker.")], london_intent)
    assert len(records) == 1
    assert records[0].location is None
    assert records[0].location_bucket == "C"


def test_targeted_profile_requires_name_and_role_evidence(london_intent):
    candidate = Candidate(name="Jane Doe", kind="individual", anchor_url="https://www.linkedin.com/in/jane-doe",
        location="London", location_bucket="A", audience_evidence="Jane Doe founder of Rocket Labs",
        company="Rocket Labs", profiles=[], source_name="fixture")
    accepted = targeted_profile_evidence(hit("https://x.com/janedoe", "Jane Doe (@janedoe)",
        "Jane Doe, founder and CEO of Rocket Labs in London"), candidate, london_intent)
    rejected = targeted_profile_evidence(hit("https://x.com/anotherjanedoe", "Jane Doe (@anotherjanedoe)",
        "London photographer and community volunteer"), candidate, london_intent)
    assert accepted and accepted.platform == Platform.x
    assert rejected is None


def test_same_name_role_without_confirmed_company_does_not_attach(london_intent):
    candidate = Candidate(name="Jane Doe", kind="individual", anchor_url="https://www.linkedin.com/in/jane-doe",
        audience_evidence="Jane Doe founder", profiles=[], source_name="fixture")
    other = hit("https://x.com/janedoe", "Jane Doe, founder", "Jane Doe founded Another Labs")
    assert targeted_profile_evidence(other, candidate, london_intent) is None


def test_wrong_company_does_not_attach_even_with_name_and_role(london_intent):
    candidate = Candidate(name="Jane Doe", kind="individual", anchor_url="https://www.linkedin.com/in/jane-doe",
        audience_evidence="Founder of Rocket Labs", company="Rocket Labs", profiles=[], source_name="fixture")
    other = hit("https://x.com/jane_other", "Jane Doe, founder", "Jane Doe founded Another Labs")
    assert targeted_profile_evidence(other, candidate, london_intent) is None


def test_location_from_profile_assertion_not_country_subdomain(london_intent):
    assert location_quality("Founder. London startup conference attendee", london_intent) == (None, "C")
    assert location_quality("Founder. Location: London", london_intent) == ("London", "A")
    assert location_quality("Founder based in Paris. London customers", london_intent) == (None, "X")


def test_founder_discovery_prefers_named_professional_sources(london_intent):
    queries = make_queries(london_intent)
    platforms = [platform for platform, _ in queries]
    assert platforms == ["Biography", "LinkedIn"]
    assert "biography" in queries[0][1]
    assert all('"London"' in query and '"London UK"' not in query for _, query in queries)
    assert not should_search_youtube(london_intent)


def test_named_profile_with_incomplete_snippet_is_potential_not_rejected(london_intent):
    potential = collect_candidates([hit("https://www.linkedin.com/in/jane-doe",
        "Jane Doe - LinkedIn", "London technology professional")], london_intent)
    assert len(potential) == 1
    assert potential[0].state == "POTENTIAL"
    assert potential[0].location is None
    evidence = hit("https://example.org/bio/jane-doe", "Jane Doe, CEO and Founder of Rocket Labs",
        "Jane Doe, CEO and founder of Rocket Labs, is based in London.")
    assert supports_candidate(evidence, potential[0], london_intent)


def test_secret_startup_claim_is_potential_pending_verification(london_intent):
    potential = collect_candidates([hit("https://www.linkedin.com/in/alex-jones",
        "Alex Jones - Startup Founder", "Startup Founder -- Secret Start Up!!! Greater London, England")], london_intent)
    assert len(potential) == 1
    assert potential[0].state == "POTENTIAL"


def test_abbreviated_identity_requires_more_evidence(london_intent):
    candidates = collect_candidates([hit("https://www.linkedin.com/in/jane-example",
        "Jane E. - Startup Founder | LinkedIn", "Jane E. Startup founder in London")], london_intent)
    assert len(candidates) == 1
    assert candidates[0].state == "POTENTIAL"
