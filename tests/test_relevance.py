from app.schemas import SourceHit, QueryIntent, Location
from app.services.relevance_service import build_candidates, has_audience_evidence, location_quality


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


def test_football_requires_interest_context():
    intent = QueryIntent(audience="football lovers", interest="football",
        location=Location(city="Washington DC", country="USA"),
        search_terms=["football fans", "football enthusiasts"])
    assert has_audience_evidence("DC football fans community", intent)
    assert not has_audience_evidence("football statistics and 2024 scoreboards", intent)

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
