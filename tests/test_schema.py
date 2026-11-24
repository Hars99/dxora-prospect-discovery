import pytest
from pydantic import ValidationError
from app.schemas import DiscoveryRequest, DiscoveryResponse, Prospect, SocialLink, Platform, QueryIntent, Location
from app.services.llm_service import normalize_geography

@pytest.mark.parametrize("query", [
    "Football lovers in Washington DC in USA",
    "Digital marketing agency owners in New York USA",
    "Startup founders in London UK",
    "Cricket lovers in Ahmedabad India",
    "Restaurant owners in Dubai UAE",
])
def test_all_required_queries_are_valid_inputs(query):
    assert DiscoveryRequest(query=query).query == query

def test_missing_and_short_queries_rejected():
    for value in ["", "  ", "x", "1234567"]:
        with pytest.raises(ValidationError):
            DiscoveryRequest(query=value)

def test_dc_geographic_normalization():
    intent = QueryIntent(audience="football lovers", interest="football",
        location=Location(city="Washington DC", country="USA"),
        search_terms=["football fans"])
    parsed = normalize_geography(intent)
    assert parsed.location.state == "District of Columbia"
    assert parsed.location.country == "USA"

def test_response_count_and_exact_fields():
    p = Prospect(name="Example Business", location=None, social_link=[
        SocialLink(platform=Platform.facebook, link="https://www.facebook.com/examplebusiness")])
    response = DiscoveryResponse(query="test query", total_prospects=1, prospects=[p]).model_dump()
    assert set(response) == {"success", "query", "total_prospects", "prospects"}
    assert set(response["prospects"][0]) == {"name", "location", "social_link"}
    with pytest.raises(ValidationError):
        DiscoveryResponse(query="test", total_prospects=2, prospects=[p])
