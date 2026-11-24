"""Full pipeline with MOCKED external sources. These are NOT live results."""
import json
import pytest
import httpx
from app.config import Settings
from app.schemas import DiscoveryRequest
from app.services.prospect_service import run_discovery

CASES = [
    ("Football lovers in Washington DC in USA", "football lovers", "football", "football fans", "Washington DC", "USA", "football fan and community organizer based in Washington DC"),
    ("Digital marketing agency owners in New York USA", "digital marketing agency owners", "digital marketing", "digital marketing agency owner", "New York", "USA", "founder and owner of a digital marketing agency in New York"),
    ("Startup founders in London UK", "startup founders", "startups", "startup founder", "London", "UK", "startup founder and CEO based in London"),
    ("Cricket lovers in Ahmedabad India", "cricket lovers", "cricket", "cricket fans", "Ahmedabad", "India", "cricket fan club and cricket community in Ahmedabad India"),
    ("Restaurant owners in Dubai UAE", "restaurant owners", "restaurants", "restaurant owners", "Dubai", "UAE", "owner of a restaurant in Dubai UAE"),
]

@pytest.mark.parametrize("query,audience,interest,term,city,country,snippet", CASES)
@pytest.mark.asyncio
async def test_full_mocked_pipeline_for_each_required_query(query,audience,interest,term,city,country,snippet):
    def respond(request):
        if request.url.host == "api.openai.com":
            intent = {"audience":audience,"interest":interest,
                "location":{"city":city,"state":None,"country":country},
                "target_type":"individual","search_terms":[term],"strict_location":False}
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop", "message":{"content":json.dumps(intent)}}],"usage":{"prompt_tokens":110,"completion_tokens":60}})
        if request.url.host == "google.serper.dev":
            return httpx.Response(200,json={"organic":[{"title":"Jordan Example - LinkedIn",
                "link":"https://www.linkedin.com/in/jordan-example", "snippet":snippet}]})
        raise AssertionError("Unexpected upstream in mock test")
    settings = Settings(openai_api_key="not-a-real-key",serper_api_key="not-a-real-key",
        max_site_fetches=0,max_prospects=5,max_search_calls=5)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        response = await run_discovery(DiscoveryRequest(query=query),settings,client)
    assert response.success is True
    assert response.total_prospects == 1
    assert response.prospects[0].name == "Jordan Example"
    assert response.prospects[0].social_link[0].link == "https://www.linkedin.com/in/jordan-example"

@pytest.mark.asyncio
async def test_partial_search_failure_preserves_valid_results():
    def respond(request):
        if request.url.host == "api.openai.com":
            intent = {"audience":"startup founders","interest":"startups",
                "location":{"city":"London","state":None,"country":"UK"},
                "target_type":"individual","search_terms":["startup founder"],"strict_location":False}
            return httpx.Response(200,json={"choices":[{"finish_reason":"stop", "message":{"content":json.dumps(intent)}}]})
        if request.url.host == "google.serper.dev":
            q = json.loads(request.content).get("q", "")
            if "site:linkedin.com" in q:
                return httpx.Response(429,json={"error":"rate_limit"})
            return httpx.Response(200,json={"organic":[{"title":"Jordan Example - LinkedIn",
                "link":"https://www.linkedin.com/in/jordan-example","snippet":"Startup founder based in London UK"}]})
        raise AssertionError("unexpected")
    settings = Settings(openai_api_key="fake",serper_api_key="fake",max_site_fetches=0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await run_discovery(DiscoveryRequest(query="Startup founders in London UK"), settings, client)
    assert result.total_prospects == 1
