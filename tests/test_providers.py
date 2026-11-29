import pytest
import httpx
from app.config import Settings
from app.schemas import QueryIntent, Location
from app.services.usage import Usage
from app.platforms import serper, youtube
from app.services.search_service import discover, DiscoveryUnavailable

@pytest.mark.asyncio
async def test_serper_extracts_real_provider_fields():
    def reply(request):
        assert str(request.url) == "https://google.serper.dev/search"
        return httpx.Response(200, json={"organic": [{"title": "Jane Doe - LinkedIn", "link": "https://linkedin.com/in/jane-doe", "snippet": "Founder of a startup in London"}]})
    settings = Settings(serper_api_key="dummy", max_search_calls=4)
    usage = Usage(max_search_calls=4)
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        result = await serper.search("startup founder London", settings, client, usage)
    assert result[0].provider == "serper" and usage.search_calls == 1

@pytest.mark.asyncio
async def test_serper_rejects_nonconforming_provider_response():
    settings = Settings(serper_api_key="dummy")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))) as client:
        with pytest.raises(serper.ProviderError):
            await serper.search("startup founder London", settings, client, Usage(8))

@pytest.mark.asyncio
async def test_youtube_does_not_invent_channel_id():
    settings = Settings(youtube_api_key="dummy")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"items": [
        {"id": {"channelId": "UC" + "1" * 22}, "snippet": {"channelTitle": "Jane Doe", "description": "Football fan and creator in Washington DC"}},
        {"id": {"channelId": "NOT-A-CHANNEL"}, "snippet": {"channelTitle": "Fake"}},
    ]}))) as client:
        hits = await youtube.search("football fans", settings, client, Usage(8))
    assert len(hits) == 1
    assert hits[0].url == "https://www.youtube.com/channel/" + "UC" + "1" * 22


@pytest.mark.asyncio
async def test_youtube_quota_does_not_consume_web_search_budget():
    settings = Settings(youtube_api_key="dummy", max_search_calls=1, max_youtube_calls=1)
    usage = Usage(1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"items": []}))) as client:
        await youtube.search("football fans", settings, client, usage)
    assert usage.search_calls == 0
    assert usage.youtube_calls == 1
    assert usage.as_log()["youtube_quota_units_estimate"] == 1

@pytest.mark.asyncio
async def test_all_sources_missing_reports_unavailable(london_intent):
    settings = Settings()
    async with httpx.AsyncClient() as client:
        with pytest.raises(DiscoveryUnavailable):
            await discover(london_intent, settings, client, Usage(8))

@pytest.mark.asyncio
async def test_search_budget_enforced():
    settings = Settings(serper_api_key="dummy", max_search_calls=1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"organic": []}))) as client:
        usage = Usage(max_search_calls=1)
        await serper.search("one", settings, client, usage)
        result = await serper.search("two", settings, client, usage)
    assert usage.search_calls == 1 and result == []

@pytest.mark.asyncio
async def test_serper_valid_zero_results_not_false_503():
    settings = Settings(serper_api_key="dummy")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"searchParameters":{"q":"impossible"}}))) as client:
        results = await serper.search("impossible", settings, client, Usage(8))
    assert results == []
