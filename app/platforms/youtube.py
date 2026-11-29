"""Official YouTube Data API channel discovery, separate from web index results."""
import httpx
import re
from app.schemas import SourceHit
from app.config import Settings
from app.services.usage import Usage
from app.platforms.serper import ProviderError

async def search(query: str, settings: Settings, client: httpx.AsyncClient, usage: Usage) -> list[SourceHit]:
    if not settings.youtube_api_key:
        raise ProviderError("YouTube API key is missing")
    if not usage.reserve_youtube(settings.max_youtube_calls):
        return []
    try:
        response = await client.get("https://www.googleapis.com/youtube/v3/search", params={
            "part": "snippet", "type": "channel", "q": query,
            "maxResults": min(10, settings.max_search_results), "key": settings.youtube_api_key,
        }, timeout=settings.request_timeout)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body.get("items"), list):
            raise ValueError("Missing items")
        hits = []
        for item in body["items"]:
            channel_id = item.get("id", {}).get("channelId")
            snippet = item.get("snippet", {})
            if not isinstance(channel_id, str) or not re.fullmatch(r"UC[A-Za-z0-9_-]{22}", channel_id):
                continue
            hits.append(SourceHit(
                url=f"https://www.youtube.com/channel/{channel_id}",
                title=str(snippet.get("channelTitle") or snippet.get("title") or "")[:300],
                snippet=str(snippet.get("description") or "")[:1500],
                provider="youtube", search_query=query,
            ))
        return hits
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise ProviderError("YouTube channel search failed") from exc
