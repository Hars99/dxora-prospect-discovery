"""Brave uses its own index; results must never be reported as Google results."""
import httpx
from app.schemas import SourceHit
from app.config import Settings
from app.services.usage import Usage
from app.platforms.serper import ProviderError

async def search(query: str, settings: Settings, client: httpx.AsyncClient, usage: Usage) -> list[SourceHit]:
    if not settings.brave_api_key:
        raise ProviderError("Brave API key is missing")
    if not usage.reserve_search("brave"):
        return []
    try:
        response = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": settings.brave_api_key, "Accept": "application/json"},
            params={"q": query, "count": settings.max_search_results, "safesearch": "moderate"},
            timeout=settings.request_timeout,
        )
        response.raise_for_status()
        body = response.json()
        if not isinstance(body.get("web", {}).get("results"), list):
            raise ValueError("Missing results")
        hits = []
        for item in body["web"]["results"]:
            url, title = item.get("url"), item.get("title")
            if isinstance(url, str) and isinstance(title, str):
                hits.append(SourceHit(url=url, title=title[:300], snippet=str(item.get("description", ""))[:1500], provider="brave", search_query=query))
        return hits
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise ProviderError("Brave search failed") from exc
