"""Serper supplies third-party Google SERP results, NOT Google's official API."""
import httpx
from app.schemas import SourceHit
from app.config import Settings
from app.services.usage import Usage

class ProviderError(RuntimeError):
    pass

async def search(query: str, settings: Settings, client: httpx.AsyncClient, usage: Usage) -> list[SourceHit]:
    if not settings.serper_api_key:
        raise ProviderError("configuration_error")
    if not usage.reserve_search("serper"):
        return []
    try:
        res = await client.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": settings.serper_api_key, "Content-Type": "application/json"},
            json={"q": query, "num": settings.max_search_results},
            timeout=settings.request_timeout,
        )
        res.raise_for_status()
        body = res.json()
        if not isinstance(body.get("organic"), list):
            if "searchParameters" in body or "searchInformation" in body:
                return []  # Genuine zero-results response; not an upstream failure.
            raise ValueError("Missing organic results")
        hits = []
        for item in body["organic"]:
            url, title = item.get("link"), item.get("title")
            if isinstance(url, str) and isinstance(title, str):
                hits.append(SourceHit(url=url, title=title[:300], snippet=str(item.get("snippet", ""))[:1500], provider="serper", search_query=query))
        return hits
    except httpx.TimeoutException as exc:
        raise ProviderError("timeout") from exc
    except httpx.HTTPStatusError as exc:
        raise ProviderError(f"http_{exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise ProviderError("network_error") from exc
    except (ValueError, TypeError) as exc:
        raise ProviderError("invalid_response") from exc
