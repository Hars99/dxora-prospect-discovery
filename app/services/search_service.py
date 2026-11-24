"""Adaptive, bounded multi-platform orchestration.

A third-party Google SERP API discovers public results. Indexed platform profiles do
NOT imply permission to scrape those services. YouTube is an official API source.
"""
import asyncio
import logging
import httpx
from app.config import Settings
from app.schemas import QueryIntent, SourceHit, Candidate, Platform, ProfileEvidence
from app.services.usage import Usage
from app.services.query_service import make_queries, enrichment_queries
from app.services.relevance_service import build_candidates
from app.services.profile_extractor import extract_first_party_links, is_first_party_site
from app.utils.safe_fetch import fetch_public_html, FetchUnavailable, UnsafeURL
from app.platforms import serper, brave, youtube
from app.platforms.serper import ProviderError

log = logging.getLogger(__name__)

class DiscoveryUnavailable(RuntimeError):
    pass


def chosen_provider(settings: Settings):
    if settings.search_provider == "brave" and settings.brave_api_key:
        return brave
    if settings.search_provider == "serper" and settings.serper_api_key:
        return serper
    if settings.serper_api_key:
        return serper
    if settings.brave_api_key:
        return brave
    return None


async def query_sources(intent: QueryIntent, settings: Settings, client: httpx.AsyncClient,
                        usage: Usage, terms: list[tuple[str, str]]) -> tuple[list[SourceHit], bool]:
    provider = chosen_provider(settings)
    if not provider:
        return [], False
    calls = []
    for platform, q in terms:
        usage.platform_attempts.add(platform)
        calls.append(provider.search(q, settings, client, usage))
    results = await asyncio.gather(*calls, return_exceptions=True)
    available = False
    hits = []
    for result in results:
        if isinstance(result, BaseException):
            usage.errors.append(provider.__name__.split(".")[-1] + ":error")
        else:
            available = True
            hits.extend(result)
    return hits, available


async def fetch_first_party(candidates: list[Candidate], settings: Settings,
                            client: httpx.AsyncClient, usage: Usage) -> None:
    websites = [c for c in candidates if is_first_party_site(c)]
    websites.sort(key=lambda c: (c.location_bucket != "A", c.kind != "individual"))
    websites = websites[:max(0, settings.max_site_fetches - usage.website_fetches)]
    limiter = asyncio.Semaphore(3)

    async def enrich(c: Candidate):
        async with limiter:
            usage.website_fetches += 1
            try:
                html = await fetch_public_html(c.anchor_url, client, timeout=min(settings.request_timeout, 6))
                evidence = extract_first_party_links(html, c.anchor_url, c)
                seen = {p.url for p in c.profiles}
                c.profiles.extend(p for p in evidence.profiles if p.url not in seen)
                for item in evidence.contacts:
                    c.profiles.append(ProfileEvidence(platform=item.platform, url=item.link,
                        source_url=c.anchor_url, level="E3", account_type=c.kind,
                        note="Explicit contact URI on first-party page"))
            except (UnsafeURL, FetchUnavailable) as exc:
                usage.errors.append("first_party_fetch:" + type(exc).__name__)

    if websites:
        await asyncio.gather(*(enrich(c) for c in websites))


async def discover(intent: QueryIntent, settings: Settings, client: httpx.AsyncClient,
                   usage: Usage) -> list[Candidate]:
    terms = make_queries(intent)
    initial_tasks = [query_sources(intent, settings, client, usage, terms)]
    if settings.youtube_api_key and settings.max_youtube_calls:
        usage.platform_attempts.add("YouTube")
        topic = f"{intent.search_terms[0]} {intent.location.city or ''} {intent.location.country or ''}".strip()
        initial_tasks.append(youtube.search(topic, settings, client, usage))
    outputs = await asyncio.gather(*initial_tasks, return_exceptions=True)
    all_hits: list[SourceHit] = []
    alive = False
    first = outputs[0]
    if isinstance(first, BaseException):
        usage.errors.append("web_discovery:error")
    else:
        hits, available = first
        alive |= available
        all_hits.extend(hits)
    if len(outputs) > 1:
        yt = outputs[1]
        if isinstance(yt, BaseException):
            usage.errors.append("youtube:error")
        else:
            alive = True
            all_hits.extend(yt)
    if not alive:
        raise DiscoveryUnavailable("No discovery source is currently available")

    candidates = build_candidates(all_hits, intent)
    await fetch_first_party(candidates, settings, client, usage)

    # Optional broadening only when confirmed local candidates are insufficient.
    # This also helps avoid over-reliance on only one indexed social network.
    quality = sum(c.location_bucket in {"A", "B"} for c in candidates)
    if quality < min(settings.max_prospects, 3) and chosen_provider(settings) and usage.search_calls < settings.max_search_calls:
        attempted = {name for name, _ in terms}
        extras = enrichment_queries(intent, attempted)
        remaining = min(2, settings.max_search_calls - usage.search_calls)
        if remaining > 0:
            extra_hits, _ = await query_sources(intent, settings, client, usage, extras[:remaining])
            new_candidates = build_candidates(extra_hits, intent)
            seen = {c.anchor_url for c in candidates}
            candidates.extend(c for c in new_candidates if c.anchor_url not in seen)
            await fetch_first_party([c for c in new_candidates if c.anchor_url not in seen], settings, client, usage)
    return candidates
