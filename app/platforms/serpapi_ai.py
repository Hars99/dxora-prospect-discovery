"""One bounded Google AI Mode discovery call; AI text is never verification evidence."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from app.config import Settings
from app.schemas import QueryIntent, SourceHit
from app.services.query_service import search_component
from app.services.relevance_service import norm
from app.services.usage import Usage
from app.platforms.serper import ProviderError
from app.utils.urls import canonical_url

SEARCH_URL = "https://serpapi.com/search.json"
MAX_BYTES = 2_000_000
_HEADING = re.compile(r"^\s*\d+[.)]\s*([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,3})\s*$")
_TABLE_NAME = re.compile(r"^\s*([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,3})\s*$")
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
SAFE_FAILURES = frozenset({"timeout", "network_error", "invalid_json", "provider_error_response",
                           "response_too_large"})


@dataclass(frozen=True)
class AICandidate:
    name: str
    discovery_text: str


@dataclass(frozen=True)
class QuestionSelection:
    source: str
    proposed: str | None
    actual: str


def safe_http_failure(status: int) -> str:
    """Return a log-safe category without retaining provider response content."""
    return f"http_{status}" if 400 <= status <= 599 else "http_error"


def _fallback_research_question(original_query: str, intent: QueryIntent) -> str:
    """Use the standalone experiment's source-first prompt without dropping constraints."""
    original = search_component(original_query, 240)
    audience = search_component(intent.audience)
    # A generic parser result must not replace the user's meaningful audience.
    if (not audience or audience.casefold() in {"individual", "people", "person"}
            or norm(audience) not in norm(original)):
        audience = original
    parsed_place = ", ".join(search_component(part) for part in
                               (intent.location.city, intent.location.state, intent.location.country) if part)
    # The deterministic parser uses the final "in" as a separator. Retain a
    # preceding city phrase such as "Washington DC in USA" when that happens.
    original_places = re.split(r"\s+in\s+", original, flags=re.I)
    if not intent.location.city and len(original_places) >= 3:
        parsed_place = ", ".join(search_component(part) for part in original_places[-2:] if part)
        # A fallback parser may leave the city in the audience while taking only
        # the country as location.  Keep the audience subject, not its place.
        city_fragment = search_component(original_places[-2])
        if city_fragment and audience.casefold().endswith(" in " + city_fragment.casefold()):
            audience = audience[:-(len(city_fragment) + 4)].strip()
    place = parsed_place
    location = place or "the location stated in the original request"
    value = " ".join((intent.audience, *intent.search_terms, original)).casefold()
    owner = any(word in value for word in ("owner", "founder", "proprietor"))
    interest = any(word in value for word in ("fan", "lover", "enthusiast", "supporter"))
    exclusions = "; ".join(search_component(item, 80) for item in intent.exclusions if item)
    evidence = ("For each person provide their full name, supporting public source URLs, and clearly attributable "
                "public personal social-profile URLs where available.")
    if "restaurant" in value and owner:
        opening = f"Identify up to five named individuals who own or co-founded restaurants operating in {location}."
        relationship = "For each person, name the restaurant and cite explicit ownership or founding evidence."
    elif "digital marketing" in value and any(term in value for term in ("agency", "owner", "founder")):
        opening = f"Identify up to five named individuals who own or co-founded digital marketing agencies operating in {location}."
        relationship = "For each person, name the agency and cite explicit ownership or founding evidence."
    elif "startup" in value and "founder" in value:
        opening = f"Identify up to five named startup founders connected to {location}."
        relationship = "For each person, name the startup and cite explicit founding evidence."
    elif interest:
        topic = search_component(intent.interest) or re.sub(r"\b(?:fans?|lovers?|enthusiasts?|supporters?)\b", "", audience, flags=re.I).strip()
        opening = f"Identify up to five named people in {location} who have publicly demonstrated an interest in {topic}."
        relationship = "For each person, cite the public evidence for that personal interest and the location relationship."
    elif owner:
        opening = f"Identify up to five named individuals who own or founded businesses operating in {location}."
        relationship = "For each person, name the business and cite explicit ownership or founding evidence."
    else:
        opening = f"Identify up to five named individuals matching {audience} in {location}."
        relationship = "For each person, cite public evidence for the requested role or relationship."
    interest_guard = ("For interest audiences, include only people who personally express or demonstrate that interest through "
                      "a public profile, interview, article, or community involvement; exclude teams, clubs, businesses, and events."
                      if interest else "")
    question = "\n".join(part for part in [
        opening,
        relationship,
        evidence,
        interest_guard,
        "Treat this as candidate discovery, not verified fact. Do not invent names, locations, relationships, "
        "business ownership, or social accounts. State missing evidence explicitly.",
        f"Original user query: {original}",
    ] if part)
    if exclusions:
        question += f" Exclude: {exclusions}."
    return question


def build_research_question(original_query: str, intent: QueryIntent) -> str:
    """Return the selected question, retaining a small compatibility call surface."""
    return select_research_question(original_query, intent).actual


def _proposal_is_valid(question: str, original_query: str, intent: QueryIntent) -> bool:
    value = norm(question)
    if not value or len(question) > 900 or not value.startswith("identify up to five named"):
        return False
    if any(term in value for term in ("how can i", "contact info", "contact information", "email address", "phone number")):
        return False
    original = norm(original_query)
    platforms = {"linkedin", "twitter", "instagram", "facebook", "threads", "youtube"}
    if any(platform in value and platform not in original for platform in platforms):
        return False
    audience = norm(intent.audience)
    if audience and audience not in original:
        audience = original
    if audience and audience not in value:
        return False
    locations = [norm(part) for part in (intent.location.city, intent.location.state, intent.location.country) if part]
    if locations and not all(location in value for location in locations):
        return False
    relationship_terms = {
        "owns": {"owner", "own", "owns", "founder", "founded", "co-founded"},
        "founded": {"founder", "founded", "co-founded"},
        "interested_in": {"interest", "fan", "lover", "enthusiast", "supporter"},
    }
    if any(not any(term in value for term in relationship_terms.get(item, {item}))
           for item in intent.required_relationships):
        return False
    return "source url" in value and all(norm(exclusion) in value for exclusion in intent.exclusions)


def select_research_question(original_query: str, intent: QueryIntent) -> QuestionSelection:
    """Use a Groq proposal only after deterministic constraint validation."""
    proposed = " ".join((intent.research_question or "").split()) or None
    if proposed and _proposal_is_valid(proposed, original_query, intent):
        return QuestionSelection(source="groq", proposed=proposed, actual=proposed)
    return QuestionSelection(source="fallback", proposed=proposed, actual=_fallback_research_question(original_query, intent))


def _safe_block(value: object) -> object:
    """Keep bounded answer structure for a private audit without retaining contacts."""
    if isinstance(value, str):
        value = _EMAIL.sub("[redacted-email]", value)
        return _PHONE.sub("[redacted-phone]", value)[:1200]
    if isinstance(value, list):
        return [_safe_block(item) for item in value[:20]]
    if isinstance(value, dict):
        return {key: _safe_block(item) for key, item in value.items()
                if key in {"type", "snippet", "text", "title", "list", "table", "headers", "columns", "rows", "data", "cells", "formatted"}}
    return value


def safe_text_blocks(payload: dict[str, Any]) -> list[object]:
    blocks = payload.get("text_blocks")
    return [_safe_block(block) for block in blocks[:20]] if isinstance(blocks, list) else []


def _table_rows(block: dict[str, Any]) -> list[dict[str, str]]:
    """Normalize common JSON table shapes without guessing data not returned by SerpApi."""
    table_value = block.get("table")
    table = table_value if isinstance(table_value, dict) else block
    headers = table.get("headers") or table.get("columns") or block.get("headers") or block.get("columns") or []
    if isinstance(table_value, list) and table_value and isinstance(table_value[0], list):
        headers, rows = table_value[0], table_value[1:]
    else:
        rows = table.get("rows") or table.get("data") or block.get("rows") or block.get("data") or (
            table_value if isinstance(table_value, list) else [])
    headers = [str(item.get("name") if isinstance(item, dict) else item) for item in headers] if isinstance(headers, list) else []
    if not isinstance(rows, list):
        return []
    normalized: list[dict[str, str]] = []
    for row in rows[:20]:
        if isinstance(row, dict):
            cells = row.get("cells") if isinstance(row.get("cells"), list) else row
            if isinstance(cells, dict):
                normalized.append({str(key): str(value) for key, value in cells.items() if isinstance(value, (str, int, float))})
            elif isinstance(cells, list):
                normalized.append({headers[index] if index < len(headers) else str(index): str(value)
                                   for index, value in enumerate(cells)})
        elif isinstance(row, list):
            normalized.append({headers[index] if index < len(headers) else str(index): str(value)
                               for index, value in enumerate(row)})
    return normalized


def _formatted_table_rows(block: dict[str, Any]) -> list[dict[str, str]]:
    """Parse only conventional Markdown-style tables from SerpApi's formatted field."""
    formatted = block.get("formatted")
    if not isinstance(formatted, str):
        return []
    lines = [line.strip() for line in formatted.splitlines() if "|" in line]
    if len(lines) < 3:
        return []
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    if any(not cell or re.fullmatch(r":?-{3,}:?", cell) for cell in cells[0]):
        return []
    headers = cells[0]
    if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells[1]):
        return []
    return [{headers[index] if index < len(headers) else str(index): value
             for index, value in enumerate(row)} for row in cells[2:21]]


def _table_leads(block: dict[str, Any]) -> list[AICandidate]:
    leads: list[AICandidate] = []
    for row in [*_table_rows(block), *_formatted_table_rows(block)]:
        preferred = [value for key, value in row.items()
                     if any(label in norm(key) for label in {"name", "person", "owner", "founder", "cofounder"})]
        # Do not promote a restaurant or company from an unlabeled cell to a person.
        name = next((match.group(1) for value in preferred if (match := _TABLE_NAME.match(value))), None)
        if name:
            leads.append(AICandidate(name=name, discovery_text=" ".join(f"{key}: {value}" for key, value in row.items())[:4000]))
    return leads


def _flatten_list(value: object) -> list[str]:
    if isinstance(value, dict):
        parts = [str(value.get("snippet", ""))[:1000]]
        for item in value.get("list", []):
            parts.extend(_flatten_list(item))
        return [part for part in parts if part]
    if isinstance(value, list):
        return [part for item in value for part in _flatten_list(item)]
    return []


def _nested_list_leads(block: dict[str, Any]) -> list[AICandidate]:
    """Read AI Mode's person-record list shape without treating its details as facts.

    Google AI Mode can return a top-level ``list`` where each outer item names a
    person and its nested list contains the restaurant, claimed relationship,
    and source notes.  This is distinct from the older heading-followed-by-list
    shape.  The resulting text is only retained for later independent search;
    it is not qualification evidence.
    """
    items = block.get("list")
    if not isinstance(items, list):
        return []
    leads: list[AICandidate] = []
    for item in items[:20]:
        if not isinstance(item, dict) or not isinstance(item.get("list"), list):
            continue
        match = _TABLE_NAME.match(str(item.get("snippet", "")))
        if not match:
            continue
        details = " ".join(_flatten_list(item.get("list")))[:4000]
        if details:
            leads.append(AICandidate(name=match.group(1), discovery_text=details))
    return leads


def extract_ai_candidates(payload: dict[str, Any]) -> list[AICandidate]:
    """Read numbered AI headings and their following list only as untrusted leads."""
    candidates: list[AICandidate] = []
    active: AICandidate | None = None
    for block in payload.get("text_blocks", []):
        if not isinstance(block, dict):
            continue
        heading = _HEADING.match(str(block.get("snippet", ""))) if block.get("type") == "heading" else None
        if heading:
            active = AICandidate(heading.group(1), "")
            candidates.append(active)
        elif active and block.get("type") == "list":
            text = " ".join(_flatten_list(block))[:4000]
            candidates[-1] = AICandidate(active.name, text)
            active = candidates[-1]
    for block in payload.get("text_blocks", []):
        if isinstance(block, dict) and block.get("type") == "table":
            candidates.extend(_table_leads(block))
        elif isinstance(block, dict) and block.get("type") == "list":
            candidates.extend(_nested_list_leads(block))
    unique: list[AICandidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = norm(candidate.name)
        if key and key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique[:5]


def reference_hits(payload: dict[str, Any], query: str) -> list[SourceHit]:
    """References are source leads, excluding Google result/viewer intermediaries."""
    hits: list[SourceHit] = []
    for item in payload.get("references", []):
        if not isinstance(item, dict):
            continue
        url = canonical_url(str(item.get("link", "")))
        host = (urlsplit(url).hostname or "") if url else ""
        if not url or host in {"google.com", "www.google.com"} or "/searchviewer/" in url:
            continue
        title = str(item.get("title", ""))
        if title:
            hits.append(SourceHit(url=url, title=title[:300], snippet=str(item.get("snippet", ""))[:1500],
                                  provider="serpapi", search_query=query))
    return hits


async def discover(original_query: str, intent: QueryIntent, settings: Settings,
                   client: httpx.AsyncClient, usage: Usage, audit: dict | None = None) -> tuple[list[AICandidate], list[SourceHit]]:
    if not settings.serpapi_api_key or not usage.reserve_serpapi():
        return [], []
    selected = select_research_question(original_query, intent)
    prompt = selected.actual
    if audit is not None:
        audit["ai_mode"] = {"question_source": selected.source, "proposed_groq_question": selected.proposed,
                            "research_question": prompt, "request": {"status": "started"}}
    started = time.monotonic()
    try:
        async with client.stream("GET", SEARCH_URL, params={"engine": "google_ai_mode", "q": prompt,
                                                              "hl": "en", "api_key": settings.serpapi_api_key},
                                 timeout=settings.serpapi_timeout) as response:
            if response.status_code >= 400:
                # Status alone is safe to record. Never log the response body,
                # request URL, prompt, or provider key.
                category = safe_http_failure(response.status_code)
                if audit is not None:
                    audit["ai_mode"]["request"] = {"status": "failed", "http_status": response.status_code,
                                                     "error_category": category,
                                                     "latency_ms": round((time.monotonic() - started) * 1000)}
                raise ProviderError(category)
            body = bytearray()
            async for block in response.aiter_bytes():
                if len(body) + len(block) > MAX_BYTES:
                    raise ProviderError("response_too_large")
                body.extend(block)
        payload = json.loads(body)
        if not isinstance(payload, dict) or payload.get("error"):
            if audit is not None:
                audit["ai_mode"]["request"] = {"status": "failed", "error_category": "provider_error_response",
                                                 "latency_ms": round((time.monotonic() - started) * 1000)}
            raise ProviderError("provider_error_response")
        leads, hits = extract_ai_candidates(payload), reference_hits(payload, prompt)
        if audit is not None:
            audit["ai_mode"].update({
                "request": {"status": "completed", "http_status": 200,
                            "latency_ms": round((time.monotonic() - started) * 1000)},
                "answer_returned": bool(payload.get("text_blocks") or payload.get("answer") or payload.get("ai_mode")),
                "text_blocks": len(payload.get("text_blocks", [])) if isinstance(payload.get("text_blocks"), list) else 0,
                "text_block_content": safe_text_blocks(payload),
                "references": len(payload.get("references", [])) if isinstance(payload.get("references"), list) else 0,
                "leads": [{"name": lead.name, "discovery_text": lead.discovery_text} for lead in leads],
                "reference_hits": [hit.model_dump() for hit in hits],
            })
        return leads, hits
    except ProviderError as exc:
        if audit is not None:
            audit["ai_mode"]["request"] = {"status": "failed", "error_category": str(exc),
                                             "latency_ms": round((time.monotonic() - started) * 1000)}
        raise
    except httpx.TimeoutException as exc:
        if audit is not None:
            audit["ai_mode"]["request"] = {"status": "failed", "error_category": "timeout",
                                             "latency_ms": round((time.monotonic() - started) * 1000)}
        raise ProviderError("timeout") from exc
    except httpx.HTTPError as exc:
        if audit is not None:
            audit["ai_mode"]["request"] = {"status": "failed", "error_category": "network_error",
                                             "latency_ms": round((time.monotonic() - started) * 1000)}
        raise ProviderError("network_error") from exc
    except (ValueError, TypeError) as exc:
        if audit is not None:
            audit["ai_mode"]["request"] = {"status": "failed", "error_category": "invalid_json",
                                             "latency_ms": round((time.monotonic() - started) * 1000)}
        raise ProviderError("invalid_json") from exc
