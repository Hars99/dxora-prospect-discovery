"""Small, grounded prospect-discovery pipeline used by the public endpoint.

LLMs may summarize retrieved evidence, but may never introduce a person, source id,
or URL that was not supplied by the application.  This module intentionally keeps
planning, extraction, enrichment, and final validation in one readable flow.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.platforms import brave, serper
from app.platforms.serper import ProviderError
from app.schemas import (
    Candidate,
    DiscoveryRequest,
    DiscoveryResponse,
    Platform,
    Prospect,
    QueryIntent,
    SocialLink,
    SourceHit,
)
from app.services.llm_service import LLMUnavailable, understand
from app.services.profile_extractor import extract_first_party_links
from app.services.usage import Usage
from app.utils.safe_fetch import FetchUnavailable, UnsafeURL, fetch_public_html
from app.utils.urls import canonical_url, platform_for_url


class ExtractedPerson(BaseModel):
    name: str = Field(min_length=3, max_length=180)
    role: str | None = Field(default=None, max_length=160)
    organization: str | None = Field(default=None, max_length=180)
    interest: str | None = Field(default=None, max_length=160)
    location: str | None = Field(default=None, max_length=120)
    source_ids: list[str] = Field(min_length=1, max_length=8)


class ExtractedPeople(BaseModel):
    people: list[ExtractedPerson] = Field(default_factory=list, max_length=12)


class FinalAccount(BaseModel):
    url: str
    source_id: str


class FinalPerson(BaseModel):
    name: str
    relevant: bool
    location: str | None = None
    location_status: str = "unknown"  # supported, unknown, contradictory
    evidence_source_ids: list[str] = Field(default_factory=list)
    accounts: list[FinalAccount] = Field(default_factory=list)


class FinalPeople(BaseModel):
    people: list[FinalPerson] = Field(default_factory=list)


@dataclass
class EvidenceSource:
    source_id: str
    url: str
    title: str
    text: str
    provider: str
    profiles: set[str] = field(default_factory=set)
    contacts: dict[str, SocialLink] = field(default_factory=dict)


@dataclass
class SearchOutcome:
    query: str
    hits: list[SourceHit]
    error: str | None = None


def _norm(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def _provider(settings: Settings):
    if settings.search_provider == "brave" and settings.brave_api_key:
        return brave
    if settings.serper_api_key:
        return serper
    if settings.brave_api_key:
        return brave
    return None


def discovery_queries(intent: QueryIntent) -> list[str]:
    """Three varied, deterministic queries derived from LLM-planned intent."""
    def clean(value: str | None) -> str:
        return " ".join(re.sub(r"[\"'\\\\]", " ", value or "").split())[:120]

    subject = clean(intent.audience or (intent.search_terms[0] if intent.search_terms else ""))
    place = clean(" ".join(x for x in (intent.location.city, intent.location.country) if x))
    context = clean(intent.interest or next((term for term in intent.search_expansions if term), ""))
    suffix = context or "biography interview"
    interest_audience = "interested_in" in intent.required_relationships
    profile_domain = "instagram.com/" if interest_audience else "linkedin.com/in/"
    queries = [
        f"{subject} {place}",
        f"{subject} {place} {suffix}",
        f"{subject} {place} site:{profile_domain}",
    ]
    return list(dict.fromkeys(" ".join(query.split()) for query in queries if query.strip()))[:3]


def _provider_error_detail(response: httpx.Response) -> str:
    """Keep a short provider diagnostic without retaining response payloads."""
    try:
        error = response.json().get("error", {})
        value = error.get("code") if isinstance(error, dict) else None
    except (ValueError, TypeError):
        value = None
    # Error messages can quote prompt data. A compact provider code is useful
    # operationally and avoids retaining person/source content in diagnostics.
    return str(value)[:80] if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", value) else "http_error"


async def _json_call(stage: str, system: str, schema: dict, payload: dict, settings: Settings,
                     client: httpx.AsyncClient, usage: Usage, audit: dict | None) -> dict | None:
    """One bounded JSON LLM call. Failure yields no analysis, never invented fallback."""
    if settings.llm_provider == "groq":
        key, model, endpoint = settings.groq_api_key, settings.groq_model, "https://api.groq.com/openai/v1/chat/completions"
        messages = [{"role": "user", "content": system + "\n\nDATA:\n" + json.dumps(payload)}]
    elif settings.llm_provider == "openai":
        key, model, endpoint = settings.openai_api_key, settings.openai_model, "https://api.openai.com/v1/chat/completions"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(payload)}]
    else:
        raise LLMUnavailable("Unsupported LLM provider")
    if not key:
        raise LLMUnavailable("Query-understanding API key is missing")
    response_format: dict = {"type": "json_object"}
    if settings.llm_provider == "groq":
        # Matches the working intent request. Existing integration notes record
        # GPT-OSS JSON Object Mode failing post-generation validation.
        response_format = {"type": "json_schema", "json_schema": schema}
    try:
        usage.llm_calls += 1
        request_body = {
            "model": model, "messages": messages, "response_format": response_format,
            "temperature": 0, "max_completion_tokens": 1400,
        }
        if settings.llm_provider == "groq":
            # GPT-OSS defaults to medium reasoning. These extraction tasks need
            # concise structured facts, so reserve completion room for the JSON.
            request_body.update({"reasoning_effort": "low", "include_reasoning": False,
                                 "max_completion_tokens": 3000})
        response = await client.post(endpoint, headers={"Authorization": f"Bearer {key}"}, json=request_body,
                                     timeout=settings.request_timeout)
        response.raise_for_status()
        body = response.json()
        metrics = body.get("usage") or {}
        usage.llm_input_tokens += int(metrics.get("prompt_tokens", 0))
        usage.llm_output_tokens += int(metrics.get("completion_tokens", 0))
        content = body["choices"][0]["message"]["content"]
        return json.loads(content) if isinstance(content, str) else None
    except httpx.HTTPStatusError as exc:
        usage.errors.append(f"llm_analysis:{stage}:http_{exc.response.status_code}")
        if audit is not None:
            audit.setdefault("llm_failures", []).append({"stage": stage, "http_status": exc.response.status_code,
                                                           "provider_error": _provider_error_detail(exc.response)})
        return None
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        usage.errors.append(f"llm_analysis:{stage}:{type(exc).__name__}")
        if audit is not None:
            audit.setdefault("llm_failures", []).append({"stage": stage, "error": type(exc).__name__})
        return None


EXTRACTION_PROMPT = """Extract only named individual people supported by the supplied sources.
Return {\"people\":[{\"name\",\"role\",\"organization\",\"interest\",\"location\",\"source_ids\":[]}]}. Return at most eight people and no prose. A source id must be copied exactly.
Do not invent a name, fact, source id, profile, or URL. Keep plausible people even when evidence is incomplete. Exclude organizations and teams."""

FINAL_PROMPT = """Evaluate supplied people using only supplied evidence. Return {\"people\":[{\"name\",\"relevant\",\"location\",\"location_status\",\"evidence_source_ids\":[],\"accounts\":[{\"url\",\"source_id\"}]}]}. Return no prose.
Use source ids and URLs exactly. Relevance and account ownership are separate: an account can be included only when its retrieved source specifically associates it with that person. A business social account is not an owner's personal account. For a personal-interest audience, employment in or service to that field is not personal interest; require an explicit personal-interest statement. Accounts may be social profile URLs from profiles or explicitly published professional contact URLs from contacts. Reject ambiguous same-name accounts. location_status is supported, unknown, or contradictory. Never invent facts, ids, or URLs."""

# Strict schemas are required for Groq GPT-OSS and mirror the working intent
# integration. Pydantic validates these returned objects again below.
EXTRACTION_SCHEMA = {"name": "prospect_people", "strict": True, "schema": {"type": "object",
    "additionalProperties": False, "properties": {"people": {"type": "array", "items": {"type": "object",
        "additionalProperties": False, "properties": {"name": {"type": "string"},
        "role": {"type": ["string", "null"]}, "organization": {"type": ["string", "null"]},
        "interest": {"type": ["string", "null"]}, "location": {"type": ["string", "null"]},
        "source_ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["name", "role", "organization", "interest", "location", "source_ids"]}}},
    "required": ["people"]}}

FINAL_SCHEMA = {"name": "prospect_decisions", "strict": True, "schema": {"type": "object",
    "additionalProperties": False, "properties": {"people": {"type": "array", "items": {"type": "object",
        "additionalProperties": False, "properties": {"name": {"type": "string"}, "relevant": {"type": "boolean"},
        "location": {"type": ["string", "null"]}, "location_status": {"type": "string", "enum": ["supported", "unknown", "contradictory"]},
        "evidence_source_ids": {"type": "array", "items": {"type": "string"}}, "accounts": {"type": "array", "items": {"type": "object",
            "additionalProperties": False, "properties": {"url": {"type": "string"}, "source_id": {"type": "string"}},
            "required": ["url", "source_id"]}}},
        "required": ["name", "relevant", "location", "location_status", "evidence_source_ids", "accounts"]}}},
    "required": ["people"]}}


MAX_LLM_SOURCES = 10
MAX_LLM_SOURCE_TEXT = 700


def _analysis_sources(sources: list[EvidenceSource], preferred_ids: set[str] | None = None,
                      candidates: list[ExtractedPerson] | None = None) -> list[EvidenceSource]:
    """Bound LLM context while retaining candidate evidence and matched profiles."""
    preferred_ids = preferred_ids or set()
    if not candidates:
        ranked = sorted(sources, key=lambda source: (source.source_id not in preferred_ids, not bool(source.profiles)))
        return ranked[:MAX_LLM_SOURCES]

    by_id = {source.source_id: source for source in sources}
    selected: list[EvidenceSource] = []
    selected_ids: set[str] = set()

    def add(source: EvidenceSource | None) -> None:
        if source and source.source_id not in selected_ids and len(selected) < MAX_LLM_SOURCES:
            selected.append(source)
            selected_ids.add(source.source_id)

    def profile_matches(person: ExtractedPerson, source: EvidenceSource) -> bool:
        if not any(platform_for_url(url, "individual") not in {None, Platform.google} for url in source.profiles):
            return False
        name_parts = _norm(person.name).split()
        source_text = _norm(source.title + " " + source.text)
        return bool(name_parts) and all(part in source_text for part in name_parts[:2])

    # Keep one grounding source with each candidate before adding its matching
    # public profile evidence. This preserves person relevance while making an
    # enrichment result available to the final grounded decision.
    for person in candidates:
        add(next((by_id[source_id] for source_id in person.source_ids if source_id in by_id), None))
        for source in sources:
            if profile_matches(person, source):
                add(source)

    # Some candidates need more than one source for role or location support.
    for person in candidates:
        for source_id in person.source_ids:
            add(by_id.get(source_id))

    for source in sources:
        if source.profiles:
            add(source)
    for source in sources:
        add(source)
    return selected


def _sources_payload(sources: list[EvidenceSource]) -> list[dict]:
    return [{"id": s.source_id, "url": s.url, "title": s.title, "text": s.text[:MAX_LLM_SOURCE_TEXT],
             "profiles": sorted(s.profiles),
             "contacts": [item.model_dump() for item in sorted(s.contacts.values(), key=lambda item: item.link)]}
            for s in sources]


async def _search(provider, query: str, settings: Settings, client: httpx.AsyncClient, usage: Usage) -> SearchOutcome:
    try:
        return SearchOutcome(query, await provider.search(query, settings, client, usage))
    except ProviderError as exc:
        category = str(exc)
        usage.errors.append("search:" + category)
        return SearchOutcome(query, [], category)


def _to_sources(hits: list[SourceHit]) -> tuple[list[EvidenceSource], dict[str, int]]:
    by_url: dict[str, EvidenceSource] = {}
    discarded = {"invalid_url": 0, "duplicate_url": 0}
    for hit in hits:
        url = canonical_url(hit.url)
        if not url:
            discarded["invalid_url"] += 1
            continue
        source = by_url.get(url)
        if source is None:
            source = EvidenceSource(f"S{len(by_url) + 1}", url, hit.title[:300], hit.snippet[:1500], hit.provider)
            by_url[url] = source
        else:
            discarded["duplicate_url"] += 1
        platform = platform_for_url(url, "individual")
        if platform:
            source.profiles.add(url)
        # Keep explicitly printed links from an already retrieved source.  This
        # does not infer a handle: every retained URL is canonicalized below.
        for raw in re.findall(r"https?://[^\s<>\"']+", hit.title + " " + hit.snippet):
            linked = canonical_url(raw.rstrip(".,;:)"))
            if linked and platform_for_url(linked, "individual"):
                source.profiles.add(linked)
    return list(by_url.values()), discarded


def _valid_extraction(model: ExtractedPeople, sources: list[EvidenceSource]) -> list[ExtractedPerson]:
    known = {source.source_id for source in sources}
    output, seen = [], set()
    for person in model.people:
        key = _norm(person.name)
        ids = [source_id for source_id in person.source_ids if source_id in known]
        source_text = " ".join(source.title + " " + source.text for source in sources if source.source_id in ids)
        if key and key not in seen and ids and all(part in _norm(source_text) for part in key.split()[:2]):
            person.source_ids = ids
            output.append(person)
            seen.add(key)
    return output


def _profile_queries(candidates: list[ExtractedPerson], intent: QueryIntent) -> list[str]:
    """Spend the three enrichment calls across distinct public profile indexes."""
    domains = ("instagram.com/", "x.com/", "facebook.com/")
    queries = []
    for index, person in enumerate(candidates[:3]):
        anchor = person.organization or person.role or intent.audience
        queries.append(f'"{person.name}" "{anchor}" site:{domains[index % len(domains)]}')
    return queries


async def _first_party_links(candidates: list[ExtractedPerson], sources: list[EvidenceSource], settings: Settings,
                             client: httpx.AsyncClient, usage: Usage) -> None:
    """Add explicit public cross-links from up to the configured safe pages."""
    by_id = {source.source_id: source for source in sources}
    jobs: list[tuple[ExtractedPerson, EvidenceSource]] = []
    seen_urls: set[str] = set()
    for person in candidates:
        for source_id in person.source_ids:
            source = by_id.get(source_id)
            if source and source.url not in seen_urls and not platform_for_url(source.url, "individual"):
                jobs.append((person, source))
                seen_urls.add(source.url)
            if len(jobs) >= settings.max_site_fetches:
                break
        if len(jobs) >= settings.max_site_fetches:
            break

    async def fetch(person: ExtractedPerson, source: EvidenceSource) -> None:
        usage.website_fetches += 1
        try:
            html = await fetch_public_html(source.url, client, timeout=min(settings.request_timeout, 6))
            candidate = Candidate(name=person.name, kind="individual", anchor_url=source.url,
                                  audience_evidence="", source_name=source.provider)
            extracted = extract_first_party_links(html, source.url, candidate)
            source.profiles.update(profile.url for profile in extracted.profiles)
            source.contacts.update({contact.link: contact for contact in extracted.contacts})
        except (FetchUnavailable, UnsafeURL):
            usage.errors.append("first_party_fetch:unavailable")

    await asyncio.gather(*(fetch(person, source) for person, source in jobs))


def _interest_terms(intent: QueryIntent) -> list[str]:
    generic = {"fan", "fans", "lover", "lovers", "enthusiast", "enthusiasts", "supporter", "supporters"}
    values = " ".join([intent.interest or "", intent.audience, *intent.search_terms])
    return list(dict.fromkeys(term for term in _norm(values).split() if len(term) > 3 and term not in generic))


def _has_personal_interest_evidence(candidate: ExtractedPerson, refs: set[str], source_map: dict[str, EvidenceSource],
                                    intent: QueryIntent) -> bool:
    if "interested_in" not in intent.required_relationships:
        return True
    terms = _interest_terms(intent)
    if not terms:
        return False
    direct_cue = r"(?:love|loves|lover|fan|fans|enthusias(?:t|ts)|support(?:er|ers)|passion(?:ate)?|enjoy(?:s|ed|ing)?)"
    for source_id in refs:
        source = source_map.get(source_id)
        if not source:
            continue
        title = _norm(source.title)
        text = _norm(source.title + " " + source.text)
        for term in terms:
            if re.search(rf"\b{re.escape(term)}\b.{{0,4}}\b{direct_cue}\b", title):
                return True
            if re.search(rf"\b{direct_cue}\b.{{0,80}}\b{re.escape(term)}\b", text):
                return True
    return False


def _direct_profile_location_conflicts(candidate: ExtractedPerson, source: EvidenceSource, url: str) -> bool:
    if not candidate.location or canonical_url(source.url) != url:
        return False
    match = re.search(r"\blocation\s*:\s*([^.;|·]{2,120})", source.title + " " + source.text, re.IGNORECASE)
    if not match:
        return False
    expected, stated = _norm(candidate.location), _norm(match.group(1))
    return bool(expected and stated and expected not in stated and stated not in expected)


def _is_personal_direct_profile(candidate: ExtractedPerson, source: EvidenceSource, url: str, platform: Platform) -> bool:
    if canonical_url(source.url) != url or platform == Platform.linkedin:
        return True
    name_parts = _norm(candidate.name).split()
    return bool(name_parts) and all(part in _norm(source.title) for part in name_parts[:2])


def _finalize(model: FinalPeople, candidates: list[ExtractedPerson], sources: list[EvidenceSource], intent: QueryIntent, limit: int) -> list[Prospect]:
    candidate_names = {_norm(item.name): item for item in candidates}
    source_map = {item.source_id: item for item in sources}
    requested = _norm(intent.location.city or intent.location.country or "")
    returned: list[Prospect] = []
    seen: set[str] = set()
    for item in model.people:
        key = _norm(item.name)
        candidate = candidate_names.get(key)
        refs = set(item.evidence_source_ids)
        if (not candidate or not item.relevant or not refs or not refs <= set(source_map)
                or not refs & set(candidate.source_ids) or key in seen):
            continue
        if item.location_status == "contradictory" or (intent.strict_location and item.location_status != "supported"):
            continue
        if not _has_personal_interest_evidence(candidate, refs, source_map, intent):
            continue
        links: dict[tuple[str, str], SocialLink] = {}
        for account in item.accounts:
            source = source_map.get(account.source_id)
            url = canonical_url(account.url)
            contact = source.contacts.get(account.url) if source else None
            if contact:
                links[(contact.platform.value, contact.link)] = contact
                continue
            platform = platform_for_url(url or "", "individual")
            source_text = _norm((source.title + " " + source.text) if source else "")
            name_parts = _norm(candidate.name).split()
            if (not source or not url or not platform or platform == Platform.google or url not in source.profiles
                    or not all(part in source_text for part in name_parts[:2])
                    or not _is_personal_direct_profile(candidate, source, url, platform)
                    or _direct_profile_location_conflicts(candidate, source, url)):
                continue
            links[(platform.value, url)] = SocialLink(platform=platform, link=url)
        if not links:
            continue
        # Unknown locality remains null; supplied city is never copied into output.
        location = item.location if item.location_status == "supported" and item.location else None
        if requested and location and requested not in _norm(location):
            continue
        returned.append(Prospect(name=candidate.name, location=location, social_link=list(links.values())))
        seen.add(key)
        if len(returned) >= limit:
            break
    return returned


async def run_mvp_discovery(request: DiscoveryRequest, settings: Settings, client: httpx.AsyncClient, usage: Usage, audit: dict | None = None) -> DiscoveryResponse:
    intent = await understand(request.query, settings, client, usage)
    provider = _provider(settings)
    if not provider:
        from app.services.search_service import DiscoveryUnavailable
        raise DiscoveryUnavailable("No discovery source is currently available")
    queries = discovery_queries(intent)
    outcomes = await asyncio.gather(*(_search(provider, query, settings, client, usage) for query in queries))
    hits = [hit for outcome in outcomes for hit in outcome.hits]
    usage.source_hits += len(hits)
    sources, discarded = _to_sources(hits)
    if audit is not None:
        audit["search_attempts"] = [{"query": outcome.query, "status": "error" if outcome.error else "completed",
                                     "error_category": outcome.error, "provider_hits": len(outcome.hits)}
                                    for outcome in outcomes]
        audit["source_filtering"] = {"provider_hits": len(hits), "accepted_sources": len(sources),
                                     "discarded": discarded}
    if outcomes and all(outcome.error for outcome in outcomes):
        from app.services.search_service import DiscoveryUnavailable
        raise DiscoveryUnavailable("No discovery source is currently available")
    if not sources:
        if audit is not None:
            audit.update({"intent": intent.model_dump(), "queries": queries, "sources": [], "candidates": [], "returned": 0,
                          "metrics": usage.as_log()})
        return DiscoveryResponse(query=request.query, total_prospects=0, prospects=[])
    extraction_sources = _analysis_sources(sources)
    extracted_raw = await _json_call("candidate_extraction", EXTRACTION_PROMPT, EXTRACTION_SCHEMA,
                                     {"query": request.query, "intent": intent.model_dump(), "sources": _sources_payload(extraction_sources)},
                                     settings, client, usage, audit)
    if extracted_raw is None:
        raise LLMUnavailable("Candidate extraction provider unavailable")
    try:
        candidates = _valid_extraction(ExtractedPeople.model_validate(extracted_raw or {}), extraction_sources)
    except ValidationError:
        candidates = []
    if not candidates:
        if audit is not None:
            audit.update({"intent": intent.model_dump(), "queries": queries, "sources": _sources_payload(sources),
                          "candidates": [], "returned": 0, "metrics": usage.as_log()})
        return DiscoveryResponse(query=request.query, total_prospects=0, prospects=[])
    # At most three person-specific profile searches; all URLs stay as retrieved sources.
    enrichment_outcomes = await asyncio.gather(*(_search(provider, query, settings, client, usage) for query in _profile_queries(candidates, intent)))
    enrichment_hits = [hit for outcome in enrichment_outcomes for hit in outcome.hits]
    usage.source_hits += len(enrichment_hits)
    # Rebuild the complete source collection once so source ids are unique and
    # stable across discovery and enrichment evidence.
    sources, enrichment_discarded = _to_sources([*hits, *enrichment_hits])
    if audit is not None:
        audit["search_attempts"].extend({"query": outcome.query, "stage": "profile_enrichment",
                                          "status": "error" if outcome.error else "completed",
                                          "error_category": outcome.error, "provider_hits": len(outcome.hits)}
                                         for outcome in enrichment_outcomes)
        audit["source_filtering"]["enrichment_discarded"] = enrichment_discarded
    await _first_party_links(candidates, sources, settings, client, usage)
    final_sources = _analysis_sources(sources, {source_id for candidate in candidates for source_id in candidate.source_ids}, candidates)
    final_raw = await _json_call("final_evidence_analysis", FINAL_PROMPT, FINAL_SCHEMA,
                                 {"query": request.query, "intent": intent.model_dump(), "candidates": [item.model_dump() for item in candidates], "sources": _sources_payload(final_sources)},
                                 settings, client, usage, audit)
    if final_raw is None:
        raise LLMUnavailable("Final evidence-analysis provider unavailable")
    try:
        prospects = _finalize(FinalPeople.model_validate(final_raw or {}), candidates, final_sources, intent, settings.max_prospects)
    except ValidationError:
        prospects = []
    if audit is not None:
        audit.update({"intent": intent.model_dump(), "queries": queries, "sources": _sources_payload(sources),
                      "candidates": [item.model_dump() for item in candidates], "returned": len(prospects), "metrics": usage.as_log()})
    return DiscoveryResponse(query=request.query, total_prospects=len(prospects), prospects=prospects)
