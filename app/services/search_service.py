"""Adaptive, bounded multi-platform orchestration.

A third-party Google SERP API discovers public results. Indexed platform profiles do
NOT imply permission to scrape those services. YouTube is an official API source.
"""
import asyncio
import logging
import re
import httpx
from app.config import Settings
from app.schemas import AccountEvidence, Assertion, QueryIntent, SourceHit, Candidate, Platform, ProfileEvidence
from app.services.usage import Usage
from app.services.query_service import biography_query, business_location_query, discovery_routes, identity_enrichment_queries, make_queries, recovery_query, should_search_youtube, verification_queries, search_component
from app.services.controller_service import evidence_strength, has_named_owner_business, investigation_priority
from app.services.relevance_service import metadata_cross_links, supports_candidate, targeted_profile_decision, targeted_profile_evidence
from app.services.evidence_service import (biography_url_matches_name, classify_source, collect_evidence_candidates,
                                           attach_business_location_hits, extract_assertions, named_people, needs_business_location,
                                           qualification_outcomes, qualifies)
from app.services.relevance_service import norm
from app.services.profile_extractor import extract_first_party_links, is_first_party_site, public_page_document
from app.utils.safe_fetch import fetch_public_html, FetchUnavailable, UnsafeURL
from app.utils.urls import canonical_url, platform_for_url
from app.platforms import serper, brave, youtube, serpapi_ai
from app.platforms.serper import ProviderError

log = logging.getLogger(__name__)

class DiscoveryUnavailable(RuntimeError):
    pass


def _ai_lead_context(lead: serpapi_ai.AICandidate, intent: QueryIntent) -> tuple[str | None, str | None, str | None]:
    """Read unverified lead context only to make an independent search specific."""
    text = lead.discovery_text
    business_match = re.search(r"(?:restaurant\(s\)|restaurants?)\s*:\s*(.+?)(?=\s+(?:Explicit |Ownership|Supporting |Personal )|$)", text, re.I)
    raw_business = business_match.group(1).strip() if business_match else ""
    if re.match(r"^(?:Explicit|Ownership|Supporting|Personal)\b", raw_business, re.I):
        raw_business = ""
    business, location_context = raw_business, None
    parenthetical = re.fullmatch(r"(.+?)\s*\(([^()]*)\)\s*", raw_business)
    if parenthetical:
        name_part, detail = parenthetical.group(1).strip(), parenthetical.group(2).strip()
        location_terms = {norm(value) for value in (intent.location.city, intent.location.state, intent.location.country)
                          if value} | {"location", "locations", "branch", "branches", "beach", "district", "downtown"}
        detail_words = set(norm(detail).split())
        # Parentheses remain part of a name unless they visibly describe the
        # requested geography or operating locations.
        if detail_words & location_terms or any(term and term in norm(detail) for term in location_terms):
            business, location_context = name_part, detail
    business = search_component(business) if business else None
    relationship = next((term for term in ("co-founder", "founder", "owner")
                         if re.search(rf"\b{re.escape(term)}\b", text, re.I)), None)
    return business or None, location_context, relationship


def _broader_ai_lead_query(name: str, topic: str, place: str) -> str:
    """One bounded retry that drops an over-specific business phrase, not evidence rules."""
    broad_topic = re.sub(r"\b(?:owners?|founders?|co[- ]?founders?|proprietors?)\b", "", topic, flags=re.I)
    broad_topic = search_component(broad_topic) or topic
    return " ".join(part for part in (f'"{search_component(name)}"', f'"{broad_topic}"', f'"{place}"') if part)


def _ai_lead_verification_queries(lead: serpapi_ai.AICandidate, intent: QueryIntent) -> tuple[str, str, str | None, str | None, str | None]:
    """Return the targeted and one permitted broad fallback query."""
    place = search_component(intent.location.city or intent.location.country)
    topic = search_component(intent.search_terms[0])
    business, location_context, relationship = _ai_lead_context(lead, intent)
    targeted = " ".join(part for part in (
        f'"{search_component(lead.name)}"', f'"{business}"' if business else f'"{topic}"', f'"{place}"',
    ) if part)
    return targeted, _broader_ai_lead_query(lead.name, topic, place), business, location_context, relationship


def identity_search_ready(candidate: Candidate) -> bool:
    """Permit a small account search for a named, source-backed provisional person."""
    if candidate.kind != "individual" or candidate.source_type == "social_profile":
        return candidate.state == "QUALIFIED"
    if candidate.source_type not in {"biography", "article", "company_website", "social_post", "unknown"}:
        return False
    return any(
        assertion.relationship in {"founded", "owns", "interested_in"}
        and norm(candidate.name) in norm(assertion.evidence_span)
        and assertion.confidence == "independent"
        for assertion in candidate.assertions
    )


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
                        usage: Usage, terms: list[tuple[str, str]], audit: dict | None = None,
                        stage: str = "discovery") -> tuple[list[SourceHit], bool]:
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
    for (platform, query), result in zip(terms, results):
        if audit is not None:
            audit.setdefault("search_attempts", []).append({"stage": stage, "platform": platform,
                "query": query, "hits": len(result) if isinstance(result, list) else 0,
                "status": "error" if isinstance(result, BaseException) else "completed"})
        if isinstance(result, BaseException):
            usage.errors.append(provider.__name__.split(".")[-1] + ":error")
        else:
            available = True
            hits.extend(result)
    return hits, available


async def verify_ai_leads(leads: list[serpapi_ai.AICandidate], intent: QueryIntent, settings: Settings,
                          client: httpx.AsyncClient, usage: Usage, audit: dict | None = None) -> list[SourceHit]:
    """Use at most two ordinary search calls to turn AI names into source evidence."""
    provider = chosen_provider(settings)
    if not provider:
        return []
    hits: list[SourceHit] = []
    for position, lead in enumerate(leads[:2], start=1):
        if usage.search_calls >= usage.max_search_calls:
            break
        query, fallback_query, business, location_context, relationship = _ai_lead_verification_queries(lead, intent)
        # Discovery text remains unverified. It only selects a more useful
        # independent search than the generic audience label.
        attempt = {"stage": "ai_lead_verification", "candidate": lead.name, "query": query,
                   "lead_business_context": business, "lead_location_context": location_context,
                   "lead_relationship_context": relationship}
        if audit is not None:
            audit.setdefault("ai_lead_selection", []).append({
                "candidate": lead.name,
                "selected": True,
                "reason": "unverified_named_ai_lead_within_bounded_verification_limit",
                "position": position,
            })
            audit.setdefault("search_attempts", []).append(attempt)
        try:
            results = await provider.search(query, settings, client, usage)
        except ProviderError as exc:
            usage.errors.append(provider.__name__.split(".")[-1] + ":ai_lead_verification_error")
            attempt.update({"status": "error", "hits": 0, "error_category": str(exc)})
            continue
        attempt.update({"status": "completed", "hits": len(results)})
        hits.extend(results)
        if results or usage.search_calls >= usage.max_search_calls:
            continue
        fallback = {"stage": "ai_lead_verification_fallback", "candidate": lead.name,
                    "query": fallback_query, "reason": "targeted_query_returned_zero_hits"}
        if audit is not None:
            audit.setdefault("search_attempts", []).append(fallback)
        try:
            fallback_results = await provider.search(fallback_query, settings, client, usage)
        except ProviderError as exc:
            usage.errors.append(provider.__name__.split(".")[-1] + ":ai_lead_verification_fallback_error")
            fallback.update({"status": "error", "hits": 0, "error_category": str(exc)})
            continue
        fallback.update({"status": "completed", "hits": len(fallback_results)})
        hits.extend(fallback_results)
    return hits


async def fetch_first_party(candidates: list[Candidate], intent: QueryIntent, settings: Settings,
                            client: httpx.AsyncClient, usage: Usage, audit: dict | None = None) -> None:
    websites = [c for c in candidates if c.source_type in {"biography", "company_website"}
                and is_first_party_site(c) and (c.state == "QUALIFIED" or c.assertions)]
    websites.sort(key=lambda c: (bool(c.profiles), c.state != "QUALIFIED",
                                 c.source_type != "biography", c.location_bucket != "A"))
    if audit is not None:
        audit["eligible_website_candidates"] = [c.identity for c in websites]
    websites = websites[:max(0, settings.max_site_fetches - usage.website_fetches)]
    limiter = asyncio.Semaphore(3)

    async def enrich(c: Candidate):
        async with limiter:
            usage.website_fetches += 1
            try:
                html = await fetch_public_html(c.anchor_url, client, timeout=min(settings.request_timeout, 6))
                doc = public_page_document(html, c.anchor_url, c.source_type)
                claims = next((claims for entity, claims in extract_assertions(doc, intent)
                               if entity.name == c.name), [])
                place = intent.location.city or intent.location.country
                if c.company and place:
                    operating = re.search(
                        rf"\b{re.escape(c.company)}\b.{{0,70}}\b(?:operates|based|located|operating|in)\s+(?:in\s+)?{re.escape(place)}\b",
                        doc.text, re.I)
                    if operating:
                        business = next((entity.identity for entity in c.entities if entity.kind == "business"),
                                        c.anchor_url + "#business")
                        claims.append(Assertion(subject=business, relationship="business_operates_in",
                            object=place, evidence_span=operating.group(0), source_url=doc.url,
                            confidence="independent"))
                known_claims = {(a.relationship, a.object, a.evidence_span) for a in c.assertions}
                c.assertions.extend(a for a in claims if (a.relationship, a.object, a.evidence_span) not in known_claims)
                if c.state == "POTENTIAL" and qualifies(c, intent):
                    c.state = "QUALIFIED"
                    usage.accepted_candidates += 1
                person_place = next((a for a in claims if a.relationship == "person_based_in"), None)
                business_place = next((a for a in claims if a.relationship == "business_operates_in"), None)
                if person_place:
                    c.location, c.location_bucket = person_place.object, "A"
                    c.location_source_url = person_place.source_url
                elif business_place and c.location_bucket == "C":
                    c.location_bucket = "B"
                evidence = extract_first_party_links(html, c.anchor_url, c)
                seen = {p.url for p in c.profiles}
                for profile in evidence.profiles:
                    if profile.url not in seen:
                        c.profiles.append(profile)
                        seen.add(profile.url)
                        usage.identity_links_accepted += 1
                        if audit is not None:
                            audit.setdefault("profile_decisions", []).append({"candidate": c.identity,
                                "url": profile.url, "decision": "accepted_first_party_page",
                                "source_url": c.anchor_url})
                for item in evidence.contacts:
                    c.profiles.append(ProfileEvidence(platform=item.platform, url=item.link,
                        source_url=c.anchor_url, level="E3", account_type=c.kind,
                        note="Explicit contact URI on first-party page"))
                if audit is not None:
                    audit.setdefault("website_fetches", []).append({"candidate": c.identity,
                        "url": c.anchor_url, "status": "fetched", "assertions": len(claims),
                        "profiles": len(evidence.profiles), "contacts": len(evidence.contacts)})
            except (UnsafeURL, FetchUnavailable) as exc:
                category = "unsafe_url" if isinstance(exc, UnsafeURL) else str(exc)
                usage.errors.append("first_party_fetch:" + category)
                if audit is not None:
                    audit.setdefault("website_fetches", []).append({"candidate": c.identity,
                        "url": c.anchor_url, "status": "failed", "error_category": category})

    if websites:
        await asyncio.gather(*(enrich(c) for c in websites))


async def enrich_candidate_accounts(candidates: list[Candidate], intent: QueryIntent, settings: Settings,
                                    client: httpx.AsyncClient, usage: Usage, audit: dict | None = None,
                                    skip_identities: set[str] | None = None) -> None:
    """Use remaining search budget only to fill accounts for the best known people."""
    provider = chosen_provider(settings)
    if not provider or usage.search_calls >= usage.max_search_calls:
        return
    skip_identities = skip_identities or set()
    shortlisted = sorted((c for c in candidates if c.identity not in skip_identities and identity_search_ready(c)
                          and evidence_strength(c) in {"STRONG", "POTENTIAL"}),
                         key=lambda c: (evidence_strength(c) != "STRONG", bool(c.profiles), c.state != "QUALIFIED",
                                        c.location_bucket not in {"A", "B"}, -len(c.assertions)))[:2]
    enrichment_calls_left = min(3, usage.max_search_calls - usage.search_calls)
    for candidate in shortlisted:
        independent_interest = any(a.relationship == "interested_in" and a.confidence == "independent"
                                   for a in candidate.assertions)
        if not candidate.company and not independent_interest:
            if usage.search_calls >= usage.max_search_calls or enrichment_calls_left <= 0:
                return
            usage.platform_attempts.add("Biography")
            query = biography_query(candidate.name, intent)
            attempt = {"stage": "biography", "candidate": candidate.identity, "query": query}
            if audit is not None:
                audit.setdefault("search_attempts", []).append(attempt)
            enrichment_calls_left -= 1
            try:
                hits = await provider.search(query, settings, client, usage)
            except ProviderError:
                usage.errors.append(provider.__name__.split(".")[-1] + ":biography_error")
                attempt.update({"status": "error", "hits": 0})
                continue
            attempt.update({"status": "completed", "hits": len(hits)})
            usage.source_hits += len(hits)
            if audit is not None:
                audit.setdefault("biography_hits", []).extend(hit.model_dump(mode="json") for hit in hits)
            for hit in hits:
                if not supports_candidate(hit, candidate, intent):
                    continue
                doc = classify_source(hit)
                if doc:
                    matches = extract_assertions(doc, intent)
                    for entity, claims in matches:
                        if entity.name == candidate.name:
                            candidate.assertions.extend(claims)
                            role = next((a for a in claims if a.relationship in {"founded", "owns"}), None)
                            if role and role.object != intent.search_terms[0]:
                                candidate.company = role.object
                links = metadata_cross_links(hit, candidate, intent)
                known = {p.url for p in candidate.profiles}
                for link in links:
                    if link.url not in known:
                        candidate.profiles.append(link)
                        known.add(link.url)
                        usage.identity_links_accepted += 1
                        if audit is not None:
                            audit.setdefault("profile_decisions", []).append({"candidate": candidate.identity,
                                "url": link.url, "decision": "accepted_first_party_metadata",
                                "source_url": link.source_url})
                if (usage.website_fetches < settings.max_site_fetches
                        and platform_for_url(hit.url, "individual") == Platform.google):
                    usage.website_fetches += 1
                    try:
                        html = await fetch_public_html(hit.url, client, timeout=min(settings.request_timeout, 6))
                        evidence = extract_first_party_links(html, hit.url, candidate)
                        for link in evidence.profiles:
                            if link.url not in known:
                                candidate.profiles.append(link)
                                known.add(link.url)
                                usage.identity_links_accepted += 1
                        for contact in evidence.contacts:
                            if contact.link not in known:
                                candidate.profiles.append(ProfileEvidence(platform=contact.platform, url=contact.link,
                                    source_url=canonical_url(hit.url), level="E3", account_type="individual",
                                    note="Published on named biography"))
                                known.add(contact.link)
                    except (UnsafeURL, FetchUnavailable):
                        usage.errors.append("biography_fetch_unavailable")
                break
            # A source-backed provisional candidate may still use targeted
            # profile searches. The identity matcher, not this gate, decides
            # whether the returned account supplies missing evidence.
        existing = {p.platform.value for p in candidate.profiles}
        queries = identity_enrichment_queries(candidate.name, intent, existing, candidate.company,
                                               candidate.location if candidate.location_bucket == "A" else None)
        # Two account checks per person avoid spending the remaining budget on broad discovery.
        for platform, query in queries[:2]:
            if usage.search_calls >= usage.max_search_calls or enrichment_calls_left <= 0:
                return
            usage.platform_attempts.add(platform)
            attempt = {"stage": "profile", "candidate": candidate.identity,
                "platform": platform, "query": query}
            if audit is not None:
                audit.setdefault("search_attempts", []).append(attempt)
            enrichment_calls_left -= 1
            try:
                hits = await provider.search(query, settings, client, usage)
            except ProviderError:
                usage.errors.append(provider.__name__.split(".")[-1] + ":identity_enrichment_error")
                attempt.update({"status": "error", "hits": 0})
                continue
            attempt.update({"status": "completed", "hits": len(hits)})
            usage.source_hits += len(hits)
            if audit is not None:
                audit.setdefault("enrichment_hits", []).extend(hit.model_dump(mode="json") for hit in hits)
            known = {p.url for p in candidate.profiles}
            for hit in hits:
                evidence, reason = targeted_profile_decision(hit, candidate, intent)
                if evidence and evidence.url not in known:
                    candidate.profiles.append(evidence)
                    known.add(evidence.url)
                    usage.identity_links_accepted += 1
                    doc = classify_source(hit)
                    if doc:
                        claims = next((items for entity, items in extract_assertions(doc, intent)
                                       if entity.name == candidate.name), [])
                        existing_claims = {(a.relationship, a.object, a.evidence_span) for a in candidate.assertions}
                        candidate.assertions.extend(a for a in claims if (a.relationship, a.object, a.evidence_span) not in existing_claims)
                    if candidate.state == "POTENTIAL" and qualifies(candidate, intent):
                        candidate.state = "QUALIFIED"
                        usage.accepted_candidates += 1
                        if audit is not None:
                            audit.setdefault("verification_decisions", []).append({
                                "candidate": candidate.identity,
                                "url": hit.url,
                                "decision": "qualified",
                            })
                    decision = "accepted"
                elif platform_for_url(hit.url, "individual"):
                    usage.identity_links_rejected += 1
                    decision = "already_known_profile" if evidence else reason
                else:
                    decision = reason
                if audit is not None:
                    audit.setdefault("profile_decisions", []).append({"candidate": candidate.identity,
                        "url": hit.url, "decision": decision, "source_query": query})
            # Once an attributable account exists, a business-location lookup
            # is more valuable than a second platform query for an owner request.
            if candidate.profiles and needs_business_location(candidate, intent):
                break


async def verify_business_locations(candidates: list[Candidate], intent: QueryIntent, settings: Settings,
                                    client: httpx.AsyncClient, usage: Usage, audit: dict | None = None,
                                    existing_hits: list[SourceHit] | None = None) -> None:
    """Spend at most one remaining request on an owner business's operation place."""
    provider = chosen_provider(settings)
    if not provider or usage.search_calls >= usage.max_search_calls:
        return
    # Existing discovery results are free evidence.  Only spend a provider call
    # if they do not already establish the business's requested operation city.
    for candidate in candidates:
        if candidate.kind != "individual" or not candidate.profiles:
            continue
        reused = attach_business_location_hits(candidate, existing_hits or [], intent)
        if candidate.state == "POTENTIAL" and qualifies(candidate, intent):
            candidate.state = "QUALIFIED"
            usage.accepted_candidates += 1
        if reused and audit is not None:
            audit.setdefault("business_location_decisions", []).append({
                "candidate": candidate.identity, "accepted_source_urls": reused,
                "decision": "qualified" if candidate.state == "QUALIFIED" else
                            "reused_business_location_evidence_insufficient",
                "evidence_origin": "existing_search_hit",
            })
    targets = sorted((candidate for candidate in candidates if candidate.kind == "individual"
                      and candidate.profiles and needs_business_location(candidate, intent)
                      and evidence_strength(candidate) in {"STRONG", "POTENTIAL"}),
                     key=lambda candidate: (-candidate.score, -len(candidate.assertions)))[:1]
    for candidate in targets:
        query = business_location_query(candidate.company or "", intent)
        attempt = {"stage": "business_location", "candidate": candidate.identity,
                   "business": candidate.company, "query": query}
        if audit is not None:
            audit.setdefault("search_attempts", []).append(attempt)
        try:
            hits = await provider.search(query, settings, client, usage)
        except ProviderError as exc:
            usage.errors.append(provider.__name__.split(".")[-1] + ":business_location_error")
            attempt.update({"status": "error", "hits": 0, "error_category": str(exc)})
            return
        attempt.update({"status": "completed", "hits": len(hits)})
        usage.source_hits += len(hits)
        if audit is not None:
            audit.setdefault("business_location_hits", []).extend(hit.model_dump(mode="json") for hit in hits)
        accepted = attach_business_location_hits(candidate, hits, intent)
        if candidate.state == "POTENTIAL" and qualifies(candidate, intent):
            candidate.state = "QUALIFIED"
            usage.accepted_candidates += 1
        if audit is not None:
            audit.setdefault("business_location_decisions", []).append({
                "candidate": candidate.identity, "accepted_source_urls": accepted,
                "decision": "qualified" if candidate.state == "QUALIFIED" else
                            "no_verified_business_operation_in_requested_location",
            })


async def verify_potential_candidates(candidates: list[Candidate], intent: QueryIntent, settings: Settings,
                                      client: httpx.AsyncClient, usage: Usage, audit: dict | None = None) -> set[str]:
    """Give the most promising indexed people a small, bounded second evidence pass."""
    provider = chosen_provider(settings)
    no_progress: set[str] = set()
    if not provider:
        return no_progress
    # Account lookup runs first, so verification uses only the remaining budget.
    potentials = sorted((c for c in candidates if c.state == "POTENTIAL" and c.kind == "individual"
                         and evidence_strength(c) in {"STRONG", "POTENTIAL"}
                         and not any(re.fullmatch(r"[A-Z]\.", part) for part in c.name.split())),
                        key=lambda c: (evidence_strength(c) != "STRONG", -c.score, -len(c.assertions),
                                       not bool(c.company), c.location_bucket == "C"))[:2]
    for candidate in potentials:
        made_progress = False
        for platform, query in verification_queries(candidate.name, intent, candidate.company)[:1]:
            if usage.search_calls >= usage.max_search_calls:
                return no_progress
            usage.platform_attempts.add(platform)
            usage.verification_attempts += 1
            attempt = {"stage": "verification", "candidate": candidate.identity,
                "query": query, "platform": platform}
            if audit is not None:
                audit.setdefault("search_attempts", []).append(attempt)
            try:
                hits = await provider.search(query, settings, client, usage)
            except ProviderError as exc:
                usage.errors.append(provider.__name__.split(".")[-1] + ":verification_error")
                # The provider emits a bounded category (timeout, http_NNN,
                # network_error, invalid_response, or configuration_error),
                # never a response body or credential.
                attempt.update({"status": "error", "hits": 0, "error_category": str(exc)})
                continue
            attempt.update({"status": "completed", "hits": len(hits)})
            usage.source_hits += len(hits)
            for hit in hits:
                if audit is not None:
                    audit.setdefault("verification_hits", []).append(hit.model_dump(mode="json"))
                matched_account, account_reason = targeted_profile_decision(hit, candidate, intent)
                source_supports = supports_candidate(hit, candidate, intent)
                if not source_supports and not matched_account:
                    if audit is not None:
                        audit.setdefault("verification_decisions", []).append({"candidate": candidate.identity,
                            "url": hit.url, "decision": account_reason if account_reason != "not_individual_profile"
                            else "not_candidate_specific_evidence"})
                    continue
                if source_supports or matched_account:
                    made_progress = True
                    doc = classify_source(hit)
                    matches = extract_assertions(doc, intent) if doc else []
                    matched = next((claims for entity, claims in matches if entity.name == candidate.name), [])
                    if candidate.company and any(a.relationship in {"founded", "owns"}
                            and a.object not in {candidate.company, intent.search_terms[0]} for a in matched):
                        if audit is not None:
                            audit.setdefault("verification_decisions", []).append({"candidate": candidate.identity,
                                "url": hit.url, "decision": "conflicting_company"})
                        continue
                    candidate.assertions.extend(matched)
                    if not qualifies(candidate, intent):
                        if audit is not None:
                            audit.setdefault("verification_decisions", []).append({"candidate": candidate.identity,
                                "url": hit.url, "decision": "relationship_still_insufficient"})
                        continue
                    candidate.state = "QUALIFIED"
                    candidate.role_source_url = canonical_url(hit.url)
                    candidate.role_evidence_type = "self_declared" if candidate.role_source_url == candidate.anchor_url else "independent"
                    usage.accepted_candidates += 1
                    person_place = next((a for a in matched if a.relationship == "person_based_in"), None)
                    business_place = next((a for a in matched if a.relationship == "business_operates_in"), None)
                    if person_place:
                        candidate.location, candidate.location_bucket = person_place.object, "A"
                        candidate.location_source_url = person_place.source_url
                    elif business_place and candidate.location_bucket == "C":
                        candidate.location_bucket = "B"
                    evidence = matched_account
                    if evidence and evidence.url not in {p.url for p in candidate.profiles}:
                        candidate.profiles.append(evidence)
                        usage.identity_links_accepted += 1
                    existing = {p.url for p in candidate.profiles}
                    links = [link for link in metadata_cross_links(hit, candidate, intent) if link.url not in existing]
                    candidate.profiles.extend(links)
                    usage.identity_links_accepted += len(links)
                    if audit is not None:
                        audit.setdefault("verification_decisions", []).append({"candidate": candidate.identity,
                            "url": hit.url, "decision": "qualified"})
                    break
            if candidate.state == "QUALIFIED":
                break
            if not made_progress and candidate.identity:
                no_progress.add(candidate.identity)
    return no_progress


async def discover(intent: QueryIntent, settings: Settings, client: httpx.AsyncClient,
                   usage: Usage, audit: dict | None = None, original_query: str = "") -> list[Candidate]:
    terms = make_queries(intent)
    if audit is not None:
        audit["discovery_routes"] = discovery_routes(intent)
    ai_hits: list[SourceHit] = []
    ai_leads: list[serpapi_ai.AICandidate] = []
    ai_available = False
    if settings.serpapi_api_key:
        try:
            ai_leads, ai_hits = await serpapi_ai.discover(original_query or intent.audience, intent, settings, client, usage, audit)
            ai_available = True
            ai_hits.extend(await verify_ai_leads(ai_leads, intent, settings, client, usage, audit))
        except ProviderError as exc:
            # Only SerpApi's locally generated safe categories reach metrics.
            category = str(exc)
            if not (category in serpapi_ai.SAFE_FAILURES or category.startswith("http_")):
                category = "error"
            usage.errors.append(f"serpapi_ai:{category}")
            if audit is not None:
                audit.setdefault("ai_mode", {}).setdefault("request", {}).setdefault("error_category", category)
    provisional_ai, _ = collect_evidence_candidates(ai_hits, intent)
    # AI names are only leads. Fall back to broad discovery unless independent
    # cited/verified snippets already produced usable source evidence.
    # A source-backed potential created from an AI-lead verification hit is
    # worth processing before spending three broad discovery calls.
    needs_serper_discovery = not provisional_ai
    initial_tasks: list[tuple[str, object]] = []
    if needs_serper_discovery:
        initial_tasks.append(("web", query_sources(intent, settings, client, usage, terms, audit)))
    if settings.youtube_api_key and settings.max_youtube_calls and should_search_youtube(intent):
        usage.platform_attempts.add("YouTube")
        topic = f"{intent.search_terms[0]} {intent.location.city or ''} {intent.location.country or ''}".strip()
        initial_tasks.append(("youtube", youtube.search(topic, settings, client, usage)))
    outputs = await asyncio.gather(*(task for _, task in initial_tasks), return_exceptions=True) if initial_tasks else []
    all_hits: list[SourceHit] = list(ai_hits)
    alive = ai_available
    for (source, _), output in zip(initial_tasks, outputs):
        if source == "web":
            if isinstance(output, BaseException):
                usage.errors.append("web_discovery:error")
            else:
                hits, available = output
                alive |= available
                all_hits.extend(hits)
        elif isinstance(output, BaseException):
            usage.errors.append("youtube:error")
        else:
            alive = True
            all_hits.extend(output)
    if not alive:
        raise DiscoveryUnavailable("No discovery source is currently available")

    provisional, _ = collect_evidence_candidates(all_hits, intent)
    if not any(c.state == "QUALIFIED" for c in provisional) and usage.search_calls < usage.max_search_calls - 3:
        extra, _ = await query_sources(intent, settings, client, usage, [recovery_query(intent)], audit, "recovery")
        all_hits.extend(extra)
    usage.source_hits = len(all_hits)
    if audit is not None:
        audit["source_hits"] = [hit.model_dump() for hit in all_hits]
    candidates, documents = collect_evidence_candidates(all_hits, intent, usage)
    generic_owner_candidates = [candidate for candidate in candidates
                                if not has_named_owner_business(candidate, intent)]
    weak = [candidate for candidate in candidates
            if evidence_strength(candidate) == "WEAK" or candidate in generic_owner_candidates]
    candidates = [candidate for candidate in candidates if candidate not in weak]
    if weak:
        usage.rejected_candidates["weak_evidence"] = usage.rejected_candidates.get("weak_evidence", 0) + len(weak)
    if generic_owner_candidates:
        usage.rejected_candidates["owner_business_not_named"] = (
            usage.rejected_candidates.get("owner_business_not_named", 0) + len(generic_owner_candidates))
    for candidate in candidates:
        candidate.score = investigation_priority(candidate, intent)
    if audit is not None:
        for lead in ai_leads[:2]:
            matched = [candidate for candidate in candidates if norm(candidate.name) == norm(lead.name)]
            audit.setdefault("ai_lead_handoff", []).append({
                "candidate": lead.name,
                "person_key": "person:" + norm(lead.name).replace(" ", "-"),
                "candidate_created": bool(matched),
                "candidate_states": [candidate.state for candidate in matched],
                "source_urls": [candidate.anchor_url for candidate in matched],
                "reason": "independent_source_assertions_extracted" if matched
                else "no_independent_person_specific_relationship_extracted",
            })
        verification_queries_by_name = {
            item.get("candidate"): item.get("query") for item in audit.get("search_attempts", [])
            if item.get("stage") == "ai_lead_verification"
        }
        for lead in ai_leads[:2]:
            lead_hits = [hit for hit in all_hits
                         if hit.search_query == verification_queries_by_name.get(lead.name)]
            records = []
            for hit in lead_hits[:settings.max_search_results]:
                document = classify_source(hit)
                extracted = extract_assertions(document, intent) if document else []
                matching_assertions = [assertion for entity, assertions in extracted
                                       if norm(entity.name) == norm(lead.name) for assertion in assertions]
                candidate_ids = [candidate.identity for candidate in candidates
                                 if norm(candidate.name) == norm(lead.name)
                                 and candidate.anchor_url == (document.url if document else canonical_url(hit.url))]
                if document and not biography_url_matches_name(document, lead.name):
                    decision = "biography_url_name_mismatch"
                elif matching_assertions:
                    decision = "candidate_created" if candidate_ids else "assertion_not_retained"
                elif document and norm(lead.name) in norm(document.title + " " + document.text):
                    decision = "no_person_specific_assertion"
                else:
                    decision = "not_candidate_specific"
                records.append({
                    "url": hit.url, "title": hit.title[:300], "snippet": hit.snippet[:800],
                    "source_type": document.source_type if document else "invalid",
                    "extracted_person": lead.name if matching_assertions else None,
                    "business": next((assertion.object for assertion in matching_assertions
                                      if assertion.relationship in {"founded", "owns"}), None),
                    "assertions": [assertion.relationship for assertion in matching_assertions],
                    "candidate_ids": candidate_ids, "decision": decision,
                })
            audit.setdefault("ai_lead_evidence", []).append({"candidate": lead.name, "records": records})
        audit["source_documents"] = [doc.model_dump(mode="json") for doc in documents]
        audit["extracted_assertions"] = [claim.model_dump(mode="json") for candidate in candidates for claim in candidate.assertions]
        audit["stages"] = {"discovery_hits": len(all_hits), "documents": len(documents),
            "named_individuals": sum(len(named_people(doc)) for doc in documents),
            "role_or_interest_candidates": sum(any(a.relationship in {"founded", "owns", "works_as", "interested_in"}
                                                 for a in c.assertions) for c in candidates),
            "location_evidence_candidates": sum(any(a.relationship in {"person_based_in", "business_operates_in"}
                                                  for a in c.assertions) for c in candidates),
            "pending_before_verification": sum(c.state == "POTENTIAL" for c in candidates)}
        audit["source_decisions"] = [{"url": doc.url, "source_type": doc.source_type,
            "names": named_people(doc), "decision": ("candidate_extracted" if any(c.anchor_url == doc.url for c in candidates)
            else "no_named_person" if not named_people(doc) else "no_supported_role_or_interest")}
            for doc in documents]
    for candidate in candidates:
        existing = {profile.url for profile in candidate.profiles}
        for hit in all_hits:
            for link in metadata_cross_links(hit, candidate, intent):
                if link.url not in existing:
                    candidate.profiles.append(link)
                    existing.add(link.url)
                    usage.identity_links_accepted += 1
                    if audit is not None:
                        audit.setdefault("profile_decisions", []).append({"candidate": candidate.identity,
                            "url": link.url, "decision": "accepted_first_party_metadata",
                            "source_url": link.source_url})
        if candidate.kind == "individual" and candidate.state == "QUALIFIED" and candidate.company:
            for hit in all_hits:
                evidence = targeted_profile_evidence(hit, candidate, intent)
                if evidence and evidence.url not in existing:
                    candidate.profiles.append(evidence)
                    existing.add(evidence.url)
                    usage.identity_links_accepted += 1
                    if audit is not None:
                        audit.setdefault("profile_decisions", []).append({"candidate": candidate.identity,
                            "url": evidence.url, "decision": "accepted_matching_metadata",
                            "source_url": evidence.source_url})
    await fetch_first_party(candidates, intent, settings, client, usage, audit)
    for candidate in candidates:
        candidate.score = investigation_priority(candidate, intent)
    if audit is not None:
        audit["candidate_priorities"] = [{"identity": c.identity, "score": c.score, "strength": evidence_strength(c), "state": c.state}
                                         for c in sorted(candidates, key=lambda c: c.score, reverse=True)]
    # Preserve the remaining provider budget for person-specific account lookup;
    # do not spend it repeatedly trying to strengthen weak candidates.
    all_candidates = candidates
    await enrich_candidate_accounts(all_candidates, intent, settings, client, usage, audit)
    await verify_business_locations(all_candidates, intent, settings, client, usage, audit, all_hits)
    await verify_potential_candidates(all_candidates, intent, settings, client, usage, audit)
    candidates = [candidate for candidate in all_candidates if candidate.state == "QUALIFIED"]
    for candidate in candidates:
        candidate.score = (len({a.source_url for a in candidate.assertions}) * 2
                           + (3 if candidate.location_bucket == "A" else 1 if candidate.location_bucket == "B" else 0)
                           + sum(3 if p.level == "E3" else 1 for p in candidate.profiles))
    for candidate in candidates:
        candidate.accounts = [AccountEvidence(url=profile.url, platform=profile.platform,
            owner=candidate.identity or candidate.anchor_url, source_url=profile.source_url,
            attribution=("indexed_profile" if profile.level == "E2" else
                         "first_party_link" if candidate.source_type == "social_profile" else
                         "authoritative_biography")) for profile in candidate.profiles
            if profile.platform in {Platform.linkedin, Platform.x, Platform.instagram,
                                    Platform.youtube, Platform.facebook, Platform.threads}]
    if audit is not None:
        audit["qualified_candidates"] = [candidate.model_dump(mode="json") for candidate in candidates]
        verified_identities = {item["candidate"] for item in audit.get("search_attempts", [])
                               if item["stage"] == "verification"}
        later_hits = [SourceHit.model_validate(item) for key in ("verification_hits", "biography_hits", "enrichment_hits")
                      for item in audit.get(key, [])]
        later_documents = [doc for hit in later_hits if (doc := classify_source(hit))]
        account_urls = {canonical_url(hit.url) for hit in [*all_hits, *later_hits]
                        if platform_for_url(hit.url, "individual") not in {None, Platform.google}}
        account_urls.update(p.url for c in all_candidates for p in c.profiles
                            if p.platform not in {Platform.google, Platform.email, Platform.phone, Platform.whatsapp})
        selected_ai_names = {norm(lead.name) for lead in ai_leads[:2]}
        audit["stages"].update({"qualified_after_verification": len(candidates),
            "total_source_hits": usage.source_hits,
            "documents_processed_total": len(documents) + len(later_documents)
                + sum(item["status"] == "fetched" for item in audit.get("website_fetches", [])),
            "named_individual_mentions_total": sum(len(named_people(doc)) for doc in [*documents, *later_documents]),
            "profile_search_candidates": len({item["candidate"] for item in audit.get("search_attempts", [])
                                               if item["stage"] == "profile"}),
            "potential_accounts_found": len(account_urls),
            "accounts_accepted": usage.identity_links_accepted,
            "accounts_rejected": usage.identity_links_rejected,
            "qualified_with_profile": sum(bool(c.profiles) for c in candidates)})
        audit["candidate_decisions"] = [{"identity": c.identity, "name": c.name,
            "source_url": c.anchor_url, "source_type": c.source_type,
            "state": c.state, "profile_count": len(c.profiles),
            "qualification": qualification_outcomes(c, intent),
            "reason": ("returned_eligible" if c.state == "QUALIFIED" and c.profiles
                       else "qualified_but_no_attributed_profile" if c.state == "QUALIFIED"
                       else "ai_lead_pending_missing_location_or_attributable_profile"
                       if norm(c.name) in selected_ai_names
                       else "insufficient_relationship_evidence_after_verification"
                       if c.identity in verified_identities else "not_selected_for_verification")}
            for c in all_candidates]
    return candidates
