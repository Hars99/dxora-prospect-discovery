"""Conservative, deterministic prospect qualification from public metadata."""
import re
import unicodedata
from html import unescape
from urllib.parse import urlsplit

from app.schemas import Candidate, Platform, ProfileEvidence, QueryIntent, SourceHit
from app.utils.urls import HOSTS, canonical_url, known_domain, platform_for_url

BAD_NAMES = {"home", "login", "profile", "search", "sign up", "sign in", "not found", "pages", "directory"}
OWNER_SIGNALS = {"owner", "founder", "co-founder", "cofounder", "ceo", "principal", "proprietor", "restaurantier"}
FAN_SIGNALS = {"fan", "fans", "lover", "lovers", "enthusiast", "enthusiasts", "supporter", "supporters"}
# Page-type concepts rather than a blacklist of individual results.
NON_PERSON_CONCEPTS = {"community", "network", "house", "program", "mentorship", "directory", "listing", "rankings", "ranking", "guide", "resources", "events", "conference", "association", "collective", "incubator", "accelerator", "newsletter", "podcast", "magazine", "club", "sports", "football", "cricket", "copyright"}
BUSINESS_CONCEPTS = {"agency", "restaurant", "cafe", "studio", "solutions", "consulting", "services", "company", "limited", "ltd", "llc", "inc"}
ARTICLE_CONCEPTS = {"top", "best", "how", "why", "what", "news", "article", "blog", "report", "list"}
ORGANIZATION_SUFFIXES = {"group", "holdings", "foundation", "association", "institute", "university", "collective", "network", "ventures"}
LOCATION_VERBS = r"(?:based|located|living|lives|resident|working|works|operating)\s+(?:in|from|at)"


def identity_text(value: str) -> str:
    """Remove invisible format controls while retaining letters and accents."""
    return "".join(char for char in unescape(value) if unicodedata.category(char) != "Cf")


def norm(value: str) -> str:
    value = identity_text(re.sub(r"<[^>]*>", " ", value))
    value = "".join(char for char in unicodedata.normalize("NFKD", value) if not unicodedata.combining(char))
    return " ".join(re.sub(r"[^\w]+", " ", value.casefold()).split())


def compact_name_equivalent(left: str, right: str) -> bool:
    """Recognise a spacing-only surname variant in an observed display name.

    This deliberately operates on parsed display names, never profile handles or
    URL slugs.  It is only an identity *candidate* signal; the account matcher
    still requires the established role and company evidence below.
    """
    left_normalized, right_normalized = norm(left), norm(right)
    if left_normalized == right_normalized:
        return True
    left_parts, right_parts = left_normalized.split(), right_normalized.split()
    return (len(left_parts) >= 2 and len(right_parts) >= 2
            and "".join(left_parts) == "".join(right_parts))


def _company_matches_profile(candidate_company: str, context: str) -> bool:
    """Match an explicit company name, allowing only a generic venue suffix.

    ``SALT`` and ``SALT Restaurant`` can identify the same named venue; this
    must not turn a partial word match (for example ``Salt & Pepper``) into an
    identity link.
    """
    company = norm(candidate_company)
    observed = norm(context)
    if company in observed:
        return True
    suffixes = {"restaurant", "restaurants", "cafe", "cafes", "bistro", "bar", "bars"}
    company_parts = company.split()
    if company_parts and company_parts[-1] in suffixes:
        base = " ".join(company_parts[:-1])
        return bool(base and re.search(rf"\b{re.escape(base)}\b", observed))
    return False


def _has_independent_company_anchor(candidate: Candidate) -> bool:
    """Require existing non-profile evidence before accepting a compact name."""
    if not candidate.company:
        return False
    return any(
        assertion.relationship in {"founded", "owns"}
        and assertion.confidence == "independent"
        and _company_matches_profile(candidate.company, assertion.object)
        for assertion in candidate.assertions
    )


def title_stem(title: str) -> str:
    clean = identity_text(re.sub(r"<[^>]*>", "", title)).strip()
    clean = re.split(r"\s+(?:\||–|—|-|/)\s+", clean, maxsplit=1)[0]
    clean = re.sub(r"\s*\(@[\w.-]+\).*", "", clean).strip()
    return re.sub(r"(?i)^(?:meet|about|profile of|dr\.?|mr\.?|mrs\.?)\s+", "", clean).strip()


def person_name(title: str) -> str | None:
    """Extract a plausible human name, never merely a two-word title."""
    raw = identity_text(re.sub(r"<[^>]*>", "", title)).strip()
    # Handles realistic indexed title formats before removing their role suffix.
    match = re.match(r"(?i)^(?:meet\s+)?(?P<name>(?:[A-Z][A-Za-z'’.-]*|[A-Z]\.)\s+(?:[A-Z][A-Za-z'’.-]*|[A-Z]\.){1,4})(?:\s*(?:,|[-|–—])\s*(?:co[- ]?founder|founder|ceo|chief executive|owner|director)\b|\s+\(@)", raw)
    clean = match.group("name") if match else title_stem(raw)
    words = clean.split()
    lowered = norm(clean)
    if len(words) not in range(2, 6) or len(clean) > 80 or lowered in BAD_NAMES:
        return None
    if any(concept in lowered.split() for concept in NON_PERSON_CONCEPTS | BUSINESS_CONCEPTS | ARTICLE_CONCEPTS):
        return None
    if lowered.split() and lowered.split()[-1] in ORGANIZATION_SUFFIXES:
        return None
    name_tokens = [word for word in words if any(char.isalpha() for char in word)]
    if len(name_tokens) < 2 or not all(
        word[0].isupper() and all(char.isalpha() or char in "'’.-" for char in word)
        for word in name_tokens
    ):
        return None
    if any(re.fullmatch(r"[A-Z]{2,}", word) for word in name_tokens):
        return None  # Acronym prefixes usually identify teams or organisations, not a first name.
    # A title made entirely of acronyms/country codes is an organisation signal, not
    # a human-name signal (for example "GEN UK").
    if not any(any(char.islower() for char in word) for word in name_tokens):
        return None
    return clean


def business_name(title: str) -> str | None:
    clean = title_stem(title)
    words = set(norm(clean).split())
    if (not 3 <= len(clean) <= 100 or norm(clean) in BAD_NAMES
            or words & (ARTICLE_CONCEPTS | NON_PERSON_CONCEPTS | {"jobs", "employment", "salary", "salaries", "owner", "owners"})):
        return None
    return clean


def company_from_evidence(text: str) -> str | None:
    """Extract an explicitly named organisation only; never manufacture one."""
    raw = unescape(re.sub(r"<[^>]*>", " ", text))
    patterns = [
        r"\b(?:founder|co[- ]?founder|ceo|chief executive)\s+(?:of|at)\s+([A-Z][A-Za-z0-9&.'-]{1,60})",
        r"\b(?:founder|co[- ]?founder|ceo)\s*@\s*([A-Z][A-Za-z0-9&.'-]{1,60})",
    ]
    for pattern in patterns:
        match = re.search(pattern, raw, re.I)
        if match:
            value = match.group(1).strip(" .,:;|-@")
            if value and value.casefold() not in {"london", "startup", "founder", "stealth", "secret"}:
                return value
    return None


def role_query(intent: QueryIntent) -> str:
    return norm(" ".join([intent.audience, intent.interest or "", *intent.search_terms]))


def is_founder_query(intent: QueryIntent) -> bool:
    return "founder" in role_query(intent) or "startup" in role_query(intent)


def allows_business_fallback(intent: QueryIntent) -> bool:
    value = role_query(intent)
    return "owner" in value and ("agency" in value or "restaurant" in value)


def has_person_specific_role(text: str, name: str, intent: QueryIntent, strict_identity: bool = False) -> bool:
    """Require a role assertion about the candidate, not founder-related content."""
    title, _, snippet = text.partition("\n")
    person = norm(name)
    # An executive title alone does not establish that the person founded a
    # startup. Founder queries require an explicit founding relationship.
    role = r"(?:founder|co founder|cofounder)" if is_founder_query(intent) else r"(?:owner|founder|co founder|cofounder|proprietor|restaurantier|chief executive|ceo)"
    def assertion(value: str) -> bool:
        value = norm(value)
        return bool(re.search(rf"\b{re.escape(person)}\b.{{0,100}}\b{role}\b", value)
                    or re.search(rf"\b{role}\b.{{0,100}}\b{re.escape(person)}\b", value)
                    or re.search(rf"\bfounded by\s+{re.escape(person)}\b", value)
                    or re.search(rf"\bowned by\s+{re.escape(person)}\b", value))
    if assertion(title) or assertion(snippet):
        return True
    # LinkedIn binds the profile heading and summary to one /in/ record, unlike a
    # social post result. Its heading may contain only the person's name.
    if ("linkedin" in title.casefold() and person in norm(title)
            and re.match(rf"^(?:startup\s+)?{role}\b", norm(snippet))):
        return True
    if strict_identity:
        raw = unescape(re.sub(r"<[^>]*>", " ", text)).casefold()
        # For noisier X metadata, a name and a distant hashtag/meeting reference is
        # not enough. Require a direct role assertion in the same title/snippet.
        return bool(re.search(rf"\b{re.escape(name.casefold())}\b(?:\s*(?:[-,|–—:]|is|was|as)\s*|\s+(?:is|was|a|an)\s+).{{0,100}}\b{role}\b", raw))
    return False


def has_audience_evidence(text: str, intent: QueryIntent, kind: str = "individual", name: str | None = None, strict_identity: bool = False) -> bool:
    value, query = norm(text), role_query(intent)
    if is_founder_query(intent) or "owner" in query:
        if kind == "individual":
            return bool(name) and has_person_specific_role(text, name or "", intent, strict_identity)
        if not allows_business_fallback(intent):
            return False
        return ("agency" in value or "marketing" in value) if "agency" in query else ("restaurant" in value or "cafe" in value)
    if any(signal in query.split() for signal in FAN_SIGNALS):
        subject = re.sub(r"\b(?:fans?|lovers?|enthusiasts?|supporters?)\b", "", norm(intent.search_terms[0])).strip()
        return kind == "individual" and bool(subject) and subject in value and any(signal in value.split() for signal in FAN_SIGNALS)
    return any(len(term) >= 4 and term in value for term in [norm(x) for x in [intent.audience, intent.interest or "", *intent.search_terms]])


def _location_markers(intent: QueryIntent) -> tuple[list[str], list[str]]:
    city, country = norm(intent.location.city or ""), norm(intent.location.country or "")
    cities = {"washington dc": ["washington dc", "washington d c", "district of columbia"], "new york": ["new york", "nyc"], "dubai": ["dubai"], "london": ["london", "greater london", "london area"], "ahmedabad": ["ahmedabad"]}
    countries = {"usa": ["usa", "united states", "u s a"], "uk": ["uk", "united kingdom", "england"], "uae": ["uae", "united arab emirates"], "india": ["india"]}
    return cities.get(city, [city] if city else []), countries.get(country, [country] if country else [])


def location_quality(text: str, intent: QueryIntent) -> tuple[str | None, str]:
    """A city mention is not enough; it needs a professional/residence association."""
    if not (intent.location.city or intent.location.state or intent.location.country):
        return None, "A"
    evidence = norm(text)
    cities, countries = _location_markers(intent)
    # A clearly stated base elsewhere overrides a loose target-place mention.
    known_places = ["washington dc", "new york", "london", "dubai", "ahmedabad", "los angeles", "san francisco", "chicago", "mumbai", "hyderabad", "bengaluru", "delhi", "paris", "toronto", "singapore"]
    for place in known_places:
        if place not in cities and re.search(rf"\b{LOCATION_VERBS}\s+{re.escape(place)}\b", evidence):
            return None, "X"
    for city in cities:
        city_match = re.escape(city) + r"\b(?!\s+(?:state|province|region|county)\b)"
        if city and (re.search(rf"\b{LOCATION_VERBS}\s+{city_match}", evidence) or re.search(rf"\blocation\s+{city_match}", evidence) or re.search(rf"\b{re.escape(city)}\s+based\b", evidence) or re.search(rf"\b(?:founder|ceo|owner|director)(?:\s+and\s+(?:ceo|owner|director))?\s+in\s+{city_match}", evidence)):
            return intent.location.city, "A"
    if intent.location.city == "London" and re.search(r"\b(?:greater london|london area)\b", evidence) and re.search(r"\b(?:founder|ceo|owner|director)\b", evidence):
        return "London", "A"
    for country in countries:
        if country and (re.search(rf"\b{LOCATION_VERBS}\s+{re.escape(country)}\b", evidence) or re.search(rf"\b{re.escape(country)}\s+based\b", evidence) or re.search(rf"\b(?:founder|ceo|owner|director)(?:\s+and\s+(?:ceo|owner|director))?\s+in\s+{re.escape(country)}\b", evidence)):
            return intent.location.country, "B"
    return None, "C"


def page_type(hit: SourceHit, individual_platform: Platform | None, business_platform: Platform | None) -> str:
    parsed, title = urlsplit(hit.url), norm(title_stem(hit.title))
    path, tokens = norm(parsed.path), set(title.split())
    if any(part in path.split() for part in {"search", "tag", "category", "topics", "collections", "list", "ranking", "jobs", "salaries", "salary"}):
        return "directory"
    if re.search(r"\btop\s+\d+\b", title) or (tokens & ARTICLE_CONCEPTS and not individual_platform):
        return "article"
    if tokens & NON_PERSON_CONCEPTS:
        return "organization"
    if individual_platform and person_name(hit.title):
        return "individual"
    if business_platform and (tokens & BUSINESS_CONCEPTS) and business_name(hit.title):
        return "business"
    return "ambiguous"


NON_PROSPECT_HOSTS = {"tripadvisor.com", "yelp.com", "justdial.com", "zomato.com", "clutch.co", "yellowpages.com", "medium.com", "wikipedia.org", "reddit.com", "glassdoor.com", "indeed.com", "theguardian.com", "bbc.com", "youtube.com", "google.com", "google.co.in", "businessinsider.com", "topstartups.io"}


def is_plausible_first_party_business(url: str, brand_name: str) -> bool:
    host = known_domain(urlsplit(url).hostname or "")
    if host in HOSTS or host in NON_PROSPECT_HOSTS or any(host.endswith("." + blocked) for blocked in NON_PROSPECT_HOSTS):
        return False
    prefix = host.split(".")[0].replace("-", "").replace("_", "")
    brand = [word for word in norm(brand_name).split() if len(word) >= 4 and word not in BUSINESS_CONCEPTS | {"official", "group", "cafe", "digital", "marketing", "restaurant", "owner", "owners", "dubai", "york"}]
    return any(word in prefix for word in brand) or prefix in "".join(brand)


def build_candidates(hits: list[SourceHit], intent: QueryIntent, usage=None) -> list[Candidate]:
    candidates: list[Candidate] = []
    seen: set[str] = set()
    def reject(reason: str) -> None:
        if usage is not None:
            usage.rejected_candidates[reason] = usage.rejected_candidates.get(reason, 0) + 1
    for hit in hits:
        url = canonical_url(hit.url)
        if not url or url in seen:
            reject("invalid_or_duplicate_url")
            continue
        individual_platform, business_platform = platform_for_url(url, "individual"), platform_for_url(url, "business")
        kind = page_type(hit, individual_platform, business_platform)
        if kind not in {"individual", "business"} or (kind == "business" and not allows_business_fallback(intent)):
            reject(f"page_type:{kind}")
            continue
        platform = individual_platform if kind == "individual" else business_platform
        name = person_name(hit.title) if kind == "individual" else business_name(hit.title)
        if not name or not platform:
            reject("unsupported_identity")
            continue
        if kind == "business" and platform == Platform.google and not is_plausible_first_party_business(url, name):
            if usage is not None:
                usage.rejected_candidates["non_first_party_business"] = usage.rejected_candidates.get("non_first_party_business", 0) + 1
            continue
        if platform == Platform.google and kind == "individual" and not is_plausible_first_party_business(url, name):
            reject("non_first_party_webpage")
            continue
        context = f"{hit.title}\n{hit.snippet}"
        if not has_audience_evidence(context, intent, kind, name, platform == Platform.x):
            reject("missing_person_specific_relevance")
            continue
        location, bucket = location_quality(context, intent)
        if bucket == "X" or (intent.strict_location and bucket != "A"):
            reject("location_mismatch")
            continue
        candidates.append(Candidate(name=name, kind=kind, anchor_url=url, location=location, location_bucket=bucket, audience_evidence=context[:1100], source_name=hit.provider, company=company_from_evidence(context), profiles=[ProfileEvidence(platform=platform, url=url, source_url=url, level="E2", account_type=kind, note=f"{hit.provider} metadata links this identity to the requested audience")]))
        seen.add(url)
        if usage is not None:
            usage.accepted_candidates += 1
    return candidates


def collect_candidates(hits: list[SourceHit], intent: QueryIntent, usage=None) -> list[Candidate]:
    """Keep credible people as POTENTIAL until bounded evidence collection finishes."""
    records: list[Candidate] = []
    seen: set[str] = set()
    for hit in hits:
        url = canonical_url(hit.url)
        if not url or url in seen:
            continue
        individual, business = platform_for_url(url, "individual"), platform_for_url(url, "business")
        kind = page_type(hit, individual, business)
        if kind in {"directory", "article", "organization", "ambiguous"}:
            # A recognised LinkedIn /in/ URL with an extractable name is a potential
            # person even if the page title lacks a role; other ambiguous accounts are
            # not safe enough to retain.
            name = person_name(hit.title) if individual else None
            if not (individual == Platform.linkedin and name and kind == "ambiguous"):
                if usage is not None:
                    usage.rejected_candidates[f"page_type:{kind}"] = usage.rejected_candidates.get(f"page_type:{kind}", 0) + 1
                continue
            kind = "individual"
        if kind == "business":
            if not allows_business_fallback(intent):
                continue
            name, platform = business_name(hit.title), business
        else:
            name, platform = person_name(hit.title), individual
        if not name or not platform:
            if usage is not None:
                usage.rejected_candidates["unsupported_identity"] = usage.rejected_candidates.get("unsupported_identity", 0) + 1
            continue
        if kind == "business" and platform == Platform.google and not is_plausible_first_party_business(url, name):
            if usage is not None:
                usage.rejected_candidates["non_first_party_business"] = usage.rejected_candidates.get("non_first_party_business", 0) + 1
            continue
        context = f"{hit.title}\n{hit.snippet}"
        if (kind == "individual" and "owner" in role_query(intent)
                and not set(norm(context).split()) & OWNER_SIGNALS
                and re.search(r"\b(?:manager|chef|clerk|assistant|associate|employee|executive)\b",
                              norm(hit.title))):
            if usage is not None:
                usage.rejected_candidates["employee_without_ownership"] = usage.rejected_candidates.get(
                    "employee_without_ownership", 0) + 1
            continue
        location, bucket = location_quality(context, intent)
        if bucket == "X":
            if usage is not None:
                usage.rejected_candidates["location_mismatch"] = usage.rejected_candidates.get("location_mismatch", 0) + 1
            continue
        qualified = has_audience_evidence(context, intent, kind, name, platform == Platform.x)
        # A vague hidden/"secret startup" assertion is not evidence of an operating
        # business. Retain the person for bounded verification, but do not surface
        # the claim as a confirmed founder on its own.
        if "secret start" in norm(context) or (kind == "individual" and any(re.fullmatch(r"[A-Z]\.", part) for part in name.split())):
            qualified = False
        state = "QUALIFIED" if qualified else "POTENTIAL"
        if usage is not None:
            if qualified:
                usage.accepted_candidates += 1
            else:
                usage.potential_candidates += 1
        records.append(Candidate(name=name, kind=kind, anchor_url=url, location=location,
            location_bucket=bucket, audience_evidence=context[:1100], source_name=hit.provider,
            state=state, company=company_from_evidence(context),
            role_source_url=url if qualified else None,
            role_evidence_type="self_declared" if qualified and platform != Platform.google else ("independent" if qualified else "unverified"),
            location_source_url=url if location else None,
            profiles=[ProfileEvidence(platform=platform, url=url, source_url=url,
            level="E2", account_type=kind, note="Indexed profile URL with source metadata")]))
        seen.add(url)
    return records


def supports_candidate(hit: SourceHit, candidate: Candidate, intent: QueryIntent) -> bool:
    """A second source can qualify a potential person; it must name and role-match them."""
    context = f"{hit.title}\n{hit.snippet}"
    platform = platform_for_url(hit.url, "individual")
    url = canonical_url(hit.url)
    if not url or norm(candidate.name) not in norm(context):
        return False
    # Public articles and interviews may corroborate an explicit named
    # relationship. Social posts from a different account cannot.
    host = known_domain(urlsplit(url).hostname or "")
    if url != canonical_url(candidate.anchor_url) and host in HOSTS and platform != Platform.google:
        return False
    if re.search(r"/(?:search|jobs|tag|category|list|ranking)(?:/|$)", urlsplit(url).path, re.I):
        return False
    return has_audience_evidence(context, intent, "individual", candidate.name, platform == Platform.x)


def targeted_profile_decision(hit: SourceHit, candidate: Candidate, intent: QueryIntent) -> tuple[ProfileEvidence | None, str]:
    """Require a confirmed company plus role on an indexed missing account.

    Name and role alone are common across people. Direct cross-links are handled
    separately as stronger E3 evidence.
    """
    url = canonical_url(hit.url)
    platform = platform_for_url(url, "individual") if url and candidate.kind == "individual" else None
    context = f"{hit.title}\n{hit.snippet}"
    if not platform:
        return None, "not_individual_profile"
    if url == canonical_url(candidate.anchor_url):
        return None, "already_known_profile"
    display_name = person_name(hit.title)
    if not display_name:
        # A handle such as "masoud.shahidzadeh" is not a verified display
        # name. It may guide a human review but cannot establish ownership.
        return None, "profile_display_name_missing"
    if not compact_name_equivalent(display_name, candidate.name):
        return None, "profile_name_mismatch"
    # A compact surname variant ("Almarri" versus "Al Marri") is not enough
    # by itself.  It needs an independent, named business relationship already
    # associated with the candidate before it can be compared as the same person.
    if norm(display_name) != norm(candidate.name) and not _has_independent_company_anchor(candidate):
        return None, "profile_compact_name_unverified"
    if not has_audience_evidence(context, intent, "individual", display_name, platform == Platform.x):
        return None, "profile_role_or_interest_missing"
    if candidate.company:
        if not _company_matches_profile(candidate.company, context):
            return None, "company_mismatch"
        note = "Indexed account matches name, role and confirmed company"
    else:
        # Interest audiences have no company anchor. Require an independent
        # person-specific interest and place assertion, then the same signals in
        # an indexed individual profile. A name-only result never qualifies.
        independent_interest = any(a.relationship == "interested_in" and a.confidence == "independent"
                                   for a in candidate.assertions)
        independent_place = any(a.relationship == "person_based_in" and a.confidence == "independent"
                                for a in candidate.assertions)
        profile_place, bucket = location_quality(context, intent)
        source_role = any(a.relationship in {"founded", "owns", "interested_in"}
                          and norm(candidate.name) in norm(a.evidence_span)
                          and a.confidence == "independent" for a in candidate.assertions)
        source_business_place = any(a.relationship == "business_operates_in" and a.confidence == "independent"
                                    for a in candidate.assertions)
        owner_or_founder = any(a.relationship in {"founded", "owns"} for a in candidate.assertions)
        requested_place = intent.location.city or intent.location.country or ""
        industry_terms = [word for word in norm(intent.search_terms[0]).split()
                          if word not in {"owner", "owners", "proprietor", "proprietors"}]
        profile_has_business_place = bool(requested_place and industry_terms
                                          and industry_terms[-1] in norm(context)
                                          and norm(requested_place) in norm(context))
        interest_match = (candidate.source_type != "social_profile" and independent_interest and independent_place
                          and profile_place == candidate.location and bucket == "A")
        owner_match = (candidate.source_type != "social_profile" and source_role and source_business_place
                       and owner_or_founder and profile_has_business_place)
        if not (interest_match or owner_match):
            return None, "independent_identity_signals_missing"
        note = ("Independent role and business location match indexed individual profile"
                if owner_match else "Independent interest and location match indexed individual profile")
    return ProfileEvidence(platform=platform, url=url, source_url=url, level="E2", account_type="individual", note=note), "accepted"


def targeted_profile_evidence(hit: SourceHit, candidate: Candidate, intent: QueryIntent) -> ProfileEvidence | None:
    return targeted_profile_decision(hit, candidate, intent)[0]


_SOCIAL_URL = re.compile(r"(?<![\w.])(?:https://)?(?:www\.)?(?:linkedin\.com/in/[\w-]+|x\.com/[\w-]+|instagram\.com/[\w.-]+|facebook\.com/[\w.-]+|threads\.(?:net|com)/@[\w.-]+|youtube\.com/(?:@[\w.-]+|channel/UC[\w-]{22}))(?![\w.-])", re.I)


def metadata_cross_links(hit: SourceHit, candidate: Candidate, intent: QueryIntent) -> list[ProfileEvidence]:
    """Return only explicit links printed in an attributable public profile/bio.

    This never derives a handle from a name. A direct social profile may attest to
    its own outbound link; an eligible biography must also identify the candidate
    and their requested role before its links are used.
    """
    source_url = canonical_url(hit.url)
    source_platform = platform_for_url(source_url, "individual") if source_url else None
    context = f"{hit.title}\n{hit.snippet}"
    direct_profile = source_url == canonical_url(candidate.anchor_url) and source_platform is not None
    authoritative_bio = source_platform == Platform.google and supports_candidate(hit, candidate, intent)
    named_source = (source_url == canonical_url(candidate.anchor_url)
                    and candidate.source_type == "biography"
                    and norm(candidate.name) in norm(hit.title)
                    and any(a.relationship in {"founded", "owns", "works_as", "interested_in"}
                            and a.source_url == source_url for a in candidate.assertions))
    if not (direct_profile or authoritative_bio or named_source):
        return []
    seen: set[str] = set()
    links: list[ProfileEvidence] = []
    for match in _SOCIAL_URL.finditer(context):
        raw = match.group(0)
        if not raw:
            continue
        if not raw.lower().startswith("https://"):
            raw = "https://" + raw
        url = canonical_url(raw)
        platform = platform_for_url(url, "individual") if url else None
        if not url or not platform or url == source_url or url in seen:
            continue
        seen.add(url)
        links.append(ProfileEvidence(platform=platform, url=url, source_url=source_url,
            level="E3", account_type="individual",
            note="Explicit social link in attributable public profile metadata"))
    return links
