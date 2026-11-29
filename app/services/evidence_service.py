"""Extract attributable claims from sources before deciding what is a prospect."""
import re
import unicodedata
from urllib.parse import urlsplit

from app.schemas import AccountEvidence, Assertion, Candidate, Entity, Platform, QueryIntent, SourceDocument, SourceHit
from app.services.relevance_service import collect_candidates, is_founder_query, norm, person_name
from app.utils.urls import HOSTS, canonical_url, known_domain, platform_for_url

NAME = r"[A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,3}"
ROLE_WORD = r"(?:co[- ]?founder|founder|owner|proprietor|chief executive|CEO)"
GENERIC_NAME_WORDS = {"founder", "owner", "startup", "coaching", "coach", "copyright"}
HEADING_PREFIXES = {"introducing", "meet", "about", "profile"}
INDUSTRY_SERVICE_TERMS = {"software", "platform", "reservation", "booking", "management", "technology", "tech", "saas", "marketplace", "crm"}
GENERIC_BUSINESS_VALUES = {"restaurant owner", "restaurant owners", "hospitality juggernaut", "hospitality group", "restaurant"}
VENUE_SUFFIXES = {"restaurant", "restaurants", "cafe", "cafes", "bistro", "bar", "bars"}


def classify_source(hit: SourceHit) -> SourceDocument | None:
    url = canonical_url(hit.url)
    if not url:
        return None
    path = urlsplit(url).path.casefold()
    title = norm(hit.title)
    individual_platform = platform_for_url(url, "individual")
    business_platform = platform_for_url(url, "business")
    if (individual_platform and individual_platform != Platform.google) or (business_platform and business_platform != Platform.google):
        kind = "social_profile"
    elif known_domain(urlsplit(url).hostname or "") in HOSTS:
        kind = "social_post"  # A reel, post or video is evidence, not its author's profile.
    elif re.search(r"/(?:search|jobs|salary|salaries|tag|category|list|ranking)(?:/|$)", path) or re.search(r"\b(?:top \d+|jobs|salaries|directory|list of)\b", title):
        kind = "directory"
    elif re.search(r"/(?:bio|team|people|person|profiles?|author|founders)(?:/|$)", path) or (person_name(hit.title) and re.search(r"\b" + ROLE_WORD + r"\b", hit.title, re.I)):
        kind = "biography"
    elif re.search(r"/(?:news|article|blog|stories|interview|post)(?:/|$)", path):
        kind = "article"
    elif re.search(r"\b(?:community|association|club|stadium|team|network)\b", title) or re.search(r"\b(?:is|are)\s+(?:a|an|the)\s+(?:professional\s+)?(?:sports?|football|cricket)?\s*(?:team|club|venue|stadium)\b", hit.snippet, re.I):
        kind = "organization"
    elif path in {"", "/"} or path.startswith("/about"):
        kind = "company_website"
    else:
        kind = "unknown"
    return SourceDocument(url=url, provider=hit.provider, title=hit.title, text=hit.snippet, source_type=kind)


def _identity(name: str, source_url: str) -> str:
    # Separate documents with the same name are separate identities until linked.
    return source_url + "#" + norm(name).replace(" ", "-")


def biography_url_matches_name(document: SourceDocument, name: str) -> bool:
    """A person-biography path must not visibly identify a different person."""
    if document.source_type != "biography":
        return True
    path = urlsplit(document.url).path.casefold().rstrip("/")
    if not re.search(r"/(?:team|people|person|profile|author|founders?)/", path):
        return True
    slug = re.split(r"/", path)[-1]
    slug_words = set(norm(slug.replace("-", " ")).split()) - {"team", "people", "person", "profile", "author"}
    name_words = set(norm(name).split())
    # Numeric IDs and descriptive prefixes are harmless; explicit different
    # alphabetic name tokens are not identity evidence.
    return not slug_words or name_words.issubset(slug_words)


def _fold(value: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKD", value) if not unicodedata.combining(char))


def _business_key(value: str) -> str:
    """Canonical business label without broad alias or parent-company guesses."""
    words = norm(value).split()
    if words and words[-1] in VENUE_SUFFIXES:
        words.pop()
    return " ".join(words)


def business_location_assertion(hit: SourceHit, candidate: Candidate, intent: QueryIntent) -> Assertion | None:
    """Return a current, source-backed operating-location assertion for one business.

    A business-only result is deliberately not treated as a person profile.  It
    can only be linked when its explicit business label equals the candidate's
    already source-backed business (allowing a generic venue suffix), mentions
    the requested place, and describes current restaurant/location activity.
    """
    if not candidate.company:
        return None
    url = canonical_url(hit.url)
    place = intent.location.city or intent.location.country
    if not url or not place:
        return None
    # This stage needs independent business-operation evidence.  A social
    # result may help discover a business but is not sufficient on its own.
    if known_domain(urlsplit(url).hostname or "") in HOSTS:
        return None
    title_and_text = f"{hit.title}\n{hit.snippet}"
    value = norm(title_and_text)
    company = _business_key(candidate.company)
    requested = norm(place)
    if not company or not re.search(rf"\b{re.escape(company)}\b", value):
        return None
    if requested not in value:
        return None
    # Historical pages and closure notices are not evidence of current service.
    if re.search(r"\b(?:closed|permanently closed|formerly|former location|was located|shut down)\b", value):
        return None
    restaurant_signal = bool(re.search(r"\b(?:restaurant|restaurants|food truck|burger|dining|eat(?:ery|ing)|food and drink)\b", value))
    # Current directories and official tourism/venue listings rarely say
    # "operates in".  A named restaurant plus its current branch, opening,
    # delivery, venue, or restaurant-directory record is still direct
    # operation evidence; closure wording above remains an explicit veto.
    location_signal = bool(re.search(
        r"\b(?:our locations?|store locations?|participating .* locations?|find .* locations?|"
        r"locations? in|located in|operates? in|branches? in|hotspot|branch|opening hours?|"
        r"opens? at|delivery|serves|mall)\b", value))
    restaurant_directory_path = bool(re.search(r"/(?:restaurants?|dine|directory|locations?)(?:/|$)",
                                                urlsplit(url).path, re.I))
    if not (restaurant_signal and (location_signal or restaurant_directory_path)):
        return None
    subject = next((entity.identity for entity in candidate.entities
                    if entity.kind == "business" and _business_key(entity.name) == company),
                   candidate.identity or candidate.anchor_url + "#business")
    return Assertion(subject=subject, relationship="business_operates_in", object=place,
        evidence_span=title_and_text[:350], source_url=url, confidence="independent")


def needs_business_location(candidate: Candidate, intent: QueryIntent) -> bool:
    """Whether an owner/co-founder prospect is missing the requested operation place."""
    query = norm(intent.audience + " " + " ".join(intent.search_terms))
    place = norm(intent.location.city or intent.location.country or "")
    return bool("owner" in query and candidate.company and place and not any(
        assertion.relationship == "business_operates_in" and norm(assertion.object) == place
        for assertion in candidate.assertions))


def attach_business_location_hits(candidate: Candidate, hits: list[SourceHit], intent: QueryIntent) -> list[str]:
    """Attach verified business-location assertions from already retrieved hits."""
    existing = {(assertion.relationship, assertion.object, assertion.source_url)
                for assertion in candidate.assertions}
    accepted = []
    for hit in hits:
        assertion = business_location_assertion(hit, candidate, intent)
        if assertion and (assertion.relationship, assertion.object, assertion.source_url) not in existing:
            candidate.assertions.append(assertion)
            existing.add((assertion.relationship, assertion.object, assertion.source_url))
            accepted.append(assertion.source_url)
    return accepted


def _title_person(document: SourceDocument) -> str | None:
    match = re.match(rf"(?i)^who\s+is\s+({NAME})\?", document.title.strip())
    return match.group(1) if match else person_name(document.title)


def named_people(document: SourceDocument) -> list[str]:
    names: list[str] = []
    title_name = _title_person(document)
    if (title_name and document.source_type not in {"organization", "company_website"}
            and not set(norm(title_name).split()) & (GENERIC_NAME_WORDS | HEADING_PREFIXES)):
        names.append(title_name)
    text = document.text
    for match in re.finditer(rf"\b({NAME})\s+and\s+({NAME})\s+(?i:co[- ]?founded|founded|launched)\b", text):
        for name in match.groups():
            if person_name(name + " - LinkedIn") and name not in names:
                names.append(name)
    patterns = [
        rf"\b(?i:founded|owned|operated|led)\s+by\s+(?:[a-z]{{2,16}}\s+){{0,5}}(?:Chef\s+)?({NAME})\b",
        rf"\b({NAME})\s+(?i:is|was|became|co[- ]?founded|founded|owns|operates|leads)\b",
        # Search snippets commonly use "Name, Founder of Company" rather
        # than a full sentence.  This is a name-discovery pattern only; the
        # exact surrounding span is still required for any assertion.
        rf"\b({NAME})\s*,\s*(?i:(?:chairman|CEO)(?:\s+and)?\s+)?"
        rf"(?i:co[- ]?founder|founder|owner|proprietor|CEO|chief executive)\b",
        # Articles also invert the relationship: "restaurant owner Name".
        rf"\b(?i:restaurant\s+)?(?i:co[- ]?founder|founder|owner|proprietor)\s+({NAME})\b",
        rf"\b(?:[A-Z][A-Za-z0-9&.'’-]*(?:\s+[A-Z][A-Za-z0-9&.'’-]*){{0,3}}\s+)?"
        rf"(?i:restaurant\s+)?(?i:co[- ]?founder|founder|owner|proprietor)\s+({NAME})\b",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            name = match.group(1).strip()
            if norm(name).split() and norm(name).split()[0] in HEADING_PREFIXES:
                continue
            if document.source_type == "company_website" and norm(name) == norm(re.split(r"\s+[|–—-]\s+", document.title, maxsplit=1)[0]):
                continue
            if person_name(name + " - LinkedIn") and name not in names:
                names.append(name)
    return names[:4]


def _company(text: str, role: str) -> str | None:
    match = re.search(rf"\b{role}\s+(?:of|at)\s+([A-Z][^,|;\n]{{2,80}})", text, re.I)
    if not match:
        return None
    name = re.split(r"\s+(?:in|based|located|with|and)\s+|\s+[|–—-]\s+|\s+&\s+", match.group(1), maxsplit=1, flags=re.I)[0].strip(" .,:;")
    return name if len(name) > 2 and norm(name) not in {"startup", "company", "stealth", "secret"} else None


def _named_business(value: str | None) -> str | None:
    """Reject role labels and descriptive phrases that are not business names."""
    if not value:
        return None
    cleaned = value.strip(" .,:;")
    return cleaned if norm(cleaned) not in GENERIC_BUSINESS_VALUES else None


def _action_business(span: str, action: str) -> str | None:
    match = re.search(rf"(?i:\b{action}\s+)((?-i:[A-Z][A-Za-z0-9&.'’-]*(?:\s+[A-Z][A-Za-z0-9&.'’-]*){{0,3}}))", span)
    return _named_business(match.group(1) if match else None)


def _industry_business_context(text: str, industry: str, name: str | None = None) -> bool:
    """A supplier to an industry is not automatically an operator in it."""
    words = set(norm(text).split())
    if not (industry and ({industry, industry + "s"} & words) and not words & INDUSTRY_SERVICE_TERMS):
        return False
    if not name:
        return True
    # For an owner query, an industry word elsewhere in a social post is not
    # enough. It must occur in the named person's own role statement.
    escaped_name = re.escape(name)
    escaped_industry = re.escape(industry)
    return bool(
        re.search(rf"\b{escaped_industry}s?\s+(?:owner|co[- ]?founder|founder|proprietor)\s+{escaped_name}\b", text, re.I)
        or re.search(rf"\b{escaped_name}\b.{{0,55}}\b(?:owner|proprietor)\b.{{0,55}}\b{escaped_industry}s?\b", text, re.I)
    )


def extract_assertions(document: SourceDocument, intent: QueryIntent) -> list[tuple[Entity, list[Assertion]]]:
    """Only literal spans from the title/snippet may support a claim."""
    results = []
    spans = [document.title, *re.split(r"(?<=[.!?])\s+", document.text)]
    for name in named_people(document):
        if not biography_url_matches_name(document, name):
            continue
        identity = _identity(name, document.url)
        entity = Entity(identity=identity, kind="person", name=name)
        claims: list[Assertion] = []
        for span in spans:
            # A named biography heading binds its summary to that person. General
            # articles must name the person in the same sentence as the assertion.
            title_tail = document.title[document.title.casefold().index(name.casefold()) + len(name):] if name.casefold() in document.title.casefold() else ""
            bound_bio = (document.source_type in {"biography", "social_profile"}
                         and _title_person(document) == name and not re.search(NAME, title_tail))
            bound_summary = (bound_bio and span != document.title
                             and (re.match(r"(?i)^\s*(?:(?:startup\s+)?co[- ]?founder|(?:startup\s+)?founder|owner|CEO|chief executive|location\s*:)", span)
                                  or document.source_type == "social_profile"))
            pronoun_founded = bool(bound_bio and re.search(r"\b(?:she|he|they)\s+(?:co[- ]?founded|founded)\b", span, re.I))
            if name.casefold() not in span.casefold() and not bound_summary and not pronoun_founded:
                continue
            value = norm(span)
            if name.casefold() in span.casefold():
                trailing = span[span.casefold().index(name.casefold()) + len(name):]
                role_match = re.search(r"\b(?:founder|founded|owner|owns|owned|proprietor|fan|lover|enthusiast|supporter)\b", trailing, re.I)
                if role_match and re.search(NAME, trailing[:role_match.start()]):
                    continue  # The role follows a different named person.
            relation = None
            group_founded = bool(re.search(rf"\b(?:{NAME})\s+and\s+{re.escape(name)}\s+(?:co[- ]?founded|founded)\b|\b{re.escape(name)}\s+and\s+(?:{NAME})\s+(?:co[- ]?founded|founded)\b", span, re.I))
            group_launched = bool(re.search(rf"\b(?:{NAME})\s+and\s+{re.escape(name)}\s+launched\b|\b{re.escape(name)}\s+and\s+(?:{NAME})\s+launched\b", span, re.I))
            direct_role = bool(re.search(rf"(?i)\b{re.escape(name)}\b\s*(?:,|[-|–—:]|is|was|has been|founded|co-founded)\s*(?:a\s+|an\s+|the\s+|startup\s+|serial\s+|chairman(?:\s+and)?\s+|CEO(?:\s+and)?\s+)*{ROLE_WORD}\b", span)
                               or re.search(rf"(?i)\b{re.escape(name)}\b\s+(?:founded|owns|owned|operates)\b", span)
                               or re.search(rf"(?i)\b(?:founded|owned|operated)\s+by\s+(?:[a-z]{{2,16}}\s+){{0,5}}(?:Chef\s+)?{re.escape(name)}\b", span)
                               or re.search(rf"(?i)\b(?:restaurant\s+)?{ROLE_WORD}\s+{re.escape(name)}\b", span)
                               or pronoun_founded or group_founded)
            direct_interest = bool(re.search(rf"(?i)\b{re.escape(name)}\b\s*(?:,|[-|–—:]|is|was)\s*(?:a\s+|an\s+)?[\w\s]{{0,35}}\b(?:fan|lover|enthusiast|supporter)\b", span))
            titled_role = bound_bio and span == document.title and name.casefold() in span.casefold()
            if group_launched and not group_founded:
                relation = "launched"
            elif is_founder_query(intent) and re.search(r"\b(?:co founder|cofounder|founder|founded)\b", value) and (direct_role or titled_role or bound_summary):
                relation = "founded"
            elif "owner" in norm(intent.audience + " " + " ".join(intent.search_terms)) and re.search(r"\b(?:owner|owns|owned|proprietor|operates|founder|founded)\b", value) and (direct_role or titled_role or bound_summary):
                subject = [word for word in norm(intent.search_terms[0]).split()
                           if word not in {"owner", "owners", "proprietor", "proprietors"}]
                industry = subject[-1] if subject else ""
                first_party_named_owner = bool(
                    document.source_type == "company_website"
                    and industry in norm(document.title)
                    and re.search(rf"(?i)\b(?:owned|operated|founded)\s+by\s+{re.escape(name)}\b", span)
                )
                if not industry or _industry_business_context(span + " " + document.title, industry, name) or first_party_named_owner:
                    relation = "owns"
                elif re.search(r"\b(?:co[- ]?founder|founder|founded)\b", value):
                    # This remains useful identity evidence for a bounded
                    # follow-up search, but is not restaurant ownership.
                    relation = "founded"
            elif re.search(r"\b(?:fan|fans|lover|lovers|enthusiast|enthusiasts|supporter|supporters)\b", norm(intent.audience)):
                topic = norm(intent.search_terms[0])
                topic = re.sub(r"\b(?:fans|lovers|enthusiasts|supporters)\b", lambda match: match.group(0)[:-1], topic)
                if topic in value and re.search(r"\b(?:fan|fans|lover|lovers|enthusiast|enthusiasts|supporter|supporters)\b", value) and (direct_interest or titled_role or bound_summary):
                    relation = "interested_in"
            else:
                role = norm(intent.search_terms[0])
                named_role = False
                if name.casefold() in span.casefold():
                    tail = span[span.casefold().index(name.casefold()) + len(name):]
                    role_match = re.search(rf"\b{re.escape(role)}\b", tail, re.I)
                    named_role = bool(role_match and not re.search(NAME, tail[:role_match.start()]))
                named_role |= bool(re.search(rf"(?i)\b{re.escape(role)}\s+{re.escape(name)}\b", span))
                if len(role) >= 4 and role in value and (named_role or bound_summary):
                    relation = "works_as"
            if relation:
                company = _company(span, ROLE_WORD) if relation in {"founded", "owns"} else None
                if relation == "launched":
                    company = _action_business(span, "launched")
                if not company and relation == "founded":
                    company = _action_business(span, "founded")
                if not company and relation in {"founded", "owns"}:
                    founded_by = re.search(
                        rf"(?i:\bfounded\s+by\s+){re.escape(name)}\s*,\s*"
                        r"((?-i:[A-Z][A-Za-z0-9&.'’-]*(?:\s+[A-Z][A-Za-z0-9&.'’-]*){0,3}))"
                        r"(?=\s+[a-z]|\s+(?:was|is|has|which|with|in|and)\b|[,.]|$)", span)
                    if founded_by:
                        company = founded_by.group(1).strip(" .,:;")
                if not company and relation in {"founded", "owns"}:
                    # "Fundamental Hospitality, founded by chairman Jane Doe"
                    # and "Gaia restaurant owner Jane Doe" are common indexed
                    # article forms.  The business is read only from this same
                    # source span; AI lead text is never used as evidence.
                    before_name = re.escape(name)
                    reverse = list(re.finditer(
                        rf"\b([A-Z][A-Za-z0-9&.'’-]*(?:\s+[A-Z][A-Za-z0-9&.'’-]*){{0,3}})\s*,\s*"
                        rf"(?:was\s+)?founded\s+by\s+(?:[a-z]{{2,16}}\s+){{0,5}}{before_name}\b"
                        rf"|\b([A-Z][A-Za-z0-9&.'’-]*(?:\s+[A-Z][A-Za-z0-9&.'’-]*){{0,3}})\s+"
                        rf"(?:restaurant\s+)?(?:owner|co[- ]?founder|founder)\s+{before_name}\b", span, re.I))
                    if reverse:
                        company = next((group for group in reverse[-1].groups() if group), None)
                if (not company and relation in {"founded", "owns"}
                        and document.source_type == "company_website"
                        and re.search(r"\b(?:founded|owned|operated)\s+by\b", span, re.I)):
                    company = re.split(r"\s+[|–—-]\s+", document.title, maxsplit=1)[0].strip()
                # A truncated result such as "Dubai-based restaurant ..." does
                # not identify a restaurant business.  It may describe a
                # supplier, marketplace, or software provider. The candidate
                # can remain pending, but the named-business guard below stops
                # it being qualified as an operator or placed in the city.
                company = _named_business(company)
                obj = company or (norm(intent.search_terms[0]) if relation not in {"interested_in", "launched"} else norm(intent.search_terms[0]))
                claims.append(Assertion(subject=identity, relationship=relation, object=obj,
                    evidence_span=span[:350], source_url=document.url,
                    confidence="self_declared" if document.source_type == "social_profile" else "independent"))
            place = intent.location.city or intent.location.country
            place_pattern = re.escape(place) + r"\b(?!\s+(?:state|province|region|county)\b)" if place else ""
            profile_place = (bound_bio and document.source_type == "social_profile" and span != document.title
                             and re.search(rf"\b(?:greater\s+)?{re.escape(place)}\s*(?:area\b|,|$)", span, re.I)) if place else False
            if place and (re.search(rf"\b(?:{re.escape(name)}).{{0,65}}\b(?:based|lives|living|located|resident)\s+in\s+{place_pattern}", span, re.I)
                          or bound_summary and re.search(rf"\b(?:based|lives|living|located|resident)\s+in\s+{place_pattern}", span, re.I)
                          or profile_place):
                claims.append(Assertion(subject=identity, relationship="person_based_in", object=place,
                    evidence_span=span[:350], source_url=document.url,
                    confidence="self_declared" if document.source_type == "social_profile" else "independent"))
            # A named owner/founder tied directly to an industry business in the
            # requested place supports business operations there even if the
            # business name is absent. It does not establish the person's home.
            industry = [word for word in norm(intent.search_terms[0]).split()
                        if word not in {"owner", "owners", "founder", "founders", "proprietor", "proprietors"}]
            industry_term = industry[-1] if industry else ""
            business_place = (relation in {"founded", "owns"} and company and place and industry_term
                              and _industry_business_context(span + " " + document.title, industry_term)
                              and re.search(rf"\b(?:{re.escape(place)}[-\s]+based\s+{re.escape(industry_term)}s?|{re.escape(industry_term)}s?\s+(?:in|based in)\s+{place_pattern})", span, re.I))
            if business_place:
                claims.append(Assertion(subject=identity, relationship="business_operates_in", object=place,
                    evidence_span=span[:350], source_url=document.url,
                    confidence="self_declared" if document.source_type == "social_profile" else "independent"))
            company = next((a.object for a in claims if a.relationship in {"founded", "owns"} and a.object != norm(intent.search_terms[0])), None)
            if company and place and re.search(rf"\b{re.escape(_fold(company))}\b.{{0,70}}\b(?:in|based in|located in|operates in)\s+{place_pattern}", _fold(span), re.I):
                claims.append(Assertion(subject=_identity(company, document.url), relationship="business_operates_in",
                    object=place, evidence_span=span[:350], source_url=document.url,
                    confidence="self_declared" if document.source_type == "social_profile" else "independent"))
        company = next((a.object for a in claims if a.relationship in {"founded", "owns"} and a.object != norm(intent.search_terms[0])), None)
        place = intent.location.city or intent.location.country
        if company and place and not any(a.relationship == "business_operates_in" for a in claims):
            place_pattern = re.escape(place) + r"\b(?!\s+(?:state|province|region|county)\b)"
            for span in spans:
                if re.search(rf"\b{re.escape(_fold(company))}\b.{{0,70}}\b(?:in|based in|located in|operates in)\s+{place_pattern}", _fold(span), re.I):
                    claims.append(Assertion(subject=_identity(company, document.url), relationship="business_operates_in",
                        object=place, evidence_span=span[:350], source_url=document.url,
                        confidence="self_declared" if document.source_type == "social_profile" else "independent"))
                    break
        if claims:
            results.append((entity, claims))
    return results


def qualifies(candidate: Candidate, intent: QueryIntent) -> bool:
    """One relationship policy for extracted and indexed individual candidates."""
    if candidate.kind != "individual" or candidate.location_bucket == "X":
        return False
    query = norm(intent.audience + " " + " ".join(intent.search_terms))
    if is_founder_query(intent):
        roles = [a for a in candidate.assertions if a.relationship == "founded"]
        valid = bool(roles)
        if "startup" in query:
            valid = valid and any(re.search(r"\bstartup(?:s)?\b", norm(a.evidence_span)) for a in roles)
    elif "owner" in query:
        # The request is for business owners.  An independently documented
        # founder/co-founder of the *named restaurant business* is an eligible
        # ownership relationship too; a founder of restaurant software is not.
        ownership = [a for a in candidate.assertions if a.relationship in {"owns", "founded"}]
        subject = [word for word in norm(intent.search_terms[0]).split()
                   if word not in {"owner", "owners", "proprietor", "proprietors"}]
        industry = subject[-1] if subject else ""
        valid = bool(ownership) and (not industry or any(
            re.search(rf"\b{re.escape(industry)}s?\b", norm(a.evidence_span + " " + a.object))
            for a in [*ownership, *(a for a in candidate.assertions
                                    if a.relationship in {"works_as", "business_operates_in"})]))
        if intent.location.city or intent.location.country:
            requested_place = norm(intent.location.city or intent.location.country or "")
            valid = valid and any(a.relationship == "business_operates_in" and
                norm(a.object) == requested_place and
                (not candidate.company or norm(candidate.company) in norm(a.evidence_span))
                for a in candidate.assertions)
    elif re.search(r"\b(?:fan|fans|lover|lovers|enthusiast|enthusiasts|supporter|supporters)\b", query):
        valid = any(a.relationship == "interested_in" for a in candidate.assertions)
        if intent.location.city or intent.location.country:
            valid = valid and any(a.relationship == "person_based_in" for a in candidate.assertions)
    else:
        valid = any(a.relationship == "works_as" for a in candidate.assertions)
        if intent.location.city or intent.location.country:
            valid = valid and any(a.relationship == "person_based_in" for a in candidate.assertions)
    if intent.strict_location and (intent.location.city or intent.location.country):
        valid = valid and any(a.relationship in {"person_based_in", "business_operates_in"} for a in candidate.assertions)
    return valid


def qualification_outcomes(candidate: Candidate, intent: QueryIntent) -> dict:
    """Private, explainable final-qualification gates for diagnostics only."""
    query = norm(intent.audience + " " + " ".join(intent.search_terms))
    owner_query = "owner" in query
    founder_or_owner = [a for a in candidate.assertions if a.relationship in {"founded", "owns"}]
    requested_place = norm(intent.location.city or intent.location.country or "")
    operation_claims = [a for a in candidate.assertions if a.relationship == "business_operates_in"]
    operation_in_requested_place = any(norm(a.object) == requested_place for a in operation_claims) if requested_place else True
    industry = next((word for word in reversed(norm(intent.search_terms[0]).split())
                     if word not in {"owner", "owners", "proprietor", "proprietors"}), "")
    industry_supported = (not industry or any(
        re.search(rf"\b{re.escape(industry)}s?\b", norm(a.evidence_span + " " + a.object))
        for a in [*founder_or_owner, *operation_claims]))
    role_passed = bool(founder_or_owner) if owner_query else any(
        a.relationship in {"founded", "owns", "works_as", "interested_in"} for a in candidate.assertions)
    profile_passed = bool(candidate.profiles)
    result = {
        "person_identity": {"passed": bool(candidate.name and candidate.identity),
                            "source_urls": sorted({a.source_url for a in founder_or_owner})},
        "founder_or_ownership_evidence": {"passed": role_passed,
                                             "relationships": sorted({a.relationship for a in founder_or_owner})},
        "restaurant_operation_in_requested_location": {
            "passed": operation_in_requested_place and industry_supported,
            "requested_location": intent.location.city or intent.location.country,
            "observed_locations": sorted({a.object for a in operation_claims}),
            "industry_supported": industry_supported,
        },
        "attributable_personal_social_profile": {"passed": profile_passed,
                                                    "urls": [profile.url for profile in candidate.profiles]},
        "final_qualified": qualifies(candidate, intent),
    }
    missing = []
    if not result["person_identity"]["passed"]:
        missing.append("missing_person_identity")
    if not result["founder_or_ownership_evidence"]["passed"]:
        missing.append("missing_founder_or_ownership_evidence")
    if not result["restaurant_operation_in_requested_location"]["passed"]:
        missing.append("missing_restaurant_operation_in_requested_location")
    if not result["attributable_personal_social_profile"]["passed"]:
        missing.append("missing_attributable_personal_social_profile")
    result["final_rejection_reason"] = "qualified" if result["final_qualified"] else ",".join(missing)
    return result


def collect_evidence_candidates(hits: list[SourceHit], intent: QueryIntent, usage=None) -> tuple[list[Candidate], list[SourceDocument]]:
    """Preserve the existing profile path and add source-backed biography candidates."""
    documents = [doc for hit in hits if (doc := classify_source(hit))]
    original_existing = collect_candidates(hits, intent, usage)
    source_by_url = {doc.url: doc for doc in documents}
    existing = [candidate for candidate in original_existing if candidate.kind == "business"
                or source_by_url.get(candidate.anchor_url, None) is None
                or source_by_url[candidate.anchor_url].source_type == "social_profile"]
    if usage is not None:
        retained = {id(candidate) for candidate in existing}
        usage.accepted_candidates -= sum(c.state == "QUALIFIED" for c in original_existing if id(c) not in retained)
        usage.potential_candidates -= sum(c.state == "POTENTIAL" for c in original_existing if id(c) not in retained)
    for candidate in existing:
        candidate.identity = _identity(candidate.name, candidate.anchor_url)
        candidate.source_type = source_by_url[candidate.anchor_url].source_type if candidate.anchor_url in source_by_url else None
        if candidate.source_type == "social_profile":
            candidate.accounts = [AccountEvidence(url=p.url, platform=p.platform, owner=candidate.identity,
                source_url=p.source_url, attribution="indexed_profile") for p in candidate.profiles]
            matches = extract_assertions(source_by_url[candidate.anchor_url], intent)
            candidate.assertions = next((claims for entity, claims in matches if entity.name == candidate.name), [])
            if candidate.state == "QUALIFIED" and not qualifies(candidate, intent):
                candidate.state = "POTENTIAL"
                if usage is not None:
                    usage.accepted_candidates -= 1
                    usage.potential_candidates += 1
    candidates = list(existing)
    for doc in documents:
        if doc.source_type == "social_profile":
            continue  # Existing URL-specific profile classification remains authoritative.
        # Directories can name people, but their claims require corroboration.
        for entity, assertions in extract_assertions(doc, intent):
            role = next((a for a in assertions if a.relationship in {"founded", "owns", "works_as", "interested_in"}), None)
            if not role:
                continue
            # A founder title without an explicitly named business may be
            # useful source context, but "restaurant owner" is a role label,
            # not a business association for an owner prospect.
            if ("owner" in norm(intent.audience + " " + " ".join(intent.search_terms))
                    and role.relationship in {"founded", "owns"}
                    and norm(role.object) == norm(intent.search_terms[0])):
                continue
            person_place = next((a for a in assertions if a.relationship == "person_based_in"), None)
            business_place = next((a for a in assertions if a.relationship == "business_operates_in"), None)
            candidate = Candidate(name=entity.name, kind="individual", identity=entity.identity,
                anchor_url=doc.url, audience_evidence=role.evidence_span,
                source_name=doc.provider, source_type=doc.source_type,
                state="POTENTIAL",
                company=role.object if role.relationship in {"founded", "owns"}
                    and role.object != norm(intent.search_terms[0]) else None,
                location=person_place.object if person_place else None,
                location_bucket="A" if person_place else ("B" if business_place else "C"),
                role_source_url=role.source_url, role_evidence_type=role.confidence,
                location_source_url=person_place.source_url if person_place else None,
                assertions=assertions,
                entities=[entity] + ([Entity(identity=_identity(role.object, doc.url),
                    kind="business", name=role.object)] if role.relationship in {"founded", "owns"}
                    and role.object != norm(intent.search_terms[0]) else []))
            qualified = doc.source_type != "directory" and qualifies(candidate, intent)
            candidate.state = "QUALIFIED" if qualified else "POTENTIAL"
            candidates.append(candidate)
            if usage is not None:
                if qualified:
                    usage.accepted_candidates += 1
                else:
                    usage.potential_candidates += 1
    return candidates, documents
