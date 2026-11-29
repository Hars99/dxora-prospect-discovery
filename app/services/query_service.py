"""Intent parsing and budget-aware platform-specific query planning."""
import re
import unicodedata
from app.schemas import QueryIntent
from app.config import Settings
from app.services.llm_service import understand, normalize_geography, LLMUnavailable
from app.services.relevance_service import norm


def search_component(value: str | None, limit: int = 100) -> str:
    """Make model and user-derived text a bounded quoted-search operand.

    Search syntax is owned by this module.  Quotation marks and control characters
    in untrusted intent fields therefore cannot add operators or a new site filter.
    """
    text = unicodedata.normalize("NFKC", value or "")
    text = "".join(char if char.isprintable() and char not in {'"', "'", "\\"} else " " for char in text)
    return " ".join(text.split())[:limit]


def quoted(value: str | None) -> str:
    component = search_component(value)
    return f'"{component}"' if component else ""


def subject_phrase(intent: QueryIntent) -> str:
    """Keep the audience subject while varying role words across searches."""
    topic = search_component(intent.search_terms[0])
    subject = re.sub(r"(?i)\b(?:co[- ]?founders?|owners?|proprietors?|fans?|lovers?|enthusiasts?|supporters?)\b", " ", topic)
    return " ".join(subject.split()) or topic


def discovery_routes(intent: QueryIntent) -> list[str]:
    """Small deterministic route selector; routes are evidence sources, not agents."""
    value = " ".join((intent.audience, intent.interest or "", *intent.search_terms)).casefold()
    routes = []
    if any(term in value for term in ("owner", "founder", "proprietor", "agency", "restaurant")):
        routes.extend(["business_first", "person_first"])
    elif any(term in value for term in ("fan", "lover", "enthusiast", "supporter", "creator", "community")):
        routes.extend(["content_community", "person_first"])
    else:
        routes.extend(["person_first", "content_community"])
    return routes


def make_queries(intent: QueryIntent) -> list[tuple[str, str]]:
    """Spend two initial calls on sources likely to name a person and their role."""
    loc = search_component(intent.location.city or intent.location.country)
    topic = subject_phrase(intent)
    base = " ".join(quoted(part) for part in (topic, loc) if part)
    audience = " ".join((intent.audience, intent.interest or "", *intent.search_terms)).casefold()
    requested = {item.casefold() for item in intent.preferred_platforms}
    if any(word in audience for word in ("founder", "owner", "proprietor")):
        role = "(owner OR founder)" if any(word in audience for word in ("owner", "proprietor")) else "(founder OR cofounder)"
        second = ("Instagram", f"{base} {role} site:instagram.com/") if "instagram" in requested else \
                 ("X", f"{base} {role} site:x.com/") if requested & {"x", "twitter"} else \
                 ("LinkedIn", f"{base} {role} site:linkedin.com/in/")
        return [("Biography", f"{base} {role} biography interview"), second]
    if any(word in audience for word in ("fan", "lover", "enthusiast", "supporter", "hobby")):
        second = ("Instagram", f"{base} (fan OR enthusiast) site:instagram.com/") if "instagram" in requested else \
                 ("X", f"{base} (fan OR enthusiast) site:x.com/")
        return [("Individual", f"{base} (fan OR enthusiast) personal profile"), second]
    if any(word in audience for word in ("creator", "influencer", "artist", "musician", "vlogger")):
        return [("Biography", f"{base} creator biography"),
                ("Instagram", f"{base} site:instagram.com/")]
    return [("Biography", f"{base} biography professional"),
            ("LinkedIn", f"{base} site:linkedin.com/in/")]


def should_search_youtube(intent: QueryIntent) -> bool:
    """Reserve scarce YouTube quota for queries where a channel is meaningful evidence."""
    value = " ".join([intent.audience, intent.interest or "", *intent.search_terms]).casefold()
    return any(word in value for word in ["creator", "youtube", "channel", "vlogger", "video producer"])


def enrichment_queries(intent: QueryIntent, tried: set[str]) -> list[tuple[str, str]]:
    """Fill platform categories only when initial candidate coverage is insufficient."""
    loc = " ".join(search_component(x) for x in [intent.location.city, intent.location.country] if x)
    base = " ".join(part for part in (quoted(intent.search_terms[0]), quoted(loc)) if part)
    domains = [
        ("LinkedIn", "linkedin.com/in/"), ("Instagram", "instagram.com/"),
        ("X", "x.com/"), ("Facebook", "facebook.com/"), ("Threads", "threads.net/@"),
    ]
    return [(name, f"{base} site:{domain}") for name, domain in domains if name not in tried]


def identity_enrichment_queries(name: str, intent: QueryIntent, existing_platforms: set[str], company: str | None = None,
                                person_location: str | None = None) -> list[tuple[str, str]]:
    """Search missing accounts for one qualified person, never for more prospects."""
    interest_audience = bool(re.search(r"\b(?:fans?|lovers?|enthusiasts?|supporters?)\b",
                                       " ".join((intent.audience, *intent.search_terms)), re.I))
    domains = ([("X", "x.com/"), ("Instagram", "instagram.com/"),
                ("Facebook", "facebook.com/"), ("Threads", "threads.net/@"),
                ("YouTube", "youtube.com/@"), ("LinkedIn", "linkedin.com/in/")]
               if interest_audience else
               [("LinkedIn", "linkedin.com/in/"), ("X", "x.com/"),
                ("Instagram", "instagram.com/"), ("Facebook", "facebook.com/"),
                ("Threads", "threads.net/@"), ("YouTube", "youtube.com/@")])
    role = subject_phrase(intent) if interest_audience else search_component(intent.search_terms[0])
    # Search engines frequently index compound surnames with or without a
    # space.  Keep the legal/display spelling first and add only that one
    # deterministic display-name variant; it is discovery help, never proof.
    name_parts = name.split()
    surname_variant = (" ".join([name_parts[0], "".join(name_parts[1:])])
                       if len(name_parts) >= 3 else None)
    name_term = quoted(name)
    if surname_variant and surname_variant.casefold() != name.casefold():
        name_term = f"({quoted(name)} OR {quoted(surname_variant)})"
    identity = name_term + (f' {quoted(company)}' if company else f' {quoted(role)}'
                              + (f' {quoted(person_location)}' if person_location else ''))
    return [(platform, f'{identity} site:{domain}')
            for platform, domain in domains if platform not in existing_platforms]


def recovery_query(intent: QueryIntent) -> tuple[str, str]:
    """One different source strategy when the initial pass identifies nobody."""
    place = search_component(intent.location.city or intent.location.country)
    audience = " ".join((intent.audience, *intent.search_terms)).casefold()
    topic = subject_phrase(intent)
    if any(word in audience for word in ("owner", "founder", "proprietor")):
        return "Named biography", f'{quoted(topic)} {quoted(place)} "founded by" OR "owned by"'
    if any(word in audience for word in ("fan", "lover", "enthusiast", "supporter")):
        return "Personal interest", f'{quoted(topic)} {quoted(place)} "I am a fan" OR "enthusiast"'
    return "Named biography", f'{quoted(topic)} {quoted(place)} "meet" biography'


def biography_query(name: str, intent: QueryIntent) -> str:
    """Search a named biography when company evidence is unavailable."""
    return f'{quoted(name)} {quoted(subject_phrase(intent))} biography'


def verification_queries(name: str, intent: QueryIntent, company: str | None = None) -> list[tuple[str, str]]:
    """Evidence searches for a potential person; they do not discover new prospects."""
    role = subject_phrase(intent)
    place = search_component(intent.location.city or intent.location.country)
    identity = f'{quoted(name)} {quoted(company)}' if company else f'{quoted(name)} {quoted(role)}'
    audience = " ".join((intent.audience, *intent.search_terms)).casefold()
    signal = ("owner" if "owner" in audience else "founder" if "founder" in audience
              else "fan" if re.search(r"\b(?:fans?|lovers?|enthusiasts?|supporters?)\b", audience)
              else "professional")
    return [
        ("Verification", f'{identity} {quoted(place)} {signal}'),
        ("LinkedIn", f'{quoted(name)} {quoted(role)} site:linkedin.com/in/'),
    ]


def business_location_query(company: str, intent: QueryIntent) -> str:
    """One business-first lookup; it verifies operations, not person identity."""
    place = search_component(intent.location.city or intent.location.country)
    industry = next((word for word in reversed(norm(intent.search_terms[0]).split())
                     if word not in {"owner", "owners", "proprietor", "proprietors"}), "business")
    return " ".join(part for part in (quoted(company), quoted(industry), quoted(place)) if part)
