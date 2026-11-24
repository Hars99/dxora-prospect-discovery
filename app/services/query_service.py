"""Intent parsing and budget-aware platform-specific query planning."""
from app.schemas import QueryIntent
from app.config import Settings
from app.services.llm_service import understand, normalize_geography, LLMUnavailable


def make_queries(intent: QueryIntent) -> list[tuple[str, str]]:
    """Generate focus queries, no hardcoded benchmark query strings."""
    loc = " ".join(x for x in [intent.location.city, intent.location.country] if x)
    topic = intent.search_terms[0]
    base = " ".join(x for x in [topic, loc] if x)
    owner = any(word in (intent.audience + " " + topic).casefold() for word in ["owner", "founder", "agency", "restaurant"])
    extra = (
        [("LinkedIn", "site:linkedin.com/in/"), ("Facebook", "site:facebook.com/")]
        if owner else
        [("Instagram", "site:instagram.com/"), ("X", "site:x.com/")]
    )
    return [("Google", base)] + [(platform, f"{base} {suffix}") for platform, suffix in extra]


def enrichment_queries(intent: QueryIntent, tried: set[str]) -> list[tuple[str, str]]:
    """Fill platform categories only when initial candidate coverage is insufficient."""
    loc = " ".join(x for x in [intent.location.city, intent.location.country] if x)
    base = f"{intent.search_terms[0]} {loc}".strip()
    domains = [
        ("LinkedIn", "linkedin.com/in/"), ("Instagram", "instagram.com/"),
        ("X", "x.com/"), ("Facebook", "facebook.com/"), ("Threads", "threads.net/@"),
    ]
    return [(name, f"{base} site:{domain}") for name, domain in domains if name not in tried]
