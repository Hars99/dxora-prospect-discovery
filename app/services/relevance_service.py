"""Deterministic qualification from source evidence, never from a generated identity."""
import re
from html import unescape
from urllib.parse import urlsplit
from app.schemas import Candidate, QueryIntent, ProfileEvidence, SourceHit, Platform
from app.utils.urls import canonical_url, platform_for_url, HOSTS, known_domain

BAD_NAMES = {"home", "login", "profile", "search", "sign up", "sign in", "not found", "pages", "directory"}
OWNER_SIGNALS = {"owner", "founder", "co-founder", "cofounder", "ceo", "principal", "proprietor", "restaurantier"}
FAN_SIGNALS = {"fan", "fans", "lover", "lovers", "enthusiast", "enthusiasts", "supporter", "supporters", "community"}


def norm(value: str) -> str:
    value = unescape(re.sub(r"<[^>]*>", " ", value))
    return " ".join(re.sub(r"[^\w]+", " ", value.casefold()).split())


def person_name(title: str) -> str | None:
    clean = unescape(re.sub(r"<[^>]*>", "", title)).strip()
    clean = re.split(r"\s+(?:\||–|—|-|/)\s+", clean, maxsplit=1)[0]
    clean = re.sub(r"\s*\(@[\w.-]+\).*", "", clean).strip()
    clean = re.sub(r"(?i)^(?:meet|about|profile of|dr\.?|mr\.?|mrs\.?)\s+", "", clean).strip()
    words = clean.split()
    if len(words) not in range(2, 7) or len(clean) > 80:
        return None
    if norm(clean) in BAD_NAMES or any(x in norm(clean) for x in ["people also", "results for", "football lovers", "cricket lovers", "startup founders"]):
        return None
    if not all(any(c.isalpha() for c in word) for word in words):
        return None
    return clean


def business_name(title: str) -> str | None:
    clean = unescape(re.sub(r"<[^>]*>", "", title)).strip()
    clean = re.split(r"\s+(?:\||–|—|-|/)\s+", clean, maxsplit=1)[0].strip()
    if not (3 <= len(clean) <= 100) or norm(clean) in BAD_NAMES:
        return None
    return clean


def has_audience_evidence(text: str, intent: QueryIntent, kind: str = "individual") -> bool:
    value = norm(text)
    terms = [norm(x) for x in [intent.audience, intent.interest or "", *intent.search_terms]]
    terms = [term for term in terms if len(term) >= 4]
    phrase = any(term in value for term in terms)
    role_text = norm(" ".join([intent.audience, intent.interest or "", *intent.search_terms]))
    if any(sport in role_text for sport in ["football", "cricket"]):
        sport = "football" if "football" in role_text else "cricket"
        return sport in value and (any(signal in value for signal in FAN_SIGNALS) or "creator" in value or "club" in value)
    if any(term in role_text for term in ["owner", "founder"]):
        owner_evidence = any(re.search(r"\b" + re.escape(w) + r"\b", value) for w in OWNER_SIGNALS)
        if kind == "individual":
            # Being mentioned on an agency website does not prove a person is its owner.
            return owner_evidence and (phrase or any(x in value for x in ["agency", "marketing", "restaurant", "startup", "business"]))
        # Business fallback: relevant actual business, without inventing an owner.
        if "marketing" in role_text or "agency" in role_text:
            return "marketing" in value or "agency" in value
        if "restaurant" in role_text:
            return "restaurant" in value or "cafe" in value
        return "startup" in value or "business" in value
    return phrase or any(len(t) > 5 and t in value for t in terms)


def location_quality(text: str, intent: QueryIntent) -> tuple[str | None, str]:
    city = intent.location.city
    state = intent.location.state
    country = intent.location.country
    evidence = norm(text)
    if not (city or state or country):
        return None, "A"
    aliases = {"washington dc": ["washington dc", "washington d c", "district of columbia", "washington, dc"],
               "new york": ["new york", "nyc"], "dubai": ["dubai"], "london": ["london"], "ahmedabad": ["ahmedabad"]}
    city_markers = aliases.get(norm(city), [norm(city)]) if city else []
    if city and any(c and c in evidence for c in city_markers):
        # Only output known location; adding normalized country is not proof of residence.
        return city, "A"
    if state and norm(state) in evidence:
        return state, "B"
    country_aliases = {"usa": ["usa", "united states", "u s a"], "uk": ["uk", "united kingdom", "england"],
                       "uae": ["uae", "united arab emirates"], "india": ["india"]}
    if country and any(x in evidence for x in country_aliases.get(norm(country), [norm(country)])):
        return country, "B"
    # Reject only an *explicit* conflicting base location, not a passing mention
    # of a different city (e.g. clients or trips). The list is deliberately small:
    # unrecognized places stay unknown and are never invented.
    known_places = ["washington dc", "new york", "london", "dubai", "ahmedabad",
                    "los angeles", "san francisco", "chicago", "mumbai", "hyderabad",
                    "bengaluru", "delhi", "paris", "toronto", "singapore"]
    target = norm(city or "")
    for place in known_places:
        if place != target and re.search(r"\b(?:based|located|lives|living|resident)\s+in\s+" + re.escape(place) + r"\b", evidence):
            return None, "X"
    return None, "C"


NON_PROSPECT_HOSTS = {
    "tripadvisor.com", "yelp.com", "justdial.com", "zomato.com", "clutch.co",
    "yellowpages.com", "medium.com", "wikipedia.org", "reddit.com",
    "glassdoor.com", "indeed.com", "theguardian.com", "bbc.com",
    "youtube.com", "google.com", "google.co.in", "businessinsider.com",
}


def is_plausible_first_party_business(url: str, brand_name: str) -> bool:
    host = known_domain(urlsplit(url).hostname or "")
    if host in HOSTS or host in NON_PROSPECT_HOSTS or any(host.endswith("." + blocked) for blocked in NON_PROSPECT_HOSTS):
        return False
    prefix = host.split(".")[0].replace("-", "").replace("_", "")
    brand = [word for word in norm(brand_name).split() if len(word) >= 4 and word not in {"restaurant", "agency", "marketing", "services", "company", "official", "group", "cafe"}]
    return any(word in prefix for word in brand) or prefix in "".join(brand)


def build_candidates(hits: list[SourceHit], intent: QueryIntent) -> list[Candidate]:
    candidates: list[Candidate] = []
    seen: set[str] = set()
    for hit in hits:
        url = canonical_url(hit.url)
        if not url or url in seen:
            continue
        # Detect person vs business independently of query so business fallback is explicit.
        individual_platform = platform_for_url(url, "individual")
        business_platform = platform_for_url(url, "business")
        owner_target = any(x in norm(intent.audience) for x in ["owner", "founder"])
        business_markers = {"agency", "restaurant", "cafe", "studio", "solutions", "consulting", "services", "inc", "llc", "company", "marketing"}
        title_tokens = set(norm(hit.title).split())
        # Social URL shape alone does not determine person vs company: especially
        # Facebook and Instagram support both account kinds.
        explicitly_business = bool(owner_target and title_tokens & business_markers and business_platform)
        kind = "business" if explicitly_business else "individual" if individual_platform else "business" if business_platform else None
        if kind is None:
            continue
        platform = business_platform if kind == "business" else individual_platform
        name = person_name(hit.title) if kind == "individual" else business_name(hit.title)
        if not name or not platform:
            continue
        # A generic directory/search result is not a prospect's own public profile.
        if platform == Platform.google and kind == "business" and not is_plausible_first_party_business(url, name):
            continue
        context = f"{hit.title} {hit.snippet}"
        if not has_audience_evidence(context, intent, kind):
            continue
        # Owner searches return a named person first, but correctly labeled business fallback is allowed.
        if kind == "business" and intent.target_type == "individual" and not any(
            word in norm(intent.audience) for word in ["owner", "founder", "agency", "restaurant"]
        ):
            continue
        location, bucket = location_quality(context, intent)
        if bucket == "X" or (intent.strict_location and bucket != "A"):
            continue
        # A indexed profile has source evidence that search provider returned it, but we have
        # NOT independently confirmed that the social platform is reachable/active.
        entry = ProfileEvidence(platform=platform, url=url, source_url=url,
                                level="E2", account_type=kind,
                                note=f"{hit.provider} indexed result connects name to audience")
        candidates.append(Candidate(name=name, kind=kind, anchor_url=url, location=location,
                                    location_bucket=bucket, audience_evidence=context[:1100],
                                    profiles=[entry], source_name=hit.provider))
        seen.add(url)
    return candidates
