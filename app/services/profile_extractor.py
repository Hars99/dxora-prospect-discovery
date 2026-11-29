"""Evidence-backed first-party link extraction. No social-login scraping."""
from dataclasses import dataclass
import json
import re
from urllib.parse import urljoin, urlsplit
from bs4 import BeautifulSoup
from app.schemas import Candidate, ProfileEvidence, SocialLink, Platform, SourceDocument
from app.utils.urls import canonical_url, platform_for_url, known_domain
from app.utils.contacts import unique_contacts

@dataclass
class PageEvidence:
    profiles: list[ProfileEvidence]
    contacts: list[SocialLink]


def public_page_document(html: str, page_url: str, source_type: str) -> SourceDocument:
    """Retain bounded, visible public text as evidence from a safe website fetch."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script, style, noscript, iframe, footer, nav, aside, form"):
        tag.decompose()
    region = soup.find("main") or soup.find("article") or soup.body or soup
    heading = region.find("h1")
    title = heading.get_text(" ", strip=True) if heading else (soup.title.get_text(" ", strip=True) if soup.title else "")
    return SourceDocument(url=page_url, provider="public_site", title=title[:300],
        text=region.get_text(" ", strip=True)[:5000], source_type=source_type)


def extract_first_party_links(html: str, page_url: str, candidate: Candidate) -> PageEvidence:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script, style, noscript, iframe"):
        if tag.name == "script" and tag.get("type", "").casefold() == "application/ld+json":
            continue
        tag.decompose()
    # Only a specific biography page can be treated as personal first-party evidence.
    # Company homepages and business pages are business accounts, not owner's personal links.
    region = soup.find("main") or soup.find("article") or soup.body or soup
    for tag in region.select("footer, nav, aside, form"):
        tag.decompose()
    heading = " ".join(x.get_text(" ", strip=True) for x in region.select("h1,h2")[:4])
    context = " ".join([heading, region.get_text(" ", strip=True)[:2500]]).casefold()
    if candidate.kind == "individual":
        tokens = [t.casefold() for t in candidate.name.split() if len(t) > 2]
        h1 = region.find("h1")
        identity_heading = h1.get_text(" ", strip=True).casefold() if h1 else ""
        if len(tokens) < 2 or not all(re.search(r"\b" + re.escape(t) + r"\b", identity_heading) for t in tokens[:2]):
            return PageEvidence([], [])
        # A staff listing with several names is not a person-specific biography.
        if len(region.select("h2, h3")) > 4 and len(region.select("article")) > 1:
            return PageEvidence([], [])
    profiles: list[ProfileEvidence] = []
    uris: list[str] = []
    seen = set()
    raw_links = [(a.get("href", "").strip(), bool(a.find_parent(["footer", "nav", "aside"])))
                 for a in region.select("a[href]")[:150]]
    # Public sameAs and rel=me declarations are explicit account cross-links.
    for a in soup.find_all(["link", "a"], href=True):
        rel = a.get("rel", [])
        rel_tokens = {str(item).casefold() for item in (rel if isinstance(rel, list) else [rel])}
        if "me" in rel_tokens:
            raw_links.append((a.get("href", "").strip(), False))
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.get_text(strip=True))
        except (json.JSONDecodeError, TypeError):
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            if candidate.kind == "individual":
                types = item.get("@type", [])
                types = [types] if isinstance(types, str) else types
                schema_name = item.get("name")
                if (not isinstance(types, list) or "Person" not in types
                        or (schema_name is not None and
                            (not isinstance(schema_name, str) or
                             schema_name.casefold().strip() != candidate.name.casefold().strip()))):
                    continue
            same_as = item.get("sameAs", [])
            if isinstance(same_as, str):
                same_as = [same_as]
            if isinstance(same_as, list):
                raw_links.extend((link, False) for link in same_as if isinstance(link, str))
    for raw, in_layout_chrome in raw_links:
        if candidate.kind == "individual" and in_layout_chrome:
            continue
        if not raw:
            continue
        if raw.startswith(("mailto:", "tel:")):
            uris.append(raw)
            continue
        link = urljoin(page_url, raw)
        if "wa.me/" in link or "api.whatsapp.com/send" in link:
            uris.append(link)
            continue
        clean = canonical_url(link)
        if not clean or clean in seen:
            continue
        platform = platform_for_url(clean, candidate.kind)
        if platform is None or platform == Platform.google:
            continue
        seen.add(clean)
        profiles.append(ProfileEvidence(
            platform=platform, url=clean, source_url=page_url, level="E3",
            account_type=candidate.kind, note="Public first-party page linked to this profile",
        ))
    # Even a company main page might list many staff members. Personal contact links
    # are only attributed on a person-specific bio page confirmed above.
    # Plain-text email can be attributed only when this is the validated personal
    # biography and the address appears with an explicit Email label. Business
    # pages keep their own contacts and never transfer them to an owner.
    if candidate.kind == "individual":
        for match in re.finditer(r"\bEmail\s*:\s*([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})\b", region.get_text(" ", strip=True), re.I):
            uris.append("mailto:" + match.group(1))
    return PageEvidence(profiles, unique_contacts(uris))


def is_first_party_site(candidate: Candidate) -> bool:
    clean = canonical_url(candidate.anchor_url)
    if not clean:
        return False
    host = known_domain(urlsplit(clean).hostname or "")
    from app.utils.urls import HOSTS
    return host not in HOSTS
