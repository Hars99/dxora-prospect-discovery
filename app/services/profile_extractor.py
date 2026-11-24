"""Evidence-backed first-party link extraction. No social-login scraping."""
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit
from bs4 import BeautifulSoup
from app.schemas import Candidate, ProfileEvidence, SocialLink, Platform
from app.utils.urls import canonical_url, platform_for_url, known_domain
from app.utils.contacts import unique_contacts

@dataclass
class PageEvidence:
    profiles: list[ProfileEvidence]
    contacts: list[SocialLink]


def extract_first_party_links(html: str, page_url: str, candidate: Candidate) -> PageEvidence:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.select("script, style, noscript, iframe"):
        tag.decompose()
    # Only a specific biography page can be treated as personal first-party evidence.
    # Company homepages and business pages are business accounts, not owner's personal links.
    region = soup.find("main") or soup.find("article") or soup.body or soup
    heading = " ".join(x.get_text(" ", strip=True) for x in region.select("h1,h2")[:4])
    context = " ".join([heading, region.get_text(" ", strip=True)[:2500]]).casefold()
    if candidate.kind == "individual":
        tokens = [t.casefold() for t in candidate.name.split() if len(t) > 2]
        if len(tokens) < 2 or not all(t in context for t in tokens[:2]):
            return PageEvidence([], [])
    profiles: list[ProfileEvidence] = []
    uris: list[str] = []
    seen = set()
    for a in region.select("a[href]")[:150]:
        raw = a.get("href", "").strip()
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
    return PageEvidence(profiles, unique_contacts(uris))


def is_first_party_site(candidate: Candidate) -> bool:
    clean = canonical_url(candidate.anchor_url)
    if not clean:
        return False
    host = known_domain(urlsplit(clean).hostname or "")
    from app.utils.urls import HOSTS
    return host not in HOSTS
