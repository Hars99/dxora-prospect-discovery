"""Strict, canonical URLs; exact known profile patterns only."""
import re
import ipaddress
from urllib.parse import urlsplit, urlunsplit, parse_qs, unquote
from app.schemas import Platform

HOSTS = {
    "linkedin.com": Platform.linkedin,
    "instagram.com": Platform.instagram,
    "x.com": Platform.x,
    "twitter.com": Platform.x,
    "facebook.com": Platform.facebook,
    "youtube.com": Platform.youtube,
    "threads.net": Platform.threads,
    "threads.com": Platform.threads,
}
TRUSTED_SOCIAL_SUBDOMAINS = {
    "linkedin.com": {"www", "uk", "in"},
}
BLOCKED = {"localhost", "localhost.localdomain", "metadata.google.internal"}
SOCIAL_RESERVED = {
    Platform.linkedin: {"feed", "jobs", "company", "posts", "groups", "learning", "search"},
    Platform.instagram: {"p", "reels", "reel", "stories", "explore", "accounts", "about", "direct"},
    Platform.x: {"i", "home", "search", "explore", "intent", "share", "settings"},
    Platform.facebook: {"watch", "reel", "groups", "events", "share", "login", "marketplace", "help"},
    Platform.threads: {"search", "activity", "following", "settings"},
    Platform.youtube: {"watch", "results", "shorts", "feed", "playlist", "user"},
}


def known_domain(host: str) -> str:
    host = host.lower().strip(".")
    # Only canonicalize explicitly trusted social subdomains.  This prevents a
    # deceptive host such as linkedin.com.evil.example from ever matching LinkedIn.
    for domain, subdomains in TRUSTED_SOCIAL_SUBDOMAINS.items():
        if host in {f"{sub}.{domain}" for sub in subdomains}:
            return domain
    if re.fullmatch(r"[a-z]{2}\.linkedin\.com", host):
        return "linkedin.com"
    for prefix in ("www.", "m.", "mobile."):
        if host.startswith(prefix):
            host = host[len(prefix):]
            break
    return host


def canonical_url(raw: str) -> str | None:
    try:
        parsed = urlsplit(raw.strip())
        if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.username or parsed.password:
            return None
        if parsed.port not in (None, 443):
            return None
        host = parsed.hostname.lower().rstrip(".")
        # Preserve the existing www canonical form while treating the trusted UK
        # LinkedIn host as the same profile identity.
        if re.fullmatch(r"[a-z]{2}\.linkedin\.com", host):
            host = "www.linkedin.com"
        if host in BLOCKED or not re.fullmatch(r"[a-z0-9.-]+", host):
            return None
        if "." not in host or ".." in host or len(host) > 253:
            return None
        if any(part.startswith("-") or part.endswith("-") for part in host.split(".")):
            return None
        try:
            ipaddress.ip_address(host)
            return None
        except ValueError:
            pass
        path = unquote(parsed.path or "/")
        if any(ord(x) < 32 for x in path) or "\\" in path or "//" in path:
            return None
        path = re.sub("/+", "/", path)
        query = ""
        if known_domain(host) == "facebook.com" and path.lower() == "/profile.php":
            ident = parse_qs(parsed.query).get("id", [""])[0]
            if re.fullmatch(r"\d{4,20}", ident):
                query = "id=" + ident
        return urlunsplit(("https", host, path.rstrip("/") or "/", query, ""))
    except (ValueError, UnicodeError):
        return None


def platform_for_url(raw: str, kind: str = "individual") -> Platform | None:
    canonical = canonical_url(raw)
    if not canonical:
        return None
    parsed = urlsplit(canonical)
    host = known_domain(parsed.hostname or "")
    segments = [s for s in parsed.path.split("/") if s]
    platform = HOSTS.get(host)
    if not platform:
        # A public website's own about/bio page can count as a Google-discovered profile.
        if kind == "business" or any(s.lower() in {"team", "people", "founders", "bio", "about", "author", "staff"} for s in segments[:-1]):
            return Platform.google
        return None
    if not segments:
        return None
    first = segments[0].lower()
    if first in SOCIAL_RESERVED.get(platform, set()):
        return None
    if platform == Platform.linkedin:
        if kind == "individual" and len(segments) == 2 and first == "in":
            return platform
        if kind == "business" and len(segments) == 2 and first == "company":
            return platform
        return None
    if platform == Platform.youtube:
        if len(segments) == 2 and first == "channel" and segments[1].startswith("UC"):
            return platform
        if len(segments) == 1 and first.startswith("@"):
            return platform
        return None
    if platform == Platform.threads:
        return platform if len(segments) == 1 and first.startswith("@") else None
    if platform == Platform.facebook and first == "profile.php":
        return platform if parsed.query.startswith("id=") else None
    if platform in {Platform.x, Platform.instagram, Platform.facebook}:
        return platform if len(segments) == 1 and len(first) >= 2 else None
    return None
