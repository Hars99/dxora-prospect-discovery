"""Validate only published contact URIs, never infer email from a person's name."""
import re
from urllib.parse import urlsplit, parse_qs
from email_validator import validate_email, EmailNotValidError
try:
    import phonenumbers
except ImportError:  # Local offline test environments may lack the optional parser.
    phonenumbers = None
from app.schemas import SocialLink, Platform


def contact_from_uri(uri: str) -> SocialLink | None:
    raw = uri.strip()
    if raw.lower().startswith("mailto:"):
        address = raw[7:].split("?", 1)[0].strip()
        try:
            return SocialLink(platform=Platform.email, link="mailto:" + validate_email(address, check_deliverability=False).normalized)
        except EmailNotValidError:
            return None
    if raw.lower().startswith("tel:"):
        raw_number = raw[4:].split("?", 1)[0]
        if not phonenumbers:
            # Syntax-only fallback when package is absent; never infer country codes.
            # Production installs phonenumbers for actual country-plan validation.
            return None
        try:
            number = phonenumbers.parse(raw_number, None)
            if phonenumbers.is_valid_number(number):
                formatted = phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)
                return SocialLink(platform=Platform.phone, link="tel:" + formatted)
        except phonenumbers.NumberParseException:
            pass
        return None
    parsed = urlsplit(raw)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"}:
        return None
    number = ""
    if host == "wa.me":
        number = parsed.path.strip("/")
    elif host == "api.whatsapp.com" and parsed.path == "/send":
        number = parse_qs(parsed.query).get("phone", [""])[0]
    if re.fullmatch(r"\d{8,15}", number):
        return SocialLink(platform=Platform.whatsapp, link="https://wa.me/" + number)
    return None


def unique_contacts(uris: list[str]) -> list[SocialLink]:
    unique = {}
    for uri in uris[:80]:
        item = contact_from_uri(uri)
        if item:
            unique[(item.platform, item.link)] = item
    return list(unique.values())[:8]
