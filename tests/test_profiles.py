from app.schemas import Candidate, ProfileEvidence, Platform
from app.services.deduplication_service import consolidate
from app.services.profile_extractor import extract_first_party_links
from app.utils.contacts import contact_from_uri


def candidate(name, url, platform=Platform.linkedin, bucket="A", kind="individual"):
    return Candidate(name=name, kind=kind, anchor_url=url, location=None,
        location_bucket=bucket, audience_evidence="Founder of ExampleStartup",
        profiles=[ProfileEvidence(platform=platform, url=url, source_url=url,
            level="E2", account_type=kind)])


def test_same_name_different_urls_do_not_merge():
    profiles, buckets = consolidate([
        candidate("Alex Smith", "https://www.linkedin.com/in/alex-smith"),
        candidate("Alex Smith", "https://x.com/anotheralex", Platform.x),
    ], limit=6)
    assert len(profiles) == 2


def test_same_url_dedupes():
    item = candidate("Jane Doe", "https://www.linkedin.com/in/jane-doe")
    profiles, _ = consolidate([item, item.model_copy(deep=True)], limit=6)
    assert len(profiles) == 1


def test_first_party_crosslink_merges():
    bio = candidate("Jane Doe", "https://example.org/team/jane-doe", Platform.google)
    bio.profiles.append(ProfileEvidence(platform=Platform.linkedin,
        url="https://www.linkedin.com/in/jane-doe", source_url=bio.anchor_url,
        level="E3", account_type="individual"))
    social = candidate("Jane Doe", "https://www.linkedin.com/in/jane-doe")
    profiles, _ = consolidate([bio, social], limit=6)
    assert len(profiles) == 1
    assert {x.platform for x in profiles[0].social_link} == {Platform.linkedin, Platform.google}


def test_first_party_extractor_accepts_explicit_links():
    c = candidate("Jane Doe", "https://example.org/team/jane-doe", Platform.google)
    html = '''<html><body><main><h1>Jane Doe</h1>
    <p>Jane Doe founded ExampleStartup in London.</p>
    <a href="https://www.linkedin.com/in/jane-doe">LinkedIn</a>
    <a href="mailto:jane@example.org">Email</a>
    <a href="tel:+12025550123">Phone</a>
    <a href="https://wa.me/12025550123">WhatsApp</a>
    <a href="https://www.instagram.com/jane.example/">Instagram</a>
    </main></body></html>'''
    result = extract_first_party_links(html, c.anchor_url, c)
    assert {e.platform for e in result.profiles} == {Platform.linkedin, Platform.instagram}
    assert any(x.platform == Platform.email for x in result.contacts)
    assert any(x.platform == Platform.whatsapp for x in result.contacts)
    from app.utils import contacts
    if contacts.phonenumbers is None:
        assert not any(x.platform == Platform.phone for x in result.contacts)  # optional parser unavailable offline
    else:
        assert any(x.platform == Platform.phone for x in result.contacts)  # required package installed in deployment


def test_person_bio_with_wrong_name_does_not_attribute():
    c = candidate("Jane Doe", "https://example.org/team/jane-doe", Platform.google)
    result = extract_first_party_links('''<main><h1>Alexander Smith</h1><a href="https://instagram.com/alex">Instagram</a></main>''',c.anchor_url,c)
    assert result.profiles == [] and result.contacts == []


def test_invalid_contacts_rejected():
    assert contact_from_uri("mailto:not-an-email") is None
    assert contact_from_uri("tel:12345") is None
    assert contact_from_uri("https://wa.me/notanumber") is None
