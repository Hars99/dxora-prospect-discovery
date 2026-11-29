import pytest
import httpx
from app.schemas import Platform
from app.utils.urls import canonical_url, platform_for_url
from app.utils.safe_fetch import fetch_public_html, UnsafeURL, FetchUnavailable

@pytest.mark.parametrize("url", [
    "http://example.com/bio", "https://localhost/team/bob", "https://127.0.0.1/",
    "https://user:password@example.org/x", "https://example.org:8080/bio",
    "file:///etc/passwd", "https://example.org/a%5cb", "https://example.org//double",
    "https://169.254.169.254/latest/",
])
def test_unsafe_urls_rejected(url):
    assert canonical_url(url) is None

def test_valid_url_canonicalized():
    assert canonical_url("https://www.linkedin.com/in/jane-doe/?utm_source=x") == "https://www.linkedin.com/in/jane-doe"
    assert platform_for_url("https://linkedin.com/feed/") is None
    assert platform_for_url("https://instagram.com/p/XYZ/") is None

def test_linkedin_trusted_country_subdomain_is_canonical_profile():
    cases = [
        "https://uk.linkedin.com/in/hector-campbell",
        "https://uk.linkedin.com/in/neilcocker",
        "https://uk.linkedin.com/in/anoukmoll",
        "https://www.linkedin.com/in/rahimnathwani",
    ]
    for url in cases:
        assert platform_for_url(url) == Platform.linkedin
    assert canonical_url(cases[0]) == "https://www.linkedin.com/in/hector-campbell"
    assert platform_for_url("https://linkedin.com.evil.example/in/hector-campbell") is None


def test_facebook_and_threads_public_profile_shapes():
    assert platform_for_url("https://www.facebook.com/jane.example") == Platform.facebook
    assert platform_for_url("https://www.threads.net/@jane.example") == Platform.threads
    assert platform_for_url("https://www.facebook.com/groups/example") is None
    assert platform_for_url("https://threads.net/search") is None
    assert platform_for_url("https://threads.net.evil.example/@jane") is None

@pytest.mark.asyncio
async def test_fetch_rejects_private_dns(monkeypatch):
    async def bad_dns(host):
        raise UnsafeURL("private IP")
    monkeypatch.setattr("app.utils.safe_fetch.resolve_public_ip", bad_dns)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
        with pytest.raises(UnsafeURL):
            await fetch_public_html("https://example.org/team/jane", client)

@pytest.mark.asyncio
async def test_redirect_to_localhost_is_blocked(monkeypatch):
    async def public_dns(host):
        return "93.184.215.14"
    monkeypatch.setattr("app.utils.safe_fetch.resolve_public_ip", public_dns)
    transport = httpx.MockTransport(lambda request: httpx.Response(302, headers={"location": "https://localhost/admin"}))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(UnsafeURL):
            await fetch_public_html("https://example.org/team/jane", client)

@pytest.mark.asyncio
async def test_oversized_fetch_blocked(monkeypatch):
    async def public_dns(host):
        return "93.184.215.14"
    monkeypatch.setattr("app.utils.safe_fetch.resolve_public_ip", public_dns)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=httpx.ByteStream(b"A"*300000), headers={"content-type": "text/html"}))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(FetchUnavailable):
            await fetch_public_html("https://example.org/team/jane", client)

@pytest.mark.asyncio
async def test_social_platform_not_fetched(monkeypatch):
    async def public_dns(host):
        return "93.184.215.14"
    monkeypatch.setattr("app.utils.safe_fetch.resolve_public_ip", public_dns)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
        with pytest.raises(UnsafeURL):
            await fetch_public_html("https://www.linkedin.com/in/jane", client)
