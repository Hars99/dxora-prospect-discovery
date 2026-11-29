"""Bounded public HTTPS fetch with DNS validation and pinned connection address.

Never fetch arbitrary URLs without these protections. Social sites are excluded from this
fetcher; the integration only reads eligible public first-party sites.
"""
import asyncio
import ipaddress
import socket
from urllib.parse import urlsplit, urljoin
import httpx
from app.utils.urls import canonical_url, HOSTS, known_domain

MAX_BYTES = 250_000
MAX_REDIRECTS = 2

class UnsafeURL(ValueError):
    pass

class FetchUnavailable(RuntimeError):
    pass


async def resolve_public_ip(host: str) -> str:
    try:
        records = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise FetchUnavailable("dns_resolution_failed") from exc
    addresses = [ipaddress.ip_address(record[4][0]) for record in records]
    if not addresses:
        raise FetchUnavailable("no_dns_addresses")
    if any(not addr.is_global or addr.is_multicast or addr.is_reserved for addr in addresses):
        raise UnsafeURL("Hostname resolves to a non-public IP")
    return str(next((addr for addr in addresses if addr.version == 4), addresses[0]))


async def fetch_public_html(raw_url: str, client: httpx.AsyncClient, timeout: float = 6) -> str:
    current = canonical_url(raw_url)
    if not current:
        raise UnsafeURL("Only safe public HTTPS URLs are allowed")
    for _ in range(MAX_REDIRECTS + 1):
        parsed = urlsplit(current)
        hostname = parsed.hostname or ""
        if known_domain(hostname) in HOSTS:
            raise UnsafeURL("Do not fetch social-media websites")
        ip = await resolve_public_ip(hostname)
        pinned = httpx.URL(current).copy_with(host=ip)
        try:
            async with client.stream(
                "GET", pinned,
                headers={"Host": hostname, "Accept": "text/html", "Accept-Encoding": "identity", "User-Agent": "ProspectDiscoveryResearch/1.0"},
                extensions={"sni_hostname": hostname},
                timeout=timeout,
                follow_redirects=False,
            ) as response:
                if response.is_redirect:
                    target = response.headers.get("location")
                    if not target:
                        raise FetchUnavailable("redirect_without_location")
                    current = canonical_url(urljoin(current, target))
                    if not current:
                        raise UnsafeURL("Unsafe redirect")
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type not in {"text/html", "application/xhtml+xml"}:
                    raise FetchUnavailable("not_html")
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise FetchUnavailable("unsupported_content_encoding")
                body = bytearray()
                async for block in response.aiter_raw(chunk_size=8192):
                    if len(body) + len(block) > MAX_BYTES:
                        raise FetchUnavailable("page_too_large")
                    body.extend(block)
                return body.decode(response.encoding or "utf-8", errors="replace")
        except httpx.TimeoutException as exc:
            raise FetchUnavailable("timeout") from exc
        except httpx.HTTPStatusError as exc:
            raise FetchUnavailable(f"http_{exc.response.status_code}") from exc
        except httpx.HTTPError as exc:
            raise FetchUnavailable("network_error") from exc
    raise FetchUnavailable("redirect_limit_exceeded")
