"""Safe, bounded article text extraction for user-provided URLs."""

from html.parser import HTMLParser
import ipaddress
import socket
from urllib.parse import urlparse

import httpx


class ArticleFetchError(ValueError):
    """Raised when a URL cannot be safely fetched or parsed."""


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, _attrs) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self.skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"} and self.skip_depth:
            self.skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            value = " ".join(data.split())
            if value:
                self.parts.append(value)


def _assert_public_host(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ArticleFetchError("Only public http(s) URLs are supported")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ArticleFetchError("The URL host could not be resolved") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ArticleFetchError("Private or local network URLs are not allowed")


def fetch_article(url: str, max_bytes: int = 2_000_000) -> dict[str, str]:
    _assert_public_host(url)
    try:
        with httpx.Client(timeout=8.0, follow_redirects=False, headers={"User-Agent": "NewsSignalCheck/1.0"}) as client:
            response = client.get(url)
            response.raise_for_status()
    except (httpx.HTTPError, ValueError) as exc:
        raise ArticleFetchError("The article URL could not be fetched") from exc
    if len(response.content) > max_bytes:
        raise ArticleFetchError("The article response is too large")

    content_type = response.headers.get("content-type", "").lower()
    if "text/html" not in content_type and "text/plain" not in content_type:
        raise ArticleFetchError("The URL did not return HTML or plain text")
    if "text/html" in content_type:
        parser = _TextExtractor()
        parser.feed(response.text)
        text = " ".join(parser.parts)
    else:
        text = " ".join(response.text.split())
    if len(text) < 20:
        raise ArticleFetchError("The extracted article text is too short")
    return {"text": text[:20_000], "title": ""}
