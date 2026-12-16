"""Transparent source indicators without unsupported publisher judgments."""

import ipaddress
from typing import Any
from urllib.parse import urlparse


def analyze_source(url: str) -> dict[str, Any]:
    """Return observable URL indicators; never label a publisher trustworthy."""
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    try:
        ipaddress.ip_address(hostname)
        is_ip_address = True
    except ValueError:
        is_ip_address = False

    indicators = {
        "https": parsed.scheme == "https",
        "hostname_present": bool(hostname),
        "is_ip_address": is_ip_address,
        "has_explicit_port": parsed.port is not None,
        "has_path": bool(parsed.path and parsed.path != "/"),
    }
    notes = []
    if not indicators["https"]:
        notes.append("The URL does not use HTTPS.")
    if is_ip_address:
        notes.append("The source uses an IP address instead of a domain name.")
    if not notes:
        notes.append("No obvious URL-level warning was detected.")
    return {
        "url": url,
        "domain": hostname,
        "assessment": "review_required",
        "indicators": indicators,
        "notes": notes,
        "message": "URL indicators are not a publisher reliability verdict; review the source and evidence directly.",
    }
