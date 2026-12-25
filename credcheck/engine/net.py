"""One HTTP GET that is safe to point at a link somebody else wrote.

The host is resolved once, every address is checked, and the connection goes to that
checked address. Checking the name and then letting the HTTP client resolve it again
would leave a gap where the answer can change to an internal address. Redirects are
followed by hand so each hop gets the same treatment, and bodies are capped.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import time
from dataclasses import dataclass
from urllib.parse import urljoin

import httpx

USER_AGENT = "credibility-checker/1.0"
TIMEOUT = httpx.Timeout(15.0, connect=8.0)
TOTAL_SECONDS = 60
MAX_REDIRECTS = 5
_SENSITIVE = {"authorization", "cookie"}


class Refused(Exception):
    """The request is not allowed, or the answer is too big. Trying again won't help."""


def failure(error: str, retryable: bool = False, **extra) -> dict:
    return {"ok": False, "error": error, "retryable": retryable, **extra}


@dataclass(frozen=True)
class Response:
    status: int
    url: str
    content: bytes

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.content)


def public_address(host: str, port: int) -> str:
    """An address for this host that is on the public internet, or Refused."""
    try:
        found = [info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    except (socket.gaierror, UnicodeError) as error:
        raise httpx.ConnectError(f"{host} does not resolve") from error
    for address in found:
        ip = ipaddress.ip_address(address.split("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        if not ip.is_global or ip.is_multicast:
            raise Refused("refusing to contact a private address")
    return next((a for a in found if ":" not in a), found[0])


def get(url: str, params: dict | None = None, headers: dict | None = None,
        max_bytes: int = 3_000_000) -> Response:
    """max_bytes=0 means only the status matters, so the body is never read."""
    headers = {"User-Agent": USER_AGENT, **(headers or {})}
    try:
        target = httpx.URL(url, params=params) if params else httpx.URL(url)
    except httpx.InvalidURL as error:
        raise Refused("not a valid link") from error
    deadline = time.monotonic() + TOTAL_SECONDS
    with httpx.Client(timeout=TIMEOUT, trust_env=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            if target.scheme not in ("http", "https") or not target.host:
                raise Refused("only http and https links can be checked")
            port = target.port or (443 if target.scheme == "https" else 80)
            if port not in (80, 443):
                raise Refused("only the standard web ports can be checked")
            address = public_address(target.host, port)
            request = client.build_request(
                "GET", target.copy_with(host=address), headers={**headers, "Host": target.netloc.decode()},
                extensions={"sni_hostname": target.raw_host.decode()})
            response = client.send(request, stream=True)
            try:
                location = response.headers.get("location")
                if response.is_redirect and location:
                    following = httpx.URL(urljoin(str(target), location))
                    if following.host != target.host:
                        headers = {k: v for k, v in headers.items() if k.lower() not in _SENSITIVE}
                    target = following
                    continue
                return Response(response.status_code, str(target), _body(response, max_bytes, deadline))
            finally:
                response.close()
    raise Refused("too many redirects")


def _body(response: httpx.Response, max_bytes: int, deadline: float) -> bytes:
    if not max_bytes:
        return b""
    chunks, size = [], 0
    for chunk in response.iter_bytes():
        size += len(chunk)
        if size > max_bytes:
            raise Refused("the file is too large")
        if time.monotonic() > deadline:
            raise httpx.ReadTimeout("the download took too long")
        chunks.append(chunk)
    return b"".join(chunks)
