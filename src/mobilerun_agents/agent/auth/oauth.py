"""OpenRouter's user-approved API key flow. No registered client ID is required."""

import base64
import hashlib
import secrets
import time
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

from httpx import BaseTransport

from mobilerun_agents.clients.openrouter import exchange_key
from mobilerun_agents.errors.oauth import OAuthError


def _callback(make_url: Callable[[str], str]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}

    class Handler(BaseHTTPRequestHandler):
        timeout = 2

        def log_message(self, format: str, *args: object) -> None:
            pass  # Request targets contain authorization codes.

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if url.path != "/callback":
                self.send_error(404)
                return
            result.update(parse_qs(url.query) or {"error": ["cancelled"]})
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(b"Return to the terminal to finish setup.")

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        target = make_url(f"http://127.0.0.1:{server.server_port}/callback")
        if not webbrowser.open(target):
            raise OAuthError("Could not open the browser. Use an API key instead.")
        deadline = time.monotonic() + 120
        while not result:
            server.timeout = deadline - time.monotonic()
            if server.timeout <= 0:
                raise OAuthError("Browser sign-in timed out.")
            server.handle_request()
    return result


def browser_key(
    callback: Callable[[Callable[[str], str]], dict[str, list[str]]] = _callback,
    transport: BaseTransport | None = None,
) -> str:
    verifier, state = secrets.token_urlsafe(48), secrets.token_urlsafe(32)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    )

    def auth_url(callback_url: str) -> str:
        return "https://openrouter.ai/auth?" + urlencode(
            dict(
                callback_url=callback_url,
                state=state,
                code_challenge=challenge,
                code_challenge_method="S256",
            )
        )

    try:
        response = callback(auth_url)
    except OSError:
        raise OAuthError("Browser sign-in failed. Try again or use an API key.") from None
    codes = response.get("code", [])
    if response.get("state") != [state] or len(codes) != 1 or not codes[0]:
        raise OAuthError("Browser sign-in cancelled or invalid callback.")
    return exchange_key(codes[0], verifier, transport=transport)
