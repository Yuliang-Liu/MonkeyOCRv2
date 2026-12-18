"""Model endpoint handling."""

import warnings
from urllib.parse import urlparse, urlunparse


def normalize_server_url(server_url: str) -> str:
    server_url = (server_url or "").strip().rstrip("/")
    if not server_url:
        return ""
    if "://" not in server_url:
        server_url = "http://" + server_url
    parsed = urlparse(server_url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported server URL scheme: {parsed.scheme}. Use http:// or https://.")
    if parsed.scheme == "https" and parsed.hostname in {"127.0.0.1", "localhost", "0.0.0.0"}:
        warnings.warn(
            f"Server URL {server_url} uses HTTPS for a local vLLM endpoint. "
            "vLLM serve defaults to plain HTTP; using http:// instead.",
            RuntimeWarning,
        )
        parsed = parsed._replace(scheme="http")
        server_url = urlunparse(parsed)
    return server_url.rstrip("/")
