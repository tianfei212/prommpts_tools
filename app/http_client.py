from __future__ import annotations
import httpx
import logging
import time
import json
from typing import Dict, Any, Optional
from urllib.parse import urlparse, parse_qsl, urlencode, urlunparse

logger = logging.getLogger("network")


def _redact_url(url: str) -> str:
    """Redact sensitive query params like API keys/tokens from URL for logging."""
    try:
        parsed = urlparse(url)
        qs = parse_qsl(parsed.query, keep_blank_values=True)
        redacted_keys = {"key", "api_key", "token", "access_token"}
        new_qs = []
        for k, v in qs:
            if k.lower() in redacted_keys:
                new_qs.append((k, "***"))
            else:
                new_qs.append((k, v))
        new_query = urlencode(new_qs)
        return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, new_query, parsed.fragment))
    except Exception:
        return url


def _snippet_text(value: Any, *, limit: int = 1200) -> str:
    try:
        if isinstance(value, (dict, list)):
            s = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        else:
            s = str(value)
    except Exception:
        s = str(value)
    if len(s) > limit:
        return s[:limit] + "...<truncated>"
    return s


def post_json_raw(url: str, *, headers: Optional[Dict[str, str]] = None, payload: Optional[Dict[str, Any]] = None, timeout: int = 60, verify_ssl: bool = True, log_ctx: Optional[Dict[str, Any]] = None) -> str:
    """POST JSON and return raw text using httpx with connect/read timeout and SSL verify control.

    - timeout applies to connect and read.
    - raises for non-2xx status.
    - logs URL and elapsed time for every network call, with optional model/provider context.
    - additionally logs request payload snippet and response body snippet for observability.
    """
    headers = headers or {}
    timeout_cfg = httpx.Timeout(timeout=timeout, read=timeout)
    start = time.perf_counter()
    safe_url = _redact_url(url)
    model = (log_ctx or {}).get("model")
    provider = (log_ctx or {}).get("provider")
    ctx = f" provider={provider} model={model}" if (provider or model) else ""

    # Log request snippet before sending
    try:
        req_snippet = _snippet_text(payload or {})
        logger.info(f"HTTP POST {safe_url}{ctx} request_json={req_snippet}")
    except Exception:
        logger.info(f"HTTP POST {safe_url}{ctx} request_json=<unavailable>")

    try:
        with httpx.Client(timeout=timeout_cfg, verify=verify_ssl) as client:
            resp = client.post(url, json=payload or {}, headers=headers)
            resp.raise_for_status()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            # Log response snippet
            resp_snippet = _snippet_text(resp.text)
            logger.info(f"HTTP POST {safe_url}{ctx} status={resp.status_code} elapsed_ms={elapsed_ms:.1f} response_body={resp_snippet}")
            return resp.text
    except httpx.HTTPError as e:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        # Try to read response content if available
        resp_snippet = ""
        try:
            if hasattr(e, "response") and e.response is not None:
                resp_snippet = _snippet_text(e.response.text)
        except Exception:
            resp_snippet = "<unavailable>"
        logger.error(f"HTTP POST {safe_url}{ctx} error={e.__class__.__name__} elapsed_ms={elapsed_ms:.1f} detail={str(e)} response_body={resp_snippet}")
        raise