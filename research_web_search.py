"""Opt-in public web lookup for the research Agent."""
from __future__ import annotations

import html
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx

BRAVE_WEB_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"


def web_search_available() -> bool:
    return bool(os.environ.get("BRAVE_SEARCH_API_KEY", "").strip())


def _plain(value, limit):
    if not isinstance(value, str):
        return ""
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value)).split())[:limit]


def _external_url(value) -> str | None:
    if not isinstance(value, str) or len(value) > 2000:
        return None
    try:
        url = urlsplit(value)
        if url.scheme in {"http", "https"} and url.hostname and not (url.username or url.password):
            return value
    except ValueError:
        pass
    return None


async def search_public_web(query: str) -> dict:
    """Send only the user-entered query. The application supplies no model or research context."""
    key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    lookup = {
        "provider": "Brave Search",
        "query": query,
        "searched_at": datetime.now(timezone.utc).isoformat(),
        "sources": [],
    }
    if not key:
        return {**lookup, "status": "unconfigured", "message": "网页搜索服务尚未配置，继续本地研究。"}
    try:
        async with httpx.AsyncClient(timeout=12, follow_redirects=False) as client:
            response = await client.get(
                BRAVE_WEB_SEARCH_URL,
                params={"q": query, "count": 5, "result_filter": "web", "text_decorations": "false"},
                headers={"Accept": "application/json", "X-Subscription-Token": key},
            )
            response.raise_for_status()
        results = (response.json().get("web") or {}).get("results", [])
        if not isinstance(results, list):
            raise ValueError("Invalid search results")
    except httpx.TimeoutException:
        return {**lookup, "status": "timeout", "message": "网页搜索超时，继续本地研究。"}
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return {**lookup, "status": "unavailable", "message": "网页搜索暂时不可用，继续本地研究。"}

    visited = set()
    for row in results:
        if not isinstance(row, dict):
            continue
        url = _external_url(row.get("url"))
        if url is None or url in visited:
            continue
        visited.add(url)
        lookup["sources"].append({
            "title": _plain(row.get("title"), 240) or url,
            "url": url,
            "description": _plain(row.get("description"), 650),
            "page_date": _plain(row.get("page_age") or row.get("age"), 80),
        })
        if len(lookup["sources"]) == 5:
            break
    if not lookup["sources"]:
        return {**lookup, "status": "empty", "message": "网页搜索没有返回可引用的结果，继续本地研究。"}
    return {**lookup, "status": "complete",
            "message": "外部摘要分别保留来源和时间，可能采用不同口径。用于提出研究问题和假设。"}
