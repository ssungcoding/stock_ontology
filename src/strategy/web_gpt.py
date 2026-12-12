"""One stateless, web-only request per decision, with a record of consulted sources."""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, TypeVar

from openai import OpenAI, OpenAIError
from pydantic import BaseModel

from src.core.config import Settings

T = TypeVar("T", bound=BaseModel)
SEARCH_LIMIT = 3
_URL_DATE_RE = re.compile(r"(20[0-9]{2})([-/]?)(0[1-9]|1[0-2])\2(0[1-9]|[12][0-9]|3[01])")


def extract_url_dates(url: str) -> list[date]:
    """Extract valid calendar dates (YYYY-MM-DD, YYYY/MM/DD, YYYYMMDD) appearing in a URL."""
    found: list[date] = []
    for match in _URL_DATE_RE.finditer(url):
        y, _, m, d = match.groups()
        try:
            found.append(date(int(y), int(m), int(d)))
        except ValueError:
            continue
    return found


def is_post_as_of_url(url: str, as_of: date) -> bool:
    """Return True if the URL contains any calendar date strictly after as_of."""
    return any(dt > as_of for dt in extract_url_dates(url))


class IncompleteResponse(RuntimeError):
    pass


def web_client(settings: Settings) -> OpenAI:
    if not settings.openai_api_key or not settings.openai_model:
        raise RuntimeError("OPENAI_API_KEY와 OPENAI_MODEL이 필요합니다.")
    return OpenAI(api_key=settings.openai_api_key, base_url="https://api.openai.com/v1",
                  timeout=180, max_retries=0)


def ask_web(client: OpenAI, model: str, instructions: str, payload: dict, schema: type[T]) -> tuple[T, dict]:
    try:
        result = client.responses.create(
            model=model, store=False, instructions=instructions,
            input=json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
            tools=[{"type": "web_search"}], tool_choice="required", max_tool_calls=SEARCH_LIMIT,
            include=["web_search_call.action.sources"], max_output_tokens=6000,
            text={"format": {"type": "json_schema", "name": schema.__name__,
                             "schema": schema.model_json_schema(), "strict": True}},
        )
    except OpenAIError as exc:
        raise RuntimeError(f"웹 검색 요청 실패 ({type(exc).__name__}, {getattr(exc, 'code', None)}, "
                           f"{getattr(exc, 'param', None)})") from None
    searches = [item.action.model_dump(mode="json") for item in result.output
                if item.type == "web_search_call" and item.status == "completed"]
    urls = sorted({source["url"] for action in searches for source in action.get("sources") or []
                   if (source.get("url") or "").startswith(("https://", "http://"))})
    if result.status == "incomplete":
        raise IncompleteResponse(f"응답 미완료 ({result.id})")
    if result.status != "completed" or not searches or len(searches) > SEARCH_LIMIT or not urls:
        raise RuntimeError(f"웹 검색 검증 실패 ({result.status}, 검색 {len(searches)}회, URL {len(urls)}건)")
    metadata: dict[str, Any] = {
        "response_id": result.id, "model": result.model, "created_at": result.created_at,
        "searches": searches, "urls": urls, "usage": result.usage.model_dump() if result.usage else None,
    }
    return schema.model_validate_json(result.output_text), metadata
