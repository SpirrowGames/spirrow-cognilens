"""integrate_page tool implementation."""

from __future__ import annotations

from typing import Any

from cognilens.config import get_settings
from cognilens.core.integrate import integrate_page as _integrate_page
from cognilens.llm import LLMClient, create_llm_client


async def integrate_page(
    existing_page: str,
    sources: list[dict[str, Any]],
    schema: str,
    topic: str,
    known_keys: list[str] | None = None,
    *,
    llm: LLMClient | None = None,
) -> dict[str, Any]:
    """Integrate new sources into a wiki page body. See cognilens.core.integrate."""
    settings = get_settings()
    client = llm if llm is not None else create_llm_client(settings.llm)
    return await _integrate_page(
        client,
        settings.llm,
        existing_page=existing_page,
        sources=sources,
        schema=schema,
        topic=topic,
        known_keys=known_keys,
    )
