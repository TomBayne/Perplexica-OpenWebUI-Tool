"""
title: Perplexica Web Search
author: tomba
author_url: https://github.com/TomBayne
description: Use a local Perplexica Search API instance for live web search
requirements: httpx
version: 20251124
"""

from datetime import datetime
from typing import Any, Callable, Dict, Optional

import httpx
from pydantic import BaseModel, Field


class Tools:
    class Valves(BaseModel):
        BASE_URL: str = Field(
            default="http://192.168.8.10:3001",
            description=(
                "Base URL for the Perplexica API "
                "(for example, http://192.168.8.10:3001)."
            ),
        )
        DEFAULT_FOCUS_MODE: str = Field(
            default="webSearch",
            description=(
                "Perplexica focusMode to use by default if the model does "
                "not specify one (for example, 'webSearch')."
            ),
        )
        DEFAULT_OPTIMIZATION_MODE: str = Field(
            default="balanced",
            description=(
                "Perplexica optimisationMode to use by default if the model "
                "does not specify one ('speed' or 'balanced')."
            ),
        )
        SYSTEM_INSTRUCTIONS: str = Field(
            default=(
                "You are a web search assistant. Prioritise accurate, "
                "up-to-date, and well-sourced information. Be concise and "
                "include relevant sources where possible."
            ),
            description=("Optional extra systemInstructions sent with each query."),
        )
        CHAT_PROVIDER_NAME: str = Field(
            default="",
            description=(
                "Optional preferred chat provider name, e.g. 'OpenAI' or "
                "'Ollama'. If empty, the first provider with chat models "
                "will be used."
            ),
        )
        CHAT_MODEL_KEY: str = Field(
            default="",
            description=(
                "Optional preferred chat model key (exact 'key' value from "
                "the /api/providers response, e.g. 'gpt-4o-mini' or "
                "'llama3.1:latest'). If empty, the provider's first chat "
                "model will be used."
            ),
        )
        EMBEDDING_PROVIDER_NAME: str = Field(
            default="",
            description=(
                "Optional preferred embedding provider name. If empty, the "
                "first provider with embedding models will be used."
            ),
        )
        EMBEDDING_MODEL_KEY: str = Field(
            default="",
            description=(
                "Optional preferred embedding model key (exact 'key' from "
                "the /api/providers response). If empty, the provider's "
                "first embedding model will be used."
            ),
        )

    def __init__(self) -> None:
        self.valves = self.Valves()

        # Disable auto-citations so our custom citation events are used.
        self.citation = False

        # Tool schema so the LLM knows when and how to call this.
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "perplexica_search",
                    "description": (
                        "Use Perplexica to search the web when you need "
                        "fresh, factual, or time-sensitive information. "
                        "Choose the focus_mode that best matches the query."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": (
                                    "The exact search query or question to "
                                    "send to Perplexica."
                                ),
                            },
                            "focus_mode": {
                                "type": "string",
                                "description": (
                                    "Which Perplexica focusMode to use. "
                                    "Pick one that best fits the task:\n"
                                    "- 'webSearch': general web search\n"
                                    "- 'academicSearch': papers, research, "
                                    "technical content\n"
                                    "- 'writingAssistant': drafting, "
                                    "editing, and writing help\n"
                                    "- 'wolframAlphaSearch': maths and "
                                    "computational queries\n"
                                    "- 'youtubeSearch': YouTube and other "
                                    "video content\n"
                                    "- 'redditSearch': discussions, "
                                    "opinions, experiences\n"
                                    "If omitted, a default general "
                                    "web search is used."
                                ),
                                "enum": [
                                    "webSearch",
                                    "academicSearch",
                                    "writingAssistant",
                                    "wolframAlphaSearch",
                                    "youtubeSearch",
                                    "redditSearch",
                                ],
                            },
                            "optimization_mode": {
                                "type": "string",
                                "description": (
                                    "Optional optimisationMode override. "
                                    "Use 'speed' for faster, cheaper "
                                    "results, or 'balanced' for better "
                                    "quality. If omitted, the default "
                                    "from the valves is used."
                                ),
                                "enum": ["speed", "balanced"],
                            },
                        },
                        "required": ["query"],
                    },
                },
            }
        ]

    async def _resolve_models(
        self,
        client,
        base_url: str,
    ) -> Dict[str, Dict[str, str]]:
        """
        Resolve chatModel and embeddingModel using /api/providers.

        Returns
        -------
        dict
            {
                "chatModel": {"providerId": "...", "key": "..."},
                "embeddingModel": {"providerId": "...", "key": "..."},
            }

        Raises
        ------
        RuntimeError
            If providers or models cannot be resolved.
        """
        response = await client.get(f"{base_url}/api/providers")
        response.raise_for_status()
        data: Dict[str, Any] = response.json()
        providers = data.get("providers") or []

        if not providers:
            raise RuntimeError("Perplexica returned no providers from /api/providers.")

        valves = self.valves

        def pick_provider(
            preferred_name: str,
            need_chat: bool,
            need_embedding: bool,
        ) -> Optional[Dict[str, Any]]:
            """
            Pick a provider that has the required model types.
            """
            candidates = providers
            if preferred_name:
                preferred_lower = preferred_name.lower()
                named = [
                    p
                    for p in providers
                    if str(p.get("name", "")).lower() == preferred_lower
                ]
                if named:
                    candidates = named

            for provider in candidates:
                has_chat = bool(provider.get("chatModels"))
                has_emb = bool(provider.get("embeddingModels"))
                if need_chat and not has_chat:
                    continue
                if need_embedding and not has_emb:
                    continue
                return provider
            return None

        # Chat provider + model.
        chat_provider = pick_provider(
            preferred_name=valves.CHAT_PROVIDER_NAME,
            need_chat=True,
            need_embedding=False,
        )
        if chat_provider is None:
            raise RuntimeError(
                "No provider with chat models found in /api/providers. "
                "Check your Perplexica model configuration."
            )

        chat_models = chat_provider.get("chatModels") or []
        if not chat_models:
            raise RuntimeError("Selected chat provider has no chatModels configured.")

        chat_model = None
        if valves.CHAT_MODEL_KEY:
            for model in chat_models:
                if model.get("key") == valves.CHAT_MODEL_KEY:
                    chat_model = model
                    break
        if chat_model is None:
            chat_model = chat_models[0]

        # Embedding provider + model.
        emb_provider = pick_provider(
            preferred_name=valves.EMBEDDING_PROVIDER_NAME,
            need_chat=False,
            need_embedding=True,
        )
        if emb_provider is None:
            raise RuntimeError(
                "No provider with embedding models found in /api/providers. "
                "Check your Perplexica model configuration."
            )

        emb_models = emb_provider.get("embeddingModels") or []
        if not emb_models:
            raise RuntimeError(
                "Selected embedding provider has no embeddingModels configured."
            )

        emb_model = None
        if valves.EMBEDDING_MODEL_KEY:
            for model in emb_models:
                if model.get("key") == valves.EMBEDDING_MODEL_KEY:
                    emb_model = model
                    break
        if emb_model is None:
            emb_model = emb_models[0]

        chat_provider_id = chat_provider.get("id")
        emb_provider_id = emb_provider.get("id")

        if not chat_provider_id or not emb_provider_id:
            raise RuntimeError(
                "Provider IDs are missing in /api/providers response. "
                "Perplexica may be misconfigured."
            )

        return {
            "chatModel": {
                "providerId": str(chat_provider_id),
                "key": str(chat_model.get("key")),
            },
            "embeddingModel": {
                "providerId": str(emb_provider_id),
                "key": str(emb_model.get("key")),
            },
        }

    async def perplexica_search(
        self,
        query: str,
        focus_mode: Optional[str] = None,
        optimization_mode: Optional[str] = None,
        __event_emitter__: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> str:
        """
        Perform a web search using the Perplexica Search API.

        Parameters
        ----------
        query:
            The user's search query.
        focus_mode:
            Optional Perplexica focusMode override.
        optimization_mode:
            Optional optimisationMode override.
        __event_emitter__:
            Optional Open WebUI event emitter for status and citation updates.
        """

        async def emit_status(description: str, done: bool = False) -> None:
            if __event_emitter__ is None:
                return

            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": description,
                        "done": done,
                    },
                }
            )

        base_url = self.valves.BASE_URL.rstrip("/")
        focus = focus_mode or self.valves.DEFAULT_FOCUS_MODE
        optimisation = optimization_mode or self.valves.DEFAULT_OPTIMIZATION_MODE

        await emit_status("Resolving Perplexica models (providers and keys)")

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                models = await self._resolve_models(client, base_url)

                payload: Dict[str, Any] = {
                    "focusMode": focus,
                    "optimizationMode": optimisation,
                    "query": query,
                    "systemInstructions": self.valves.SYSTEM_INSTRUCTIONS,
                    "history": [],
                    "stream": False,
                    "chatModel": models["chatModel"],
                    "embeddingModel": models["embeddingModel"],
                }

                await emit_status(f"Searching Perplexica for: {query}")

                response = await client.post(
                    f"{base_url}/api/search",
                    json=payload,
                )
                response.raise_for_status()
                result: Dict[str, Any] = response.json()
        except httpx.HTTPError as exc:
            await emit_status("Perplexica search failed", done=True)
            return (
                "Error while calling the Perplexica Search API over HTTP: "
                f"{exc!s}. "
                "Check that BASE_URL is correct, Perplexica is running, "
                "and that /api/providers and /api/search are reachable."
            )
        except Exception as exc:  # noqa: BLE001
            await emit_status("Perplexica search failed", done=True)
            return "Error while resolving Perplexica providers or models: " f"{exc!s}"

        await emit_status("Perplexica search complete", done=True)

        message = str(result.get("message", "")).strip()
        sources = result.get("sources") or []

        # Emit proper citation events so Open WebUI shows clickable sources.
        if __event_emitter__ and sources:
            for source in sources:
                metadata = source.get("metadata") or {}
                title = metadata.get("title") or metadata.get("url") or "Source"
                url = metadata.get("url") or ""
                page_content = source.get("pageContent") or ""

                await __event_emitter__(
                    {
                        "type": "citation",
                        "data": {
                            "document": [page_content or title],
                            "metadata": [
                                {
                                    "date_accessed": (
                                        datetime.utcnow().isoformat() + "Z"
                                    ),
                                    "source": title,
                                    "url": url,
                                }
                            ],
                            "source": (
                                {"name": title, "url": url} if url else {"name": title}
                            ),
                        },
                    }
                )

        if not message and not sources:
            return "Perplexica returned an empty response."

        lines = [message or "Perplexica did not return a main answer."]

        if sources:
            lines.append("")
            lines.append("Sources (via Perplexica):")
            for source in sources:
                metadata = source.get("metadata") or {}
                title = metadata.get("title") or metadata.get("url") or "Source"
                url = metadata.get("url") or ""
                if url:
                    lines.append(f"- {title}: {url}")
                else:
                    lines.append(f"- {title}")

        return "\n".join(lines)
