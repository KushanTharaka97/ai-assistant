"""CLI: verify Gemini chat, Gemini embeddings, Pinecone and LangSmith are reachable.

Responsibility: fail fast, before any feature work, if a key is wrong or a service is down.
Each check is independent, time-boxed and prints only the exception class and message, never
a secret. Exit code is 0 only when all four checks pass (used by `make smoke`).

Bootstrap exception: reads env vars directly (via python-dotenv) because `config.get_settings()`
only arrives in T01. Switch to `get_settings()` once it exists.

Task: T00  (see docs/todo/T00-*.md)
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from dotenv import load_dotenv
from pydantic import SecretStr

CHECK_TIMEOUT_SECONDS = 30
GREEN, RED, RESET = "\033[32m", "\033[31m", "\033[0m"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one connectivity check."""

    name: str
    ok: bool
    detail: str


Check = tuple[str, Callable[[], Awaitable[str]]]


def _require(var: str) -> str:
    """Return a required env var or raise a message that names the variable (not its value)."""
    value = os.environ.get(var, "").strip()
    if not value:
        raise RuntimeError(f"{var} is not set in .env")
    return value


async def check_gemini_chat() -> str:
    """Send "ping" to the fast Gemini model and return the model name plus a reply preview."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = os.environ.get("GEMINI_FAST_MODEL", "gemini-2.5-flash")
    llm = ChatGoogleGenerativeAI(model=model, api_key=_require("GOOGLE_API_KEY"), max_retries=1)
    reply = await llm.ainvoke("ping")
    return f"{model} replied {str(reply.content)[:40]!r}"


async def check_gemini_embedding() -> str:
    """Embed one string and assert the vector has the dimension the Pinecone index expects."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    model = os.environ.get("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    dim = int(os.environ.get("EMBEDDING_DIM", "768"))
    embeddings = GoogleGenerativeAIEmbeddings(
        model=model, api_key=SecretStr(_require("GOOGLE_API_KEY")), output_dimensionality=dim
    )
    vector = await embeddings.aembed_query("ping")
    if len(vector) != dim:
        raise RuntimeError(f"expected {dim} dims, got {len(vector)}")
    return f"{model} returned {len(vector)} dims"


async def check_pinecone() -> str:
    """List indexes; the Pinecone SDK call is blocking so it runs in a worker thread."""
    from pinecone import Pinecone

    client = Pinecone(api_key=_require("PINECONE_API_KEY"))
    indexes = await asyncio.to_thread(client.list_indexes)
    names = [index.name for index in indexes]
    return f"{len(names)} index(es): {', '.join(names) or 'none yet'}"


def _first_langsmith_project() -> str | None:
    """Fetch at most one project so the check does not page through every project."""
    from langsmith import Client

    client = Client(api_key=_require("LANGSMITH_API_KEY"))
    project = next(iter(client.list_projects(limit=1)), None)
    return project.name if project else None


async def check_langsmith() -> str:
    """Authenticate against LangSmith by listing projects (blocking SDK, so thread-wrapped)."""
    first = await asyncio.to_thread(_first_langsmith_project)
    return f"authenticated, first project: {first or 'none yet'}"


CHECKS: list[Check] = [
    ("Gemini chat", check_gemini_chat),
    ("Gemini embedding", check_gemini_embedding),
    ("Pinecone list_indexes", check_pinecone),
    ("LangSmith list_projects", check_langsmith),
]


async def run_check(name: str, check: Callable[[], Awaitable[str]]) -> CheckResult:
    """Run one check under a timeout and turn any failure into a result instead of raising.

    The broad except is deliberate: a smoke test must report every failure, not crash on one.
    """
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_SECONDS):
            return CheckResult(name, True, await check())
    except Exception as exc:
        return CheckResult(name, False, f"{type(exc).__name__}: {str(exc)[:200]}")


async def run_all(checks: list[Check]) -> list[CheckResult]:
    """Run all checks concurrently; results keep the order of `checks`."""
    return list(await asyncio.gather(*(run_check(name, fn) for name, fn in checks)))


def render(result: CheckResult) -> str:
    """Format one result as a green or red line."""
    mark, colour = ("✓", GREEN) if result.ok else ("✗", RED)
    return f"{colour}{mark}{RESET} {result.name}: {result.detail}"


def main(checks: list[Check] | None = None) -> int:
    """Run the checks, print one line each and return the process exit code."""
    load_dotenv()
    results = asyncio.run(run_all(checks if checks is not None else CHECKS))
    for result in results:
        print(render(result))
    passed = sum(r.ok for r in results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
