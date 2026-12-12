"""FastAPI application factory, async lifespan, and shared client container.

Why: creates and tears down shared async resources (`AsyncSqliteSaver`, `LongTermMemoryStore`,
`MCPClientWrapper`, `ToolGateway`, compiled LangGraph with RLM + HITL) in a single
lifespan while supporting clean dependency injection in offline tests.

Task: T11  (see docs/todo/T11-*.md)
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI

from cb_assistant.agents.graph import GraphDependencies, build_graph
from cb_assistant.agents.rlm.research_agent import make_research_node
from cb_assistant.api.middleware import RequestContextMiddleware, register_exception_handlers
from cb_assistant.api.routes import admin, auth, chat, feedback, health, search
from cb_assistant.auth.users import UserStore, get_user_store
from cb_assistant.config import Settings, get_settings
from cb_assistant.logging import configure_logging, get_logger
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.memory.short_term import open_checkpointer
from cb_assistant.observability.audit import AuditLogger
from cb_assistant.observability.langsmith import configure_langsmith
from cb_assistant.tools import MCPClientWrapper, ToolGateway, create_default_registry

FeedbackHandler = Callable[[dict[str, Any]], Awaitable[None]]
ReadinessProbe = Callable[[], Awaitable[str]]

_logger = get_logger(__name__)


@dataclass
class AppContainer:
    """Runtime container holding shared clients and compiled graph on `app.state.container`."""

    settings: Settings
    gateway: ToolGateway
    memory_store: LongTermMemoryStore
    graph: Any
    user_store: UserStore = field(default_factory=get_user_store)
    mcp_client: MCPClientWrapper | None = None
    feedback_handler: FeedbackHandler | None = None
    checkpointer_ready: bool = True
    readiness_probes: dict[str, ReadinessProbe] = field(default_factory=dict)

    async def check_readiness(self) -> dict[str, str]:
        """Evaluate readiness of core stores, graph, and any registered external probes."""
        checks: dict[str, str] = {
            "checkpointer": "ok" if self.checkpointer_ready else "degraded",
            "graph": "ok" if self.graph is not None else "degraded",
        }
        try:
            await self.memory_store.initialize()
            checks["memory_store"] = "ok"
        except Exception as exc:
            checks["memory_store"] = f"degraded:{type(exc).__name__}"

        for name, probe in self.readiness_probes.items():
            try:
                checks[name] = await probe()
            except Exception as exc:
                checks[name] = f"degraded:{type(exc).__name__}"

        return checks


def create_app(
    *,
    container: AppContainer | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the CB-Assist FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if container is not None:
            app.state.container = container
            yield
            return

        cfg = settings if settings is not None else get_settings()
        configure_logging()
        configure_langsmith(cfg)
        _logger.info("api.startup", env=cfg.app_env)

        async with AsyncExitStack() as stack:
            saver = await stack.enter_async_context(
                open_checkpointer(cfg.checkpoint_db, settings=cfg)
            )
            memory_store = await stack.enter_async_context(
                LongTermMemoryStore(cfg.memory_db, settings=cfg)
            )
            audit_logger = AuditLogger()
            mcp_client = MCPClientWrapper(server_url=cfg.mcp_server_url)
            registry = create_default_registry(
                mcp_client=mcp_client,
                audit_logger=audit_logger,
            )
            gateway = ToolGateway(registry, audit_logger=audit_logger, settings=cfg)
            research_node = make_research_node(settings=cfg)
            deps = GraphDependencies(
                gateway=gateway,
                memory_store=memory_store,
                research_node=research_node,
            )
            graph = build_graph(deps, checkpointer=saver)

            app.state.container = AppContainer(
                settings=cfg,
                gateway=gateway,
                memory_store=memory_store,
                graph=graph,
                user_store=get_user_store(),
                mcp_client=mcp_client,
                checkpointer_ready=True,
            )
            try:
                yield
            finally:
                _logger.info("api.shutdown")

    app = FastAPI(
        title="CB-Assist API",
        version="0.1.0",
        description="Commercial Bank enterprise knowledge assistant API.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(chat.router)
    app.include_router(search.router)
    app.include_router(feedback.router)
    app.include_router(admin.router)

    return app


app = create_app()
