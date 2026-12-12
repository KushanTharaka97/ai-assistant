"""Integration tests for T10 human-in-the-loop (HITL) approval interrupt and resume.

Why: verifies that high-risk admin tools pause via LangGraph `interrupt()`, emit
`approval.required`, enforce Admin-only approval with audit logging, run strictly once
on approval, never run on rejection/non-Admin/malformed payload, and survive a full
checkpointer/graph restart on SQLite.

Task: T10  (see docs/todo/T10-*.md)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from cb_assistant.agents.graph import GraphDependencies, build_graph
from cb_assistant.agents.nodes.human_approval import make_human_approval_node
from cb_assistant.agents.state import principal_to_state
from cb_assistant.auth.rbac import Permission
from cb_assistant.domain import Department, Principal, Role
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.memory.short_term import open_checkpointer, thread_config
from cb_assistant.observability.audit import AuditLogger
from cb_assistant.tools.base import BaseTool, ToolRisk
from cb_assistant.tools.gateway import ToolGateway
from cb_assistant.tools.registry import ToolRegistry


class _ReindexArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recreate: bool = False


class _CountingAdminTool(BaseTool):
    name: ClassVar[str] = "reindex_documents"
    description: ClassVar[str] = "High-risk admin reindex tool"
    args_schema: ClassVar[type[BaseModel]] = _ReindexArgs
    required_permission: ClassVar[Permission] = Permission.ADMIN_TOOLS
    risk_level: ClassVar[ToolRisk] = ToolRisk.HIGH
    requires_hitl: ClassVar[bool] = True

    def __init__(self) -> None:
        self.run_count = 0

    async def run(self, principal: Principal, args: BaseModel) -> dict[str, Any]:
        self.run_count += 1
        params = _ReindexArgs.model_validate(args)
        return {"reindexed": True, "recreate": params.recreate, "run_count": self.run_count}


def _reindex_plan_json() -> str:
    return json.dumps(
        {
            "intent": "Reindex knowledge base",
            "sub_tasks": ["reindex documents"],
            "route": "tool",
            "namespaces": [],
            "filters": {},
            "needs_tools": [{"name": "reindex_documents", "args": {"recreate": True}}],
            "alpha": 0.6,
        }
    )


async def test_hitl_approve_runs_tool_once_and_audits_approver(tmp_path: Path) -> None:
    tool = _CountingAdminTool()
    audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
    gateway = ToolGateway(ToolRegistry([tool]), audit_logger=audit)
    requester = Principal(user_id="admin-1", role=Role.ADMIN, department=Department.INFRASTRUCTURE)

    async with (
        LongTermMemoryStore(tmp_path / "memory.sqlite") as store,
        open_checkpointer(tmp_path / "checkpoints.sqlite") as saver,
    ):
        deps = GraphDependencies(
            gateway=gateway,
            memory_store=store,
            supervisor_llm=RunnableLambda(lambda _: AIMessage(content=_reindex_plan_json())),
            response_llm=RunnableLambda(
                lambda _: AIMessage(content="Reindex completed successfully.")
            ),
        )
        graph = build_graph(deps, checkpointer=saver)
        cfg = thread_config("hitl-approve-1")

        # 1. Run until interrupt and verify `approval.required` custom event is emitted
        custom_events: list[dict[str, Any]] = []
        async for mode, payload in graph.astream(
            {
                "principal": principal_to_state(requester),
                "messages": [HumanMessage(content="Reindex all documents with recreate")],
            },
            config=cfg,
            stream_mode=["updates", "custom"],
        ):
            if mode == "custom":
                custom_events.append(payload)

        assert tool.run_count == 0
        assert any(e["kind"] == "approval.required" for e in custom_events)

        snap = await graph.aget_state(cfg)
        assert snap.next == ("human_approval",)
        interrupt_val = snap.tasks[0].interrupts[0].value
        assert interrupt_val["tool"] == "reindex_documents"
        assert interrupt_val["args"] == {"recreate": True}

        # 2. Resume with Admin approval -> tool runs strictly once
        resumed = await graph.ainvoke(
            Command(
                resume={
                    "approve": True,
                    "approver_id": "admin-2",
                    "approver_role": "admin",
                    "comment": "Change ticket CHG-101 verified",
                }
            ),
            config=cfg,
        )

    assert tool.run_count == 1
    assert resumed["pending_hitl"] is None
    assert resumed["hitl_approved"] is False
    assert "Reindex completed" in resumed["final_answer"]

    # Audit log recorded approver_id and comment
    records = await audit.read_recent(limit=20, tool_name="reindex_documents")
    approval_records = [
        r for r in records if r.args_summary.get("approver_id") == "admin-2"
    ]
    assert len(approval_records) == 1
    assert approval_records[0].outcome == "allowed"
    assert approval_records[0].args_summary["decision"] == "approved"
    assert "CHG-101" in approval_records[0].args_summary["comment"]


async def test_hitl_reject_and_non_admin_never_run_tool(tmp_path: Path) -> None:
    tool = _CountingAdminTool()
    audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
    gateway = ToolGateway(ToolRegistry([tool]), audit_logger=audit)
    requester = Principal(user_id="admin-1", role=Role.ADMIN, department=Department.INFRASTRUCTURE)

    async with (
        LongTermMemoryStore(tmp_path / "memory.sqlite") as store,
        open_checkpointer(tmp_path / "checkpoints.sqlite") as saver,
    ):
        deps = GraphDependencies(
            gateway=gateway,
            memory_store=store,
            supervisor_llm=RunnableLambda(lambda _: AIMessage(content=_reindex_plan_json())),
            response_llm=RunnableLambda(lambda _: AIMessage(content="should not run")),
        )
        graph = build_graph(deps, checkpointer=saver)

        # Case A: Explicit Admin rejection
        cfg_reject = thread_config("hitl-reject-1")
        paused = await graph.ainvoke(
            {
                "principal": principal_to_state(requester),
                "messages": [HumanMessage(content="Reindex now")],
            },
            config=cfg_reject,
        )
        assert "__interrupt__" in paused

        res_reject = await graph.ainvoke(
            Command(
                resume={
                    "approve": False,
                    "approver_id": "admin-2",
                    "approver_role": "admin",
                    "comment": "Maintenance window closed",
                }
            ),
            config=cfg_reject,
        )
        assert tool.run_count == 0
        assert res_reject["blocked"] is True
        assert "action cancelled" in res_reject["final_answer"].lower()

        # Case B: Non-admin attempts to approve (fail-closed)
        cfg_non_admin = thread_config("hitl-non-admin-1")
        await graph.ainvoke(
            {
                "principal": principal_to_state(requester),
                "messages": [HumanMessage(content="Reindex now")],
            },
            config=cfg_non_admin,
        )
        res_non_admin = await graph.ainvoke(
            Command(
                resume={
                    "approve": True,
                    "approver_id": "analyst-9",
                    "approver_role": "analyst",
                    "comment": "trying to approve",
                }
            ),
            config=cfg_non_admin,
        )
        assert tool.run_count == 0
        assert res_non_admin["blocked"] is True
        assert "only an admin" in res_non_admin["final_answer"].lower()

        # Case C: Malformed resume payload (fail-closed)
        cfg_bad = thread_config("hitl-malformed-1")
        await graph.ainvoke(
            {
                "principal": principal_to_state(requester),
                "messages": [HumanMessage(content="Reindex now")],
            },
            config=cfg_bad,
        )
        res_bad = await graph.ainvoke(Command(resume={"bad": "payload"}), config=cfg_bad)
        assert tool.run_count == 0
        assert res_bad["blocked"] is True
        assert "action cancelled" in res_bad["final_answer"].lower()


async def test_hitl_production_forbids_self_approval(tmp_path: Path) -> None:
    tool = _CountingAdminTool()
    audit = AuditLogger(log_path=tmp_path / "audit.jsonl")
    gateway = ToolGateway(ToolRegistry([tool]), audit_logger=audit)
    requester = Principal(user_id="admin-1", role=Role.ADMIN, department=Department.INFRASTRUCTURE)

    async with (
        LongTermMemoryStore(tmp_path / "memory.sqlite") as store,
        open_checkpointer(tmp_path / "checkpoints.sqlite") as saver,
    ):
        deps = GraphDependencies(
            gateway=gateway,
            memory_store=store,
            supervisor_llm=RunnableLambda(lambda _: AIMessage(content=_reindex_plan_json())),
            response_llm=RunnableLambda(lambda _: AIMessage(content="should not run")),
            human_approval_node=make_human_approval_node(
                audit_logger=audit,
                allow_self_approval=False,
            ),
        )
        graph = build_graph(deps, checkpointer=saver)
        cfg = thread_config("hitl-self-1")

        await graph.ainvoke(
            {
                "principal": principal_to_state(requester),
                "messages": [HumanMessage(content="Reindex now")],
            },
            config=cfg,
        )
        res = await graph.ainvoke(
            Command(
                resume={
                    "approve": True,
                    "approver_id": "admin-1",
                    "approver_role": "admin",
                    "comment": "self-approve",
                }
            ),
            config=cfg,
        )
    assert tool.run_count == 0
    assert res["blocked"] is True
    assert "cannot approve their own" in res["final_answer"].lower()


async def test_hitl_survives_server_restart_via_sqlite_checkpoint(tmp_path: Path) -> None:
    """Interrupt on server instance 1, close SQLite, reopen on instance 2, and resume."""
    checkpoint_file = tmp_path / "checkpoints.sqlite"
    memory_file = tmp_path / "memory.sqlite"
    audit_file = tmp_path / "audit.jsonl"
    requester = Principal(user_id="admin-1", role=Role.ADMIN, department=Department.INFRASTRUCTURE)
    cfg = thread_config("hitl-restart-thread")

    # --- Server instance 1: hits interrupt and shuts down ---
    tool_v1 = _CountingAdminTool()
    async with (
        LongTermMemoryStore(memory_file) as store_1,
        open_checkpointer(checkpoint_file) as saver_1,
    ):
        deps_1 = GraphDependencies(
            gateway=ToolGateway(
                ToolRegistry([tool_v1]), audit_logger=AuditLogger(log_path=audit_file)
            ),
            memory_store=store_1,
            supervisor_llm=RunnableLambda(lambda _: AIMessage(content=_reindex_plan_json())),
            response_llm=RunnableLambda(lambda _: AIMessage(content="unused")),
        )
        graph_1 = build_graph(deps_1, checkpointer=saver_1)
        paused = await graph_1.ainvoke(
            {
                "principal": principal_to_state(requester),
                "messages": [HumanMessage(content="Reindex after restart")],
            },
            config=cfg,
        )
        assert "__interrupt__" in paused
        assert tool_v1.run_count == 0

    # --- Server instance 2: brand-new graph & checkpointer on the same SQLite file ---
    tool_v2 = _CountingAdminTool()
    async with (
        LongTermMemoryStore(memory_file) as store_2,
        open_checkpointer(checkpoint_file) as saver_2,
    ):
        deps_2 = GraphDependencies(
            gateway=ToolGateway(
                ToolRegistry([tool_v2]), audit_logger=AuditLogger(log_path=audit_file)
            ),
            memory_store=store_2,
            supervisor_llm=RunnableLambda(lambda _: AIMessage(content=_reindex_plan_json())),
            response_llm=RunnableLambda(
                lambda _: AIMessage(content="Reindex succeeded after restart.")
            ),
        )
        graph_2 = build_graph(deps_2, checkpointer=saver_2)
        resumed = await graph_2.ainvoke(
            Command(
                resume={
                    "approve": True,
                    "approver_id": "admin-2",
                    "approver_role": "admin",
                    "comment": "Approved after server restart",
                }
            ),
            config=cfg,
        )

    assert tool_v1.run_count == 0
    assert tool_v2.run_count == 1
    assert "Reindex succeeded after restart" in resumed["final_answer"]
