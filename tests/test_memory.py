"""Unit tests for T07 conversational and long-term memory."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from cb_assistant.agents.nodes.load_memory import make_load_memory_node
from cb_assistant.agents.nodes.memory_update import make_memory_update_node
from cb_assistant.domain import AccessLevel, Citation, Department, Principal, Role
from cb_assistant.errors import AuthzError, InvalidRequest, LLMError
from cb_assistant.memory.long_term import LongTermMemoryStore
from cb_assistant.memory.models import MemoryLoadedEvent, MemoryUpdateEvent, UserContext
from cb_assistant.memory.short_term import (
    open_checkpointer,
    thread_config,
    trim_conversation_messages,
)
from cb_assistant.memory.summarizer import (
    SUMMARY_TRIGGER_TOKENS,
    build_remove_messages,
    estimate_message_tokens,
    maybe_summarize_messages,
)


def test_memory_event_stream_payload_shape() -> None:
    loaded = MemoryLoadedEvent(detail={"has_context": True, "past_count": 2})
    payload = loaded.to_stream_payload()
    assert set(payload.keys()) == {"ts", "node", "kind", "status", "detail"}
    assert payload["node"] == "load_memory"
    assert payload["kind"] == "memory.loaded"
    assert payload["status"] == "ok"
    assert payload["detail"] == {"has_context": True, "past_count": 2}

    updated = MemoryUpdateEvent(status="skipped", detail={"reason": "no_answer"})
    assert updated.to_stream_payload()["kind"] == "memory.updated"
    assert updated.to_stream_payload()["status"] == "skipped"


def test_user_context_defaults() -> None:
    ctx = UserContext(user_id="u-1")
    assert ctx.preferred_detail_level == "standard"
    assert ctx.topics_of_interest == []


def test_thread_config_rejects_blank_id() -> None:
    assert thread_config("sess-1") == {"configurable": {"thread_id": "sess-1"}}
    with pytest.raises(InvalidRequest):
        thread_config("   ")


def test_trim_conversation_messages_keeps_system_and_latest_turns() -> None:
    messages: list[BaseMessage] = [
        SystemMessage(content="System prompt"),
        HumanMessage(content="Turn 1 " + ("alpha " * 80)),
        AIMessage(content="Reply 1 " + ("beta " * 80)),
        HumanMessage(content="Turn 2 short question"),
        AIMessage(content="Reply 2 short answer"),
    ]
    trimmed = trim_conversation_messages(messages, max_tokens=60, include_system=True)
    assert isinstance(trimmed[0], SystemMessage)
    assert any("Turn 2 short question" in str(m.content) for m in trimmed)
    assert not any("Turn 1" in str(m.content) for m in trimmed)


def test_trim_conversation_messages_empty_and_invalid() -> None:
    assert trim_conversation_messages([]) == []
    with pytest.raises(InvalidRequest):
        trim_conversation_messages([HumanMessage(content="hi")], max_tokens=0)


class _SimpleState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


async def test_open_checkpointer_persists_across_turns(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "checkpoints.sqlite"

    def echo_node(state: _SimpleState) -> dict[str, list[BaseMessage]]:
        last = state["messages"][-1].content
        return {"messages": [AIMessage(content=f"ack:{last}")]}

    builder = StateGraph(_SimpleState)
    builder.add_node("echo", echo_node)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)

    async with open_checkpointer(db_file) as saver:
        graph = builder.compile(checkpointer=saver)
        cfg = thread_config("thread-42")
        await graph.ainvoke({"messages": [HumanMessage(content="first")]}, config=cfg)
        result = await graph.ainvoke({"messages": [HumanMessage(content="second")]}, config=cfg)

    assert len(result["messages"]) == 4
    assert result["messages"][0].content == "first"
    assert result["messages"][2].content == "second"
    assert db_file.exists()


async def test_summarizer_skips_below_threshold() -> None:
    called = False

    def _fake(_: object) -> BaseMessage:
        nonlocal called
        called = True
        return AIMessage(content="should not run")

    msgs: list[BaseMessage] = [
        HumanMessage(content="What is the SLA for cards?", id="m1"),
        AIMessage(content="Four hours for P1 incidents.", id="m2"),
    ]
    res = await maybe_summarize_messages(
        msgs,
        existing_summary="Prior summary",
        token_threshold=SUMMARY_TRIGGER_TOKENS,
        llm=RunnableLambda(_fake),
    )
    assert not called
    assert res.summarized is False
    assert res.summary == "Prior summary"
    assert res.removed_message_ids == ()
    assert len(res.kept_messages) == 2


async def test_summarizer_triggers_above_3k_tokens_and_redacts_pii() -> None:
    captured_prompts: list[str] = []

    def _fake(messages: list[BaseMessage]) -> BaseMessage:
        captured_prompts.append(str(messages[-1].content))
        return AIMessage(
            content="Discussed Q3 cards review (DOC-01). Contact user@bank.lk omitted."
        )

    long_chunk = "payment gateway latency review decision " * 120
    msgs: list[BaseMessage] = [
        HumanMessage(content=f"Turn 1 {long_chunk} NIC 199012345678", id="m1"),
        AIMessage(content=f"Reply 1 {long_chunk}", id="m2"),
        HumanMessage(content=f"Turn 2 {long_chunk}", id="m3"),
        AIMessage(content=f"Reply 2 {long_chunk}", id="m4"),
        HumanMessage(content="Recent question", id="m5"),
        AIMessage(content="Recent answer", id="m6"),
    ]
    assert estimate_message_tokens(msgs) > SUMMARY_TRIGGER_TOKENS

    res = await maybe_summarize_messages(
        msgs,
        existing_summary="Initial context",
        keep_recent=2,
        llm=RunnableLambda(_fake),
    )
    assert res.summarized is True
    assert res.removed_message_ids == ("m1", "m2", "m3", "m4")
    assert len(res.kept_messages) == 2
    assert len(build_remove_messages(res.removed_message_ids)) == 4
    # Raw NIC was redacted before reaching the LLM, and email redacted from output summary
    assert "199012345678" not in captured_prompts[0]
    assert "[REDACTED:NIC]" in captured_prompts[0]
    assert "user@bank.lk" not in res.summary
    assert "[REDACTED:EMAIL]" in res.summary


async def test_summarizer_wraps_llm_failure() -> None:
    def _boom(_: object) -> BaseMessage:
        raise RuntimeError("upstream down")

    long_text = "word " * 1200
    msgs: list[BaseMessage] = [
        HumanMessage(content=long_text, id="m1"),
        AIMessage(content=long_text, id="m2"),
        HumanMessage(content=long_text, id="m3"),
        AIMessage(content=long_text, id="m4"),
        HumanMessage(content="latest", id="m5"),
    ]
    with pytest.raises(LLMError):
        await maybe_summarize_messages(msgs, keep_recent=1, llm=RunnableLambda(_boom))


async def test_long_term_store_user_context_and_partitioning(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.sqlite"
    async with LongTermMemoryStore(db_file) as store:
        assert await store.get_user_context("alice") is None

        saved = await store.upsert_user_context(
            UserContext(
                user_id="alice",
                name="Alice Perera (alice@bank.lk)",
                role=Role.ANALYST,
                department=Department.PAYMENTS,
                preferred_detail_level="detailed",
                topics_of_interest=["ISO-20022", "SLA", "ISO-20022"],
            )
        )
        assert "alice@bank.lk" not in saved.name
        assert "[REDACTED:EMAIL]" in saved.name
        assert saved.topics_of_interest == ["ISO-20022", "SLA"]

        loaded = await store.get_user_context("alice")
        assert loaded is not None
        assert loaded.user_id == "alice"
        assert loaded.preferred_detail_level == "detailed"
        assert loaded.department == Department.PAYMENTS

        # Strict user_id partitioning: Bob cannot see Alice's context
        assert await store.get_user_context("bob") is None


async def test_long_term_store_interactions_search_pii_and_access_level(tmp_path: Path) -> None:
    alice = Principal(user_id="alice", role=Role.ANALYST, department=Department.CARDS)
    bob = Principal(user_id="bob", role=Role.VIEWER, department=Department.CARDS)

    async with LongTermMemoryStore(tmp_path / "memory.sqlite") as store:
        rec1 = await store.add_interaction(
            alice,
            question="What caused the card settlement outage? Account 1234567890",
            answer_summary="Batch lock contention in DOC-INC-07; retry backoff fixed it.",
            doc_ids=["DOC-INC-07", "DOC-INC-07"],
            content_access_level=AccessLevel.CONFIDENTIAL,
        )
        assert "1234567890" not in rec1.question
        assert "[REDACTED:ACCOUNT_NO]" in rec1.question
        assert rec1.doc_ids == ["DOC-INC-07"]

        await store.add_interaction(
            alice,
            question="How do I rotate TLS certificates?",
            answer_summary="Follow runbook RB-02 every 90 days.",
            doc_ids=["RB-02"],
            content_access_level=AccessLevel.INTERNAL,
        )

        # Viewer cannot store CONFIDENTIAL content (above viewer ceiling INTERNAL)
        with pytest.raises(AuthzError):
            await store.add_interaction(
                bob,
                question="Secret audit findings",
                answer_summary="Confidential details",
                content_access_level=AccessLevel.CONFIDENTIAL,
            )

        # FTS5 search finds matching interaction for Alice
        hits = await store.search_interactions("alice", "settlement outage lock", k=5)
        assert len(hits) == 1
        assert hits[0].doc_ids == ["DOC-INC-07"]

        # Special FTS characters do not crash search
        special_hits = await store.search_interactions("alice", 'settlement "outage" : * ()', k=5)
        assert len(special_hits) == 1

        # Partitioning: Bob gets zero hits for Alice's interactions
        assert await store.search_interactions("bob", "settlement outage", k=5) == []

        # Clearance downgrade filter: querying Alice with max_level=INTERNAL hides CONFIDENTIAL
        downgraded = await store.search_interactions(
            "alice", "settlement outage", k=5, max_level=AccessLevel.INTERNAL
        )
        assert downgraded == []


async def test_load_memory_node_emits_event_and_never_overrides_role(tmp_path: Path) -> None:
    emitted: list[dict[str, Any]] = []
    # Stored profile claims ADMIN, while verified JWT principal is VIEWER
    async with LongTermMemoryStore(tmp_path / "memory.sqlite") as store:
        await store.upsert_user_context(
            UserContext(
                user_id="carol",
                name="Carol",
                role=Role.ADMIN,
                department=Department.COMPLIANCE,
                preferred_detail_level="concise",
            )
        )
        admin_principal = Principal(
            user_id="carol", role=Role.ADMIN, department=Department.COMPLIANCE
        )
        await store.add_interaction(
            admin_principal,
            question="Audit finding on SWIFT gateway",
            answer_summary="Restricted audit summary",
            doc_ids=["AUD-99"],
            content_access_level=AccessLevel.RESTRICTED,
        )
        await store.add_interaction(
            admin_principal,
            question="SWIFT gateway public SLA",
            answer_summary="Standard SLA is 99.9%",
            doc_ids=["POL-01"],
            content_access_level=AccessLevel.INTERNAL,
        )

        load_node = make_load_memory_node(store, emit=emitted.append)
        viewer_principal = Principal(
            user_id="carol", role=Role.VIEWER, department=Department.COMPLIANCE
        )
        delta = await load_node(
            {
                "principal": viewer_principal,
                "messages": [HumanMessage(content="Tell me about SWIFT gateway")],
            }
        )

    # State delta must NOT contain "events" or mutate "principal"
    assert "events" not in delta
    assert "principal" not in delta
    assert delta["user_context"]["preferred_detail_level"] == "concise"
    # Only the INTERNAL record is returned for VIEWER; RESTRICTED is filtered out
    assert len(delta["past_interactions"]) == 1
    assert delta["past_interactions"][0]["doc_ids"] == ["POL-01"]

    assert len(emitted) == 1
    assert emitted[0]["node"] == "load_memory"
    assert emitted[0]["kind"] == "memory.loaded"
    assert emitted[0]["status"] == "ok"
    assert set(emitted[0].keys()) == {"ts", "node", "kind", "status", "detail"}


async def test_memory_update_node_summarizes_persists_and_handles_authz_error(
    tmp_path: Path,
) -> None:
    emitted: list[dict[str, Any]] = []
    viewer = Principal(user_id="dan", role=Role.VIEWER, department=Department.PAYMENTS)

    def _fake_summary(_: object) -> BaseMessage:
        return AIMessage(content="Summary: discussed ISO-20022 rollout decision.")

    async with LongTermMemoryStore(tmp_path / "memory.sqlite") as store:
        update_node = make_memory_update_node(
            store,
            summarizer_llm=RunnableLambda(_fake_summary),
            token_threshold=50,
            keep_recent=2,
            emit=emitted.append,
        )

        # 1. Normal update above threshold persists interaction and returns summary + removals
        delta = await update_node(
            {
                "principal": viewer,
                "messages": [
                    HumanMessage(content="ISO-20022 migration details " * 20, id="u1"),
                    AIMessage(content="Architecture review approved phased rollout " * 20, id="a1"),
                    HumanMessage(content="What about fallback?", id="u2"),
                    AIMessage(content="Dual-run validation is required.", id="a2"),
                ],
                "final_answer": "Dual-run validation is required.",
                "citations": [
                    Citation(doc_id="ARCH-12", title="ISO-20022", section="Rollout", score=0.9)
                ],
                "content_access_level": AccessLevel.INTERNAL,
            }
        )
        assert "events" not in delta
        assert delta["summary"] == "Summary: discussed ISO-20022 rollout decision."
        assert len(delta["messages"]) == 2  # RemoveMessage for u1 and a1
        assert emitted[-1]["kind"] == "memory.updated"
        assert emitted[-1]["status"] == "ok"

        hits = await store.search_interactions("dan", "fallback dual-run", k=3)
        assert len(hits) == 1
        assert hits[0].doc_ids == ["ARCH-12"]

        # 2. Content above principal clearance becomes an error-as-data (does not crash)
        err_delta = await update_node(
            {
                "principal": viewer,
                "messages": [HumanMessage(content="Secret?")],
                "final_answer": "Restricted info",
                "content_access_level": AccessLevel.RESTRICTED,
            }
        )
        assert "errors" in err_delta
        assert emitted[-1]["status"] == "error"
        assert await store.search_interactions("dan", "Restricted info", k=3) == []


class _MemoryGraphState(TypedDict, total=False):
    principal: Principal
    messages: Annotated[list[BaseMessage], add_messages]
    summary: str
    user_context: dict[str, Any] | None
    past_interactions: list[dict[str, Any]]
    final_answer: str
    errors: list[str]


async def test_multi_turn_coreference_and_stream_writer_events(tmp_path: Path) -> None:
    """Turn 2 'what did the review decide about it?' resolves 'it' using Turn 1 memory."""
    principal = Principal(
        user_id="erika", role=Role.ANALYST, department=Department.DIGITAL_BANKING
    )

    def _responder(state: _MemoryGraphState) -> dict[str, Any]:
        trimmed = trim_conversation_messages(state.get("messages", []), max_tokens=2_000)
        history_text = " ".join(str(m.content) for m in trimmed[:-1])
        latest = str(trimmed[-1].content).lower()

        if "what did the review decide about it?" in latest:
            # Resolve "it" strictly from prior turn(s) loaded via checkpointed working memory
            if "iso-20022" in history_text.lower() and "phased rollout" in history_text.lower():
                answer = (
                    "For the ISO-20022 payment gateway migration, the Q3 architecture review "
                    "decided to approve a phased rollout with dual-run validation."
                )
            else:
                answer = "I don't know what 'it' refers to."
        else:
            answer = (
                "Noted: the Q3 architecture review for the ISO-20022 payment gateway migration "
                "decided to approve a phased rollout with dual-run validation."
            )
        return {"messages": [AIMessage(content=answer)], "final_answer": answer}

    async with (
        LongTermMemoryStore(tmp_path / "memory.sqlite") as store,
        open_checkpointer(tmp_path / "checkpoints.sqlite") as saver,
    ):
        builder = StateGraph(_MemoryGraphState)
        builder.add_node("load_memory", make_load_memory_node(store))
        builder.add_node("responder", _responder)
        builder.add_node("memory_update", make_memory_update_node(store))
        builder.add_edge(START, "load_memory")
        builder.add_edge("load_memory", "responder")
        builder.add_edge("responder", "memory_update")
        builder.add_edge("memory_update", END)

        graph = builder.compile(checkpointer=saver)
        cfg = thread_config("session-coref-1")

        # Turn 1: introduce topic & review decision, capturing custom stream events
        turn1_events: list[dict[str, Any]] = []
        async for chunk in graph.astream(
            {
                "principal": principal,
                "messages": [
                    HumanMessage(
                        content=(
                            "Summarize the Q3 architecture review on the ISO-20022 payment "
                            "gateway migration."
                        )
                    )
                ],
            },
            config=cfg,
            stream_mode="custom",
        ):
            turn1_events.append(chunk)

        assert [e["kind"] for e in turn1_events] == ["memory.loaded", "memory.updated"]

        # Turn 2: follow-up using pronoun "it" on the same thread_id
        turn2_result = await graph.ainvoke(
            {
                "principal": principal,
                "messages": [HumanMessage(content="what did the review decide about it?")],
            },
            config=cfg,
        )

        assert "ISO-20022" in turn2_result["final_answer"]
        assert "phased rollout" in turn2_result["final_answer"]
        assert "dual-run validation" in turn2_result["final_answer"]
