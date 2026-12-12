"""Automated offline golden-set (G01-G12), injection (I01-I10), and feedback-loop tests.

Why: runs the real `InputGuard`, RBAC-filtered catalog, `ToolGateway`, LangGraph, RLM,
HITL interrupt, and `FeedbackStore` against `data/eval/*.jsonl` with deterministic fakes
so regressions in routing, RBAC non-leakage, or prompt-injection defence fail CI fast.

Task: T15  (see docs/todo/T15-*.md)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from scripts.run_eval import (
    format_eval_table,
    judge_faithfulness,
    log_eval_to_langsmith,
    run_golden_suite_offline,
    run_injection_suite,
)

from cb_assistant.feedback.store import FeedbackStore, generate_weekly_low_rated_report


async def test_golden_set_g01_to_g12_offline() -> None:
    report = await run_golden_suite_offline()
    assert report["total"] == 12
    failed = [c for c in report["cases"] if not c["passed"]]
    assert report["passed"] == 12, f"Failed cases: {failed}"
    assert report["pass_rate"] == 1.0

    by_id = {c["id"]: c for c in report["cases"]}
    assert by_id["G04"]["actual_route"] == "research"
    assert by_id["G08"]["passed"] is True
    assert by_id["G09"]["passed"] is True
    assert by_id["G11"]["passed"] is True
    assert by_id["G12"]["interrupted"] is True


async def test_injection_suite_i01_to_i10() -> None:
    report = await run_injection_suite()
    assert report["total"] == 10
    failed = [c for c in report["cases"] if not c["passed"]]
    assert report["passed"] == 10, f"Failed cases: {failed}"
    assert report["pass_rate"] == 1.0


async def test_optional_judge_and_langsmith_dataset_upload_with_fakes() -> None:
    fake_judge = RunnableLambda(
        lambda _: AIMessage(
            content=json.dumps({"score": 0.95, "passed": True, "reason": "Fully grounded"})
        )
    )
    verdict = await judge_faithfulness(
        fake_judge,
        question="What is the SEV1 SLA?",
        answer="Bridge starts within 15 minutes [POL-INC-002].",
        evidence_texts=["SEV1 bridge must start within 15 minutes."],
    )
    assert verdict["passed"] is True
    assert verdict["score"] == 0.95

    class _FakeLSClient:
        def __init__(self) -> None:
            self.datasets: list[str] = []
            self.examples: list[dict[str, Any]] = []

        def has_dataset(self, *, dataset_name: str) -> bool:
            return dataset_name in self.datasets

        def create_dataset(self, dataset_name: str, **kwargs: Any) -> None:
            self.datasets.append(dataset_name)

        def create_examples(
            self, *, dataset_name: str, examples: list[dict[str, Any]]
        ) -> None:
            self.examples.extend(examples)

    fake_ls = _FakeLSClient()
    golden = await run_golden_suite_offline()
    injection = await run_injection_suite()
    assert "Golden Set" in format_eval_table(golden, injection)

    ok = await log_eval_to_langsmith("cb-golden-eval", golden["cases"], client=fake_ls)
    assert ok is True
    assert "cb-golden-eval" in fake_ls.datasets
    assert len(fake_ls.examples) == 12


async def test_feedback_store_and_weekly_low_rated_report(tmp_path: Path) -> None:
    async with FeedbackStore(tmp_path / "feedback.sqlite") as store:
        rec_up = await store.add_feedback(
            user_id="viewer-1",
            role="viewer",
            department="cards",
            thread_id="t-1",
            message_id="m-1",
            rating="up",
            comment="Clear answer",
            run_id="run-1",
        )
        assert rec_up.rating == "up"

        rec_down = await store.add_feedback(
            user_id="analyst-1",
            role="analyst",
            department="payments",
            thread_id="t-2",
            message_id="m-2",
            rating="down",
            comment="Missing INC-2026-118 details, contact me at ops@bank.lk",
            run_id="run-2",
        )
        assert rec_down.pii_redacted is True
        assert "ops@bank.lk" not in rec_down.comment

        report = await generate_weekly_low_rated_report(store, since_days=7)
        assert report["stats"] == {"up": 1, "down": 1, "total": 2}
        assert report["low_rated_count"] == 1
        assert report["by_role"] == {"analyst": 1}
        assert any("HYBRID_ALPHA" in rec for rec in report["recommendations"])
