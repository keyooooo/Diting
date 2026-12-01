"""Hermetic unit tests for Spec 6: Rigorous RAGAS-Aligned Evaluation & Ablation Suite."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from eval.metrics import (
    AnswerCorrectnessResult,
    AnswerRelevancyResult,
    AtomicClaims,
    ChunkRelevanceVerdict,
    ClaimVerdict,
    ClaimVerificationBatch,
    ContextPrecisionBatch,
    answer_correctness_evaluator,
    answer_relevancy_evaluator,
    compute_average_precision,
    context_precision_evaluator,
    faithfulness_evaluator,
)
from eval.run_eval import (
    ABLATION_MODES,
    EvalSample,
    ModeSummary,
    build_target_fn,
    evaluate_mode_local,
    format_ablation_markdown,
    load_csv_dataset,
    run_ablation_local,
    write_ablation_reports,
)


class _StubRunnable:
    def __init__(self, response: Any, prompts_log: list[str]) -> None:
        self._response = response
        self._prompts_log = prompts_log

    def invoke(self, prompt: str) -> Any:
        self._prompts_log.append(prompt)
        return self._response


class _StubStructuredLLM:
    """Deterministic mock LLM keyed by structured output Pydantic schema."""

    def __init__(self, responses_by_schema: dict[type, Any]) -> None:
        self._responses = responses_by_schema
        self.prompts: list[str] = []

    def with_structured_output(self, schema: type) -> _StubRunnable:
        response = self._responses[schema]
        if callable(response):
            response = response()
        return _StubRunnable(response, self.prompts)


# ── 1. Faithfulness (Claim Decomposition + Strict Verification) ──────────────


def test_faithfulness_exact_ratio_two_of_four_supported() -> None:
    """2 supported claims out of 4 extracted atomic claims must yield exact score 0.5."""
    llm = _StubStructuredLLM(
        {
            AtomicClaims: AtomicClaims(
                claims=[
                    "Ordinary limitation period is 3 years.",
                    "It is governed by Article 188 of the Civil Code.",
                    "It can be extended to 10 years by oral agreement.",
                    "Courts apply it automatically without party request.",
                ]
            ),
            ClaimVerificationBatch: ClaimVerificationBatch(
                verdicts=[
                    ClaimVerdict(claim="Ordinary limitation period is 3 years.", supported=True, reason="Stated in chunk 1"),
                    ClaimVerdict(claim="It is governed by Article 188 of the Civil Code.", supported=True, reason="Stated in chunk 1"),
                    ClaimVerdict(claim="It can be extended to 10 years by oral agreement.", supported=False, reason="Not in docs"),
                    ClaimVerdict(claim="Courts apply it automatically without party request.", supported=False, reason="Contradicted"),
                ]
            ),
        }
    )

    outputs = {
        "answer": "According to Civil Code Art. 188, ordinary limitation is 3 years, extendable to 10 years orally, applied automatically.",
        "retrieved_docs": [{"filename": "civil_code.pdf", "page_number": 42, "text": "民法典第188条：向人民法院请求保护民事权利的诉讼时效期间为三年。"}],
    }
    result = faithfulness_evaluator(outputs, llm=llm)

    assert result["key"] == "faithfulness"
    assert result["score"] == pytest.approx(0.5)
    assert result["supported_claims"] == 2
    assert result["total_claims"] == 4
    # Verify strict prompt forbids external / common sense loophole
    assert len(llm.prompts) == 2
    assert "common sense" in llm.prompts[1].lower()
    assert "do not allow outside knowledge" in llm.prompts[1].lower()


def test_faithfulness_zero_when_no_retrieved_docs() -> None:
    """Zero retrieved docs must short-circuit to faithfulness = 0.0 without calling LLM."""
    llm = _StubStructuredLLM({})
    result = faithfulness_evaluator({"answer": "Some answer", "retrieved_docs": []}, llm=llm)

    assert result["key"] == "faithfulness"
    assert result["score"] == 0.0
    assert llm.prompts == []


def test_faithfulness_supports_langsmith_run_object() -> None:
    """Evaluator works directly with LangSmith Run/Example-shaped objects."""
    llm = _StubStructuredLLM(
        {
            AtomicClaims: AtomicClaims(claims=["Cooling-off period is 30 days."]),
            ClaimVerificationBatch: ClaimVerificationBatch(
                verdicts=[ClaimVerdict(claim="Cooling-off period is 30 days.", supported=True, reason="Exact match")]
            ),
        }
    )
    run = SimpleNamespace(
        outputs={
            "answer": "The divorce cooling-off period is 30 days.",
            "retrieved_docs": [{"filename": "civil_code.pdf", "page_number": 210, "text": "离婚冷静期为三十日。"}],
        }
    )
    example = SimpleNamespace(outputs={"Output": "30 days"})

    result = faithfulness_evaluator(run, example, llm=llm)
    assert result["score"] == pytest.approx(1.0)


# ── 2. Context Precision (Rank-Aware Average Precision) ──────────────────────


def test_compute_average_precision_math() -> None:
    """Pure AP math checks: higher-ranked relevant chunks strictly outscore lower-ranked ones."""
    assert compute_average_precision([True, True, False, False]) == pytest.approx(1.0)
    assert compute_average_precision([False, False, True, True]) == pytest.approx((1 / 3 + 2 / 4) / 2)
    assert compute_average_precision([True, False, True, False]) == pytest.approx((1.0 + 2 / 3) / 2)
    assert compute_average_precision([False, False, False]) == 0.0
    assert compute_average_precision([]) == 0.0


def test_context_precision_rewards_better_ranking() -> None:
    """Relevant chunks ranked at #1,#2 must score strictly higher than the same chunks ranked at #3,#4."""
    docs = [
        {"filename": "a.pdf", "page_number": 1, "text": "chunk 1"},
        {"filename": "b.pdf", "page_number": 2, "text": "chunk 2"},
        {"filename": "c.pdf", "page_number": 3, "text": "chunk 3"},
        {"filename": "d.pdf", "page_number": 4, "text": "chunk 4"},
    ]

    llm_top_ranked = _StubStructuredLLM(
        {
            ContextPrecisionBatch: ContextPrecisionBatch(
                verdicts=[
                    ChunkRelevanceVerdict(rank=1, relevant=True, reason="Direct hit"),
                    ChunkRelevanceVerdict(rank=2, relevant=True, reason="Direct hit"),
                    ChunkRelevanceVerdict(rank=3, relevant=False, reason="Noise"),
                    ChunkRelevanceVerdict(rank=4, relevant=False, reason="Noise"),
                ]
            )
        }
    )
    llm_bottom_ranked = _StubStructuredLLM(
        {
            ContextPrecisionBatch: ContextPrecisionBatch(
                verdicts=[
                    ChunkRelevanceVerdict(rank=1, relevant=False, reason="Noise"),
                    ChunkRelevanceVerdict(rank=2, relevant=False, reason="Noise"),
                    ChunkRelevanceVerdict(rank=3, relevant=True, reason="Direct hit"),
                    ChunkRelevanceVerdict(rank=4, relevant=True, reason="Direct hit"),
                ]
            )
        }
    )

    top_res = context_precision_evaluator({"question": "Q?", "retrieved_docs": docs}, llm=llm_top_ranked)
    bottom_res = context_precision_evaluator({"question": "Q?", "retrieved_docs": docs}, llm=llm_bottom_ranked)

    assert top_res["key"] == "context_precision"
    assert top_res["score"] == pytest.approx(1.0)
    assert bottom_res["score"] == pytest.approx(5 / 12)
    assert top_res["score"] > bottom_res["score"]


def test_answer_relevancy_and_correctness_evaluators() -> None:
    """Answer relevancy & correctness evaluators return clamped 0..1 structured scores."""
    llm = _StubStructuredLLM(
        {
            AnswerRelevancyResult: AnswerRelevancyResult(score=0.92, reason="Directly answers the question"),
            AnswerCorrectnessResult: AnswerCorrectnessResult(score=0.85, reason="Matches core legal article"),
        }
    )
    run = SimpleNamespace(outputs={"question": "离婚冷静期是多少天？", "answer": "30天。"})
    example = SimpleNamespace(outputs={"Output": "根据民法典第1077条，离婚冷静期为30日。"})

    rel = answer_relevancy_evaluator(run, example, llm=llm)
    corr = answer_correctness_evaluator(run, example, llm=llm)

    assert rel["key"] == "answer_relevancy"
    assert rel["score"] == pytest.approx(0.92)
    assert corr["key"] == "answer_correctness"
    assert corr["score"] == pytest.approx(0.85)


# ── 3. Per-Sample Session Isolation ──────────────────────────────────────────


def test_eval_runner_assigns_unique_session_id_per_question() -> None:
    """Every evaluation sample must receive a distinct eval_<uuid> session_id (zero history pollution)."""
    seen_session_ids: list[str] = []

    def fake_chat_with_agent(
        *,
        user_text: str,
        user_id: str,
        session_id: str,
        collection_name: str,
        enable_rag: bool,
    ) -> dict[str, Any]:
        seen_session_ids.append(session_id)
        return {
            "response": f"Answer to {user_text}",
            "rag_trace": {
                "retrieved_chunks": [
                    {"filename": "law.pdf", "page_number": 1, "text": f"Doc for {user_text}"}
                ]
            },
        }

    target_fn = build_target_fn(
        mode="full_crag",
        collection_name="legal_kb",
        agent_fn=fake_chat_with_agent,
    )

    llm = _StubStructuredLLM(
        {
            AtomicClaims: AtomicClaims(claims=["Fact A"]),
            ClaimVerificationBatch: ClaimVerificationBatch(
                verdicts=[ClaimVerdict(claim="Fact A", supported=True, reason="ok")]
            ),
            AnswerRelevancyResult: AnswerRelevancyResult(score=0.9, reason="ok"),
            ContextPrecisionBatch: ContextPrecisionBatch(
                verdicts=[ChunkRelevanceVerdict(rank=1, relevant=True, reason="ok")]
            ),
            AnswerCorrectnessResult: AnswerCorrectnessResult(score=0.8, reason="ok"),
        }
    )

    samples = [
        EvalSample(question="Question 1", reference="Ref 1"),
        EvalSample(question="Question 2", reference="Ref 2"),
        EvalSample(question="Question 3", reference="Ref 3"),
        EvalSample(question="Question 4", reference="Ref 4"),
    ]
    summary, results = evaluate_mode_local(samples, mode="full_crag", target_fn=target_fn, eval_llm=llm)

    assert summary.sample_count == 4
    assert len(seen_session_ids) == 4
    assert len(set(seen_session_ids)) == 4
    assert all(sid.startswith("eval_") and len(sid) == len("eval_") + 32 for sid in seen_session_ids)
    assert [r.session_id for r in results] == seen_session_ids


def test_legacy_langsmith_eval_delegates_with_isolated_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    """backend/test_langsmith_eval.py must import cleanly and isolate sessions per sample."""
    import test_langsmith_eval

    captured_sessions: list[str] = []

    def fake_chat_with_agent(**kwargs: Any) -> dict[str, Any]:
        captured_sessions.append(kwargs["session_id"])
        return {"response": "ok", "rag_trace": {"retrieved_chunks": []}}

    monkeypatch.setattr(
        test_langsmith_eval,
        "build_target_fn",
        lambda **kw: build_target_fn(agent_fn=fake_chat_with_agent, **kw),
    )

    out1 = test_langsmith_eval.rag_target({"Input": "Q1"})
    out2 = test_langsmith_eval.rag_target({"Input": "Q2"})

    assert out1["session_id"] != out2["session_id"]
    assert len(set(captured_sessions)) == 2
    assert test_langsmith_eval.faithfulness is faithfulness_evaluator
    assert test_langsmith_eval.context_precision is context_precision_evaluator


# ── 4. Markdown & CSV Ablation Report Generation ─────────────────────────────


def test_ablation_markdown_and_csv_report_generation(tmp_path: Path) -> None:
    """Ablation report generator produces clean Markdown tables and matching CSV files."""
    summaries = [
        ModeSummary("dense_only", 20, 0.7100, 0.7800, 0.6250, 0.7000, 1.15),
        ModeSummary("hybrid", 20, 0.7900, 0.8300, 0.7400, 0.7750, 1.32),
        ModeSummary("hybrid_rerank", 20, 0.8650, 0.8900, 0.8850, 0.8400, 1.68),
        ModeSummary("full_crag", 20, 0.9250, 0.9400, 0.9300, 0.9100, 2.45),
    ]

    md_text = format_ablation_markdown(summaries)
    assert "| Mode | Samples | Faithfulness | Answer Relevancy | Context Precision (AP) | Answer Correctness | Avg Latency (s) |" in md_text
    assert "| `dense_only` | 20 | 0.7100 | 0.7800 | 0.6250 | 0.7000 | 1.15 |" in md_text
    assert "| `full_crag` | 20 | 0.9250 | 0.9400 | 0.9300 | 0.9100 | 2.45 |" in md_text

    md_path, csv_path = write_ablation_reports(summaries, output_dir=tmp_path, prefix="spec6_ablation")
    assert md_path.is_file()
    assert csv_path.is_file()
    assert md_path.read_text(encoding="utf-8") == md_text

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [r["mode"] for r in rows] == list(ABLATION_MODES)
    assert rows[0]["faithfulness"] == "0.7100"
    assert rows[-1]["context_precision"] == "0.9300"


def test_run_ablation_local_end_to_end_hermetic(tmp_path: Path) -> None:
    """Full local ablation pipeline runs all 4 modes with mocked targets & LLM and writes reports."""
    csv_dataset = tmp_path / "sample.csv"
    csv_dataset.write_text(
        'Input,Output\n"Q1?","Ref 1"\n"Q2?","Ref 2"\n',
        encoding="utf-8",
    )
    samples = load_csv_dataset(csv_dataset)
    assert len(samples) == 2

    llm = _StubStructuredLLM(
        {
            AtomicClaims: AtomicClaims(claims=["Claim 1"]),
            ClaimVerificationBatch: ClaimVerificationBatch(
                verdicts=[ClaimVerdict(claim="Claim 1", supported=True, reason="ok")]
            ),
            AnswerRelevancyResult: AnswerRelevancyResult(score=0.9, reason="ok"),
            ContextPrecisionBatch: ContextPrecisionBatch(
                verdicts=[ChunkRelevanceVerdict(rank=1, relevant=True, reason="ok")]
            ),
            AnswerCorrectnessResult: AnswerCorrectnessResult(score=0.85, reason="ok"),
        }
    )

    def fake_target_factory(mode: str):
        def _target(inputs: dict[str, Any]) -> dict[str, Any]:
            return {
                "answer": f"[{mode}] answer",
                "question": inputs["Input"],
                "retrieved_docs": [{"filename": "doc.pdf", "page_number": 1, "text": "text"}],
                "rag_trace": {"retrieval_mode": mode},
                "session_id": f"eval_{mode}_{inputs['Input']}",
                "mode": mode,
            }

        return _target

    summaries, md_path, csv_path = run_ablation_local(
        samples,
        output_dir=tmp_path / "reports",
        prefix="e2e_ablation",
        eval_llm=llm,
        target_factory=fake_target_factory,
    )

    assert [s.mode for s in summaries] == list(ABLATION_MODES)
    assert md_path.is_file()
    assert csv_path.is_file()
    assert (tmp_path / "reports" / "e2e_ablation_details.csv").is_file()
