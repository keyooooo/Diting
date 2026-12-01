"""Rigorous RAGAS-aligned evaluation metrics for Diting v2.

Every evaluator works both:
1. Standalone — via ``score_*`` helpers or by passing a plain output dict.
2. Inside LangSmith ``evaluate(...)`` — via ``(run, example)`` signature.

LLM initialization is strictly lazy so importing this module in tests or CI
never requires live API credentials.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

_eval_model: Any | None = None


def get_eval_model() -> Any:
    """Lazily initialize and cache the deterministic judge LLM."""
    global _eval_model
    if _eval_model is None:
        from langchain.chat_models import init_chat_model

        model = os.getenv("EVAL_MODEL") or os.getenv("MODEL")
        api_key = os.getenv("ARK_API_KEY")
        base_url = os.getenv("BASE_URL")
        _eval_model = init_chat_model(
            model=model,
            model_provider="openai",
            api_key=api_key,
            base_url=base_url,
            temperature=0,
        )
    return _eval_model


# ── Structured Output Schemas ────────────────────────────────────────────────


class AtomicClaims(BaseModel):
    """Decomposed atomic factual claims extracted from a generated answer."""

    claims: list[str] = Field(
        default_factory=list,
        description="List of standalone, atomic factual statements extracted from the answer.",
    )


class ClaimVerdict(BaseModel):
    """Strict verification verdict for a single atomic claim."""

    claim: str = Field(description="The exact atomic factual claim being verified.")
    supported: bool = Field(
        description=(
            "True ONLY if the claim is directly and explicitly entailed by the retrieved documents. "
            "False if unsupported, contradicted, extrapolated, or relying on external/common-sense knowledge."
        )
    )
    reason: str = Field(description="Brief justification citing supporting text or explaining what is missing.")


class ClaimVerificationBatch(BaseModel):
    """Verification verdicts for all extracted claims."""

    verdicts: list[ClaimVerdict] = Field(default_factory=list)


class AnswerRelevancyResult(BaseModel):
    """Structured 0..1 answer relevancy judgment."""

    score: float = Field(ge=0.0, le=1.0, description="Relevance score between 0.0 (irrelevant) and 1.0 (fully relevant).")
    reason: str = Field(description="Concise justification for the score.")


class ChunkRelevanceVerdict(BaseModel):
    """Binary relevance verdict for a single retrieved chunk at a specific rank."""

    rank: int = Field(ge=1, description="1-based rank of the retrieved chunk.")
    relevant: bool = Field(description="True if this chunk contains information useful for answering the question.")
    reason: str = Field(description="Short justification for the relevance verdict.")


class ContextPrecisionBatch(BaseModel):
    """Rank-ordered relevance verdicts for all retrieved chunks."""

    verdicts: list[ChunkRelevanceVerdict] = Field(default_factory=list)


class AnswerCorrectnessResult(BaseModel):
    """Structured 0..1 answer correctness judgment against ground truth."""

    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Correctness score between 0.0 (completely wrong) and 1.0 (fully accurate and complete).",
    )
    reason: str = Field(description="Comparison against the reference ground truth noting agreements and discrepancies.")


# ── Internal Extraction & Math Helpers ───────────────────────────────────────


def _clamp_unit(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _extract_outputs(run_or_outputs: Any) -> dict[str, Any]:
    if isinstance(run_or_outputs, dict):
        return run_or_outputs
    return getattr(run_or_outputs, "outputs", None) or {}


def _extract_reference(example: Any, outputs: dict[str, Any]) -> str:
    if isinstance(outputs, dict) and outputs.get("reference"):
        return str(outputs["reference"])
    if example is None:
        return ""
    if isinstance(example, dict):
        ex_outputs = example.get("outputs") if isinstance(example.get("outputs"), dict) else example
    else:
        ex_outputs = getattr(example, "outputs", None) or {}
    return str(
        ex_outputs.get("Output")
        or ex_outputs.get("output")
        or ex_outputs.get("reference")
        or ex_outputs.get("answer")
        or ""
    )


def _format_retrieved_docs(docs: Sequence[dict[str, Any]]) -> str:
    formatted: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        filename = doc.get("filename", "?")
        page = doc.get("page_number", "?")
        text = doc.get("text", "")
        formatted.append(f"[Chunk {idx}] {filename} (Page {page}):\n{text}")
    return "\n\n---\n\n".join(formatted)


def compute_average_precision(relevances: Sequence[bool]) -> float:
    """Compute Average Precision (AP) for a rank-ordered list of binary relevance labels.

    AP = (sum_{k=1..K} Precision@k * rel_k) / total_relevant
    Returns 0.0 when ``relevances`` is empty or contains zero relevant chunks.
    """
    if not relevances:
        return 0.0

    relevant_so_far = 0
    precision_sum = 0.0
    for rank, is_relevant in enumerate(relevances, start=1):
        if is_relevant:
            relevant_so_far += 1
            precision_sum += relevant_so_far / rank

    if relevant_so_far == 0:
        return 0.0
    return precision_sum / relevant_so_far


# ── 1. Faithfulness (Claim Decomposition + Strict NLI Verification) ──────────


def score_faithfulness(
    answer: str,
    retrieved_docs: Sequence[dict[str, Any]],
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Evaluate faithfulness via atomic claim decomposition and strict grounding verification.

    Strictly forbids any external or "common sense" knowledge loophole: every
    extracted factual claim must be directly entailed by ``retrieved_docs``.
    Score = ``supported_claims / total_claims``.
    """
    if not retrieved_docs:
        return {
            "key": "faithfulness",
            "score": 0.0,
            "comment": "No retrieved documents available; faithfulness is 0.0.",
            "supported_claims": 0,
            "total_claims": 0,
        }

    if not answer or not answer.strip():
        return {
            "key": "faithfulness",
            "score": 0.0,
            "comment": "Empty answer; faithfulness is 0.0.",
            "supported_claims": 0,
            "total_claims": 0,
        }

    model = llm or get_eval_model()

    # Step 1: Decompose the answer into standalone atomic factual claims.
    decompose_prompt = (
        "You are a strict fact-checking assistant. Decompose the following answer into a list of "
        "atomic, standalone factual claims. Each claim should express a single verifiable fact "
        "(resolve pronouns so each claim is self-contained). Exclude filler greetings or meta-commentary.\n\n"
        f"Answer:\n{answer}"
    )
    decomposed: AtomicClaims = model.with_structured_output(AtomicClaims).invoke(decompose_prompt)
    claims = [c.strip() for c in decomposed.claims if c and c.strip()]

    if not claims:
        return {
            "key": "faithfulness",
            "score": 0.0,
            "comment": "No atomic factual claims extracted from answer.",
            "supported_claims": 0,
            "total_claims": 0,
        }

    # Step 2: Verify each atomic claim STRICTLY against retrieved_docs.
    docs_text = _format_retrieved_docs(retrieved_docs)
    numbered_claims = "\n".join(f"{idx}. {claim}" for idx, claim in enumerate(claims, start=1))
    verify_prompt = (
        "You are a strict RAG faithfulness verifier. Determine for EACH atomic claim whether it is "
        "DIRECTLY and EXPLICITLY supported by the retrieved documents below.\n\n"
        "STRICT RULES:\n"
        "- A claim is supported ONLY if the retrieved documents explicitly state or directly entail it.\n"
        "- Do NOT allow outside knowledge, assumptions, or common sense to justify a claim.\n"
        "- Any fact, number, citation, or detail not present in the retrieved documents MUST be marked supported=False.\n"
        "- Return exactly one verdict per claim in the same order.\n\n"
        f"Retrieved Documents:\n{docs_text}\n\n"
        f"Atomic Claims:\n{numbered_claims}"
    )
    verification: ClaimVerificationBatch = model.with_structured_output(ClaimVerificationBatch).invoke(verify_prompt)
    verdicts = verification.verdicts[: len(claims)]

    total_claims = len(claims)
    supported_claims = sum(1 for v in verdicts if v.supported)
    score = supported_claims / total_claims

    unsupported_details = [f"- {v.claim} ({v.reason})" for v in verdicts if not v.supported]
    if unsupported_details:
        comment = (
            f"{supported_claims}/{total_claims} claims strictly supported. "
            f"Unsupported:\n" + "\n".join(unsupported_details)
        )
    else:
        comment = f"All {supported_claims}/{total_claims} claims strictly supported by retrieved documents."

    return {
        "key": "faithfulness",
        "score": score,
        "comment": comment,
        "supported_claims": supported_claims,
        "total_claims": total_claims,
    }


def faithfulness_evaluator(
    run: Any,
    example: Any = None,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """LangSmith-compatible & standalone faithfulness evaluator."""
    outputs = _extract_outputs(run)
    return score_faithfulness(
        answer=str(outputs.get("answer", "")),
        retrieved_docs=outputs.get("retrieved_docs") or [],
        llm=llm,
    )


# ── 2. Answer Relevancy ──────────────────────────────────────────────────────


def score_answer_relevancy(
    question: str,
    answer: str,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Evaluate how directly and completely the answer addresses the user's question (0..1)."""
    if not answer or not answer.strip():
        return {
            "key": "answer_relevancy",
            "score": 0.0,
            "comment": "Empty answer; relevancy is 0.0.",
        }

    model = llm or get_eval_model()
    prompt = (
        "You are a RAG evaluation expert. Score how relevant the answer is to the user's question "
        "on a continuous scale from 0.0 to 1.0.\n\n"
        "Criteria:\n"
        "- 1.0: Directly, completely, and concisely addresses the user's question without off-topic filler.\n"
        "- 0.5: Partially addresses the question or mixes relevant content with substantial irrelevant content.\n"
        "- 0.0: Off-topic, evasive, or fails to address the question.\n\n"
        f"Question:\n{question}\n\n"
        f"Answer:\n{answer}"
    )
    result: AnswerRelevancyResult = model.with_structured_output(AnswerRelevancyResult).invoke(prompt)
    return {
        "key": "answer_relevancy",
        "score": _clamp_unit(result.score),
        "comment": result.reason,
    }


def answer_relevancy_evaluator(
    run: Any,
    example: Any = None,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """LangSmith-compatible & standalone answer relevancy evaluator."""
    outputs = _extract_outputs(run)
    question = str(outputs.get("question", ""))
    if not question and example is not None:
        ex_inputs = example.get("inputs", example) if isinstance(example, dict) else (getattr(example, "inputs", None) or {})
        question = str(ex_inputs.get("Input") or ex_inputs.get("question") or "")
    return score_answer_relevancy(
        question=question,
        answer=str(outputs.get("answer", "")),
        llm=llm,
    )


# ── 3. Context Precision (Rank-Aware Average Precision) ──────────────────────


def score_context_precision(
    question: str,
    retrieved_docs: Sequence[dict[str, Any]],
    *,
    reference: str = "",
    llm: Any | None = None,
) -> dict[str, Any]:
    """Evaluate retrieved chunks in rank order and compute Average Precision (AP).

    Rewards ranking relevant chunks higher so RRF vs Rerank gains are directly measured.
    """
    if not retrieved_docs:
        return {
            "key": "context_precision",
            "score": 0.0,
            "comment": "No retrieved documents available; context precision (AP) is 0.0.",
            "relevances": [],
        }

    model = llm or get_eval_model()
    docs_text = _format_retrieved_docs(retrieved_docs)
    reference_block = f"\nReference Ground Truth:\n{reference}\n" if reference else ""

    prompt = (
        "You are a retrieval ranking evaluation expert. For EACH retrieved chunk below, judge whether "
        "the chunk is relevant (contains information directly useful to answer the user question).\n\n"
        "Return one verdict per chunk with its exact 1-based rank in order from 1 to "
        f"{len(retrieved_docs)}.\n\n"
        f"Question:\n{question}\n"
        f"{reference_block}\n"
        f"Retrieved Chunks:\n{docs_text}"
    )
    batch: ContextPrecisionBatch = model.with_structured_output(ContextPrecisionBatch).invoke(prompt)

    # Align verdicts strictly to rank positions 1..K.
    rank_map: dict[int, ChunkRelevanceVerdict] = {}
    for idx, verdict in enumerate(batch.verdicts, start=1):
        target_rank = verdict.rank if 1 <= verdict.rank <= len(retrieved_docs) else idx
        if target_rank not in rank_map:
            rank_map[target_rank] = verdict

    relevances = [bool(rank_map[r].relevant) if r in rank_map else False for r in range(1, len(retrieved_docs) + 1)]
    ap_score = compute_average_precision(relevances)
    relevant_ranks = [r for r, rel in enumerate(relevances, start=1) if rel]

    return {
        "key": "context_precision",
        "score": ap_score,
        "comment": (
            f"AP={ap_score:.4f} ({len(relevant_ranks)}/{len(relevances)} chunks relevant; "
            f"relevant ranks={relevant_ranks})."
        ),
        "relevances": relevances,
    }


def context_precision_evaluator(
    run: Any,
    example: Any = None,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """LangSmith-compatible & standalone context precision (AP) evaluator."""
    outputs = _extract_outputs(run)
    question = str(outputs.get("question", ""))
    if not question and example is not None:
        ex_inputs = example.get("inputs", example) if isinstance(example, dict) else (getattr(example, "inputs", None) or {})
        question = str(ex_inputs.get("Input") or ex_inputs.get("question") or "")
    reference = _extract_reference(example, outputs)
    return score_context_precision(
        question=question,
        retrieved_docs=outputs.get("retrieved_docs") or [],
        reference=reference,
        llm=llm,
    )


# ── 4. Answer Correctness (vs Reference Ground Truth) ────────────────────────


def score_answer_correctness(
    question: str,
    answer: str,
    reference: str,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Compare generated answer against reference ground truth on a 0..1 scale."""
    if not reference or not reference.strip():
        return {
            "key": "answer_correctness",
            "score": 0.0,
            "comment": "No reference ground truth provided.",
        }

    if not answer or not answer.strip():
        return {
            "key": "answer_correctness",
            "score": 0.0,
            "comment": "Empty answer; correctness is 0.0.",
        }

    model = llm or get_eval_model()
    prompt = (
        "You are a domain evaluation expert. Compare the generated answer against the reference ground truth "
        "and assign a continuous correctness score from 0.0 to 1.0.\n\n"
        "Criteria:\n"
        "- Factual accuracy and agreement with core conclusions in the reference.\n"
        "- Accuracy of cited articles, numbers, rules, or conditions.\n"
        "- Completeness (penalize missing key conditions or incorrect claims).\n\n"
        f"Question:\n{question}\n\n"
        f"Reference Ground Truth:\n{reference}\n\n"
        f"Generated Answer:\n{answer}"
    )
    result: AnswerCorrectnessResult = model.with_structured_output(AnswerCorrectnessResult).invoke(prompt)
    return {
        "key": "answer_correctness",
        "score": _clamp_unit(result.score),
        "comment": result.reason,
    }


def answer_correctness_evaluator(
    run: Any,
    example: Any = None,
    *,
    llm: Any | None = None,
) -> dict[str, Any]:
    """LangSmith-compatible & standalone answer correctness evaluator."""
    outputs = _extract_outputs(run)
    question = str(outputs.get("question", ""))
    reference = _extract_reference(example, outputs)
    return score_answer_correctness(
        question=question,
        answer=str(outputs.get("answer", "")),
        reference=reference,
        llm=llm,
    )


# ── 5. Retrieval Coverage (Diagnostic) ───────────────────────────────────────


def retrieval_coverage_evaluator(run: Any, example: Any = None) -> dict[str, Any]:
    """Diagnostic evaluator measuring retrieved chunk count and executed CRAG stages."""
    outputs = _extract_outputs(run)
    trace = outputs.get("rag_trace") or {}
    stages: list[str] = []

    if trace.get("retrieval_stage") == "initial":
        stages.append("initial_retrieval")
    if trace.get("retrieval_stage") == "expanded":
        stages.append("expanded_retrieval")
    if trace.get("grade_score"):
        stages.append(f"graded:{trace['grade_score']}")
    if trace.get("rewrite_strategy"):
        stages.append(f"rewrite:{trace['rewrite_strategy']}")
    if trace.get("rerank_applied"):
        stages.append("reranked")

    doc_count = len(outputs.get("retrieved_docs") or [])
    score = min(1.0, doc_count / 5.0)
    return {
        "key": "retrieval_coverage",
        "score": score,
        "comment": f"Retrieved docs: {doc_count}; stages: {', '.join(stages) or 'none'}",
    }


DEFAULT_EVALUATORS = [
    faithfulness_evaluator,
    answer_relevancy_evaluator,
    context_precision_evaluator,
    answer_correctness_evaluator,
]
