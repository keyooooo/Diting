"""CLI evaluation and ablation benchmark runner for Diting v2.

Usage examples:
    python -m eval.run_eval --mode full_crag --dataset ../test.csv
    python -m eval.run_eval --ablation --dataset ../test.csv
    python -m eval.run_eval --mode full_crag --langsmith-dataset RAG
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from dotenv import load_dotenv

from eval.metrics import (
    DEFAULT_EVALUATORS,
    answer_correctness_evaluator,
    answer_relevancy_evaluator,
    context_precision_evaluator,
    faithfulness_evaluator,
    get_eval_model,
)

load_dotenv()

AblationMode = Literal["dense_only", "hybrid", "hybrid_rerank", "full_crag"]
ABLATION_MODES: tuple[AblationMode, ...] = ("dense_only", "hybrid", "hybrid_rerank", "full_crag")


def _resolve_repo_root() -> Path:
    current = Path(__file__).resolve()
    # backend/eval/run_eval.py -> parents[2] == repo root
    for candidate in (current.parents[2], current.parents[1]):
        if (candidate / "pyproject.toml").is_file() or (candidate / "test.csv").is_file():
            return candidate
    return current.parents[2]


REPO_ROOT = _resolve_repo_root()
DEFAULT_DATASET_PATH = REPO_ROOT / "test.csv"
DEFAULT_REPORT_DIR = REPO_ROOT / "data" / "eval_reports"


# ── Data Structures ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class EvalSample:
    """Single evaluation question and optional reference ground truth."""

    question: str
    reference: str = ""


@dataclass(frozen=True)
class SampleResult:
    """Per-sample evaluation outcome."""

    mode: str
    session_id: str
    question: str
    reference: str
    answer: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    answer_correctness: float
    latency_seconds: float
    doc_count: int


@dataclass(frozen=True)
class ModeSummary:
    """Aggregated metric summary for one ablation mode."""

    mode: str
    sample_count: int
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    answer_correctness: float
    avg_latency_seconds: float


# ── Session Isolation Helper ─────────────────────────────────────────────────


def make_eval_session_id() -> str:
    """Generate a unique per-sample session ID to prevent cross-sample history pollution."""
    return f"eval_{uuid4().hex}"


# ── Dataset Loading ──────────────────────────────────────────────────────────


def load_csv_dataset(csv_path: Path | str, *, limit: int | None = None) -> list[EvalSample]:
    """Load evaluation samples from a local CSV file (supports Input/Output or question/reference headers)."""
    path = Path(csv_path)
    samples: list[EvalSample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            question = (
                row.get("Input")
                or row.get("input")
                or row.get("question")
                or row.get("Question")
                or ""
            ).strip()
            if not question:
                continue
            reference = (
                row.get("Output")
                or row.get("output")
                or row.get("reference")
                or row.get("Reference")
                or row.get("answer")
                or ""
            ).strip()
            samples.append(EvalSample(question=question, reference=reference))
            if limit is not None and len(samples) >= limit:
                break
    return samples


# ── Ablation Retrieval & Generation Helpers ──────────────────────────────────


def _extract_question(inputs: dict[str, Any]) -> str:
    return str(
        inputs.get("Input")
        or inputs.get("input")
        or inputs.get("question")
        or inputs.get("Question")
        or ""
    ).strip()


def _synthesize_answer_from_docs(
    question: str,
    docs: Sequence[dict[str, Any]],
    *,
    llm: Any | None = None,
) -> str:
    """Generate a grounded answer directly from retrieved chunks for non-CRAG ablation modes."""
    if not docs:
        return "文档中未找到相关内容。"

    model = llm or get_eval_model()
    context_blocks = "\n\n---\n\n".join(
        f"[{idx}] {doc.get('filename', '?')} (Page {doc.get('page_number', '?')}):\n{doc.get('text', '')}"
        for idx, doc in enumerate(docs, start=1)
    )
    prompt = (
        "请严格依据以下检索到的文档片段回答用户问题。不要编造文档中未提及的信息。\n\n"
        f"检索文档：\n{context_blocks}\n\n"
        f"用户问题：{question}\n\n"
        "回答："
    )
    response = model.invoke(prompt)
    return str(getattr(response, "content", response)).strip()


def _run_ablation_retrieval(
    question: str,
    mode: AblationMode,
    *,
    collection_name: str,
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute the specific retrieval pipeline corresponding to an ablation mode."""
    from app.rag.embedding import get_embedding_service
    from app.rag.retrieval import (
        LEAF_RETRIEVE_LEVEL,
        _auto_merge_documents,
        _milvus_manager,
        _rerank_documents,
    )

    _milvus_manager.init_collection(collection_name)
    filter_expr = f"chunk_level == {LEAF_RETRIEVE_LEVEL}"
    embedding_service = get_embedding_service(collection_name)
    dense_embedding = embedding_service.get_embeddings([question])[0]

    if mode == "dense_only":
        docs = _milvus_manager.dense_retrieve(
            collection_name,
            dense_embedding=dense_embedding,
            top_k=top_k,
            filter_expr=filter_expr,
        )
        return docs, {"retrieval_mode": "dense_only", "rerank_applied": False, "retrieval_stage": "initial"}

    sparse_embedding = embedding_service.get_sparse_embedding(question)

    if mode == "hybrid":
        docs = _milvus_manager.hybrid_retrieve(
            collection_name,
            dense_embedding=dense_embedding,
            sparse_embedding=sparse_embedding,
            top_k=top_k,
            filter_expr=filter_expr,
        )
        return docs, {"retrieval_mode": "hybrid", "rerank_applied": False, "retrieval_stage": "initial"}

    # hybrid_rerank: hybrid RRF candidate recall + cross-encoder rerank + auto-merge (no CRAG grading/rewrite)
    candidate_k = max(top_k * 3, top_k)
    candidates = _milvus_manager.hybrid_retrieve(
        collection_name,
        dense_embedding=dense_embedding,
        sparse_embedding=sparse_embedding,
        top_k=candidate_k,
        filter_expr=filter_expr,
    )
    reranked, rerank_meta = _rerank_documents(query=question, docs=candidates, top_k=top_k)
    merged_docs, merge_meta = _auto_merge_documents(docs=reranked, top_k=top_k)
    trace = {
        "retrieval_mode": "hybrid_rerank",
        "retrieval_stage": "initial",
        **rerank_meta,
        **merge_meta,
    }
    return merged_docs, trace


def build_target_fn(
    mode: AblationMode = "full_crag",
    *,
    collection_name: str = "default",
    top_k: int = 5,
    user_id: str = "eval_user",
    agent_fn: Callable[..., dict[str, Any]] | None = None,
    generator_llm: Any | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build an evaluation target function with strict per-sample session isolation.

    Every single invocation mints a fresh ``session_id = f"eval_{uuid4().hex}"``
    so evaluation samples never leak conversation history into one another.
    """

    def _target(inputs: dict[str, Any]) -> dict[str, Any]:
        question = _extract_question(inputs)
        session_id = make_eval_session_id()

        if mode == "full_crag":
            if agent_fn is None:
                from app.agent.agent import chat_with_agent

                fn = chat_with_agent
            else:
                fn = agent_fn

            result = fn(
                user_text=question,
                user_id=user_id,
                session_id=session_id,
                collection_name=collection_name,
                enable_rag=True,
            )
            rag_trace = result.get("rag_trace") or {}
            retrieved_docs = (
                rag_trace.get("retrieved_chunks")
                or rag_trace.get("expanded_retrieved_chunks")
                or result.get("retrieved_docs")
                or []
            )
            return {
                "answer": result.get("response", ""),
                "question": question,
                "retrieved_docs": retrieved_docs,
                "rag_trace": rag_trace,
                "session_id": session_id,
                "mode": mode,
            }

        retrieved_docs, rag_trace = _run_ablation_retrieval(
            question,
            mode,
            collection_name=collection_name,
            top_k=top_k,
        )
        answer = _synthesize_answer_from_docs(question, retrieved_docs, llm=generator_llm)
        return {
            "answer": answer,
            "question": question,
            "retrieved_docs": retrieved_docs,
            "rag_trace": rag_trace,
            "session_id": session_id,
            "mode": mode,
        }

    return _target


# ── Local Evaluation & Ablation Orchestration ────────────────────────────────


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_mode_local(
    samples: Sequence[EvalSample],
    mode: AblationMode = "full_crag",
    *,
    target_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    collection_name: str = "default",
    top_k: int = 5,
    eval_llm: Any | None = None,
) -> tuple[ModeSummary, list[SampleResult]]:
    """Run all four RAGAS-aligned evaluators over a local dataset for a single mode."""
    target = target_fn or build_target_fn(mode=mode, collection_name=collection_name, top_k=top_k)
    results: list[SampleResult] = []

    for sample in samples:
        started = time.perf_counter()
        output = target({"Input": sample.question})
        elapsed = time.perf_counter() - started

        example_payload = {"outputs": {"Output": sample.reference}}
        faith = faithfulness_evaluator(output, example_payload, llm=eval_llm)
        relev = answer_relevancy_evaluator(output, example_payload, llm=eval_llm)
        prec = context_precision_evaluator(output, example_payload, llm=eval_llm)
        corr = answer_correctness_evaluator(output, example_payload, llm=eval_llm)

        results.append(
            SampleResult(
                mode=mode,
                session_id=str(output.get("session_id") or make_eval_session_id()),
                question=sample.question,
                reference=sample.reference,
                answer=str(output.get("answer", "")),
                faithfulness=float(faith["score"]),
                answer_relevancy=float(relev["score"]),
                context_precision=float(prec["score"]),
                answer_correctness=float(corr["score"]),
                latency_seconds=elapsed,
                doc_count=len(output.get("retrieved_docs") or []),
            )
        )

    summary = ModeSummary(
        mode=mode,
        sample_count=len(results),
        faithfulness=_mean([r.faithfulness for r in results]),
        answer_relevancy=_mean([r.answer_relevancy for r in results]),
        context_precision=_mean([r.context_precision for r in results]),
        answer_correctness=_mean([r.answer_correctness for r in results]),
        avg_latency_seconds=_mean([r.latency_seconds for r in results]),
    )
    return summary, results


# ── Report Generation (Markdown + CSV) ───────────────────────────────────────


def format_ablation_markdown(
    summaries: Sequence[ModeSummary],
    *,
    title: str = "Diting v2 RAG Ablation Benchmark Report",
) -> str:
    """Render ablation mode summaries as a clean GitHub-flavored Markdown comparison table."""
    lines = [
        f"# {title}",
        "",
        f"Generated at: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "| Mode | Samples | Faithfulness | Answer Relevancy | Context Precision (AP) | Answer Correctness | Avg Latency (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.mode}` | {s.sample_count} | {s.faithfulness:.4f} | "
            f"{s.answer_relevancy:.4f} | {s.context_precision:.4f} | "
            f"{s.answer_correctness:.4f} | {s.avg_latency_seconds:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_ablation_reports(
    summaries: Sequence[ModeSummary],
    output_dir: Path | str = DEFAULT_REPORT_DIR,
    *,
    prefix: str = "ablation_report",
    details: Sequence[SampleResult] | None = None,
) -> tuple[Path, Path]:
    """Persist Markdown and CSV ablation comparison reports under ``output_dir``."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    md_path = out_path / f"{prefix}.md"
    csv_path = out_path / f"{prefix}.csv"

    md_content = format_ablation_markdown(summaries)
    md_path.write_text(md_content, encoding="utf-8")

    fieldnames = [
        "mode",
        "sample_count",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "answer_correctness",
        "avg_latency_seconds",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow(
                {
                    "mode": s.mode,
                    "sample_count": s.sample_count,
                    "faithfulness": f"{s.faithfulness:.4f}",
                    "answer_relevancy": f"{s.answer_relevancy:.4f}",
                    "context_precision": f"{s.context_precision:.4f}",
                    "answer_correctness": f"{s.answer_correctness:.4f}",
                    "avg_latency_seconds": f"{s.avg_latency_seconds:.4f}",
                }
            )

    if details:
        detail_path = out_path / f"{prefix}_details.csv"
        detail_fields = [
            "mode",
            "session_id",
            "question",
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "answer_correctness",
            "latency_seconds",
            "doc_count",
        ]
        with detail_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=detail_fields)
            writer.writeheader()
            for item in details:
                writer.writerow(
                    {
                        "mode": item.mode,
                        "session_id": item.session_id,
                        "question": item.question,
                        "faithfulness": f"{item.faithfulness:.4f}",
                        "answer_relevancy": f"{item.answer_relevancy:.4f}",
                        "context_precision": f"{item.context_precision:.4f}",
                        "answer_correctness": f"{item.answer_correctness:.4f}",
                        "latency_seconds": f"{item.latency_seconds:.4f}",
                        "doc_count": item.doc_count,
                    }
                )

    return md_path, csv_path


def run_ablation_local(
    samples: Sequence[EvalSample],
    *,
    modes: Sequence[AblationMode] = ABLATION_MODES,
    collection_name: str = "default",
    top_k: int = 5,
    output_dir: Path | str = DEFAULT_REPORT_DIR,
    prefix: str = "ablation_report",
    eval_llm: Any | None = None,
    target_factory: Callable[[AblationMode], Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[list[ModeSummary], Path, Path]:
    """Run local ablation benchmark across modes and save Markdown + CSV reports."""
    summaries: list[ModeSummary] = []
    all_details: list[SampleResult] = []

    for mode in modes:
        target_fn = (
            target_factory(mode)
            if target_factory is not None
            else build_target_fn(mode=mode, collection_name=collection_name, top_k=top_k)
        )
        summary, mode_results = evaluate_mode_local(
            samples,
            mode=mode,
            target_fn=target_fn,
            collection_name=collection_name,
            top_k=top_k,
            eval_llm=eval_llm,
        )
        summaries.append(summary)
        all_details.extend(mode_results)

    md_path, csv_path = write_ablation_reports(
        summaries,
        output_dir=output_dir,
        prefix=prefix,
        details=all_details,
    )
    return summaries, md_path, csv_path


# ── LangSmith Runner ─────────────────────────────────────────────────────────


def run_langsmith_eval(
    dataset_name: str,
    *,
    mode: AblationMode = "full_crag",
    collection_name: str = "default",
    experiment_prefix: str = "Diting RAG Eval",
    evaluators: Sequence[Callable[..., dict[str, Any]]] | None = None,
    top_k: int = 5,
) -> Any:
    """Run evaluation against a LangSmith dataset using isolated per-sample sessions."""
    from langsmith import evaluate

    target_fn = build_target_fn(mode=mode, collection_name=collection_name, top_k=top_k)
    return evaluate(
        target_fn,
        data=dataset_name,
        evaluators=list(evaluators or DEFAULT_EVALUATORS),
        experiment_prefix=f"{experiment_prefix} [{mode}]",
    )


# ── CLI Entrypoint ───────────────────────────────────────────────────────────


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Diting v2 RAGAS-Aligned Evaluation & Ablation Runner")
    parser.add_argument(
        "--mode",
        choices=ABLATION_MODES,
        default="full_crag",
        help="Single RAG pipeline mode to evaluate (ignored when --ablation is set).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run all four ablation modes (dense_only, hybrid, hybrid_rerank, full_crag) and emit comparison reports.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to local CSV evaluation dataset (default: test.csv).",
    )
    parser.add_argument(
        "--langsmith-dataset",
        type=str,
        default=None,
        help="Optional LangSmith dataset name. If provided, runs via langsmith.evaluate().",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=os.getenv("EVAL_COLLECTION_NAME", "default"),
        help="Milvus collection name to evaluate against.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORT_DIR,
        help="Directory where Markdown and CSV reports are saved.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved documents per query.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of samples loaded from CSV.",
    )
    parser.add_argument(
        "--experiment-prefix",
        type=str,
        default="Diting RAG Eval",
        help="Experiment name prefix for LangSmith runs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    modes_to_run: tuple[AblationMode, ...] = ABLATION_MODES if args.ablation else (args.mode,)

    if args.langsmith_dataset:
        for mode in modes_to_run:
            run_langsmith_eval(
                args.langsmith_dataset,
                mode=mode,
                collection_name=args.collection,
                experiment_prefix=args.experiment_prefix,
                top_k=args.top_k,
            )
        return 0

    samples = load_csv_dataset(args.dataset, limit=args.limit)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    prefix = f"ablation_{timestamp}" if args.ablation else f"eval_{args.mode}_{timestamp}"

    summaries, md_path, csv_path = run_ablation_local(
        samples,
        modes=modes_to_run,
        collection_name=args.collection,
        top_k=args.top_k,
        output_dir=args.output_dir,
        prefix=prefix,
    )
    print(format_ablation_markdown(summaries))
    print(f"Saved Markdown report: {md_path}")
    print(f"Saved CSV report: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
