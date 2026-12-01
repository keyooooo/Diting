"""Legacy LangSmith evaluation entrypoint — delegates to ``eval.metrics`` & ``eval.run_eval``.

Preserves backward-compatible names while enforcing per-sample isolated ``session_id``
and rigorous RAGAS-aligned evaluators.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from eval.metrics import (
    answer_correctness_evaluator,
    answer_relevancy_evaluator,
    context_precision_evaluator,
    faithfulness_evaluator,
    retrieval_coverage_evaluator,
)
from eval.run_eval import build_target_fn, run_langsmith_eval

load_dotenv()

DATASET_NAME = os.getenv("EVAL_DATASET_NAME", "RAG")
COLLECTION_NAME = os.getenv("EVAL_COLLECTION_NAME", "default")

# Backward-compatible evaluator aliases pointing to the rigorous RAGAS-aligned implementations.
answer_relevance = answer_relevancy_evaluator
faithfulness = faithfulness_evaluator
context_precision = context_precision_evaluator
context_relevance = context_precision_evaluator
answer_correctness = answer_correctness_evaluator
retrieval_coverage = retrieval_coverage_evaluator

EVALUATORS = [
    faithfulness_evaluator,
    answer_relevancy_evaluator,
    context_precision_evaluator,
    answer_correctness_evaluator,
    retrieval_coverage_evaluator,
]


def rag_target(inputs: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single sample with a fresh isolated ``session_id``."""
    target_fn = build_target_fn(mode="full_crag", collection_name=COLLECTION_NAME)
    return target_fn(inputs)


def run() -> Any:
    """Execute the LangSmith evaluation suite using ``eval.run_eval``."""
    return run_langsmith_eval(
        dataset_name=DATASET_NAME,
        mode="full_crag",
        collection_name=COLLECTION_NAME,
        experiment_prefix="RAG quality eval",
        evaluators=EVALUATORS,
    )


if __name__ == "__main__":
    run()
