"""Relevance feedback demo for fine-tuned SPLADE models.

Shows how Qdrant's RelevanceFeedbackQuery (v1.17+) can push fine-tuned SPLADE
results further by re-traversing the full index with a feedback-adjusted scoring
formula.

Companion script for the addendum article:
  https://qdrant.tech/articles/sparse-embeddings-ecommerce-addendum-relevance-feedback/

Requirements:
  pip install qdrant-client fastembed sentence-transformers numpy

Usage:
  # against a running Qdrant instance with indexed products
  python scripts/relevance_feedback_demo.py \
      --model thierrydamiba/splade-ecommerce-esci \
      --collection ecommerce_splade \
      --query "matte black kitchen faucet pull-down sprayer"

  # or with the sparse-finetune CLI (recommended):
  qdrant-finetune query-rf --model ./output/finetune/final \
      --collection ecommerce_splade \
      "matte black kitchen faucet pull-down sprayer"
"""

import argparse
import os
import time

import numpy as np
from qdrant_client import QdrantClient, models
from sentence_transformers import SparseEncoder


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def sparse_to_qdrant(embedding):
    """Convert a SparseEncoder output to Qdrant SparseVector."""
    if isinstance(embedding, dict):
        indices = embedding["indices"]
        values = embedding["values"]
    else:
        arr = np.asarray(embedding)
        if hasattr(arr, 'coalesce'):
            arr = arr.coalesce()
        nonzero = np.nonzero(arr.flatten())[0]
        indices = nonzero
        values = arr.flatten()[nonzero]

    return models.SparseVector(
        indices=[int(i) for i in indices],
        values=[float(v) for v in values],
    )


def run_demo(args):
    # connect to qdrant
    client = QdrantClient(
        url=args.qdrant_url,
        api_key=args.qdrant_api_key or None,
    )

    # load SPLADE model
    print(f"Loading SPLADE model: {args.model}")
    splade = SparseEncoder(args.model)

    # load feedback model
    print(f"Loading feedback model: {args.feedback_model}")
    from fastembed import TextEmbedding
    feedback_model = TextEmbedding(args.feedback_model)

    query = args.query
    print(f"\nQuery: {query}")
    print(f"Collection: {args.collection}")
    print(f"Context limit: {args.context_limit}")
    print()

    # --- pass 1: vanilla SPLADE retrieval ---
    print("=" * 60)
    print("Pass 1: Vanilla SPLADE retrieval")
    print("=" * 60)

    t0 = time.perf_counter()
    query_sparse = sparse_to_qdrant(splade.encode([query])[0])

    vanilla_results = client.query_points(
        collection_name=args.collection,
        query=query_sparse,
        using="text",
        with_payload=True,
        limit=args.limit,
    ).points
    t1 = time.perf_counter()

    for i, p in enumerate(vanilla_results, 1):
        text = p.payload.get("text", "")[:80]
        print(f"  {i:2d}. [{p.score:.4f}] {text}")
    print(f"  ({t1 - t0:.3f}s)")

    # --- score top results with feedback model ---
    print(f"\nScoring top {args.context_limit} results with feedback model...")
    context_results = vanilla_results[:args.context_limit]

    query_dense = list(feedback_model.embed([query]))[0]
    feedback_scores = []
    for p in context_results:
        doc_text = p.payload.get("text", "")
        doc_dense = list(feedback_model.embed([doc_text]))[0]
        score = cosine_similarity(query_dense, doc_dense)
        feedback_scores.append(score)
        print(f"  id={p.id}: retriever={p.score:.4f}, feedback={score:.4f}")

    # --- pass 2: relevance feedback retrieval ---
    print()
    print("=" * 60)
    print("Pass 2: SPLADE + Relevance Feedback")
    print("=" * 60)

    feedback_items = [
        models.FeedbackItem(example=p.id, score=s)
        for p, s in zip(context_results, feedback_scores)
    ]

    t0 = time.perf_counter()
    rf_results = client.query_points(
        collection_name=args.collection,
        query=models.RelevanceFeedbackQuery(
            relevance_feedback=models.RelevanceFeedbackInput(
                target=query_sparse,
                feedback=feedback_items,
                strategy=models.NaiveFeedbackStrategy(
                    naive=models.NaiveFeedbackStrategyParams(
                        a=args.rf_a,
                        b=args.rf_b,
                        c=args.rf_c,
                    )
                ),
            )
        ),
        using="text",
        with_payload=True,
        limit=args.limit,
    ).points
    t1 = time.perf_counter()

    for i, p in enumerate(rf_results, 1):
        text = p.payload.get("text", "")[:80]
        print(f"  {i:2d}. [{p.score:.4f}] {text}")
    print(f"  ({t1 - t0:.3f}s)")

    # --- comparison ---
    vanilla_ids = {p.id for p in vanilla_results}
    rf_ids = {p.id for p in rf_results}
    new_ids = rf_ids - vanilla_ids

    print()
    print("=" * 60)
    print("Comparison")
    print("=" * 60)
    print(f"  Vanilla results: {len(vanilla_results)}")
    print(f"  RF results:      {len(rf_results)}")
    print(f"  New results surfaced by RF: {len(new_ids)}")

    if new_ids:
        print("\n  New products surfaced:")
        for p in rf_results:
            if p.id in new_ids:
                text = p.payload.get("text", "")[:80]
                print(f"    [{p.score:.4f}] {text}")


def main():
    parser = argparse.ArgumentParser(description="Relevance feedback demo for SPLADE")
    parser.add_argument("--model", required=True, help="SPLADE model path or HuggingFace name")
    parser.add_argument("--collection", required=True, help="Qdrant collection name")
    parser.add_argument("--query", required=True, help="Search query")
    parser.add_argument("--feedback-model", default="mixedbread-ai/mxbai-embed-large-v1",
                        help="Dense embedding model for feedback scoring")
    parser.add_argument("--context-limit", type=int, default=10,
                        help="Number of initial results to score with feedback model")
    parser.add_argument("--limit", type=int, default=10, help="Number of results to return")
    parser.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL", "http://localhost:6333"))
    parser.add_argument("--qdrant-api-key", default=os.environ.get("QDRANT_API_KEY", ""))
    parser.add_argument("--rf-a", type=float, default=0.25, help="RF formula param a")
    parser.add_argument("--rf-b", type=float, default=1.0, help="RF formula param b")
    parser.add_argument("--rf-c", type=float, default=0.5, help="RF formula param c")
    args = parser.parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
