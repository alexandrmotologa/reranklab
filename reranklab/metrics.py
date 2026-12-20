"""Exact Information Retrieval evaluation metrics: Recall@K, Precision@K, MRR, NDCG@K."""

from __future__ import annotations

import math

from reranklab.models import QueryMetrics


def recall_at_k(ranked_ids: list[str], relevant_set: set[str], k: int) -> float:
    if not relevant_set or k <= 0:
        return 0.0
    hits = sum(1 for cid in ranked_ids[:k] if cid in relevant_set)
    return hits / len(relevant_set)


def precision_at_k(ranked_ids: list[str], relevant_set: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for cid in ranked_ids[:k] if cid in relevant_set)
    return hits / k


def hit_at_k(ranked_ids: list[str], relevant_set: set[str], k: int) -> float:
    if not relevant_set or k <= 0:
        return 0.0
    return 1.0 if any(cid in relevant_set for cid in ranked_ids[:k]) else 0.0


def first_relevant_rank(ranked_ids: list[str], relevant_set: set[str]) -> int | None:
    if not relevant_set:
        return None
    for idx, cid in enumerate(ranked_ids, start=1):
        if cid in relevant_set:
            return idx
    return None


def reciprocal_rank(ranked_ids: list[str], relevant_set: set[str]) -> float:
    rank = first_relevant_rank(ranked_ids, relevant_set)
    return (1.0 / rank) if rank is not None else 0.0


def dcg_at_k(ranked_ids: list[str], graded_relevance: dict[str, int], k: int) -> float:
    if k <= 0 or not graded_relevance:
        return 0.0
    total = 0.0
    for idx, cid in enumerate(ranked_ids[:k], start=1):
        rel = max(0, int(graded_relevance.get(cid, 0)))
        if rel > 0:
            total += rel / math.log2(idx + 1)
    return total


def ndcg_at_k(ranked_ids: list[str], graded_relevance: dict[str, int], k: int) -> float:
    if k <= 0 or not graded_relevance:
        return 0.0
    ideal_rels = sorted((max(0, int(r)) for r in graded_relevance.values() if r > 0), reverse=True)
    if not ideal_rels:
        return 0.0
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels[:k], start=1))
    if idcg <= 0.0:
        return 0.0
    dcg = dcg_at_k(ranked_ids, graded_relevance, k)
    return min(1.0, dcg / idcg)


def compute_query_metrics(
    ranked_ids: list[str],
    graded_relevance: dict[str, int],
    k_cutoff: int,
    tokens_total: int,
) -> QueryMetrics:
    relevant_set = {cid for cid, rel in graded_relevance.items() if rel > 0}
    if not relevant_set:
        return QueryMetrics(tokens_total=tokens_total)

    first_rank = first_relevant_rank(ranked_ids, relevant_set)
    return QueryMetrics(
        recall_at_1=round(recall_at_k(ranked_ids, relevant_set, 1), 4),
        recall_at_3=round(recall_at_k(ranked_ids, relevant_set, 3), 4),
        recall_at_5=round(recall_at_k(ranked_ids, relevant_set, 5), 4),
        recall_at_k=round(recall_at_k(ranked_ids, relevant_set, k_cutoff), 4),
        precision_at_k=round(precision_at_k(ranked_ids, relevant_set, k_cutoff), 4),
        hit_at_k=round(hit_at_k(ranked_ids, relevant_set, k_cutoff), 4),
        mrr=round((1.0 / first_rank) if first_rank is not None else 0.0, 4),
        ndcg_at_k=round(ndcg_at_k(ranked_ids, graded_relevance, k_cutoff), 4),
        ndcg_at_5=round(ndcg_at_k(ranked_ids, graded_relevance, 5), 4),
        first_relevant_rank=first_rank,
        tokens_total=tokens_total,
    )


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight
