"""Inference helpers: list clusters, map a role's skills to its closest cluster."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import models
from .features import per_cluster_sector_mix, per_cluster_top_skills

DATA_PROC = Path(__file__).resolve().parents[2] / "data" / "processed"


@lru_cache(maxsize=1)
def _load_artifacts():
    panel = pd.read_parquet(DATA_PROC / "skills_occupations.parquet")
    partition = models.load("communities.joblib")
    return panel, partition


def list_clusters(top_k_skills: int = 8) -> list[dict]:
    panel, partition = _load_artifacts()
    top = per_cluster_top_skills(panel, partition, k=top_k_skills)
    mix = per_cluster_sector_mix(panel, partition)
    out = []
    for c, skills in top.items():
        sectors = mix.get(c, {})
        dominant = sorted(sectors.items(), key=lambda kv: -kv[1])[:3]
        out.append(dict(
            cluster_id=int(c),
            size=int(sum(1 for v in partition.values() if v == c)),
            top_skills=skills,
            sector_mix=sectors,
            dominant_sectors=[s for s, _ in dominant],
        ))
    out.sort(key=lambda d: -d["size"])
    return out


def role_to_cluster(role_skills: list[str]) -> dict:
    """Assign a role's skill list to its best-matching cluster.

    Heuristic: majority vote over the role's skills, weighted equally.
    Returns the chosen cluster_id, the vote distribution, and the cluster's top skills.
    """
    _, partition = _load_artifacts()
    votes = Counter()
    matched = []
    for s in role_skills:
        if s in partition:
            votes[partition[s]] += 1
            matched.append(s)
    if not votes:
        return dict(
            cluster_id=None,
            confidence=0.0,
            matched_skills=[],
            vote_distribution={},
            note="No input skills matched the skill graph vocabulary.",
        )
    best, best_votes = votes.most_common(1)[0]
    total = sum(votes.values())
    return dict(
        cluster_id=int(best),
        confidence=round(best_votes / total, 4),
        matched_skills=matched,
        vote_distribution={int(k): int(v) for k, v in votes.items()},
        note="Cluster assigned via majority vote over matched skills.",
    )
