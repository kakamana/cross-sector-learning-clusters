"""Graph + sector-mix featurisation helpers."""
from __future__ import annotations

import pandas as pd


def per_cluster_top_skills(panel: pd.DataFrame, partition: dict[str, int], k: int = 8) -> dict[int, list[str]]:
    """Top-k skills per community by occupation-frequency."""
    skill_freq = panel.groupby("skill").size()
    out: dict[int, list[str]] = {}
    for c in sorted(set(partition.values())):
        cluster_skills = [s for s, cc in partition.items() if cc == c]
        ranked = sorted(cluster_skills, key=lambda s: -skill_freq.get(s, 0))[:k]
        out[c] = ranked
    return out


def per_cluster_sector_mix(panel: pd.DataFrame, partition: dict[str, int]) -> dict[int, dict[str, float]]:
    """For each cluster, share of distinct occupations per sector that touch it."""
    out: dict[int, dict[str, float]] = {}
    occ_sector = panel.drop_duplicates("occupation_id").set_index("occupation_id")["sector"]
    for c in sorted(set(partition.values())):
        cluster_skills = {s for s, cc in partition.items() if cc == c}
        touching_occ = panel.loc[panel["skill"].isin(cluster_skills), "occupation_id"].unique()
        if len(touching_occ) == 0:
            out[c] = {}
            continue
        sectors = occ_sector.reindex(touching_occ).value_counts(normalize=True).round(4).to_dict()
        out[c] = {str(k): float(v) for k, v in sectors.items()}
    return out
