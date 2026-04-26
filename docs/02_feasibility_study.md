# Feasibility Study — Cross-Sector Learning Clusters

## 1. Data feasibility
- **Synthetic skill-occupation matrix** (~150 skills × ~1,500 occupations × 6 sectors) generated reproducibly in `src/skill_clusters/data.py`.
- **Real-world drop-in:** O*NET 28.1 Skills + Knowledge file (~28k role-skill links) and ESCO skill-occupation mapping. Both are open and load into the same schema.
- **Fit:** the public sources cover the same problem at higher fidelity; the synthetic pass keeps the demo deterministic and reproducible.

## 2. Technical feasibility
- **Algorithmic shortlist**
  - Community detection: Louvain (main), Leiden (stretch)
  - Embeddings: Node2Vec (stretch), TruncatedSVD on adjacency (fallback)
  - Cluster validation: modularity Q, ARI across seeds
- **Compute:** 1 CPU, < 2 minutes for end-to-end run on 150-node graph.
- **Serving:** FastAPI returns partition JSON + per-cluster top-skills + per-cluster sector mix.

## 3. Economic feasibility
| Line item | Monthly cost |
|---|---|
| 1× small container | ~$8 |
| Storage | ~$1 |
| **Total** | **~$9 / mo** |

**Value:** identifying 3 cross-sector clusters can collapse 3 sector-specific training contracts into 1 → multi-six-figure annual saving at enterprise scale.

## 4. Operational feasibility
- Recompute monthly; trigger if ARI < 0.5 vs last partition.
- Outputs (graph + communities) persisted as `data/processed/skill_graph.gpickle` and `models/communities.joblib`.

## 5. Ethical / legal feasibility
- No personal data — pure skill / occupation taxonomy.
- Cluster labels are descriptive, not prescriptive — they inform L&D budget conversations, not individual performance decisions.

## 6. Recommendation
**Go.** Open data, trivial infra, clean methodology. Synthetic generator allows public release without leaking any internal taxonomies.
