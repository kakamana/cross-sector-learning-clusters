# Model Card — Cross-Sector Learning Clusters

## Intended use
Decision-aid for L&D leaders: discover transferable skill clusters across sectors so a single training program can serve multiple workforce segments. Anchored on ICT.

## Training data
Synthetic skill-occupation panel (~150 skills × ~1,500 occupations × 6 sectors), built deterministically in `src/skill_clusters/data.py`. Drop-in real sources: O*NET 28.1 Skills, ESCO Skill-Occupation.

## Model family
- Louvain modularity-maximisation (python-louvain) — communities
- Random-walk skill embeddings via TruncatedSVD on walk co-occurrence — similarity

## Metrics (target)
| Metric | Target |
|---|---|
| Modularity Q | >= 0.35 |
| ARI across 5 seeds | >= 0.65 |
| ICT-anchored cluster purity | >= 70% |
| Sector-mix coverage per cluster | >= 3 |
| Mean intra-cluster cosine | >= 0.55 |

## Limitations
- Louvain has a known resolution-limit; very small clusters can be merged into larger ones.
- Skill names are illustrative; real deployments must use a curated taxonomy.
- This is a structural model — it does not predict learning outcomes; that's a downstream project.

## Ethical considerations
- No personal data.
- Cluster output is descriptive, not prescriptive — informs L&D budget decisions, never employment decisions.

## Retraining
- Monthly. Trigger if ARI < 0.5 vs the previous partition.

## Ownership
- On-call DS: Asad
