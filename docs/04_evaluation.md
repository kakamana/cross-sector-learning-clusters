# Evaluation Plan — Cross-Sector Learning Clusters

## 1. Internal validity
| Metric | Definition | Target |
|---|---|---|
| Modularity Q | Newman-Girvan modularity of Louvain partition | >= 0.35 |
| ARI across 5 seeds | Adjusted Rand Index of partitions | >= 0.65 |
| Mean cluster size | Avg # skills per cluster | 8 - 25 |
| # clusters | Number of communities | 6 - 15 |

## 2. ICT-anchor validity
- For each cluster, compute the % of in-cluster skills that are tagged ICT-relevant (controlled list).
- A cluster is **ICT-anchored** if >= 50% of its mass is ICT-tagged.
- Target: >= 3 such clusters.

## 3. Cross-sector transfer
- For each cluster, compute the **sector mix** — the share of occupations across sectors that contain at least one cluster skill.
- Target: mean sector-mix coverage per cluster >= 3 sectors at >= 5% mass.

## 4. Embedding quality
- For each cluster, compute the **mean intra-cluster cosine** on the random-walk embeddings.
- Target: >= 0.55 (vs ~0.18 for a random partition baseline).

## 5. Robustness
- Re-run with a 10% rewired graph (random edge swaps preserving degree) — modularity should drop sharply, confirming the partition is signal-not-artefact.
- Re-run after dropping the cross-sector boost $\alpha$; verify some clusters become trivial sector-only buckets (the boost is doing useful work).

## 6. Business impact simulation
- For each ICT-anchored cluster, count the non-ICT occupations that share >= 30% of the cluster's skills. Each such occupation is a candidate for **shared training enrolment**.
- Aggregate "shared seats" across clusters → annual saving estimate.

## 7. Deployment readiness checklist
- [ ] Q >= 0.35 on the deterministic seed
- [ ] ARI across 5 seeds >= 0.65
- [ ] >= 3 ICT-anchored clusters
- [ ] /clusters and /role_to_cluster wired to disk artefacts
- [ ] UI shows per-cluster sector mix
- [ ] Model card published
