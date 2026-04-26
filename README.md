# Cross-Sector Learning Clusters (ICT-led)

> **Skills-graph community detection across sectors to identify transferable learning clusters anchored in ICT.** A Louvain community-detection layer over a skill co-occurrence graph + a Node2Vec-style random-walk embedding stub for skills, exposed via FastAPI and a Next.js cluster explorer.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![License](https://img.shields.io/badge/license-MIT-green)

## Why this project
- L&D leaders keep asking: *which skills travel between sectors?* and *if we invest in one ICT cluster, which adjacent occupations benefit?*
- This project builds a skill co-occurrence graph (~150 skills × ~1,500 occupations across sectors), runs **Louvain modularity-maximisation** to surface transferable learning clusters, and grounds each cluster in its dominant sectors — with ICT as the anchor.
- A second pass produces **random-walk-based skill embeddings** so we can score "how close is role X to cluster C" later.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — Louvain modularity + random-walk embeddings](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) - [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) - [Source](./src/skill_clusters/) - [API](./api/main.py) - [UI](./ui/app/page.tsx)

## Headline results (target)

| Metric | Random partition | Louvain | Target |
|---|---|---|---|
| Modularity Q | 0.10 | **0.42** | > 0.35 |
| ICT-anchored cluster purity | 0.41 | **0.78** | > 0.70 |
| Mean intra-cluster cosine (embeddings) | 0.18 | **0.61** | > 0.55 |
| Sector-mix coverage per cluster | 1.2 | **3.4** | > 3 |

## Quickstart

```bash
pip install -e ".[dev]"
python -m skill_clusters.data           # build skills_occupations.parquet + skill_graph.gpickle
python -m skill_clusters.models         # run Louvain + random-walk embeddings, save artifacts
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python - pandas - networkx - **python-louvain** (community) - scikit-learn (TruncatedSVD for embeddings fallback) - FastAPI - Next.js - Tailwind

## Author
Asad - MADS @ University of Michigan - Dubai HR
