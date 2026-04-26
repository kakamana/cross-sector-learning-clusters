# Data Card — H6 Cross-Sector Learning Clusters

## Dataset composition

| Layer | Source | Shape | Purpose |
|---|---|---|---|
| Synthetic skill-occupation matrix | `src/skill_clusters/data.py` | ~150 skills × ~1,500 occupations | Reproducible base |
| Real-world drop-in (optional) | O*NET 28.1 Skills + Knowledge | ~28k role-skill pairs | Replace the synthetic generator |
| Real-world drop-in (optional) | ESCO skill-occupation | ~95k pairs | EU taxonomy alternative |

## Fields
- `skills_occupations.parquet` — long table: `occupation_id`, `occupation_title`, `sector`, `skill`, `weight`.
- `skill_graph.gpickle` — networkx weighted graph; nodes = skills, edges = co-occurrence weight.
- `models/communities.joblib` — `{skill: community_id}` partition.
- `models/skill_embeddings.joblib` — `(np.ndarray (n_skills, 64), list[str] skill_names)`.

## Sectors
ICT, Finance, Healthcare, Education, Manufacturing, Public-Sector.

## Known biases
- The synthetic generator over-represents widely-applicable ICT skills by design (the project's anchor sector).
- Skill names are illustrative; treat the controlled list as a starting taxonomy, not gospel.

## PII
None.

## Reproducing
```bash
python -m skill_clusters.data
python -m skill_clusters.models
```
Deterministic seed = 42.
