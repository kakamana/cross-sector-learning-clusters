# Data Sources — H6 Cross-Sector Learning Clusters

## Primary (synthetic)
| # | Source | Notes |
|---|---|---|
| 1 | `src/skill_clusters/data.py::build_skill_occupation_matrix` | Deterministic, seed=42 |

## Real-world drop-ins
| Source | URL | Use |
|---|---|---|
| O*NET 28.1 Skills | https://www.onetcenter.org/database.html | Real US-SOC role-skill matrix |
| ESCO Skill-Occupation | https://esco.ec.europa.eu/en/use-esco/download | EU taxonomy alternative |
| World Economic Forum *Future of Jobs 2023* | https://www.weforum.org/publications/the-future-of-jobs-report-2023/ | Cross-sector skill trend signals |
| LinkedIn Economic Graph (skills) | https://economicgraph.linkedin.com/ | Real cross-sector skill flows |

## How to swap in a real source
The processed schema is `(occupation_id, occupation_title, sector, skill, weight)`.
Anything you can reduce to this long-format CSV plugs in with no code change to `models.py`.

## Attribution
- O*NET data is public domain (US DoL).
- ESCO is open under CC BY 4.0.
