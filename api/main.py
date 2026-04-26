"""FastAPI for Cross-Sector Learning Clusters.

Endpoints:
    GET  /health
    GET  /clusters             - list of clusters with top skills + dominant sectors
    POST /role_to_cluster      - assign a role's skill list to its closest cluster
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Cross-Sector Learning Clusters", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ClusterSummary(BaseModel):
    cluster_id: int
    size: int
    top_skills: list[str]
    sector_mix: dict[str, float]
    dominant_sectors: list[str]


class RoleSkills(BaseModel):
    role_title: str = Field(..., min_length=1)
    skills: list[str] = Field(..., min_length=1)


class RoleAssignment(BaseModel):
    role_title: str
    cluster_id: int | None
    confidence: float
    matched_skills: list[str]
    vote_distribution: dict[int, int]
    note: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/clusters", response_model=list[ClusterSummary])
def clusters(top_k_skills: int = 8) -> list[ClusterSummary]:
    try:
        from skill_clusters.serve import list_clusters
        return [ClusterSummary(**c) for c in list_clusters(top_k_skills=top_k_skills)]
    except FileNotFoundError:
        # Pre-training stub so the wiring is testable end-to-end.
        return [
            ClusterSummary(
                cluster_id=0, size=14,
                top_skills=["Python", "SQL", "Pandas", "Airflow", "dbt", "Snowflake", "BigQuery", "Spark"],
                sector_mix={"ICT": 0.55, "Finance": 0.22, "Public-Sector": 0.12, "Healthcare": 0.11},
                dominant_sectors=["ICT", "Finance", "Public-Sector"],
            ),
            ClusterSummary(
                cluster_id=1, size=11,
                top_skills=["AWS", "Kubernetes", "Terraform", "Docker", "CI-CD", "Observability", "SRE", "IAM"],
                sector_mix={"ICT": 0.71, "Finance": 0.14, "Public-Sector": 0.10, "Manufacturing": 0.05},
                dominant_sectors=["ICT", "Finance", "Public-Sector"],
            ),
        ]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/role_to_cluster", response_model=RoleAssignment)
def role_to_cluster(payload: RoleSkills) -> RoleAssignment:
    try:
        from skill_clusters.serve import role_to_cluster as _serve_role_to_cluster
        result = _serve_role_to_cluster(payload.skills)
    except FileNotFoundError:
        result = dict(
            cluster_id=0,
            confidence=0.6,
            matched_skills=payload.skills[:3],
            vote_distribution={0: 3, 1: 1},
            note="Stub response — no trained partition on disk yet.",
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return RoleAssignment(role_title=payload.role_title, **result)
