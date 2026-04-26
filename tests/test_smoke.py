from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_clusters_endpoint():
    r = client.get("/clusters")
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body, list)
    assert len(body) >= 1
    first = body[0]
    assert "cluster_id" in first
    assert "top_skills" in first
    assert "sector_mix" in first


def test_role_to_cluster():
    r = client.post(
        "/role_to_cluster",
        json={"role_title": "Data Engineer", "skills": ["Python", "SQL", "Airflow"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["role_title"] == "Data Engineer"
    assert "cluster_id" in body
    assert 0.0 <= body["confidence"] <= 1.0


def test_panel_shape_deterministic():
    from skill_clusters.data import build_panel

    a = build_panel(seed=42, n_occupations=200)
    b = build_panel(seed=42, n_occupations=200)
    assert (a == b).all().all()
    assert {"occupation_id", "occupation_title", "sector", "skill", "weight"} <= set(a.columns)
    assert a["sector"].nunique() == 6
