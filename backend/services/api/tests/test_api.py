from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    assert res.json()["active_schemes"] >= 20


def test_tristate_missing_income_returns_more_details_needed():
    payload = {
        "profile": {"age": 21, "gender": "male", "occupation": "student"},
        "background": {"domicile_state": "Maharashtra", "caste_category": "General"},
        "education": {"is_enrolled": True},
        "family": {"annual_income": None},
        "interests": {"domains": ["education"], "government_level": "state"},
    }
    res = client.post("/api/v1/recommendations/run", json=payload)
    assert res.status_code == 200
    data = res.json()
    ids = [s["scheme_id"] for s in data["more_details_needed"]]
    assert "MH-EDU-001" in ids


def test_eligible_student_triggers_qubo_shortlist():
    payload = {
        "profile": {"age": 21, "gender": "male", "occupation": "student"},
        "background": {"domicile_state": "Maharashtra", "caste_category": "General"},
        "education": {"is_enrolled": True},
        "family": {"annual_income": 200000, "income_confirmed": True},
        "interests": {
            "domains": ["education"],
            "government_level": "both",
            "free_text_need": "Need scholarship for college tuition fees and hostel allowance",
            "available_documents": ["income_certificate", "domicile_certificate"],
        },
    }
    res = client.post("/api/v1/recommendations/run", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert len(data["likely_matches"]) >= 2
    assert 1 <= len(data["shortlist"]) <= 2
    # Mutual restriction check: MH-EDU-001 and CEN-EDU-001 should not both be shortlisted
    shortlist_ids = {s["scheme_id"] for s in data["shortlist"]}
    assert not ({"MH-EDU-001", "CEN-EDU-001"}.issubset(shortlist_ids))


def test_grounded_rag_chat():
    res = client.post("/api/v1/chat", json={"query": "hostel allowance Maharashtra", "language": "en"})
    assert res.status_code == 200
    data = res.json()
    assert data["grounded"] is True
    assert len(data["citations"]) >= 1
