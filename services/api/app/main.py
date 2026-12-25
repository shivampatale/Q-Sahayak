from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.auth import create_access_token, get_current_user, get_optional_user, hash_password, require_admin, verify_password
from app.config import settings
from app.database import Base, SessionLocal, engine, get_db
from app.models import AuditEvent, ChatMessage, ChatSession, CitizenProfileRecord, DocumentRecord, RecommendationRun, SchemeRecord, User
from app.schemas import (
    ChatRequest,
    CitizenProfile,
    CompareRequest,
    DocumentConfirmRequest,
    EligibilityStatus,
    LoginRequest,
    RecommendationResponse,
    RegisterRequest,
    SchemeCreateRequest,
    TokenResponse,
)
from app.seed import seed_schemes_if_empty
from app.services.document_ai import extract_document_fields
from app.services.eligibility import evaluate_scheme
from app.services.rag_chat import answer_query
from app.services.ranking import rank_and_shortlist


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_schemes_if_empty(db)
    finally:
        db.close()
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_active_schemes(db: Session) -> list[dict]:
    rows = db.query(SchemeRecord).filter(SchemeRecord.status == "active").all()
    return [r.data_json for r in rows]


@app.get("/api/v1/health")
def health_check(db: Session = Depends(get_db)):
    count = db.query(SchemeRecord).filter(SchemeRecord.status == "active").count()
    return {"status": "ok", "active_schemes": count, "quantum_enabled": settings.use_quantum}


# --- Authentication ---
@app.post("/api/v1/auth/register", response_model=TokenResponse)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(status_code=400, detail="Email already registered")
    user = User(email=req.email, password_hash=hash_password(req.password), consent_given=req.consent_given)
    db.add(user)
    db.commit()
    db.refresh(user)
    return TokenResponse(access_token=create_access_token(user.id, user.role), role=user.role)


@app.post("/api/v1/auth/login", response_model=TokenResponse)
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return TokenResponse(access_token=create_access_token(user.id, user.role), role=user.role)


# --- Citizen Profile ---
@app.put("/api/v1/profile")
def upsert_profile(profile: CitizenProfile, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    latest = (
        db.query(CitizenProfileRecord)
        .filter(CitizenProfileRecord.user_id == user.id)
        .order_by(CitizenProfileRecord.version.desc())
        .first()
    )
    next_version = (latest.version + 1) if latest else 1
    rec = CitizenProfileRecord(user_id=user.id, version=next_version, profile_json=profile.model_dump())
    db.add(rec)
    db.commit()
    return {"profile_version": next_version, "profile": profile}


@app.get("/api/v1/profile")
def get_profile(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    latest = (
        db.query(CitizenProfileRecord)
        .filter(CitizenProfileRecord.user_id == user.id)
        .order_by(CitizenProfileRecord.version.desc())
        .first()
    )
    if not latest:
        raise HTTPException(status_code=404, detail="Profile not found")
    return {"profile_version": latest.version, "profile": latest.profile_json}


@app.get("/api/v1/profile/completeness")
def profile_completeness(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    latest = (
        db.query(CitizenProfileRecord)
        .filter(CitizenProfileRecord.user_id == user.id)
        .order_by(CitizenProfileRecord.version.desc())
        .first()
    )
    if not latest:
        return {"completeness_pct": 0, "missing": ["profile"]}
    p = latest.profile_json
    checks = {
        "age": p.get("profile", {}).get("age"),
        "gender": p.get("profile", {}).get("gender"),
        "occupation": p.get("profile", {}).get("occupation"),
        "domicile_state": p.get("background", {}).get("domicile_state"),
        "caste_category": p.get("background", {}).get("caste_category"),
        "annual_income": p.get("family", {}).get("annual_income"),
    }
    filled = sum(1 for v in checks.values() if v is not None)
    missing = [k for k, v in checks.items() if v is None]
    return {"completeness_pct": round((filled / len(checks)) * 100), "missing": missing}


# --- Document Intelligence ---
@app.post("/api/v1/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    allowed = {"image/jpeg", "image/png", "application/pdf"}
    if file.content_type not in allowed:
        raise HTTPException(status_code=400, detail="Only JPEG, PNG, and PDF files are supported")

    content = await file.read()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 5MB limit")

    extracted = extract_document_fields(content, file.content_type)
    doc = DocumentRecord(
        user_id=user.id if user else None,
        filename=file.filename or "upload",
        content_type=file.content_type,
        readability_score=extracted["quality"]["blur_score"],
        extracted_fields_json=extracted,
        confirmed=False,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return {"document_id": doc.id, "filename": doc.filename, "extraction": extracted}


@app.post("/api/v1/documents/{document_id}/confirm")
def confirm_document(
    document_id: str,
    req: DocumentConfirmRequest,
    db: Session = Depends(get_db),
):
    doc = db.query(DocumentRecord).filter(DocumentRecord.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    doc.confirmed = True
    updated = dict(doc.extracted_fields_json)
    updated["user_confirmed_values"] = req.model_dump()
    doc.extracted_fields_json = updated
    db.commit()
    return {"document_id": doc.id, "confirmed": True, "confirmed_values": req.model_dump()}


@app.delete("/api/v1/documents/{document_id}")
def delete_document(document_id: str, db: Session = Depends(get_db)):
    doc = db.query(DocumentRecord).filter(DocumentRecord.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    db.delete(doc)
    db.commit()
    return {"deleted": True, "document_id": document_id}


# --- Schemes & Comparison ---
@app.get("/api/v1/schemes")
def list_schemes(
    level: str | None = None,
    category: str | None = None,
    db: Session = Depends(get_db),
):
    schemes = _load_active_schemes(db)
    if level and level != "both":
        schemes = [s for s in schemes if s["government_level"] == level]
    if category:
        schemes = [s for s in schemes if s["category"] == category]
    return {"count": len(schemes), "schemes": schemes}


@app.get("/api/v1/schemes/{scheme_id}")
def get_scheme(scheme_id: str, db: Session = Depends(get_db)):
    row = db.query(SchemeRecord).filter(SchemeRecord.scheme_id == scheme_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Scheme not found")
    return row.data_json


@app.post("/api/v1/schemes/compare")
def compare_schemes(req: CompareRequest, db: Session = Depends(get_db)):
    rows = db.query(SchemeRecord).filter(SchemeRecord.scheme_id.in_(req.scheme_ids)).all()
    found_map = {r.scheme_id: r.data_json for r in rows}
    compared = []
    for sid in req.scheme_ids:
        if sid not in found_map:
            raise HTTPException(status_code=404, detail=f"Scheme {sid} not found")
        s = found_map[sid]
        compared.append({
            "scheme_id": s["scheme_id"],
            "name": s["name"],
            "government_level": s["government_level"],
            "category": s["category"],
            "benefits": s["benefits"],
            "required_documents": s.get("required_documents", []),
            "restricted_with": s.get("restricted_with", []),
            "official_source_url": s["official_source_url"],
        })
    return {"comparison": compared}


# --- Deterministic Eligibility + Quantum/Classical Ranking ---
@app.post("/api/v1/recommendations/run", response_model=RecommendationResponse)
def run_recommendations(
    citizen: CitizenProfile,
    use_quantum: bool = True,
    user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    schemes = _load_active_schemes(db)
    scheme_map = {s["scheme_id"]: s for s in schemes}
    likely, more_details, unmet = [], [], []

    for scheme in schemes:
        lvl = citizen.interests.government_level
        if lvl != "both" and scheme["government_level"] != lvl:
            continue
        if citizen.interests.domains and scheme["category"] not in citizen.interests.domains:
            continue

        result = evaluate_scheme(citizen, scheme)
        if result.eligibility_status == EligibilityStatus.LIKELY_MATCH:
            likely.append(result)
        elif result.eligibility_status == EligibilityStatus.MORE_DETAILS_NEEDED:
            more_details.append(result)
        else:
            unmet.append(result)

    shortlist, ordered_likely, used_quantum, method, _ = rank_and_shortlist(
        citizen, likely, scheme_map, enable_quantum=use_quantum
    )

    run_record = RecommendationRun(
        user_id=user.id if user else None,
        quantum_used=used_quantum,
        ranking_method=method,
        results_json={"shortlist": [s.scheme_id for s in shortlist], "likely_count": len(ordered_likely)},
    )
    db.add(run_record)
    db.commit()
    db.refresh(run_record)

    return RecommendationResponse(
        run_id=run_record.id,
        shortlist=shortlist,
        likely_matches=ordered_likely,
        more_details_needed=more_details,
        criteria_unmet=unmet,
        quantum_engine_used=used_quantum,
        ranking_method=method,
    )


@app.post("/api/v1/recommendations/quantum-lab")
def quantum_lab_comparison(citizen: CitizenProfile, db: Session = Depends(get_db)):
    """Compares PennyLane QAOA vs Classical Greedy vs Exact QUBO search."""
    schemes = _load_active_schemes(db)
    scheme_map = {s["scheme_id"]: s for s in schemes}
    likely = [
        evaluate_scheme(citizen, s)
        for s in schemes
        if (citizen.interests.government_level == "both" or s["government_level"] == citizen.interests.government_level)
        and (not citizen.interests.domains or s["category"] in citizen.interests.domains)
    ]
    likely = [r for r in likely if r.eligibility_status == EligibilityStatus.LIKELY_MATCH]

    shortlist, ordered, used_q, method, lab_info = rank_and_shortlist(citizen, likely, scheme_map, enable_quantum=True)
    greedy_top2 = [s.scheme_id for s in ordered[:2]]

    return {
        "candidates_evaluated": len(likely),
        "quantum_engine_used": used_q,
        "method": method,
        "qaoa_shortlist": [s.scheme_id for s in shortlist],
        "greedy_top2": greedy_top2,
        "lab_metrics": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in lab_info.items()},
    }


# --- Grounded Local RAG Chat ---
@app.post("/api/v1/chat")
def quick_chat(req: ChatRequest, db: Session = Depends(get_db)):
    schemes = _load_active_schemes(db)
    return answer_query(req.query, schemes, req.language)


@app.post("/api/v1/chat/sessions")
def create_chat_session(
    language: str = "en",
    user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    sess = ChatSession(user_id=user.id if user else None, language=language)
    db.add(sess)
    db.commit()
    db.refresh(sess)
    return {"session_id": sess.id, "language": sess.language}


@app.post("/api/v1/chat/sessions/{session_id}/messages")
def send_chat_message(session_id: str, req: ChatRequest, db: Session = Depends(get_db)):
    sess = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Chat session not found")

    db.add(ChatMessage(session_id=session_id, role="user", content=req.query))
    schemes = _load_active_schemes(db)
    reply = answer_query(req.query, schemes, req.language)
    db.add(ChatMessage(session_id=session_id, role="assistant", content=reply["answer"], citations_json=reply["citations"]))
    db.commit()
    return reply


# --- Admin Scheme Governance ---
@app.post("/api/v1/admin/schemes")
def create_scheme(req: SchemeCreateRequest, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    if db.query(SchemeRecord).filter(SchemeRecord.scheme_id == req.scheme_id).first():
        raise HTTPException(status_code=400, detail="Scheme ID already exists")
    data = req.model_dump()
    data["status"] = "active"
    data["version_no"] = 1
    rec = SchemeRecord(
        scheme_id=req.scheme_id,
        name=req.name,
        government_level=req.government_level,
        state=req.state,
        category=req.category,
        official_source_url=req.official_source_url,
        data_json=data,
    )
    db.add(rec)
    db.add(AuditEvent(actor_id=admin.id, action="create_scheme", resource=req.scheme_id))
    db.commit()
    return {"created": True, "scheme_id": req.scheme_id}
