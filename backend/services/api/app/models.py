import uuid
from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from app.database import Base


def utcnow():
    return datetime.now(timezone.utc)


def new_id():
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True, default=new_id)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(String, default="citizen", nullable=False)  # citizen | admin
    consent_given = Column(Boolean, default=True, nullable=False)
    consent_timestamp = Column(DateTime, default=utcnow)
    created_at = Column(DateTime, default=utcnow)


class CitizenProfileRecord(Base):
    __tablename__ = "citizen_profiles"
    id = Column(String, primary_key=True, default=new_id)
    user_id = Column(String, ForeignKey("users.id"), index=True, nullable=False)
    version = Column(Integer, default=1, nullable=False)
    profile_json = Column(JSON, nullable=False)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class SchemeRecord(Base):
    __tablename__ = "schemes"
    id = Column(String, primary_key=True, default=new_id)
    scheme_id = Column(String, unique=True, index=True, nullable=False)
    version_no = Column(Integer, default=1, nullable=False)
    name = Column(String, nullable=False)
    government_level = Column(String, index=True, nullable=False)  # central | state
    state = Column(String, index=True, nullable=False)
    category = Column(String, index=True, nullable=False)
    status = Column(String, default="active", index=True, nullable=False)
    official_source_url = Column(String, nullable=False)
    data_json = Column(JSON, nullable=False)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class DocumentRecord(Base):
    __tablename__ = "documents"
    id = Column(String, primary_key=True, default=new_id)
    user_id = Column(String, ForeignKey("users.id"), index=True, nullable=True)
    filename = Column(String, nullable=False)
    content_type = Column(String, nullable=False)
    status = Column(String, default="processed", nullable=False)
    readability_score = Column(Float, default=0.0)
    extracted_fields_json = Column(JSON, nullable=False)
    confirmed = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class RecommendationRun(Base):
    __tablename__ = "recommendation_runs"
    id = Column(String, primary_key=True, default=new_id)
    user_id = Column(String, ForeignKey("users.id"), index=True, nullable=True)
    profile_version = Column(Integer, default=1)
    quantum_used = Column(Boolean, default=False)
    ranking_method = Column(String, nullable=False)
    results_json = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    id = Column(String, primary_key=True, default=new_id)
    user_id = Column(String, ForeignKey("users.id"), index=True, nullable=True)
    language = Column(String, default="en")
    created_at = Column(DateTime, default=utcnow)


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id = Column(String, primary_key=True, default=new_id)
    session_id = Column(String, ForeignKey("chat_sessions.id"), index=True, nullable=False)
    role = Column(String, nullable=False)  # user | assistant
    content = Column(Text, nullable=False)
    citations_json = Column(JSON, default=list)
    created_at = Column(DateTime, default=utcnow)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id = Column(String, primary_key=True, default=new_id)
    actor_id = Column(String, nullable=True)
    action = Column(String, nullable=False)
    resource = Column(String, nullable=False)
    created_at = Column(DateTime, default=utcnow)
