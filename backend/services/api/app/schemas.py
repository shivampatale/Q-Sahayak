from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, EmailStr, Field


class TriState(str, Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


class EligibilityStatus(str, Enum):
    LIKELY_MATCH = "likely_match"
    MORE_DETAILS_NEEDED = "more_details_needed"
    CRITERIA_UNMET = "criteria_unmet"


# --- Auth ---
class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=6)
    consent_given: bool = True


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str


# --- 6-Filter Citizen Profile ---
class BasicProfile(BaseModel):
    name: str | None = None
    age: int | None = None
    gender: str | None = None
    occupation: str | None = None


class BackgroundInfo(BaseModel):
    caste_category: str | None = None
    domicile_state: str | None = None
    area_type: Literal["rural", "urban"] | None = None


class EducationInfo(BaseModel):
    qualification: str | None = None
    is_enrolled: bool | None = None
    course: str | None = None


class FamilyInfo(BaseModel):
    household_size: int | None = None
    annual_income: float | None = None
    income_confirmed: bool = False


class InterestInfo(BaseModel):
    domains: list[str] = Field(default_factory=list)
    government_level: Literal["central", "state", "both"] = "both"
    free_text_need: str = ""
    available_documents: list[str] = Field(default_factory=list)
    bookmarked_schemes: list[str] = Field(default_factory=list)


class CitizenProfile(BaseModel):
    profile: BasicProfile = Field(default_factory=BasicProfile)
    background: BackgroundInfo = Field(default_factory=BackgroundInfo)
    education: EducationInfo = Field(default_factory=EducationInfo)
    family: FamilyInfo = Field(default_factory=FamilyInfo)
    interests: InterestInfo = Field(default_factory=InterestInfo)
    final_checks: dict[str, Any] = Field(default_factory=dict)
    preferred_language: Literal["en", "hi", "mr"] = "en"


# --- Rule & Recommendation ---
class RuleResult(BaseModel):
    rule_id: str
    field: str
    operator: str
    expected: Any
    actual: Any
    result: TriState


class SchemeEvaluation(BaseModel):
    scheme_id: str
    version_no: int = 1
    name: str
    government_level: str
    category: str
    benefits: str
    eligibility_status: EligibilityStatus
    passed_rules: list[RuleResult]
    failed_rules: list[RuleResult]
    unknown_rules: list[RuleResult]
    missing_fields: list[str]
    classical_score: float = 0.0
    quantum_shortlisted: bool = False
    reasons: list[str] = Field(default_factory=list)
    missing_documents: list[str] = Field(default_factory=list)
    official_source_url: str


class RecommendationResponse(BaseModel):
    run_id: str
    shortlist: list[SchemeEvaluation]
    likely_matches: list[SchemeEvaluation]
    more_details_needed: list[SchemeEvaluation]
    criteria_unmet: list[SchemeEvaluation]
    quantum_engine_used: bool
    ranking_method: str
    disclaimer: str = "Verify on the official portal. The issuing department makes the final eligibility decision."


class CompareRequest(BaseModel):
    scheme_ids: list[str] = Field(..., min_length=1, max_length=4)


class DocumentConfirmRequest(BaseModel):
    annual_income: float | None = None
    confirmed_fields: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    query: str
    language: Literal["en", "hi", "mr"] = "en"


class SchemeCreateRequest(BaseModel):
    scheme_id: str
    name: str
    government_level: Literal["central", "state"]
    state: str = "ALL"
    category: str
    benefits: str
    keywords: list[str] = Field(default_factory=list)
    restricted_with: list[str] = Field(default_factory=list)
    required_documents: list[str] = Field(default_factory=list)
    official_source_url: str
    eligibility_rule: dict[str, Any]
    sections: dict[str, str]
