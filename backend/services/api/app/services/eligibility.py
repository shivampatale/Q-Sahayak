from typing import Any
from app.schemas import CitizenProfile, EligibilityStatus, RuleResult, SchemeEvaluation, TriState


def _get_nested_value(data: dict, dotted_path: str) -> Any:
    current = data
    for key in dotted_path.split("."):
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None
    return current


def _compare(actual: Any, operator: str, expected: Any) -> TriState:
    if operator == "exists":
        return TriState.TRUE if actual is not None else TriState.FALSE
    if actual is None:
        return TriState.UNKNOWN

    if operator == "equals":
        if isinstance(actual, str) and isinstance(expected, str):
            return TriState.TRUE if actual.strip().lower() == expected.strip().lower() else TriState.FALSE
        return TriState.TRUE if actual == expected else TriState.FALSE
    if operator == "not_equals":
        if isinstance(actual, str) and isinstance(expected, str):
            return TriState.TRUE if actual.strip().lower() != expected.strip().lower() else TriState.FALSE
        return TriState.TRUE if actual != expected else TriState.FALSE
    if operator == "in":
        if isinstance(actual, str):
            expected_lower = [str(v).strip().lower() for v in expected]
            return TriState.TRUE if actual.strip().lower() in expected_lower else TriState.FALSE
        return TriState.TRUE if actual in expected else TriState.FALSE
    if operator == "not_in":
        if isinstance(actual, str):
            expected_lower = [str(v).strip().lower() for v in expected]
            return TriState.TRUE if actual.strip().lower() not in expected_lower else TriState.FALSE
        return TriState.TRUE if actual not in expected else TriState.FALSE
    if operator == "gt":
        return TriState.TRUE if actual > expected else TriState.FALSE
    if operator == "gte":
        return TriState.TRUE if actual >= expected else TriState.FALSE
    if operator == "lt":
        return TriState.TRUE if actual < expected else TriState.FALSE
    if operator == "lte":
        return TriState.TRUE if actual <= expected else TriState.FALSE
    if operator == "between":
        low, high = expected
        return TriState.TRUE if low <= actual <= high else TriState.FALSE
    if operator == "contains":
        return TriState.TRUE if str(expected).lower() in str(actual).lower() else TriState.FALSE
    raise ValueError(f"Unsupported operator: {operator}")


def _evaluate_group(group: dict, profile_dict: dict, passed: list, failed: list, unknown: list, missing: list) -> TriState:
    mode = group.get("mode", "all")
    results: list[TriState] = []

    for node in group.get("rules", []):
        if "rules" in node:
            res = _evaluate_group(node, profile_dict, passed, failed, unknown, missing)
            results.append(res)
        else:
            actual = _get_nested_value(profile_dict, node["field"])
            res = _compare(actual, node["operator"], node.get("value"))
            trace = RuleResult(
                rule_id=node["rule_id"],
                field=node["field"],
                operator=node["operator"],
                expected=node.get("value"),
                actual=actual,
                result=res,
            )
            if res == TriState.TRUE:
                passed.append(trace)
            elif res == TriState.FALSE:
                failed.append(trace)
            else:
                unknown.append(trace)
                if node["field"] not in missing:
                    missing.append(node["field"])
            results.append(res)

    if mode == "all":
        if TriState.FALSE in results:
            return TriState.FALSE
        if TriState.UNKNOWN in results:
            return TriState.UNKNOWN
        return TriState.TRUE
    if mode == "any":
        if TriState.TRUE in results:
            return TriState.TRUE
        if TriState.UNKNOWN in results:
            return TriState.UNKNOWN
        return TriState.FALSE
    raise ValueError(f"Unsupported rule group mode: {mode}")


def evaluate_scheme(citizen: CitizenProfile, scheme: dict) -> SchemeEvaluation:
    profile_dict = citizen.model_dump()
    # Add derived attributes (Blueprint Section 6.6)
    hh_size = citizen.family.household_size
    ann_inc = citizen.family.annual_income
    profile_dict["derived"] = {
        "income_per_capita": (ann_inc / hh_size) if (ann_inc is not None and hh_size and hh_size > 0) else None
    }

    passed, failed, unknown, missing = [], [], [], []
    overall = _evaluate_group(scheme["eligibility_rule"], profile_dict, passed, failed, unknown, missing)

    if overall == TriState.TRUE:
        status = EligibilityStatus.LIKELY_MATCH
    elif overall == TriState.UNKNOWN:
        status = EligibilityStatus.MORE_DETAILS_NEEDED
    else:
        status = EligibilityStatus.CRITERIA_UNMET

    user_docs = set(citizen.interests.available_documents)
    req_docs = scheme.get("required_documents", [])
    missing_docs = [d for d in req_docs if d not in user_docs]

    reasons = [f"Passed {len(passed)} rule checks"]
    if status == EligibilityStatus.MORE_DETAILS_NEEDED:
        reasons.append(f"Missing required info: {', '.join(missing)}")
    if not missing_docs:
        reasons.append("All required documents are ready")
    else:
        reasons.append(f"{len(req_docs) - len(missing_docs)}/{len(req_docs)} required documents ready")

    return SchemeEvaluation(
        scheme_id=scheme["scheme_id"],
        version_no=scheme.get("version_no", 1),
        name=scheme["name"],
        government_level=scheme["government_level"],
        category=scheme["category"],
        benefits=scheme.get("benefits", ""),
        eligibility_status=status,
        passed_rules=passed,
        failed_rules=failed,
        unknown_rules=unknown,
        missing_fields=missing,
        reasons=reasons,
        missing_documents=missing_docs,
        official_source_url=scheme["official_source_url"],
    )
