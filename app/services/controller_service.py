"""Small deterministic selector for the bounded discovery loop."""
from dataclasses import dataclass
from typing import Literal

from app.schemas import Candidate, QueryIntent

Action = Literal["DISCOVER_MORE", "VERIFY_RELATIONSHIP", "RESOLVE_PERSON", "ENRICH_ACCOUNTS", "STOP"]
EvidenceStrength = Literal["STRONG", "POTENTIAL", "WEAK"]


@dataclass(frozen=True)
class NextStep:
    action: Action
    candidate_identity: str | None = None
    reason: str = ""


def evidence_strength(candidate: Candidate) -> EvidenceStrength:
    """Small, observable triage rule used only to spend the bounded search budget."""
    relationships = {claim.relationship for claim in candidate.assertions}
    direct_role = bool(relationships & {"founded", "owns", "interested_in", "works_as"})
    independent_role = any(claim.relationship in {"founded", "owns", "interested_in", "works_as"}
                           and claim.confidence == "independent" for claim in candidate.assertions)
    if candidate.state == "QUALIFIED" and direct_role:
        return "STRONG"
    if direct_role and (independent_role or candidate.company or candidate.profiles):
        return "STRONG"
    if direct_role or candidate.profiles:
        return "POTENTIAL"
    return "WEAK"


def has_named_owner_business(candidate: Candidate, intent: QueryIntent) -> bool:
    """An industry label such as 'restaurant owner' is not a named business."""
    query = " ".join((intent.audience, *intent.search_terms)).casefold()
    if "owner" not in query and "proprietor" not in query:
        return True
    generic = {"owner", "owners", "proprietor", "proprietors", "restaurant", "restaurants",
               "agency", "agencies", "business", "businesses", "digital", "marketing"}
    for assertion in candidate.assertions:
        if assertion.relationship not in {"owns", "founded"}:
            continue
        words = set(assertion.object.casefold().replace("-", " ").split())
        if words and words - generic:
            return True
    return False


def investigation_priority(candidate: Candidate, intent: QueryIntent) -> float:
    """Observable evidence only; score is internal and never a probability."""
    relationships = {claim.relationship for claim in candidate.assertions}
    score = 0.0
    score += 4 if relationships & {"founded", "owns", "interested_in", "works_as"} else 0
    score += 2 * len({claim.source_url for claim in candidate.assertions})
    score += 3 if candidate.source_type in {"biography", "company_website"} else 1 if candidate.source_type in {"article", "social_post"} else 0
    score += 3 if candidate.profiles else 0
    score += 2 if candidate.company else 0
    score += 2 if candidate.location_bucket in {"A", "B"} else 0
    score += 1 if candidate.role_evidence_type == "independent" else 0
    if not has_named_owner_business(candidate, intent):
        score -= 8
    elif any(claim.relationship == "business_operates_in" for claim in candidate.assertions):
        score += 4
    if candidate.state == "POTENTIAL":
        score += 1  # Uncertainty has value only when identity signals already exist.
    if any(exclusion.casefold() in candidate.name.casefold() for exclusion in intent.exclusions):
        return -100.0
    return score


def choose_next_action(candidates: list[Candidate], remaining_calls: int) -> NextStep:
    if remaining_calls <= 0:
        return NextStep("STOP", reason="search_budget_exhausted")
    ranked = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    provisional = next((candidate for candidate in ranked if candidate.state == "POTENTIAL"), None)
    qualified_without_account = next((candidate for candidate in ranked
                                      if candidate.state == "QUALIFIED" and not candidate.profiles), None)
    qualified = next((candidate for candidate in ranked if candidate.state == "QUALIFIED"), None)
    if provisional and remaining_calls >= 2:
        return NextStep("VERIFY_RELATIONSHIP", provisional.identity, "source-backed candidate has unresolved requirements")
    if qualified_without_account:
        return NextStep("RESOLVE_PERSON", qualified_without_account.identity, "qualified candidate lacks attributable account")
    if qualified and remaining_calls:
        return NextStep("ENRICH_ACCOUNTS", qualified.identity, "qualified identity has incomplete account coverage")
    return NextStep("DISCOVER_MORE", reason="no named qualified candidate")
