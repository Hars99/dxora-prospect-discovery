"""Dxora public JSON contract and minimal source-backed internal models."""
from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DiscoveryRequest(StrictModel):
    query: str = Field(min_length=6, max_length=240)

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 6 or not any(ch.isalpha() for ch in value):
            raise ValueError("Provide a meaningful natural-language query")
        return value


class Location(StrictModel):
    city: str | None = None
    state: str | None = None
    country: str | None = None


class QueryIntent(StrictModel):
    audience: str = Field(min_length=2, max_length=100)
    interest: str | None = Field(default=None, max_length=100)
    location: Location = Field(default_factory=Location)
    target_type: Literal["individual", "business", "mixed", "either"] = "individual"
    search_terms: list[str] = Field(min_length=1, max_length=4)
    strict_location: bool = False
    # Internal contract: later qualification treats these as mandatory, while
    # preferences steer ranking and search choice only.
    required_relationships: list[str] = Field(default_factory=list, max_length=6)
    mandatory_terms: list[str] = Field(default_factory=list, max_length=8)
    optional_preferences: list[str] = Field(default_factory=list, max_length=6)
    preferred_platforms: list[str] = Field(default_factory=list, max_length=4)
    exclusions: list[str] = Field(default_factory=list, max_length=8)
    search_expansions: list[str] = Field(default_factory=list, max_length=6)
    # Internal only. A validated proposal may improve the deterministic prompt;
    # it is never exposed through the public request or response models.
    research_question: str | None = Field(default=None, max_length=900)


class Platform(str, Enum):
    google = "Google"
    linkedin = "LinkedIn"
    x = "X"
    youtube = "YouTube"
    instagram = "Instagram"
    whatsapp = "WhatsApp"
    facebook = "Facebook"
    email = "Email"
    threads = "Threads"
    phone = "Phone"  # Phone is demanded by brief but omitted from its platform enumeration.


class SocialLink(StrictModel):
    platform: Platform
    link: str = Field(min_length=5, max_length=2048)


class Prospect(StrictModel):
    name: str = Field(min_length=3, max_length=180)
    location: str | None = None
    social_link: list[SocialLink] = Field(default_factory=list)


class DiscoveryResponse(StrictModel):
    success: Literal[True] = True
    query: str
    total_prospects: int = Field(ge=0)
    prospects: list[Prospect] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_count(self):
        if self.total_prospects != len(self.prospects):
            raise ValueError("total_prospects must match prospects length")
        return self


class ErrorResponse(StrictModel):
    success: Literal[False] = False
    error: str


class SourceHit(StrictModel):
    url: str
    title: str
    snippet: str = ""
    provider: Literal["serper", "brave", "youtube", "serpapi", "fixture"]
    search_query: str = ""


class ProfileEvidence(StrictModel):
    platform: Platform
    url: str
    source_url: str
    level: Literal["E1", "E2", "E3"]
    account_type: Literal["individual", "business"]
    note: str = ""


class SourceDocument(StrictModel):
    url: str
    provider: str
    title: str
    text: str = ""
    source_type: Literal["social_profile", "social_post", "biography", "company_website", "article", "directory", "organization", "unknown"]


class Entity(StrictModel):
    identity: str
    kind: Literal["person", "business", "organization", "unknown"]
    name: str


class Assertion(StrictModel):
    subject: str
    relationship: Literal["founded", "owns", "launched", "works_as", "interested_in", "person_based_in", "business_based_in", "business_operates_in"]
    object: str
    evidence_span: str
    source_url: str
    confidence: Literal["self_declared", "independent"]


class AccountEvidence(StrictModel):
    url: str
    platform: Platform
    owner: str
    source_url: str
    attribution: Literal["indexed_profile", "first_party_link", "authoritative_biography"]


class Candidate(StrictModel):
    name: str
    kind: Literal["individual", "business"]
    anchor_url: str
    location: str | None = None
    location_bucket: Literal["A", "B", "C", "X"] = "C"
    audience_evidence: str
    profiles: list[ProfileEvidence] = Field(default_factory=list)
    source_name: str = ""
    score: float = 0.0
    state: Literal["POTENTIAL", "QUALIFIED", "REJECTED"] = "QUALIFIED"
    company: str | None = None  # Internal evidence signal; never returned in public JSON.
    role_source_url: str | None = None
    role_evidence_type: Literal["self_declared", "independent", "unverified"] = "unverified"
    location_source_url: str | None = None
    identity: str | None = None
    assertions: list[Assertion] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    accounts: list[AccountEvidence] = Field(default_factory=list)
    source_type: str | None = None
