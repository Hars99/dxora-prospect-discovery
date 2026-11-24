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
    target_type: Literal["individual", "business", "mixed"] = "individual"
    search_terms: list[str] = Field(min_length=1, max_length=4)
    strict_location: bool = False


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
    provider: Literal["serper", "brave", "youtube", "fixture"]
    search_query: str = ""


class ProfileEvidence(StrictModel):
    platform: Platform
    url: str
    source_url: str
    level: Literal["E1", "E2", "E3"]
    account_type: Literal["individual", "business"]
    note: str = ""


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
