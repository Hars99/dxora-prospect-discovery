"""Per-request API usage and bounded call budgets; never logs personal contacts."""
from dataclasses import dataclass, field

@dataclass
class Usage:
    max_search_calls: int
    search_calls: int = 0
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    website_fetches: int = 0
    errors: list[str] = field(default_factory=list)
    platform_attempts: set[str] = field(default_factory=set)
    provider_call_counts: dict[str, int] = field(default_factory=dict)

    def reserve_search(self, provider: str = "unknown") -> bool:
        if self.search_calls >= self.max_search_calls:
            return False
        self.search_calls += 1
        self.provider_call_counts[provider] = self.provider_call_counts.get(provider, 0) + 1
        return True

    def as_log(self) -> dict:
        return {
            "search_calls": self.search_calls, "llm_calls": self.llm_calls,
            "llm_input_tokens": self.llm_input_tokens, "llm_output_tokens": self.llm_output_tokens,
            "website_fetches": self.website_fetches,
            "platform_attempts": sorted(self.platform_attempts), "provider_errors": self.errors,
            "provider_calls": dict(self.provider_call_counts),
            "estimated_search_cost_usd": round(
                self.provider_call_counts.get("serper", 0)*0.001
                + self.provider_call_counts.get("brave", 0)*0.005, 6),
            "youtube_quota_units_estimate": self.provider_call_counts.get("youtube", 0)*100,
        }
