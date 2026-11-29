"""Environment configuration. Requires Python 3.11+."""
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


def bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return min(maximum, max(minimum, int(os.getenv(name, str(default)))))
    except (ValueError, TypeError):
        return default


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    search_provider: str = "serper"
    serper_api_key: str = ""
    brave_api_key: str = ""
    youtube_api_key: str = ""
    serpapi_api_key: str = ""
    max_search_calls: int = 8
    max_search_results: int = 10
    max_prospects: int = 6
    max_site_fetches: int = 3
    max_youtube_calls: int = 1
    request_timeout: float = 9.0
    # Google AI Mode can take longer than ordinary web search.  This mirrors
    # the bounded standalone diagnostic while remaining within the request cap.
    serpapi_timeout: float = 20.0
    # One AI Mode request plus the permitted bounded evidence work can exceed
    # 28 seconds under ordinary upstream latency. Keep a hard, capped budget
    # while allowing the complete verification path to finish.
    request_budget_seconds: float = 60.0
    rate_limit_per_minute: int = 5

    @classmethod
    def from_env(cls) -> "Settings":
        def bounded_float(name: str, default: float, low: float, high: float) -> float:
            try:
                return min(high, max(low, float(os.getenv(name, str(default)))))
            except ValueError:
                return default

        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "openai").lower().strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
            search_provider=os.getenv("SEARCH_PROVIDER", "serper").lower().strip(),
            serper_api_key=os.getenv("SERPER_API_KEY", "").strip(),
            brave_api_key=os.getenv("BRAVE_API_KEY", "").strip(),
            youtube_api_key=os.getenv("YOUTUBE_API_KEY", "").strip(),
            serpapi_api_key=os.getenv("SERPAPI_API_KEY", "").strip(),
            # The assessment contract caps Serper work at eight calls per request.
            max_search_calls=bounded_int("MAX_SEARCH_CALLS", 8, 1, 8),
            max_search_results=bounded_int("MAX_SEARCH_RESULTS", 10, 1, 20),
            max_prospects=bounded_int("MAX_PROSPECTS", 6, 1, 15),
            max_site_fetches=bounded_int("MAX_SITE_FETCHES", 3, 0, 10),
            max_youtube_calls=bounded_int("MAX_YOUTUBE_CALLS", 1, 0, 3),
            request_timeout=bounded_float("REQUEST_TIMEOUT", 9, 2, 20),
            serpapi_timeout=bounded_float("SERPAPI_TIMEOUT", 20, 5, 30),
            request_budget_seconds=bounded_float("REQUEST_BUDGET_SECONDS", 60, 5, 60),
            rate_limit_per_minute=bounded_int("RATE_LIMIT_PER_MINUTE", 5, 1, 30),
        )
