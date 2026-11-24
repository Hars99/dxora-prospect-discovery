import pytest
from app.schemas import QueryIntent, Location

@pytest.fixture
def london_intent():
    return QueryIntent(audience="startup founders", interest="startups",
        location=Location(city="London", country="UK"),
        target_type="individual", search_terms=["startup founder", "startup CEO"])
