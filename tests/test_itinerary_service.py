"""
Unit tests for backend/itinerary_service.py and backend/llm_client.py.
"""

import json
import os
import pytest
from unittest.mock import MagicMock, patch

from backend.models import (
    Itinerary,
    Day,
    Activity,
    ActivityCategory,
    BudgetSummary,
    BudgetCategoryBreakdown,
)
from backend.llm_client import LLMClient, LLMClientError, AuthenticationError
from backend.itinerary_service import ItineraryService


SAMPLE_VALID_ITINERARY_DICT = {
    "trip_title": "3 Days in Barcelona",
    "destination": "Barcelona, Spain",
    "duration_days": 3,
    "travel_style": "mid_range",
    "best_season_to_visit": "May - June",
    "days": [
        {
            "day_number": 1,
            "theme": "Gothic Quarter & Tapas",
            "day_summary": "Walk through narrow medieval alleys and enjoy Catalan delicacies.",
            "morning_activity": {
                "title": "Sagrada Familia Tour",
                "description": "Admire Gaudi's breathtaking masterpiece inside and out.",
                "time_of_day": "morning",
                "duration": "2.5 hours",
                "location": "Eixample",
                "estimated_cost": 30.0,
                "category": "sightseeing",
                "insider_tips": "Pre-book tower access tickets for morning light."
            },
            "afternoon_activity": {
                "title": "Park Guell Exploration",
                "description": "Stroll mosaic terraces and whimsical gingerbread houses.",
                "time_of_day": "afternoon",
                "duration": "2 hours",
                "location": "Gracia",
                "estimated_cost": 15.0,
                "category": "sightseeing",
                "insider_tips": "Take the escalators on Baixada de la Gloria."
            },
            "evening_activity": {
                "title": "El Born Tapas Crawl",
                "description": "Taste patatas bravas, jamon iberico, and local vermouth.",
                "time_of_day": "evening",
                "duration": "2.5 hours",
                "location": "El Born",
                "estimated_cost": 40.0,
                "category": "food_dining",
                "insider_tips": "Try the sparkling Cava at Can Culleretes."
            },
            "estimated_daily_cost": 85.0
        }
    ],
    "budget_summary": {
        "currency": "EUR",
        "stated_budget": 800.0,
        "total_estimated_cost": 650.0,
        "breakdown": {
            "transport": 50.0,
            "accommodation": 300.0,
            "food": 180.0,
            "activities": 90.0,
            "miscellaneous": 30.0
        },
        "variance": 150.0,
        "status": "under_budget",
        "budget_analysis_note": "Great fit with room for souvenir shopping."
    },
    "packing_tips": ["Comfortable walking shoes", "Sunscreen and sunglasses"],
    "local_customs_advice": ["Dinners typically start late, around 9:00 PM"]
}


def test_json_extraction_from_markdown_fence():
    raw_markdown = f"""
Here is your generated itinerary:
```json
{json.dumps(SAMPLE_VALID_ITINERARY_DICT)}
```
Hope you enjoy your trip!
"""
    extracted = LLMClient.extract_json(raw_markdown)
    assert extracted["trip_title"] == "3 Days in Barcelona"
    assert len(extracted["days"]) == 1


def test_json_extraction_raw_braces():
    raw_text = f"Some introductory note: {json.dumps({'key': 'value', 'count': 42})} and concluding note."
    extracted = LLMClient.extract_json(raw_text)
    assert extracted["key"] == "value"
    assert extracted["count"] == 42


def test_json_extraction_invalid_raises():
    with pytest.raises(ValueError, match="Failed to parse model response"):
        LLMClient.extract_json("This is purely plain text with no json inside.")


def test_llm_client_unconfigured_error():
    client = LLMClient(api_key="")
    with pytest.raises(AuthenticationError):
        client.call_claude("system", "user")


def test_itinerary_service_mock_mode():
    service = ItineraryService(llm_client=LLMClient(api_key=""), db_path=":memory:")
    itinerary = service.generate_itinerary(
        user_query="5 days in Kyoto for foodie on $1500 budget",
        travel_style="mid_range",
        budget=1500.0,
        currency="USD"
    )
    assert isinstance(itinerary, Itinerary)
    assert "Kyoto" in itinerary.destination
    assert len(itinerary.days) >= 3
    assert itinerary.budget_summary.total_estimated_cost > 0


def test_itinerary_service_caching():
    mock_client = MagicMock(spec=LLMClient)
    mock_client.is_configured = True
    mock_client.generate_raw_itinerary.return_value = SAMPLE_VALID_ITINERARY_DICT

    service = ItineraryService(llm_client=mock_client, db_path=":memory:")
    
    # First call - should call LLM
    res1 = service.generate_itinerary("3 days in Barcelona", budget=800.0, currency="EUR")
    assert mock_client.generate_raw_itinerary.call_count == 1

    # Second call with same parameters - should hit cache
    res2 = service.generate_itinerary("3 days in Barcelona", budget=800.0, currency="EUR")
    assert mock_client.generate_raw_itinerary.call_count == 1
    assert res1.trip_title == res2.trip_title


def test_itinerary_service_clarification_check():
    service = ItineraryService(llm_client=LLMClient(api_key=""), db_path=":memory:")
    
    # Empty query
    check_empty = service.check_clarification_needed("")
    assert check_empty.needs_clarification is True
    assert "destination" in check_empty.missing_fields

    # Vague query missing duration
    check_vague = service.check_clarification_needed("I want to visit Tokyo")
    assert check_vague.needs_clarification is True
    assert "duration" in check_vague.missing_fields

    # Detailed query
    check_detailed = service.check_clarification_needed("5 days in Kyoto with a $2000 budget")
    assert check_detailed.needs_clarification is False


def test_itinerary_service_edit_flow():
    service = ItineraryService(llm_client=LLMClient(api_key=""), db_path=":memory:")
    initial_itinerary = service.generate_itinerary("5 days in Kyoto", budget=1500.0)
    
    edited = service.edit_itinerary(initial_itinerary, "Swap afternoon on day 1 for tea ceremony")
    assert isinstance(edited, Itinerary)
    assert "tea ceremony" in edited.days[0].afternoon_activity.description.lower() or "custom" in edited.days[0].afternoon_activity.title.lower()


def test_sqlite_trip_history_persistence():
    test_db = "test_travel_history.db"
    if os.path.exists(test_db):
        os.remove(test_db)

    try:
        service = ItineraryService(llm_client=LLMClient(api_key=""), db_path=test_db)
        itinerary = service.get_mock_itinerary("5 days in Paris", budget=1200.0)
        service.save_to_history(itinerary)

        history = service.get_trip_history(limit=5)
        assert len(history) >= 1
        assert history[0]["duration_days"] == itinerary.duration_days

        loaded = service.load_itinerary_by_id(history[0]["id"])
        assert loaded is not None
        assert loaded.trip_title == itinerary.trip_title
    finally:
        if os.path.exists(test_db):
            os.remove(test_db)
