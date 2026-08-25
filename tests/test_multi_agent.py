"""
Unit tests for the Multi-Agent Sequential Pipeline in backend/multi_agent_service.py.
"""

import pytest
from unittest.mock import MagicMock
from backend.multi_agent_service import MultiAgentTravelService
from backend.llm_client import LLMClient
from backend.models import Itinerary


def test_multi_agent_mock_sequential_pipeline():
    service = MultiAgentTravelService(llm_client=LLMClient(api_key=""))
    
    logs = []
    def callback(agent_name, msg):
        logs.append((agent_name, msg))

    itinerary = service.run_sequential_pipeline(
        destination="Kyoto, Japan",
        duration_days=3,
        travel_style="mid_range",
        budget=1500.0,
        currency="USD",
        step_callback=callback
    )

    assert isinstance(itinerary, Itinerary)
    assert itinerary.destination == "Kyoto, Japan"
    assert len(logs) >= 3
    assert any("Itinerary Builder" in name for name, _ in logs)
    assert any("Budget Tracker" in name for name, _ in logs)
    assert any("Local Guide" in name for name, _ in logs)


def test_multi_agent_with_mocked_llm_calls():
    mock_client = MagicMock(spec=LLMClient)
    mock_client.is_configured = True
    
    # Mock responses for the 3 agents
    mock_client.call_llm.side_effect = [
        # Agent 1 (Itinerary Builder)
        """{
            "trip_title": "3 Days in Tokyo",
            "destination": "Tokyo, Japan",
            "duration_days": 3,
            "travel_style": "mid_range",
            "best_season_to_visit": "Spring",
            "days": [
                {
                    "day_number": 1,
                    "theme": "Modern Tokyo & Tech",
                    "day_summary": "Explore Shibuya and Shinjuku",
                    "morning_activity": {"title": "Shibuya Crossing", "description": "Famous crossing", "time_of_day": "morning", "duration": "2 hours", "location": "Shibuya", "estimated_cost": 0, "category": "sightseeing", "insider_tips": "Go to Starbucks for top view"},
                    "afternoon_activity": {"title": "Meiji Shrine", "description": "Shinto shrine in forest", "time_of_day": "afternoon", "duration": "2.5 hours", "location": "Harajuku", "estimated_cost": 0, "category": "culture", "insider_tips": "Peaceful retreat"},
                    "evening_activity": {"title": "Omoide Yokocho Dinner", "description": "Yakitori skewers", "time_of_day": "evening", "duration": "2 hours", "location": "Shinjuku", "estimated_cost": 30, "category": "food_dining", "insider_tips": "Cash only stalls"}
                }
            ]
        }""",
        # Agent 2 (Budget Tracker)
        """{
            "currency": "USD",
            "stated_budget": 1000.0,
            "total_estimated_cost": 850.0,
            "breakdown": {
                "accommodation": 400.0,
                "food": 250.0,
                "activities": 100.0,
                "transport": 70.0,
                "miscellaneous": 30.0
            },
            "variance": 150.0,
            "status": "under_budget",
            "budget_analysis_note": "Well balanced budget."
        }""",
        # Agent 3 (Local Guide)
        """{
            "packing_tips": ["IC Transit Card", "Walking shoes"],
            "local_customs_advice": ["Do not walk and eat", "No tipping required"]
        }"""
    ]
    mock_client.extract_json.side_effect = LLMClient.extract_json

    service = MultiAgentTravelService(llm_client=mock_client)
    result = service.run_sequential_pipeline(
        destination="Tokyo, Japan",
        duration_days=3,
        travel_style="mid_range",
        budget=1000.0,
        currency="USD"
    )

    assert result.trip_title == "3 Days in Tokyo"
    assert result.budget_summary.status == "under_budget"
    assert len(result.packing_tips) >= 1
    assert len(result.local_customs_advice) >= 1
    assert mock_client.call_llm.call_count == 3
