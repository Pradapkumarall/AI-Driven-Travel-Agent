"""
Unit tests for Pydantic data models in backend/models.py.
"""

import pytest
from backend.models import (
    Activity,
    ActivityCategory,
    Day,
    BudgetCategoryBreakdown,
    BudgetSummary,
    Itinerary,
    ClarificationCheck,
    TripEditRequest,
)


def test_activity_normalization_and_cost_parsing():
    # String cost with currency symbols
    act = Activity(
        title="Eiffel Tower Tour",
        description="Climb the tower for scenic views.",
        time_of_day="morning",
        duration="2 hours",
        location="Paris, France",
        estimated_cost="$45.50",  # validator should clean string to float
        category="museum",        # should normalize to CULTURE
        insider_tips="Book tickets in advance"
    )
    assert act.estimated_cost == 45.50
    assert act.category == ActivityCategory.CULTURE
    assert act.title == "Eiffel Tower Tour"


def test_activity_category_fallback():
    act = Activity(
        title="Unknown Adventure",
        description="Just exploring randomly.",
        estimated_cost=0,
        category="some_random_category_name"
    )
    assert act.category == ActivityCategory.OTHER


def test_day_daily_cost_auto_computation():
    morning = Activity(title="Breakfast & Walk", description="Desc", estimated_cost=15.0)
    afternoon = Activity(title="Museum Visit", description="Desc", estimated_cost=25.0)
    evening = Activity(title="Fine Dining", description="Desc", estimated_cost=60.0)

    day = Day(
        day_number=1,
        theme="Art and Gastronomy",
        morning_activity=morning,
        afternoon_activity=afternoon,
        evening_activity=evening
    )

    assert day.estimated_daily_cost == 100.0


def test_budget_summary_status_under_budget():
    breakdown = BudgetCategoryBreakdown(
        transport=100.0,
        accommodation=400.0,
        food=250.0,
        activities=150.0,
        miscellaneous=50.0
    )
    summary = BudgetSummary(
        currency="USD",
        stated_budget=1500.0,
        total_estimated_cost=950.0,
        breakdown=breakdown
    )
    assert summary.variance == 550.0
    assert summary.status == "under_budget"


def test_budget_summary_status_over_budget():
    breakdown = BudgetCategoryBreakdown(
        transport=200.0,
        accommodation=800.0,
        food=400.0,
        activities=300.0,
        miscellaneous=100.0
    )
    summary = BudgetSummary(
        currency="USD",
        stated_budget=1200.0,
        total_estimated_cost=1800.0,
        breakdown=breakdown
    )
    assert summary.variance == -600.0
    assert summary.status == "over_budget"


def test_itinerary_recalculate_budget_and_markdown_export():
    act1 = Activity(title="Walk", description="Morning walk", estimated_cost=0.0, category=ActivityCategory.SIGHTSEEING)
    act2 = Activity(title="Lunch", description="Tasty ramen", estimated_cost=15.0, category=ActivityCategory.FOOD_DINING)
    act3 = Activity(title="Night Show", description="Kabuki drama", estimated_cost=40.0, category=ActivityCategory.ENTERTAINMENT)

    day1 = Day(
        day_number=1,
        theme="Cultural introduction",
        morning_activity=act1,
        afternoon_activity=act2,
        evening_activity=act3
    )

    itinerary = Itinerary(
        trip_title="3 Days in Kyoto",
        destination="Kyoto, Japan",
        duration_days=3,
        travel_style="mid_range",
        days=[day1],
        budget_summary=BudgetSummary(currency="USD", stated_budget=1000.0)
    )

    itinerary.recalculate_budget(daily_accommodation_est=70.0, daily_transport_est=15.0)

    assert itinerary.budget_summary.total_estimated_cost > 0
    assert itinerary.budget_summary.breakdown.activities == 40.0
    assert itinerary.budget_summary.breakdown.food == 15.0

    md = itinerary.to_markdown()
    assert "# ✈️ 3 Days in Kyoto" in md
    assert "Day 1: Cultural introduction" in md
    assert "Night Show" in md


def test_clarification_check_model():
    check = ClarificationCheck(
        needs_clarification=True,
        missing_fields=["budget", "duration"],
        follow_up_question="How many days are you planning and what is your budget?"
    )
    assert check.needs_clarification is True
    assert len(check.missing_fields) == 2


def test_trip_edit_request_model():
    edit = TripEditRequest(
        day_number=2,
        target_period="afternoon",
        instruction="Change the museum visit to an outdoor bike tour."
    )
    assert edit.day_number == 2
    assert edit.target_period == "afternoon"
    assert "bike tour" in edit.instruction
