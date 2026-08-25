"""
Pydantic Data Models for AI-Driven Travel Agent Service.
Provides strict validation, data schemas, and helper calculation methods.
"""

from __future__ import annotations
from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator, model_validator


class ActivityCategory(str, Enum):
    SIGHTSEEING = "sightseeing"
    FOOD_DINING = "food_dining"
    TRANSPORT = "transport"
    ACCOMMODATION = "accommodation"
    ENTERTAINMENT = "entertainment"
    RELAXATION = "relaxation"
    SHOPPING = "shopping"
    ADVENTURE = "adventure"
    CULTURE = "culture"
    OTHER = "other"


class TravelStyle(str, Enum):
    BUDGET = "budget"
    BACKPACKER = "backpacker"
    MID_RANGE = "mid_range"
    LUXURY = "luxury"
    FAMILY = "family"
    SOLO = "solo"
    ADVENTURE = "adventure"
    RELAXED = "relaxed"
    CULTURAL = "cultural"


class Activity(BaseModel):
    """Represents a specific activity scheduled during a day."""
    title: str = Field(..., description="Short descriptive name of the activity")
    description: str = Field(..., description="Detailed description of what to see or do")
    time_of_day: str = Field("morning", description="morning, afternoon, or evening")
    duration: str = Field("2-3 hours", description="Estimated duration (e.g. '2 hours', 'Half day')")
    location: str = Field("Local Area", description="Specific neighborhood, landmark, or address")
    estimated_cost: float = Field(0.0, ge=0.0, description="Estimated cost in the target currency")
    category: ActivityCategory = Field(ActivityCategory.SIGHTSEEING, description="Category of the activity")
    insider_tips: Optional[str] = Field(None, description="Local advice, photography spots, or booking tips")

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, v: Any) -> ActivityCategory:
        if isinstance(v, ActivityCategory):
            return v
        if isinstance(v, str):
            v_lower = v.strip().lower().replace(" ", "_").replace("-", "_")
            # Match aliases
            aliases = {
                "food": ActivityCategory.FOOD_DINING,
                "dining": ActivityCategory.FOOD_DINING,
                "restaurant": ActivityCategory.FOOD_DINING,
                "sight": ActivityCategory.SIGHTSEEING,
                "attraction": ActivityCategory.SIGHTSEEING,
                "transit": ActivityCategory.TRANSPORT,
                "hotel": ActivityCategory.ACCOMMODATION,
                "lodging": ActivityCategory.ACCOMMODATION,
                "nightlife": ActivityCategory.ENTERTAINMENT,
                "fun": ActivityCategory.ENTERTAINMENT,
                "nature": ActivityCategory.ADVENTURE,
                "outdoor": ActivityCategory.ADVENTURE,
                "history": ActivityCategory.CULTURE,
                "museum": ActivityCategory.CULTURE,
                "temple": ActivityCategory.CULTURE,
                "spa": ActivityCategory.RELAXATION,
                "beach": ActivityCategory.RELAXATION,
                "market": ActivityCategory.SHOPPING,
            }
            if v_lower in aliases:
                return aliases[v_lower]
            try:
                return ActivityCategory(v_lower)
            except ValueError:
                return ActivityCategory.OTHER
        return ActivityCategory.OTHER

    @field_validator("estimated_cost", mode="before")
    @classmethod
    def parse_cost(cls, v: Any) -> float:
        if isinstance(v, (int, float)):
            return max(0.0, float(v))
        if isinstance(v, str):
            cleaned = "".join(ch for ch in v if ch.isdigit() or ch == ".")
            try:
                return float(cleaned) if cleaned else 0.0
            except ValueError:
                return 0.0
        return 0.0


class Day(BaseModel):
    """Represents a single day's plan within an itinerary."""
    day_number: int = Field(..., ge=1, description="Day index (1, 2, 3, etc.)")
    theme: str = Field(..., description="Daily theme, e.g. 'Historic Temples & Traditional Flavors'")
    day_summary: Optional[str] = Field(None, description="Overview of the day's flow and logistics")
    morning_activity: Activity = Field(..., description="Morning activity")
    afternoon_activity: Activity = Field(..., description="Afternoon activity")
    evening_activity: Activity = Field(..., description="Evening activity")
    estimated_daily_cost: Optional[float] = Field(None, description="Calculated or estimated day total")

    @model_validator(mode="after")
    def compute_daily_cost(self) -> Day:
        if self.estimated_daily_cost is None or self.estimated_daily_cost == 0:
            total = (
                self.morning_activity.estimated_cost +
                self.afternoon_activity.estimated_cost +
                self.evening_activity.estimated_cost
            )
            self.estimated_daily_cost = round(total, 2)
        return self


class BudgetCategoryBreakdown(BaseModel):
    """Categorized breakdown of expenses."""
    transport: float = Field(0.0, ge=0.0, description="Local transit, taxis, trains")
    accommodation: float = Field(0.0, ge=0.0, description="Hotels, hostels, or stays")
    food: float = Field(0.0, ge=0.0, description="Meals, street food, dining")
    activities: float = Field(0.0, ge=0.0, description="Entrance fees, tickets, tours")
    miscellaneous: float = Field(0.0, ge=0.0, description="Souvenirs, snacks, tips, buffer")


class BudgetSummary(BaseModel):
    """Summary of the trip budget and comparison with stated limits."""
    currency: str = Field("USD", description="Currency code (e.g. USD, EUR, JPY, GBP, INR)")
    stated_budget: Optional[float] = Field(None, description="Budget specified by the user")
    total_estimated_cost: float = Field(0.0, ge=0.0, description="Sum of all planned expenses")
    breakdown: BudgetCategoryBreakdown = Field(
        default_factory=BudgetCategoryBreakdown,
        description="Detailed category breakdown"
    )
    variance: Optional[float] = Field(None, description="stated_budget - total_estimated_cost")
    status: str = Field("on_track", description="'under_budget', 'on_track', or 'over_budget'")
    budget_analysis_note: Optional[str] = Field(
        None, description="Helpful note on whether this trip fits the budget and savings advice"
    )

    @model_validator(mode="after")
    def sync_totals_and_status(self) -> BudgetSummary:
        breakdown_sum = (
            self.breakdown.transport +
            self.breakdown.accommodation +
            self.breakdown.food +
            self.breakdown.activities +
            self.breakdown.miscellaneous
        )
        if self.total_estimated_cost <= 0 and breakdown_sum > 0:
            self.total_estimated_cost = round(breakdown_sum, 2)
        elif self.total_estimated_cost > 0 and breakdown_sum == 0:
            # Distribute roughly if breakdown wasn't provided
            self.breakdown.activities = round(self.total_estimated_cost * 0.35, 2)
            self.breakdown.food = round(self.total_estimated_cost * 0.30, 2)
            self.breakdown.transport = round(self.total_estimated_cost * 0.15, 2)
            self.breakdown.accommodation = round(self.total_estimated_cost * 0.15, 2)
            self.breakdown.miscellaneous = round(self.total_estimated_cost * 0.05, 2)

        if self.stated_budget is not None and self.stated_budget > 0:
            self.variance = round(self.stated_budget - self.total_estimated_cost, 2)
            if self.variance > self.stated_budget * 0.10:
                self.status = "under_budget"
            elif self.variance < - (self.stated_budget * 0.05):
                self.status = "over_budget"
            else:
                self.status = "on_track"
        return self


class Itinerary(BaseModel):
    """Complete generated trip itinerary."""
    trip_title: str = Field(..., description="Catchy title for the trip")
    destination: str = Field(..., description="Main city or country")
    duration_days: int = Field(..., ge=1, le=30, description="Total number of days")
    travel_style: str = Field("mid_range", description="Travel style (e.g. budget, luxury, foodie, family)")
    best_season_to_visit: Optional[str] = Field(None, description="Recommended season or weather notes")
    days: List[Day] = Field(..., min_length=1, description="List of day-by-day plans")
    budget_summary: BudgetSummary = Field(..., description="Overall budget and cost breakdown")
    packing_tips: List[str] = Field(default_factory=list, description="Essential items to pack")
    local_customs_advice: List[str] = Field(default_factory=list, description="Cultural etiquette and practical tips")

    def recalculate_budget(self, daily_accommodation_est: float = 80.0, daily_transport_est: float = 20.0):
        """Recalculates budget breakdown summing up all activities plus accommodation & transport."""
        activity_sum = 0.0
        food_sum = 0.0
        transport_sum = 0.0

        for day in self.days:
            for act in [day.morning_activity, day.afternoon_activity, day.evening_activity]:
                if act.category == ActivityCategory.FOOD_DINING:
                    food_sum += act.estimated_cost
                elif act.category == ActivityCategory.TRANSPORT:
                    transport_sum += act.estimated_cost
                else:
                    activity_sum += act.estimated_cost

        # If food was not explicitly tagged as activities, provide reasonable baseline
        if food_sum == 0.0:
            food_sum = round(self.duration_days * 35.0, 2)

        est_transport = round(transport_sum + (daily_transport_est * self.duration_days), 2)
        est_accommodation = round(daily_accommodation_est * max(1, self.duration_days - 1), 2)
        est_misc = round(activity_sum * 0.1, 2)

        total = round(activity_sum + food_sum + est_transport + est_accommodation + est_misc, 2)

        self.budget_summary.breakdown.activities = round(activity_sum, 2)
        self.budget_summary.breakdown.food = round(food_sum, 2)
        self.budget_summary.breakdown.transport = est_transport
        self.budget_summary.breakdown.accommodation = est_accommodation
        self.budget_summary.breakdown.miscellaneous = est_misc
        self.budget_summary.total_estimated_cost = total

        if self.budget_summary.stated_budget:
            self.budget_summary.variance = round(self.budget_summary.stated_budget - total, 2)
            if self.budget_summary.variance > self.budget_summary.stated_budget * 0.10:
                self.budget_summary.status = "under_budget"
            elif self.budget_summary.variance < - (self.budget_summary.stated_budget * 0.05):
                self.budget_summary.status = "over_budget"
            else:
                self.budget_summary.status = "on_track"

    def to_markdown(self) -> str:
        """Exports itinerary to a clean Markdown document."""
        lines = [
            f"# ✈️ {self.trip_title}",
            f"**Destination:** {self.destination} | **Duration:** {self.duration_days} Days | **Style:** {self.travel_style.title()}",
            f"**Estimated Total Cost:** {self.budget_summary.currency} {self.budget_summary.total_estimated_cost:,.2f}",
            "",
            "---",
            "## 📅 Day-by-Day Itinerary",
            ""
        ]

        for day in self.days:
            lines.append(f"### Day {day.day_number}: {day.theme}")
            if day.day_summary:
                lines.append(f"*{day.day_summary}*\n")

            for period, act in [
                ("🌅 Morning", day.morning_activity),
                ("☀️ Afternoon", day.afternoon_activity),
                ("🌙 Evening", day.evening_activity),
            ]:
                cost_str = f"({self.budget_summary.currency} {act.estimated_cost:.2f})" if act.estimated_cost > 0 else "(Free)"
                lines.append(f"- **{period}: {act.title}** {cost_str}")
                lines.append(f"  - {act.description}")
                lines.append(f"  - 📍 *Location:* {act.location} | ⏱️ *Duration:* {act.duration}")
                if act.insider_tips:
                    lines.append(f"  - 💡 *Tip:* {act.insider_tips}")
            lines.append("")

        lines.extend([
            "---",
            "## 💰 Budget Breakdown",
            f"- **Accommodation:** {self.budget_summary.currency} {self.budget_summary.breakdown.accommodation:,.2f}",
            f"- **Food & Dining:** {self.budget_summary.currency} {self.budget_summary.breakdown.food:,.2f}",
            f"- **Activities & Sightseeing:** {self.budget_summary.currency} {self.budget_summary.breakdown.activities:,.2f}",
            f"- **Transportation:** {self.budget_summary.currency} {self.budget_summary.breakdown.transport:,.2f}",
            f"- **Miscellaneous & Buffer:** {self.budget_summary.currency} {self.budget_summary.breakdown.miscellaneous:,.2f}",
            f"- **Total Estimated Cost:** {self.budget_summary.currency} {self.budget_summary.total_estimated_cost:,.2f}",
            ""
        ])

        if self.packing_tips:
            lines.extend(["---", "## 🎒 Packing Checklist"] + [f"- [ ] {tip}" for tip in self.packing_tips] + [""])

        if self.local_customs_advice:
            lines.extend(["---", "## 🏯 Local Customs & Etiquette"] + [f"- {tip}" for tip in self.local_customs_advice] + [""])

        return "\n".join(lines)


class ClarificationCheck(BaseModel):
    """Result of analyzing whether a user query has enough details to generate a plan."""
    needs_clarification: bool = Field(..., description="True if vital details are missing")
    missing_fields: List[str] = Field(default_factory=list, description="List of missing fields (e.g. destination, duration, budget, style)")
    follow_up_question: Optional[str] = Field(None, description="Concise, friendly follow-up question asking for the missing info")
    extracted_details: Dict[str, Any] = Field(default_factory=dict, description="Extracted fields like destination, duration, etc.")


class TripEditRequest(BaseModel):
    """Structured request for modifying an existing itinerary."""
    day_number: int = Field(..., ge=1, description="Day to modify")
    target_period: Optional[str] = Field(None, description="'morning', 'afternoon', 'evening', or 'all'")
    instruction: str = Field(..., description="User's change instruction (e.g. 'swap afternoon activity for a museum')")
