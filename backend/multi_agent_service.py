"""
Multi-Agent Sequential Pipeline for AI-Driven Travel Planning.
Contains 3 specialized agents:
1. Itinerary Builder Agent: Plans daily activities and logistical routes.
2. Budget Tracker Agent: Calculates categorized expenses, budget variance, and savings tips.
3. Local Guide Agent: Curates cultural etiquette, safety warnings, and hidden gems.
"""

from __future__ import annotations
import os
import json
import logging
from typing import Optional, Dict, Any, Callable, List
from dotenv import load_dotenv

from backend.models import (
    Itinerary,
    Day,
    Activity,
    ActivityCategory,
    BudgetSummary,
    BudgetCategoryBreakdown,
)
from backend.llm_client import LLMClient, LLMClientError

load_dotenv()
logger = logging.getLogger(__name__)


class MultiAgentTravelService:
    """
    Sequential Multi-Agent Orchestration Service.
    Executes Agent 1 (Itinerary Builder) -> Agent 2 (Budget Tracker) -> Agent 3 (Local Guide).
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or LLMClient()

    # =========================================================================
    # Agent 1: Itinerary Builder
    # =========================================================================
    def run_itinerary_builder_agent(
        self,
        destination: str,
        duration_days: int,
        travel_style: str = "mid_range"
    ) -> Dict[str, Any]:
        """
        Agent 1: Plans the schedule, themes, and activities (morning, afternoon, evening).
        """
        system_prompt = """You are the 'Itinerary Builder Agent', a master logistical travel planner.
Your sole job is to design a realistic, logically grouped day-by-day travel plan.
Ensure activities in the morning, afternoon, and evening are geographically close to minimize transit time.

Output MUST be strictly valid JSON matching this schema with NO markdown wrapping:
{
  "trip_title": "string",
  "destination": "string",
  "duration_days": integer,
  "travel_style": "string",
  "best_season_to_visit": "string",
  "days": [
    {
      "day_number": 1,
      "theme": "string",
      "day_summary": "string",
      "morning_activity": {
        "title": "string",
        "description": "string",
        "time_of_day": "morning",
        "duration": "string",
        "location": "string",
        "estimated_cost": number,
        "category": "sightseeing",
        "insider_tips": "string"
      },
      "afternoon_activity": {
        "title": "string",
        "description": "string",
        "time_of_day": "afternoon",
        "duration": "string",
        "location": "string",
        "estimated_cost": number,
        "category": "culture",
        "insider_tips": "string"
      },
      "evening_activity": {
        "title": "string",
        "description": "string",
        "time_of_day": "evening",
        "duration": "string",
        "location": "string",
        "estimated_cost": number,
        "category": "food_dining",
        "insider_tips": "string"
      }
    }
  ]
}
"""
        user_message = f"""
Build a comprehensive day-by-day itinerary for:
- Destination: {destination}
- Duration: {duration_days} days
- Travel Style: {travel_style}
"""
        if not self.llm_client.is_configured:
            # Return realistic mock activities if unconfigured
            return {
                "trip_title": f"{duration_days} Days in {destination}",
                "destination": destination,
                "duration_days": duration_days,
                "travel_style": travel_style,
                "best_season_to_visit": "Spring or Autumn",
                "days": [
                    {
                        "day_number": i + 1,
                        "theme": f"Explore {destination} - Part {i + 1}",
                        "day_summary": f"A wonderful day discovering top sights in {destination}.",
                        "morning_activity": {
                            "title": "Iconic Landmark Morning Visit",
                            "description": f"Explore top historic landmarks in {destination}.",
                            "time_of_day": "morning",
                            "duration": "2.5 hours",
                            "location": f"Central {destination}",
                            "estimated_cost": 15.0,
                            "category": "sightseeing",
                            "insider_tips": "Arrive early to avoid crowds."
                        },
                        "afternoon_activity": {
                            "title": "Artisan District & Local Tasting",
                            "description": "Walk through cultural lanes and sample regional specialties.",
                            "time_of_day": "afternoon",
                            "duration": "3 hours",
                            "location": "Historic Quarter",
                            "estimated_cost": 25.0,
                            "category": "culture",
                            "insider_tips": "Try local street food."
                        },
                        "evening_activity": {
                            "title": "Evening Dining & Night Walk",
                            "description": "Relaxed dinner at a traditional local restaurant.",
                            "time_of_day": "evening",
                            "duration": "2 hours",
                            "location": f"Downtown {destination}",
                            "estimated_cost": 40.0,
                            "category": "food_dining",
                            "insider_tips": "Book ahead for evening views."
                        }
                    }
                    for i in range(duration_days)
                ]
            }

        raw_response = self.llm_client.call_llm(
            system_prompt=system_prompt,
            user_message=user_message,
            temperature=0.7
        )
        return self.llm_client.extract_json(raw_response)

    # =========================================================================
    # Agent 2: Budget Tracker
    # =========================================================================
    def run_budget_tracker_agent(
        self,
        destination: str,
        duration_days: int,
        itinerary_data: Dict[str, Any],
        stated_budget: Optional[float] = None,
        currency: str = "USD"
    ) -> Dict[str, Any]:
        """
        Agent 2: Analyzes the planned activities and calculates categorized cost breakdown, variance, and status.
        """
        system_prompt = """You are the 'Budget Tracker Agent', an expert financial travel analyst.
You receive a planned itinerary and must estimate realistic categorized costs in the target currency:
- accommodation (hotel/hostel per night)
- food (daily meals and dining)
- activities (entry fees, tickets, tours)
- transport (local trains, buses, cabs)
- miscellaneous (buffer, tips, souvenirs)

Calculate total_estimated_cost = accommodation + food + activities + transport + miscellaneous.
Compare total_estimated_cost against stated_budget:
- status: 'under_budget', 'on_track', or 'over_budget'
- variance: stated_budget - total_estimated_cost

Output MUST be strictly valid JSON matching this schema:
{
  "currency": "string",
  "stated_budget": number_or_null,
  "total_estimated_cost": number,
  "breakdown": {
    "accommodation": number,
    "food": number,
    "activities": number,
    "transport": number,
    "miscellaneous": number
  },
  "variance": number_or_null,
  "status": "under_budget | on_track | over_budget",
  "budget_analysis_note": "string"
}
"""
        days_summary = []
        for d in itinerary_data.get("days", []):
            days_summary.append(f"Day {d.get('day_number')}: {d.get('theme')}")

        user_message = f"""
Analyze and calculate budget for:
- Destination: {destination} ({duration_days} days)
- Target Currency: {currency}
- User Stated Budget: {f'{currency} {stated_budget}' if stated_budget else 'Flexible'}
- Planned Days: {', '.join(days_summary)}
"""
        if not self.llm_client.is_configured:
            # Fallback estimation
            est_total = round(duration_days * 180.0, 2)
            stated = stated_budget or (est_total * 1.2)
            return {
                "currency": currency,
                "stated_budget": stated,
                "total_estimated_cost": est_total,
                "breakdown": {
                    "accommodation": round(est_total * 0.4, 2),
                    "food": round(est_total * 0.3, 2),
                    "activities": round(est_total * 0.15, 2),
                    "transport": round(est_total * 0.1, 2),
                    "miscellaneous": round(est_total * 0.05, 2)
                },
                "variance": round(stated - est_total, 2),
                "status": "under_budget" if (stated - est_total) > 0 else "on_track",
                "budget_analysis_note": "Budget is well-distributed with healthy room for incidental costs."
            }

        raw_response = self.llm_client.call_llm(
            system_prompt=system_prompt,
            user_message=user_message,
            temperature=0.3
        )
        return self.llm_client.extract_json(raw_response)

    # =========================================================================
    # Agent 3: Local Guide & Safety Expert
    # =========================================================================
    def run_local_guide_agent(
        self,
        destination: str,
        travel_style: str = "mid_range"
    ) -> Dict[str, Any]:
        """
        Agent 3: Curates cultural etiquette, safety alerts, packing tips, and local customs.
        """
        system_prompt = """You are the 'Local Guide Agent', a resident insider and safety expert.
Provide essential cultural etiquette, safety advice, and packing recommendations for this trip.

Output MUST be strictly valid JSON matching this schema:
{
  "packing_tips": ["string", "string", "string"],
  "local_customs_advice": ["string", "string", "string"]
}
"""
        user_message = f"""
Destination: {destination}
Travel Style: {travel_style}
Provide essential packing items and cultural etiquette advice.
"""
        if not self.llm_client.is_configured:
            return {
                "packing_tips": [
                    "Comfortable walking shoes with good traction",
                    "Universal power adapter and portable power bank",
                    "Light rain jacket / compact umbrella"
                ],
                "local_customs_advice": [
                    "Be mindful of local photography and quiet zones",
                    "Learn basic greeting phrases in the local language",
                    "Check local tipping customs before dining out"
                ]
            }

        raw_response = self.llm_client.call_llm(
            system_prompt=system_prompt,
            user_message=user_message,
            temperature=0.4
        )
        return self.llm_client.extract_json(raw_response)

    # =========================================================================
    # Sequential Pipeline Orchestration
    # =========================================================================
    def run_sequential_pipeline(
        self,
        destination: str,
        duration_days: int,
        travel_style: str = "mid_range",
        budget: Optional[float] = None,
        currency: str = "USD",
        step_callback: Optional[Callable[[str, str], None]] = None
    ) -> Itinerary:
        """
        Runs Agent 1 -> Agent 2 -> Agent 3 sequentially and returns a validated Itinerary model.
        """
        # Step 1: Itinerary Builder Agent
        if step_callback:
            step_callback("Itinerary Builder Agent", f"Planning {duration_days}-day itinerary for {destination}...")
        itinerary_raw = self.run_itinerary_builder_agent(
            destination=destination,
            duration_days=duration_days,
            travel_style=travel_style
        )

        # Step 2: Budget Tracker Agent
        if step_callback:
            step_callback("Budget Tracker Agent", f"Calculating categorized costs and budget analytics in {currency}...")
        budget_raw = self.run_budget_tracker_agent(
            destination=destination,
            duration_days=duration_days,
            itinerary_data=itinerary_raw,
            stated_budget=budget,
            currency=currency
        )

        # Step 3: Local Guide Agent
        if step_callback:
            step_callback("Local Guide Agent", f"Curating cultural etiquette and safety guidelines for {destination}...")
        guide_raw = self.run_local_guide_agent(
            destination=destination,
            travel_style=travel_style
        )

        # Combine into complete Itinerary JSON
        combined_json = {
            "trip_title": itinerary_raw.get("trip_title", f"{duration_days} Days in {destination}"),
            "destination": destination,
            "duration_days": duration_days,
            "travel_style": travel_style,
            "best_season_to_visit": itinerary_raw.get("best_season_to_visit"),
            "days": itinerary_raw.get("days", []),
            "budget_summary": budget_raw,
            "packing_tips": guide_raw.get("packing_tips", []),
            "local_customs_advice": guide_raw.get("local_customs_advice", [])
        }

        # Validate with Pydantic
        itinerary = Itinerary.model_validate(combined_json)
        itinerary.recalculate_budget()

        if step_callback:
            step_callback("Orchestrator", "All 3 agents completed successfully! Assembling final itinerary.")

        return itinerary
