"""
Itinerary Service: Core Business Logic & Orchestration Layer.
Coordinates LLM queries, Pydantic validation, budget calculations, caching, and editing.
"""

from __future__ import annotations
import hashlib
import json
import sqlite3
import os
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime

from backend.models import (
    Itinerary,
    Day,
    Activity,
    ActivityCategory,
    BudgetSummary,
    BudgetCategoryBreakdown,
    ClarificationCheck,
)
from backend.llm_client import LLMClient, LLMClientError


class ItineraryService:
    """
    Orchestrates trip planning flows, session caching, validation, and history persistence.
    """

    def __init__(self, llm_client: Optional[LLMClient] = None, db_path: str = "travel_history.db"):
        self.llm_client = llm_client or LLMClient()
        self._cache: Dict[str, Itinerary] = {}
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initializes a lightweight SQLite table for past itineraries (stretch goal)."""
        try:
            conn = sqlite3.connect(self.db_path)
            try:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS trip_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        trip_title TEXT,
                        destination TEXT,
                        duration_days INTEGER,
                        travel_style TEXT,
                        total_cost REAL,
                        currency TEXT,
                        created_at TEXT,
                        itinerary_json TEXT
                    )
                """)
                conn.commit()
            finally:
                conn.close()
        except Exception:
            # Non-blocking fallback if SQLite write fails
            pass

    def _generate_cache_key(self, query: str, travel_style: str, budget: Optional[float], currency: str) -> str:
        raw_key = f"{query.strip().lower()}|{travel_style}|{budget}|{currency}"
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def check_clarification_needed(self, user_query: str) -> ClarificationCheck:
        """
        Determines if essential information is missing from the user's prompt.
        """
        query_clean = user_query.strip()
        if not query_clean:
            return ClarificationCheck(
                needs_clarification=True,
                missing_fields=["destination", "duration", "budget", "travel_style"],
                follow_up_question="Where would you like to travel, for how many days, and what is your general budget?"
            )

        # If LLM client is configured, run intelligent check
        if self.llm_client.is_configured:
            try:
                raw_check = self.llm_client.check_clarification(query_clean)
                return ClarificationCheck.model_validate(raw_check)
            except Exception:
                # Fallback to local heuristic if API check fails
                pass

        # Heuristic / rule-based fallback check
        q_lower = query_clean.lower()
        has_number_days = any(
            token in q_lower for token in ["day", "days", "week", "weekend", "night", "nights"]
        ) or any(char.isdigit() for char in q_lower)

        # Check for destination signals
        has_destination = len(query_clean.split()) >= 3 and not (
            q_lower.startswith("i want to travel") and len(query_clean.split()) <= 4
        )

        missing = []
        if not has_destination:
            missing.append("destination")
        if not has_number_days:
            missing.append("duration")

        if missing:
            if "destination" in missing and "duration" in missing:
                question = "Where are you dreaming of traveling, and how many days will your trip be?"
            elif "destination" in missing:
                question = "Which city, country, or region would you like to visit?"
            else:
                question = "How many days (or dates) are you planning for this trip?"
            return ClarificationCheck(
                needs_clarification=True,
                missing_fields=missing,
                follow_up_question=question,
                extracted_details={}
            )

        return ClarificationCheck(
            needs_clarification=False,
            missing_fields=[],
            follow_up_question=None,
            extracted_details={"raw_query": user_query}
        )

    def generate_itinerary(
        self,
        user_query: str,
        travel_style: str = "mid_range",
        budget: Optional[float] = None,
        currency: str = "USD",
        duration_days: Optional[int] = None,
        use_cache: bool = True
    ) -> Itinerary:
        """
        Generates and validates an Itinerary, managing caching and budget normalization.
        """
        cache_key = self._generate_cache_key(user_query, travel_style, budget, currency)
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        if not self.llm_client.is_configured:
            # Generate rich realistic mock itinerary when API key is not present
            mock = self.get_mock_itinerary(user_query, travel_style, budget, currency)
            self._cache[cache_key] = mock
            self.save_to_history(mock)
            return mock

        # Call Claude API via LLMClient
        raw_json = self.llm_client.generate_raw_itinerary(
            user_query=user_query,
            travel_style=travel_style,
            budget=budget,
            currency=currency,
            duration_days=duration_days
        )

        # Validate with Pydantic
        try:
            itinerary = Itinerary.model_validate(raw_json)
        except Exception as pydantic_err:
            raise LLMClientError(f"Itinerary data structure validation failed: {str(pydantic_err)}")

        # Ensure currency and stated budget consistency
        itinerary.budget_summary.currency = currency
        if budget is not None:
            itinerary.budget_summary.stated_budget = budget
        itinerary.recalculate_budget()

        # Cache and save
        self._cache[cache_key] = itinerary
        self.save_to_history(itinerary)
        return itinerary

    def edit_itinerary(
        self,
        current_itinerary: Itinerary,
        instruction: str
    ) -> Itinerary:
        """
        Applies a user-requested modification to an existing itinerary.
        """
        if not self.llm_client.is_configured:
            # Mock edit for demo mode
            updated = current_itinerary.model_copy(deep=True)
            if updated.days:
                # Update day 1 or mentioned day
                updated.days[0].afternoon_activity.title = f"Custom: {instruction[:35]}..."
                updated.days[0].afternoon_activity.description = f"Updated as requested: {instruction}"
                updated.days[0].afternoon_activity.insider_tips = "Tailored adjustment based on your feedback."
                updated.recalculate_budget()
            return updated

        raw_current = current_itinerary.model_dump(mode="json")
        updated_raw = self.llm_client.edit_raw_itinerary(raw_current, instruction)

        try:
            updated_itinerary = Itinerary.model_validate(updated_raw)
        except Exception as pydantic_err:
            raise LLMClientError(f"Failed to validate edited itinerary: {str(pydantic_err)}")

        updated_itinerary.recalculate_budget()
        self.save_to_history(updated_itinerary)
        return updated_itinerary

    def save_to_history(self, itinerary: Itinerary):
        """Saves generated itinerary to SQLite database."""
        try:
            conn = sqlite3.connect(self.db_path)
            try:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO trip_history (
                        trip_title, destination, duration_days, travel_style, 
                        total_cost, currency, created_at, itinerary_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        itinerary.trip_title,
                        itinerary.destination,
                        itinerary.duration_days,
                        itinerary.travel_style,
                        itinerary.budget_summary.total_estimated_cost,
                        itinerary.budget_summary.currency,
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        itinerary.model_dump_json()
                    )
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            pass

    def get_trip_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieves past saved trips from SQLite database."""
        try:
            conn = sqlite3.connect(self.db_path)
            try:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT id, trip_title, destination, duration_days, travel_style, total_cost, currency, created_at FROM trip_history ORDER BY id DESC LIMIT ?",
                    (limit,)
                )
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
            finally:
                conn.close()
        except Exception:
            return []

    def load_itinerary_by_id(self, trip_id: int) -> Optional[Itinerary]:
        """Loads a specific past itinerary from SQLite by ID."""
        try:
            conn = sqlite3.connect(self.db_path)
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT itinerary_json FROM trip_history WHERE id = ?", (trip_id,))
                row = cursor.fetchone()
                if row and row[0]:
                    return Itinerary.model_validate_json(row[0])
            finally:
                conn.close()
        except Exception:
            pass
        return None

    def get_mock_itinerary(
        self,
        query: str,
        travel_style: str = "mid_range",
        budget: Optional[float] = 1500.0,
        currency: str = "USD"
    ) -> Itinerary:
        """
        Returns a beautifully detailed mock itinerary tailored for demo and testing.
        """
        q_lower = query.lower()
        if "tokyo" in q_lower or "japan" in q_lower or "kyoto" in q_lower:
            destination = "Kyoto & Tokyo, Japan"
            title = "5-Day Authentic Cultural & Gastronomy Exploration"
        elif "paris" in q_lower or "france" in q_lower:
            destination = "Paris, France"
            title = "4-Day Art, Historic Cafes & Architecture Getaway"
        elif "italy" in q_lower or "rome" in q_lower:
            destination = "Rome & Amalfi, Italy"
            title = "5-Day La Dolce Vita & Coastal Splendor"
        else:
            destination = "Kyoto, Japan"
            title = "5-Day Highlights & Hidden Gems Adventure"

        days = [
            Day(
                day_number=1,
                theme="Historic Heritage & Historic Lanes",
                day_summary="Immerse in ancient shrines, winding stone alleys, and local artisan delicacies.",
                morning_activity=Activity(
                    title="Fushimi Inari-Taisha Torii Gates Hike",
                    description="Climb the famous vibrant red Senbon Torii gates winding up sacred Mount Inari.",
                    time_of_day="morning",
                    duration="2.5 hours",
                    location="Southern Kyoto",
                    estimated_cost=0.0,
                    category=ActivityCategory.SIGHTSEEING,
                    insider_tips="Start at dawn (7:00 AM) to experience the quiet mystical atmosphere with zero crowds."
                ),
                afternoon_activity=Activity(
                    title="Ninenzaka & Sannenzaka Teahouse Stroll",
                    description="Explore preserved wooden merchant houses, ceramic shops, and traditional matcha tasting.",
                    time_of_day="afternoon",
                    duration="3 hours",
                    location="Higashiyama District",
                    estimated_cost=25.0,
                    category=ActivityCategory.CULTURE,
                    insider_tips="Try freshly made warabi mochi at a heritage teahouse."
                ),
                evening_activity=Activity(
                    title="Pontocho Alley Izakaya Dinner",
                    description="Dine in narrow atmospheric alleyways lined with riverside lanterns and regional specialties.",
                    time_of_day="evening",
                    duration="2.5 hours",
                    location="Pontocho, Central Kyoto",
                    estimated_cost=45.0,
                    category=ActivityCategory.FOOD_DINING,
                    insider_tips="Book riverside kawadoko dining in advance during warmer months."
                ),
                estimated_daily_cost=70.0
            ),
            Day(
                day_number=2,
                theme="Bamboo Groves & Riverside Tranquility",
                day_summary="Explore the natural wonders and serene Zen temples of western Arashiyama.",
                morning_activity=Activity(
                    title="Arashiyama Bamboo Forest & Tenryu-ji Temple",
                    description="Wander towering bamboo stalks followed by UNESCO-listed Zen landscape gardens.",
                    time_of_day="morning",
                    duration="3 hours",
                    location="Arashiyama",
                    estimated_cost=8.0,
                    category=ActivityCategory.SIGHTSEEING,
                    insider_tips="Visit the Sogenchi pond garden early for breathtaking mountain reflections."
                ),
                afternoon_activity=Activity(
                    title="Monkey Park Iwatayama & Hozu River Walk",
                    description="Hike up for panoramic valley views followed by an artisanal coffee by Togetsukyo Bridge.",
                    time_of_day="afternoon",
                    duration="2.5 hours",
                    location="Arashiyama Riverside",
                    estimated_cost=12.0,
                    category=ActivityCategory.ADVENTURE,
                    insider_tips="Grab coffee at % Arabica overlooking the emerald river."
                ),
                evening_activity=Activity(
                    title="Traditional Tofu Kaiseki Banquet",
                    description="Savor multi-course delicate yudofu (hot pot tofu) in a secluded garden villa.",
                    time_of_day="evening",
                    duration="2 hours",
                    location="Saga-Arashiyama",
                    estimated_cost=55.0,
                    category=ActivityCategory.FOOD_DINING,
                    insider_tips="Vegetarian-friendly dining with deep culinary roots dating back 400 years."
                ),
                estimated_daily_cost=75.0
            ),
            Day(
                day_number=3,
                theme="Golden Pavilion & Zen Rock Gardens",
                day_summary="Contemplate zen minimalism and wander the famous textile and food markets.",
                morning_activity=Activity(
                    title="Kinkaku-ji (Golden Pavilion) & Ryoan-ji",
                    description="Marvel at the gold-leaf pavilion shimmering over Kyoko-chi pond and the famous 15-rock dry garden.",
                    time_of_day="morning",
                    duration="3 hours",
                    location="Northern Kyoto",
                    estimated_cost=10.0,
                    category=ActivityCategory.CULTURE,
                    insider_tips="Morning sunlight illuminates the top two floors with intense radiance."
                ),
                afternoon_activity=Activity(
                    title="Nishiki Market Street Food Safari",
                    description="Sample tamagoyaki skewers, matcha soft serve, takoyaki, and pickled seasonal delicacies.",
                    time_of_day="afternoon",
                    duration="2.5 hours",
                    location="Nakagyo Ward",
                    estimated_cost=30.0,
                    category=ActivityCategory.SHOPPING,
                    insider_tips="Remember to eat near the stalls where purchased rather than walking through crowds."
                ),
                evening_activity=Activity(
                    title="Gion Lantern Walk & Geisha District Exploration",
                    description="A quiet evening stroll along Shirakawa Canal and Hanamikoji street.",
                    time_of_day="evening",
                    duration="2 hours",
                    location="Gion",
                    estimated_cost=35.0,
                    category=ActivityCategory.ENTERTAINMENT,
                    insider_tips="Always respect private property signs and give space to working geiko/maiko."
                ),
                estimated_daily_cost=75.0
            )
        ]

        stated = budget if budget else 1400.0
        itinerary = Itinerary(
            trip_title=title,
            destination=destination,
            duration_days=len(days),
            travel_style=travel_style,
            best_season_to_visit="Spring (Cherry Blossoms) or Autumn (Foliage)",
            days=days,
            budget_summary=BudgetSummary(
                currency=currency,
                stated_budget=stated,
                total_estimated_cost=980.0,
                breakdown=BudgetCategoryBreakdown(
                    transport=90.0,
                    accommodation=450.0,
                    food=240.0,
                    activities=150.0,
                    miscellaneous=50.0
                ),
                variance=stated - 980.0,
                status="under_budget" if (stated - 980.0) > 0 else "on_track",
                budget_analysis_note="This itinerary fits comfortably within your budget, reserving a great cushion for souvenirs."
            ),
            packing_tips=[
                "Comfortable slip-on walking shoes (temples require shoes off at entrance)",
                "Pocket Wi-Fi device or e-SIM for navigation",
                "Small coin purse for transit cards and temple admission kiosks",
                "Compact power bank for full-day sightseeing"
            ],
            local_customs_advice=[
                "Keep public transit quiet; phone calls on trains are strictly avoided",
                "Tipping is not customary in restaurants or taxis",
                "Carry a small bag for your trash, as street public bins are rare"
            ]
        )
        itinerary.recalculate_budget()
        return itinerary
