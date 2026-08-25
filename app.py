"""
AI-Driven Travel Agent Service - Streamlit Web Application.
Conversational AI trip planner with dynamic itinerary generation, budget analytics, and editing.
Supports Google Gemini (Free), Groq (Free), Anthropic Claude, and Offline Demo Mode.
"""

from __future__ import annotations
import os
import json
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from dotenv import load_dotenv

from backend.models import (
    Itinerary,
    Day,
    Activity,
    ActivityCategory,
    BudgetSummary,
    TravelStyle,
    ClarificationCheck,
)
from backend.llm_client import LLMClient, LLMClientError, AuthenticationError
from backend.itinerary_service import ItineraryService
from backend.multi_agent_service import MultiAgentTravelService

# Initialize environment
load_dotenv()
logger = logging.getLogger(__name__)

# Configure Streamlit page
st.set_page_config(
    page_title="AI Travel Agent | Conversational Trip Planner",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and modern typography
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

h1, h2, h3, h4, .brand-title {
    font-family: 'Outfit', sans-serif;
    letter-spacing: -0.02em;
}

/* Main Container Header */
.main-header {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(59, 130, 246, 0.12) 50%, rgba(139, 92, 246, 0.12) 100%);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 24px 30px;
    margin-bottom: 24px;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1);
    backdrop-filter: blur(10px);
}

.brand-badge {
    background: linear-gradient(90deg, #10B981, #06B6D4);
    color: white;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 4px 10px;
    border-radius: 20px;
    display: inline-block;
    margin-bottom: 8px;
}

/* Activity Cards */
.activity-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 14px;
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.activity-card:hover {
    border-color: rgba(16, 185, 129, 0.4);
    transform: translateY(-2px);
}

.activity-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
}

.period-badge {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
    text-transform: uppercase;
}

.period-morning { background-color: rgba(245, 158, 11, 0.15); color: #F59E0B; }
.period-afternoon { background-color: rgba(59, 130, 246, 0.15); color: #3B82F6; }
.period-evening { background-color: rgba(139, 92, 246, 0.15); color: #A78BFA; }

.cost-pill {
    background: rgba(16, 185, 129, 0.15);
    color: #10B981;
    font-weight: 600;
    font-size: 0.82rem;
    padding: 3px 9px;
    border-radius: 12px;
}

.tip-box {
    background: rgba(245, 158, 11, 0.08);
    border-left: 3px solid #F59E0B;
    padding: 8px 12px;
    border-radius: 0 8px 8px 0;
    font-size: 0.85rem;
    margin-top: 10px;
}

/* Stat Metric Cards */
.metric-box {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 12px;
    padding: 14px 18px;
    text-align: center;
}

.metric-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: #10B981;
    font-family: 'Outfit', sans-serif;
}

.metric-label {
    font-size: 0.8rem;
    color: #9CA3AF;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Status Badges */
.status-under {
    color: #10B981;
    background: rgba(16, 185, 129, 0.15);
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.85rem;
    display: inline-block;
}

.status-over {
    color: #EF4444;
    background: rgba(239, 68, 68, 0.15);
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.85rem;
    display: inline-block;
}

.status-ontrack {
    color: #3B82F6;
    background: rgba(59, 130, 246, 0.15);
    padding: 4px 12px;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.85rem;
    display: inline-block;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# Session state initialization
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 **Welcome to your AI Travel Agent!**\n\n"
                "Tell me about your dream vacation! For example:\n"
                "• *'5 days in Kyoto in November, mid-range budget $1,500, love food and temples'*\n"
                "• *'4 days romantic weekend in Paris, luxury style, art & wine'*\n"
                "• *'1 week family trip to Costa Rica, adventure and wildlife'* "
            )
        }
    ]

if "current_itinerary" not in st.session_state:
    st.session_state.current_itinerary: Optional[Itinerary] = None

if "last_query" not in st.session_state:
    st.session_state.last_query = ""

if "pending_clarification" not in st.session_state:
    st.session_state.pending_clarification: Optional[ClarificationCheck] = None


# Sidebar: AI Provider Settings, Styles, & History
with st.sidebar:
    st.markdown("### 🤖 AI Model Provider")

    provider_choice = st.selectbox(
        "Select AI Provider",
        options=[
            "Google Gemini (Free)",
            "Groq (Free)",
            "Anthropic Claude (Paid)",
            "Offline Demo Mode (100% Free, No Key)"
        ],
        index=0,
        help="Google Gemini & Groq provide 100% free API access with high performance."
    )

    provider_key = "gemini"
    default_env_key = ""
    model_options = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-flash-latest", "gemini-2.5-flash-lite"]
    key_helper = "Get a free key at [Google AI Studio](https://aistudio.google.com/app/apikey)"

    if "Gemini" in provider_choice:
        provider_key = "gemini"
        default_env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        model_options = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-flash-latest", "gemini-2.5-flash-lite"]
        key_helper = "Get your **100% Free** key at: [Google AI Studio](https://aistudio.google.com/app/apikey)"
    elif "Groq" in provider_choice:
        provider_key = "groq"
        default_env_key = os.getenv("GROQ_API_KEY", "")
        model_options = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"]
        key_helper = "Get your **100% Free** key at: [Groq Console](https://console.groq.com/keys)"
    elif "Claude" in provider_choice:
        provider_key = "anthropic"
        default_env_key = os.getenv("ANTHROPIC_API_KEY", "")
        model_options = ["claude-3-5-sonnet-20241022", "claude-3-haiku-20240307", "claude-3-opus-20240229"]
        key_helper = "Get API key at [Anthropic Console](https://console.anthropic.com/)"
    else:
        provider_key = "demo"
        default_env_key = ""
        model_options = ["Built-in Offline Engine"]
        key_helper = "Runs offline with zero external API calls."

    if provider_key != "demo":
        user_api_key = st.text_input(
            f"{provider_choice.split(' ')[0]} API Key",
            value=default_env_key,
            type="password",
            help="Reads from .env file by default or enter here."
        )
        st.caption(key_helper)
        
        if user_api_key and len(user_api_key) > 5:
            st.success(f"🟢 {provider_choice.split(' ')[0]} Connected", icon="✅")
        else:
            st.info("ℹ️ Enter key or use Demo Mode", icon="🔑")
    else:
        user_api_key = ""
        st.success("🟢 Demo Mode Ready (100% Free)", icon="✨")

    model_choice = st.selectbox("Model", options=model_options, index=0)

    arch_mode = st.radio(
        "Agent Architecture",
        options=["🤖 3-Agent Sequential Team", "⚡ Single Fast LLM"],
        index=0,
        help="3-Agent mode uses specialized Itinerary Builder, Budget Tracker, and Local Guide agents."
    )

    st.markdown("---")
    st.markdown("### ⚙️ Trip Preferences")

    travel_style = st.selectbox(
        "Travel Style",
        options=[
            "Mid-Range (Comfort & Culture)",
            "Budget / Backpacker",
            "Luxury & Exclusive",
            "Family & Kids",
            "Solo Explorer",
            "Adventure & Active",
            "Relaxed & Wellness",
            "Foodie & Culinary"
        ],
        index=0
    )

    currency = st.selectbox(
        "Currency",
        options=["USD ($)", "EUR (€)", "GBP (£)", "JPY (¥)", "CAD ($)", "AUD ($)", "INR (₹)"],
        index=0
    )
    currency_code = currency.split(" ")[0]

    budget_input = st.number_input(
        f"Stated Budget ({currency_code})",
        min_value=0.0,
        value=1500.0,
        step=100.0,
        help="Optional spending limit to evaluate against estimated costs."
    )

    st.markdown("---")
    st.markdown("### 💡 Quick Trip Starters")
    starter_prompts = [
        "🇯🇵 5 Days in Kyoto (Food, Temples & Matcha)",
        "🇫🇷 4 Days in Paris (Art, Cafes & Architecture)",
        "🇮🇹 5 Days in Rome & Amalfi (History & Coast)",
        "🇨🇷 7 Days in Costa Rica (Rainforest & Wildlife)"
    ]

    for starter in starter_prompts:
        if st.button(starter, use_container_width=True):
            st.session_state.starter_selected = starter

    st.markdown("---")
    st.markdown("### 📜 Past Itineraries")
    
    # Initialize service
    actual_api_key = user_api_key if provider_key != "demo" else ""
    llm_client = LLMClient(provider=provider_key, api_key=actual_api_key, model=model_choice)
    itinerary_service = ItineraryService(llm_client=llm_client)

    history = itinerary_service.get_trip_history(limit=5)
    if history:
        for item in history:
            col_hist_a, col_hist_b = st.columns([3, 1])
            with col_hist_a:
                st.caption(f"**{item['destination']}** ({item['duration_days']}d)")
                st.caption(f"{item['currency']} {item['total_cost']:,.0f} • {item['created_at'][:10]}")
            with col_hist_b:
                if st.button("Load", key=f"hist_{item['id']}"):
                    loaded = itinerary_service.load_itinerary_by_id(item["id"])
                    if loaded:
                        st.session_state.current_itinerary = loaded
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"Loaded past itinerary: **{loaded.trip_title}**"
                        })
                        st.rerun()
    else:
        st.caption("No past itineraries saved yet.")

    st.markdown("---")
    if st.button("🔄 New Trip / Reset Chat", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Ready for your next adventure! Where would you like to go?"
            }
        ]
        st.session_state.current_itinerary = None
        st.session_state.pending_clarification = None
        st.rerun()


# Top Brand Header
st.markdown("""
<div class="main-header">
    <div class="brand-badge">Free Multi-Provider AI (Gemini • Groq • Claude)</div>
    <h1 style="margin: 0; font-size: 2.2rem; font-weight: 700;">✈️ AI-Driven Travel Agent</h1>
    <p style="margin: 6px 0 0 0; color: #9CA3AF; font-size: 1.05rem;">
        Conversational trip planning with intelligent day-by-day scheduling and dynamic budget analytics.
    </p>
</div>
""", unsafe_allow_html=True)


# Layout: Chat & Controls (Left 42%) and Rendered Itinerary + Budget (Right 58%)
col_chat, col_display = st.columns([0.42, 0.58], gap="large")


# Helper function to plot budget chart
def render_budget_chart(budget_summary: BudgetSummary):
    breakdown = budget_summary.breakdown
    categories = ["Accommodation", "Food & Dining", "Activities", "Transportation", "Miscellaneous"]
    values = [
        breakdown.accommodation,
        breakdown.food,
        breakdown.activities,
        breakdown.transport,
        breakdown.miscellaneous
    ]
    colors = ["#3B82F6", "#F59E0B", "#10B981", "#8B5CF6", "#6B7280"]

    fig = go.Figure(data=[go.Pie(
        labels=categories,
        values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="#1E293B", width=2)),
        textinfo='label+percent',
        hoverinfo='label+value+percent',
        textfont_size=11,
    )])

    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        margin=dict(t=10, b=10, l=10, r=10),
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0")
    )
    return fig


# Chat interaction column
with col_chat:
    st.subheader("💬 Trip Concierge Chat")

    # Display chat history
    chat_container = st.container(height=520)
    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # Chat Input handling
    prompt_from_starter = None
    if "starter_selected" in st.session_state:
        prompt_from_starter = st.session_state.pop("starter_selected")

    user_input = st.chat_input("Describe your trip (destination, days, budget, vibe)...")
    active_prompt = prompt_from_starter or user_input

    if active_prompt:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": active_prompt})

        # Check if user is asking to edit an existing itinerary
        is_edit_request = bool(
            st.session_state.current_itinerary and any(
                keyword in active_prompt.lower()
                for keyword in ["swap", "change", "replace", "make it cheaper", "make it luxury", "modify", "remove", "add to day", "day 1", "day 2", "day 3"]
            )
        )

        with st.spinner("🤖 Consulting travel database & planning..."):
            try:
                if is_edit_request and st.session_state.current_itinerary:
                    # Apply partial edit
                    updated_itinerary = itinerary_service.edit_itinerary(
                        st.session_state.current_itinerary,
                        active_prompt
                    )
                    st.session_state.current_itinerary = updated_itinerary
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": f"✨ **Itinerary Updated!** I have modified your plan according to: *\"{active_prompt}\"*. Check out the updated schedule on the right!"
                    })
                    st.rerun()

                else:
                    # Check for missing details / clarification
                    clarification = itinerary_service.check_clarification_needed(active_prompt)

                    if clarification.needs_clarification and clarification.follow_up_question:
                        st.session_state.pending_clarification = clarification
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"🤔 {clarification.follow_up_question}"
                        })
                        st.rerun()

                    style_key = travel_style.split(" ")[0].lower()
                    
                    if "3-Agent" in arch_mode:
                        multi_agent = MultiAgentTravelService(llm_client=llm_client)
                        with st.status("🤖 Multi-Agent Team Orchestrating Trip...", expanded=True) as agent_status:
                            def on_step(agent_name, message):
                                st.write(f"**[{agent_name}]**: {message}")

                            itinerary = multi_agent.run_sequential_pipeline(
                                destination=active_prompt,
                                duration_days=5,
                                travel_style=style_key,
                                budget=budget_input if budget_input > 0 else None,
                                currency=currency_code,
                                step_callback=on_step
                            )
                            agent_status.update(label="✅ All 3 Agents Finished Successfully!", state="complete", expanded=False)
                        
                        itinerary_service.save_to_history(itinerary)
                    else:
                        itinerary = itinerary_service.generate_itinerary(
                            user_query=active_prompt,
                            travel_style=style_key,
                            budget=budget_input if budget_input > 0 else None,
                            currency=currency_code
                        )

                    st.session_state.current_itinerary = itinerary
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": (
                            f"🎉 **Your customized trip to {itinerary.destination} is ready!**\n\n"
                            f"**{itinerary.trip_title}** ({itinerary.duration_days} Days)\n"
                            f"Total Estimated Cost: **{itinerary.budget_summary.currency} {itinerary.budget_summary.total_estimated_cost:,.2f}**\n\n"
                            f"Explore the day-by-day cards on the right. You can ask me to tweak any activity or budget item anytime!"
                        )
                    })
                    st.rerun()

            except AuthenticationError as auth_err:
                st.error(f"⚠️ {str(auth_err)}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ **API Key Required**: {str(auth_err)}"
                })
            except LLMClientError as llm_err:
                st.error(f"⚠️ Service error: {str(llm_err)}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"⚠️ I encountered an error: {str(llm_err)}. Please try rephrasing your request."
                })
            except Exception as e:
                logger.exception("Unexpected error in UI")
                st.error(f"⚠️ Unexpected error: {str(e)}")


# Rendered Itinerary and Budget Display Column
with col_display:
    itinerary = st.session_state.current_itinerary

    if not itinerary:
        st.markdown("""
        <div style="text-align: center; padding: 60px 20px; border: 2px dashed rgba(255,255,255,0.1); border-radius: 16px;">
            <div style="font-size: 3.5rem; margin-bottom: 12px;">🗺️</div>
            <h3 style="margin-bottom: 8px;">No Itinerary Generated Yet</h3>
            <p style="color: #9CA3AF; max-width: 420px; margin: 0 auto 20px auto;">
                Describe your dream trip in the chat or pick a quick starter prompt from the sidebar to generate a complete personalized day-by-day itinerary with budget estimation!
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Trip Header
        st.markdown(f"""
        <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 14px; padding: 20px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap;">
                <div>
                    <span class="period-badge period-morning">{itinerary.duration_days} Days Plan</span>
                    <span class="period-badge period-afternoon" style="margin-left: 6px;">{itinerary.travel_style.title()} Style</span>
                    <h2 style="margin: 8px 0 4px 0; font-size: 1.6rem;">{itinerary.trip_title}</h2>
                    <p style="margin: 0; color: #9CA3AF; font-size: 0.9rem;">📍 {itinerary.destination} {f'• 🌤️ Best Season: {itinerary.best_season_to_visit}' if itinerary.best_season_to_visit else ''}</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Tabs for Itinerary, Budget Analytics, Tips & Export
        tab_days, tab_budget, tab_tips, tab_export = st.tabs([
            "📅 Day-by-Day Plan",
            "💰 Budget & Costs",
            "🎒 Travel Tips & Culture",
            "📥 Export & Share"
        ])

        with tab_days:
            # Render expandable cards for each day
            for day in itinerary.days:
                with st.expander(f"📍 Day {day.day_number}: {day.theme} — ({itinerary.budget_summary.currency} {day.estimated_daily_cost:.2f})", expanded=(day.day_number == 1)):
                    if day.day_summary:
                        st.markdown(f"*{day.day_summary}*")
                        st.markdown("---")

                    activities = [
                        ("Morning", "period-morning", "🌅", day.morning_activity),
                        ("Afternoon", "period-afternoon", "☀️", day.afternoon_activity),
                        ("Evening", "period-evening", "🌙", day.evening_activity),
                    ]

                    for period_label, badge_class, icon, act in activities:
                        cost_display = f"{itinerary.budget_summary.currency} {act.estimated_cost:.2f}" if act.estimated_cost > 0 else "Free"
                        
                        st.markdown(f"""
                        <div class="activity-card">
                            <div class="activity-header">
                                <div>
                                    <span class="period-badge {badge_class}">{icon} {period_label}</span>
                                    <strong style="margin-left: 8px; font-size: 1.05rem;">{act.title}</strong>
                                </div>
                                <span class="cost-pill">{cost_display}</span>
                            </div>
                            <p style="margin: 6px 0; font-size: 0.92rem; color: #D1D5DB;">{act.description}</p>
                            <div style="font-size: 0.82rem; color: #9CA3AF; display: flex; gap: 16px; margin-top: 6px;">
                                <span>📍 {act.location}</span>
                                <span>⏱️ {act.duration}</span>
                                <span>🏷️ {act.category.value.replace('_', ' ').title()}</span>
                            </div>
                            {f'<div class="tip-box">💡 <strong>Insider Tip:</strong> {act.insider_tips}</div>' if act.insider_tips else ''}
                        </div>
                        """, unsafe_allow_html=True)

                    # Quick Day Edit Trigger
                    col_edit_txt, col_edit_btn = st.columns([4, 1])
                    with col_edit_txt:
                        custom_edit = st.text_input(
                            f"Tweak Day {day.day_number}",
                            placeholder=f"e.g. 'Swap Day {day.day_number} afternoon for an art gallery'",
                            key=f"edit_input_{day.day_number}",
                            label_visibility="collapsed"
                        )
                    with col_edit_btn:
                        if st.button("Apply", key=f"btn_edit_{day.day_number}"):
                            if custom_edit:
                                with st.spinner("Applying update..."):
                                    updated = itinerary_service.edit_itinerary(itinerary, custom_edit)
                                    st.session_state.current_itinerary = updated
                                    st.rerun()

        with tab_budget:
            bs = itinerary.budget_summary
            st.markdown("### 📊 Budget Analysis & Cost Breakdown")

            # Status and Metrics Row
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Stated Budget</div>
                    <div class="metric-value">{f"{bs.currency} {bs.stated_budget:,.0f}" if bs.stated_budget else "Flexible"}</div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Estimated Total</div>
                    <div class="metric-value">{bs.currency} {bs.total_estimated_cost:,.0f}</div>
                </div>
                """, unsafe_allow_html=True)
            with m3:
                variance_val = bs.variance if bs.variance is not None else 0
                var_color = "#10B981" if variance_val >= 0 else "#EF4444"
                var_sign = "+" if variance_val > 0 else ""
                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Budget Variance</div>
                    <div class="metric-value" style="color: {var_color};">{var_sign}{bs.currency} {variance_val:,.0f}</div>
                </div>
                """, unsafe_allow_html=True)
            with m4:
                status_html = '<span class="status-ontrack">On Track</span>'
                if bs.status == "under_budget":
                    status_html = '<span class="status-under">Under Budget</span>'
                elif bs.status == "over_budget":
                    status_html = '<span class="status-over">Over Budget</span>'

                st.markdown(f"""
                <div class="metric-box">
                    <div class="metric-label">Status</div>
                    <div style="margin-top: 6px;">{status_html}</div>
                </div>
                """, unsafe_allow_html=True)

            if bs.budget_analysis_note:
                st.info(f"💡 **AI Budget Insight:** {bs.budget_analysis_note}")

            # Plotly Donut Chart
            st.plotly_chart(render_budget_chart(bs), use_container_width=True)

            # Detailed Table
            table_data = {
                "Category": ["🏨 Accommodation", "🍽️ Food & Dining", "🎟️ Activities & Attractions", "🚆 Local Transportation", "🛍️ Miscellaneous & Buffer"],
                f"Estimated ({bs.currency})": [
                    f"{bs.breakdown.accommodation:,.2f}",
                    f"{bs.breakdown.food:,.2f}",
                    f"{bs.breakdown.activities:,.2f}",
                    f"{bs.breakdown.transport:,.2f}",
                    f"{bs.breakdown.miscellaneous:,.2f}"
                ],
                "Share of Budget": [
                    f"{(bs.breakdown.accommodation / max(1, bs.total_estimated_cost)) * 100:.1f}%",
                    f"{(bs.breakdown.food / max(1, bs.total_estimated_cost)) * 100:.1f}%",
                    f"{(bs.breakdown.activities / max(1, bs.total_estimated_cost)) * 100:.1f}%",
                    f"{(bs.breakdown.transport / max(1, bs.total_estimated_cost)) * 100:.1f}%",
                    f"{(bs.breakdown.miscellaneous / max(1, bs.total_estimated_cost)) * 100:.1f}%"
                ]
            }
            st.table(pd.DataFrame(table_data))

        with tab_tips:
            col_pack, col_customs = st.columns(2)
            with col_pack:
                st.markdown("#### 🎒 Essential Packing Checklist")
                if itinerary.packing_tips:
                    for tip in itinerary.packing_tips:
                        st.checkbox(tip, key=f"pack_{tip[:20]}")
                else:
                    st.caption("Standard travel essentials recommended.")

            with col_customs:
                st.markdown("#### 🏯 Local Customs & Etiquette")
                if itinerary.local_customs_advice:
                    for advice in itinerary.local_customs_advice:
                        st.markdown(f"• {advice}")
                else:
                    st.caption("Be mindful of local cultural traditions and courtesy.")

        with tab_export:
            st.markdown("### 📥 Download & Share Itinerary")
            md_content = itinerary.to_markdown()
            json_content = itinerary.model_dump_json(indent=2)

            col_dl_md, col_dl_json = st.columns(2)
            with col_dl_md:
                st.download_button(
                    label="📄 Download Markdown (.md)",
                    data=md_content,
                    file_name=f"Itinerary_{itinerary.destination.replace(' ', '_')}.md",
                    mime="text/markdown",
                    use_container_width=True
                )
            with col_dl_json:
                st.download_button(
                    label="📦 Download JSON (.json)",
                    data=json_content,
                    file_name=f"Itinerary_{itinerary.destination.replace(' ', '_')}.json",
                    mime="application/json",
                    use_container_width=True
                )

            with st.expander("👁️ Preview Raw Markdown Text"):
                st.code(md_content, language="markdown")
