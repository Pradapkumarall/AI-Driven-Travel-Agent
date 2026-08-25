# ✈️ AI-Driven Travel Agent Service

An intelligent, conversational AI trip-planning assistant built with **Streamlit**, **Anthropic Claude API**, and **Pydantic v2**. The application crafts personalized day-by-day travel itineraries, computes realistic categorized budget estimates with interactive **Plotly** visualizations, and supports dynamic conversational itinerary editing.

---

## 🌟 Key Features

1. **💬 Conversational Input & Proactive Clarification**:
   - Natural language trip query input (`st.chat_message` & `st.chat_input`).
   - Analyzes user requests for completeness (destination, dates/duration, budget, style). If key details are missing, the assistant asks a brief follow-up question before generating a plan.

2. **📅 Dynamic Day-by-Day Itinerary Generation**:
   - Structured JSON schema enforcement with **Pydantic v2** data models.
   - Automatic single-retry logic if raw LLM response fails validation.
   - Rendered as expandable, visually styled cards (`st.expander`) with time-of-day badges, durations, locations, costs, and local insider tips.

3. **💰 Cost Estimation & Budget Analytics**:
   - Aggregates activity costs, dining, local transit, and daily accommodation.
   - Interactive **Plotly donut chart** and numeric breakdown table.
   - Real-time comparison against the user's stated budget, highlighting **Under Budget**, **On Track**, or **Over Budget** statuses with AI insights.

4. **✨ Personalized Travel Styles & Interactive Editing**:
   - Adapts tone and activity suggestions based on travel styles (Budget/Backpacker, Mid-range, Luxury, Family, Solo, Adventure, Relaxed).
   - In-session editing: ask to *"swap Day 2 afternoon activity for a cooking class"* or *"make it cheaper"* and the backend updates only that part while preserving the rest of the schedule.

5. **📜 Trip History & Export**:
   - Built-in SQLite history tracking of past generated itineraries with 1-click restore.
   - 1-click export to Markdown (`.md`) and JSON (`.json`).
   - Seamless **Demo/Mock Mode** if running without an API key.

---

## 🏗️ Architecture & Data Flow

```mermaid
flowchart TD
    UserInput["User Natural Language Input / Chat / Edits"] --> StreamlitUI["Streamlit UI (app.py)"]
    StreamlitUI --> SessionState["Session State & Cache Manager"]
    SessionState --> ItineraryService["ItineraryService (backend/itinerary_service.py)"]
    ItineraryService --> ClarificationCheck{"Missing Key Details?"}
    ClarificationCheck -- Yes --> FollowUpPrompt["Follow-up Question Prompt"]
    FollowUpPrompt --> LLMClient["LLMClient (backend/llm_client.py)"]
    ClarificationCheck -- No --> ItineraryGen["Itinerary Generation Prompt"]
    ItineraryGen --> LLMClient
    LLMClient --> AnthropicAPI["Anthropic Claude API (official SDK)"]
    AnthropicAPI --> ResponseParser["JSON Extraction & Pydantic Validation (backend/models.py)"]
    ResponseParser -- Fails --> RetryPrompt["Retry with Stricter System Prompt"]
    RetryPrompt --> LLMClient
    ResponseParser -- Success --> BudgetCalc["Budget Calculation & Analysis"]
    BudgetCalc --> RenderUI["Render Day-by-Day Cards + Plotly Budget Chart in UI"]
```

---

## 📁 Project Structure

```text
TravelAgent/
├── app.py                      # Streamlit entry point & interactive UI layer
├── backend/
│   ├── __init__.py
│   ├── models.py               # Pydantic schemas (Itinerary, Day, Activity, BudgetSummary)
│   ├── prompts.py              # System prompts & JSON schemas
│   ├── llm_client.py           # Anthropic Claude API wrapper, JSON parser & retries
│   ├── itinerary_service.py    # Orchestration: prompts, LLM calls, validation, cache & history
│   └── constants/
│       ├── __init__.py
│       └── prompts.py
├── tests/
│   ├── __init__.py
│   ├── test_models.py          # Pydantic schema validation tests
│   └── test_itinerary_service.py # LLM client, caching, budget & service tests
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI workflow
├── requirements.txt            # Python dependencies
├── .env.example                # Example environment variables template
├── .gitignore                  # Git ignore rules
└── README.md                   # Setup guide and documentation
```

---

## 🚀 Quickstart & Local Setup

### 1. Clone the Repository & Navigate to Directory
```bash
git clone <repo-url>
cd TravelAgent
```

### 2. Create and Activate a Virtual Environment
```bash
# On Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the `.env.example` file to `.env`:
```bash
cp .env.example .env
```
Edit `.env` and provide your Anthropic API Key:
```env
ANTHROPIC_API_KEY=sk-ant-api03-...
CLAUDE_MODEL=claude-3-5-sonnet-20241022
```
> **Note**: You can get an API key at [console.anthropic.com](https://console.anthropic.com/). If you don't have an API key right away, you can still run the application in **Demo Mode** or enter your key directly into the sidebar at runtime.

### 5. Launch the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Running Automated Tests

Run the test suite with `pytest`:
```bash
pytest -v tests/
```

All 17 tests validate Pydantic models, JSON extraction edge-cases, LLM retry mechanisms, clarification checks, and history persistence.
