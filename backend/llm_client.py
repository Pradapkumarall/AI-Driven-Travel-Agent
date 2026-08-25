"""
Multi-Provider LLM Client Wrapper.
Supports:
1. Google Gemini API (Free Tier via Google AI Studio)
2. Groq API (Free Tier via Groq Console)
3. Anthropic Claude API (Paid / Custom Key)
Handles prompt sending, JSON extraction, error formatting, and retries.
"""

from __future__ import annotations
import os
import json
import re
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv

from backend.constants.prompts import (
    CLARIFICATION_SYSTEM_PROMPT,
    ITINERARY_GENERATION_SYSTEM_PROMPT,
    ITINERARY_RETRY_SYSTEM_PROMPT,
    ITINERARY_EDIT_SYSTEM_PROMPT,
)

load_dotenv()
logger = logging.getLogger(__name__)


class LLMClientError(Exception):
    """Base exception for LLM Client failures."""
    pass


class AuthenticationError(LLMClientError):
    """Raised when the API key is missing or invalid."""
    pass


class LLMClient:
    """
    Multi-provider LLM client supporting Google Gemini (Free), Groq (Free), and Anthropic Claude.
    """

    def __init__(
        self,
        provider: str = "gemini",  # "gemini", "groq", "anthropic"
        api_key: Optional[str] = None,
        model: Optional[str] = None
    ):
        self.provider = provider.lower()
        if api_key is not None:
            self.api_key = api_key.strip()
        else:
            # Resolve API Key from provider-specific env vars
            if self.provider == "gemini":
                self.api_key = (
                    os.getenv("GEMINI_API_KEY") or
                    os.getenv("GOOGLE_API_KEY") or
                    ""
                ).strip()
            elif self.provider == "groq":
                self.api_key = os.getenv("GROQ_API_KEY", "").strip()
            elif self.provider == "anthropic":
                self.api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
            else:
                self.api_key = (
                    os.getenv("GEMINI_API_KEY") or
                    os.getenv("GROQ_API_KEY") or
                    os.getenv("ANTHROPIC_API_KEY") or
                    ""
                ).strip()

        # Set default model per provider
        if model:
            self.model = model
        else:
            if self.provider == "gemini":
                self.model = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
            elif self.provider == "groq":
                self.model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
            elif self.provider == "anthropic":
                self.model = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20241022")
            else:
                self.model = "gemini-3.6-flash"

        self._anthropic_client = None
        self._groq_client = None
        self._gemini_configured = False

    @property
    def is_configured(self) -> bool:
        """Returns True if an API key is available."""
        return bool(self.api_key and len(self.api_key) > 5)

    @staticmethod
    def extract_json(raw_text: str) -> Dict[str, Any]:
        """
        Extracts JSON from text, handling markdown fences, leading/trailing text, and unicode quirks.
        """
        if not raw_text or not raw_text.strip():
            raise ValueError("Received empty response from AI model.")

        text = raw_text.strip()

        # Check for ```json ... ``` or ``` ... ```
        json_fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if json_fence_match:
            candidate = json_fence_match.group(1).strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        # Try to find outer-most curly braces
        brace_match = re.search(r"(\{[\s\S]*\})", text)
        if brace_match:
            candidate = brace_match.group(1).strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

        # Direct parse attempt
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse model response into valid JSON: {str(e)}\nRaw Response:\n{text[:200]}...")

    def _call_gemini(self, system_prompt: str, user_message: str, temperature: float = 0.7) -> str:
        """Calls Google Gemini API (Free tier)."""
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            
            # Map legacy names if any
            model_name = self.model
            if not model_name.startswith("models/") and not model_name.startswith("gemini-"):
                model_name = "gemini-1.5-flash"

            model = genai.GenerativeModel(
                model_name=model_name,
                system_instruction=system_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature,
                    response_mime_type="application/json"
                )
            )
            response = model.generate_content(user_message)
            return response.text
        except Exception as e:
            err_str = str(e)
            if "API_KEY_INVALID" in err_str or "400" in err_str and "key" in err_str.lower():
                raise AuthenticationError(f"Google Gemini API Key is invalid: {err_str}")
            raise LLMClientError(f"Gemini API Error: {err_str}")

    def _call_groq(self, system_prompt: str, user_message: str, temperature: float = 0.7) -> str:
        """Calls Groq API (Free tier)."""
        try:
            from groq import Groq
            if not self._groq_client:
                self._groq_client = Groq(api_key=self.api_key)

            response = self._groq_client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            err_str = str(e)
            if "authentication" in err_str.lower() or "401" in err_str:
                raise AuthenticationError(f"Groq API Key is invalid: {err_str}")
            raise LLMClientError(f"Groq API Error: {err_str}")

    def _call_anthropic(self, system_prompt: str, user_message: str, temperature: float = 0.7) -> str:
        """Calls Anthropic Claude API."""
        try:
            import anthropic
            if not self._anthropic_client:
                self._anthropic_client = anthropic.Anthropic(api_key=self.api_key)

            response = self._anthropic_client.messages.create(
                model=self.model,
                max_tokens=4096,
                temperature=temperature,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_message}
                ]
            )
            return response.content[0].text
        except anthropic.AuthenticationError as e:
            raise AuthenticationError(f"Anthropic Authentication Failed: {str(e)}. Please check your API key.")
        except anthropic.RateLimitError as e:
            raise LLMClientError(f"Anthropic Rate Limit: {str(e)}")
        except Exception as e:
            raise LLMClientError(f"Claude API Error: {str(e)}")

    def call_llm(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.7
    ) -> str:
        """
        Dispatches prompt call to the chosen provider.
        """
        if not self.is_configured:
            raise AuthenticationError(
                f"No API key provided for {self.provider.title()}. Please enter your API key "
                "or switch to Demo Mode."
            )

        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_message, temperature)
        elif self.provider == "groq":
            return self._call_groq(system_prompt, user_message, temperature)
        elif self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_message, temperature)
        else:
            return self._call_gemini(system_prompt, user_message, temperature)

    # Backward compatibility alias
    def call_claude(self, system_prompt: str, user_message: str, temperature: float = 0.7, max_tokens: int = 4000) -> str:
        return self.call_llm(system_prompt, user_message, temperature)

    def check_clarification(self, user_query: str) -> Dict[str, Any]:
        """
        Evaluates whether the user's travel request has enough details.
        """
        prompt = f"Analyze this user travel query:\n\n\"{user_query}\""
        raw = self.call_llm(
            system_prompt=CLARIFICATION_SYSTEM_PROMPT,
            user_message=prompt,
            temperature=0.2
        )
        return self.extract_json(raw)

    def generate_raw_itinerary(
        self,
        user_query: str,
        travel_style: str = "mid_range",
        budget: Optional[float] = None,
        currency: str = "USD",
        duration_days: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Generates itinerary JSON with automatic single retry if parsing fails.
        """
        user_message = f"""
Trip Request: "{user_query}"
Preferred Travel Style: {travel_style}
Target Currency: {currency}
Stated Budget: {f'{currency} {budget}' if budget else 'Flexible / Moderate'}
Duration Hint: {f'{duration_days} days' if duration_days else 'Infer from request'}

Generate the full itinerary conforming strictly to the required JSON schema.
"""
        raw_response = self.call_llm(
            system_prompt=ITINERARY_GENERATION_SYSTEM_PROMPT,
            user_message=user_message,
            temperature=0.7
        )

        try:
            return self.extract_json(raw_response)
        except Exception as first_error:
            logger.warning(f"First JSON parse failed: {first_error}. Attempting retry with repair prompt...")
            retry_prompt = f"""
Original User Request: "{user_query}"
Malformed Response:
{raw_response}

Parsing Error:
{str(first_error)}

Please repair and output strictly valid JSON conforming to the schema.
"""
            retry_raw = self.call_llm(
                system_prompt=ITINERARY_RETRY_SYSTEM_PROMPT,
                user_message=retry_prompt,
                temperature=0.2
            )
            return self.extract_json(retry_raw)

    def edit_raw_itinerary(
        self,
        current_itinerary_json: Dict[str, Any],
        edit_instruction: str
    ) -> Dict[str, Any]:
        """
        Edits an existing itinerary based on user instruction.
        """
        user_message = f"""
Current Itinerary JSON:
{json.dumps(current_itinerary_json, indent=2)}

Requested Change:
"{edit_instruction}"

Please regenerate the complete Itinerary JSON with ONLY the specified changes applied.
"""
        raw_response = self.call_llm(
            system_prompt=ITINERARY_EDIT_SYSTEM_PROMPT,
            user_message=user_message,
            temperature=0.4
        )

        try:
            return self.extract_json(raw_response)
        except Exception as first_error:
            logger.warning(f"Edit JSON parse failed: {first_error}. Retrying...")
            retry_raw = self.call_llm(
                system_prompt=ITINERARY_RETRY_SYSTEM_PROMPT,
                user_message=f"Original Request:\n{user_message}\n\nMalformed Output:\n{raw_response}",
                temperature=0.2
            )
            return self.extract_json(retry_raw)
