"""
LLM Client Wrapper for Anthropic Claude API.
Handles API authentication, prompt sending, JSON extraction, error formatting, and retries.
"""

from __future__ import annotations
import os
import json
import re
import logging
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import anthropic

from backend.constants.prompts import (
    CLARIFICATION_SYSTEM_PROMPT,
    ITINERARY_GENERATION_SYSTEM_PROMPT,
    ITINERARY_RETRY_SYSTEM_PROMPT,
    ITINERARY_EDIT_SYSTEM_PROMPT,
)

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20241022")


class LLMClientError(Exception):
    """Base exception for LLM Client failures."""
    pass


class AuthenticationError(LLMClientError):
    """Raised when the API key is missing or invalid."""
    pass


class LLMClient:
    """
    Anthropic Claude API client with built-in retry and JSON extraction.
    """

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "").strip()
        self.model = model or DEFAULT_MODEL
        self._client: Optional[anthropic.Anthropic] = None

        if self.api_key:
            try:
                self._client = anthropic.Anthropic(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Could not initialize Anthropic client: {e}")

    @property
    def is_configured(self) -> bool:
        """Returns True if an API key is available."""
        return bool(self.api_key and len(self.api_key) > 5)

    def _get_client(self) -> anthropic.Anthropic:
        if not self._client:
            if not self.api_key:
                raise AuthenticationError(
                    "Anthropic API key is not configured. Please add your key to the .env file "
                    "or enter it in the sidebar settings."
                )
            self._client = anthropic.Anthropic(api_key=self.api_key)
        return self._client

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

    def call_claude(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float = 0.7,
        max_tokens: int = 4000
    ) -> str:
        """
        Makes a single API call to Claude.
        """
        client = self._get_client()
        try:
            response = client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_message}
                ]
            )
            # Anthropic response content is a list of TextBlock
            return response.content[0].text
        except anthropic.AuthenticationError as e:
            raise AuthenticationError(f"Anthropic Authentication Failed: {str(e)}. Please check your API key.")
        except anthropic.RateLimitError as e:
            raise LLMClientError(f"Anthropic API Rate limit exceeded: {str(e)}. Please wait a moment and try again.")
        except anthropic.APIConnectionError as e:
            raise LLMClientError(f"Network error connecting to Anthropic API: {str(e)}. Check your internet connection.")
        except anthropic.BadRequestError as e:
            raise LLMClientError(f"Invalid request to Anthropic API: {str(e)}")
        except Exception as e:
            raise LLMClientError(f"Unexpected error during Claude API call: {str(e)}")

    def check_clarification(self, user_query: str) -> Dict[str, Any]:
        """
        Evaluates whether the user's travel request has enough details.
        """
        prompt = f"Analyze this user travel query:\n\n\"{user_query}\""
        raw = self.call_claude(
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
        raw_response = self.call_claude(
            system_prompt=ITINERARY_GENERATION_SYSTEM_PROMPT,
            user_message=user_message,
            temperature=0.7,
            max_tokens=4096
        )

        try:
            return self.extract_json(raw_response)
        except Exception as first_error:
            logger.warning(f"First JSON parse failed: {first_error}. Attempting retry with stricter repair prompt...")
            # Retry with stricter system prompt
            retry_prompt = f"""
Original User Request: "{user_query}"
Malformed Response:
{raw_response}

Parsing Error:
{str(first_error)}

Please repair and output strictly valid JSON conforming to the schema.
"""
            retry_raw = self.call_claude(
                system_prompt=ITINERARY_RETRY_SYSTEM_PROMPT,
                user_message=retry_prompt,
                temperature=0.2,
                max_tokens=4096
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
        raw_response = self.call_claude(
            system_prompt=ITINERARY_EDIT_SYSTEM_PROMPT,
            user_message=user_message,
            temperature=0.5,
            max_tokens=4096
        )

        try:
            return self.extract_json(raw_response)
        except Exception as first_error:
            logger.warning(f"Edit JSON parse failed: {first_error}. Retrying...")
            retry_raw = self.call_claude(
                system_prompt=ITINERARY_RETRY_SYSTEM_PROMPT,
                user_message=f"Original Request:\n{user_message}\n\nMalformed Output:\n{raw_response}",
                temperature=0.2,
                max_tokens=4096
            )
            return self.extract_json(retry_raw)
