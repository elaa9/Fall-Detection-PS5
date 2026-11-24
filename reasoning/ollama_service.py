"""
Ollama Service Integration.
Communicates with locally hosted Ollama API to run Qwen 3.5 reasoning.
Handles model discovery, JSON formatting, timeout resilience, and offline fallback.
"""

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

from core.config import OllamaConfig
from core.telemetry import FallDetectionEvent, LLMIncidentAnalysis
from reasoning.prompts import SYSTEM_PROMPT, format_fall_analysis_prompt

logger = logging.getLogger(__name__)


class OllamaService:
    """Interface to local Ollama instance running Qwen 3.5."""

    def __init__(self, config: Optional[OllamaConfig] = None):
        self.cfg = config or OllamaConfig()
        self.base_url = self.cfg.base_url.rstrip("/")
        self._cached_available: Optional[bool] = None
        self._cached_models: List[str] = []
        self._selected_model: Optional[str] = None
        self._last_check_t: float = 0.0

    def check_connection(self, force: bool = False) -> Tuple[bool, List[str], Optional[str]]:
        """
        Verifies if Ollama is running and discovers available models.
        
        Returns:
            Tuple of (is_connected, list_of_models, selected_qwen_model).
        """
        now = time.time()
        if not force and (now - self._last_check_t < 10.0) and self._cached_available is not None:
            return self._cached_available, self._cached_models, self._selected_model

        self._last_check_t = now
        url = f"{self.base_url}/api/tags"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    models = [m.get("name", "") for m in data.get("models", [])]
                    self._cached_available = True
                    self._cached_models = models
                    self._selected_model = self._select_best_qwen_model(models)
                    return True, models, self._selected_model
        except Exception as e:
            logger.debug("Ollama is not currently reachable at %s: %s", self.base_url, e)

        self._cached_available = False
        self._cached_models = []
        self._selected_model = None
        return False, [], None

    def _select_best_qwen_model(self, available_models: List[str]) -> str:
        """Selects the best available Qwen model from installed Ollama models."""
        # 1. Exact priority match
        for preferred in self.cfg.preferred_models:
            for avail in available_models:
                if preferred.lower() == avail.lower() or avail.lower().startswith(preferred.lower()):
                    return avail

        # 2. Substring match for any Qwen variant
        for avail in available_models:
            if "qwen" in avail.lower():
                return avail

        # 3. If any model is available, use the first one
        if available_models:
            return available_models[0]

        return self.cfg.fallback_model

    def analyze_event(
        self,
        event: FallDetectionEvent,
        model_override: Optional[str] = None,
    ) -> LLMIncidentAnalysis:
        """
        Dispatches structured event to Qwen 3.5 on Ollama.
        Falls back to local rule-based heuristic analysis if Ollama is offline.
        """
        start_t = time.time()
        is_connected, available_models, selected_model = self.check_connection()
        model_name = model_override or selected_model or self.cfg.fallback_model

        if not is_connected or not self.cfg.enabled:
            return self._generate_fallback_analysis(
                event=event,
                duration=time.time() - start_t,
                reason="Ollama service is currently offline or unreachable at " + self.base_url,
            )

        prompt = format_fall_analysis_prompt(event)
        
        # Call Ollama /api/chat with format="json"
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.cfg.temperature,
                "num_predict": self.cfg.max_tokens,
            },
        }

        try:
            req_data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=req_data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.cfg.api_timeout_s) as resp:
                if resp.status == 200:
                    raw_text = resp.read().decode("utf-8")
                    resp_json = json.loads(raw_text)
                    content = resp_json.get("message", {}).get("content", "")
                    duration = time.time() - start_t
                    return self._parse_llm_json_response(
                        event=event,
                        content=content,
                        model_name=model_name,
                        duration=duration,
                    )
        except Exception as e:
            logger.warning("Error querying Ollama (%s). Using fallback: %s", model_name, e)
            return self._generate_fallback_analysis(
                event=event,
                duration=time.time() - start_t,
                reason=f"Ollama call failed ({e}). Fallback assessment applied.",
            )

        return self._generate_fallback_analysis(
            event=event,
            duration=time.time() - start_t,
            reason="Empty response from LLM",
        )

    def _parse_llm_json_response(
        self,
        event: FallDetectionEvent,
        content: str,
        model_name: str,
        duration: float,
    ) -> LLMIncidentAnalysis:
        """Parses and validates the JSON output returned by Qwen."""
        try:
            # Strip markdown code blocks if the model wrapped them
            cleaned = re.sub(r"^```json\s*", "", content.strip(), flags=re.MULTILINE)
            cleaned = re.sub(r"```$", "", cleaned.strip(), flags=re.MULTILINE).strip()
            data = json.loads(cleaned)

            classification = str(data.get("classification", "possible_fall"))
            risk_level = str(data.get("risk_level", "medium")).lower()
            fall_prob = float(data.get("fall_probability_assessed", event.fall_score))
            reasoning = str(data.get("reasoning", "Kinematic patterns suggest a fall incident."))
            alt_explanations = data.get("alternative_explanations", [])
            if isinstance(alt_explanations, str):
                alt_explanations = [alt_explanations]
            rec_action = str(
                data.get(
                    "recommended_action",
                    "Conduct human verification of the monitored individual.",
                )
            )
            requires_human = bool(data.get("requires_human_verification", True))

            return LLMIncidentAnalysis(
                event_id=event.event_id,
                track_id=event.track_id,
                classification=classification,
                risk_level=risk_level,
                fall_probability_assessed=round(fall_prob, 2),
                reasoning=reasoning,
                alternative_explanations=alt_explanations,
                recommended_action=rec_action,
                requires_human_verification=requires_human,
                model_name=model_name,
                inference_duration_s=round(duration, 2),
                raw_llm_response=content,
                status="COMPLETED",
            )
        except Exception as parse_err:
            logger.error("Failed to parse Qwen JSON response: %s\nRaw: %s", parse_err, content)
            return self._generate_fallback_analysis(
                event=event,
                duration=duration,
                reason=f"JSON parsing error from LLM response ({parse_err}).",
            )

    def _generate_fallback_analysis(
        self,
        event: FallDetectionEvent,
        duration: float,
        reason: str = "",
    ) -> LLMIncidentAnalysis:
        """
        Deterministic, rule-grounded fallback analysis when Ollama is offline.
        Ensures the system never fails or produces blanks.
        """
        # Determine risk and classification from computer vision metrics
        if event.fall_score >= 0.80 and event.ground_position_duration >= 2.0:
            classification = "confirmed_fall"
            risk_level = "critical" if event.ground_position_duration >= 4.0 else "high"
            requires_human = True
            reasoning = (
                f"Individual (ID {event.track_id}) exhibited a sudden downward displacement "
                f"({event.vertical_displacement_ratio:.2f}x height) transitioning to a sustained horizontal "
                f"posture for {event.ground_position_duration:.1f}s with minimal movement. "
                f"Kinematics match an accidental fall."
            )
            alt = [
                "Sudden collapse or medical episode",
                "Fast intentional floor exercise with immediate pause",
            ]
            action = "Dispatch immediate physical verification to the monitored individual."
        elif event.fall_score >= 0.50:
            classification = "possible_fall"
            risk_level = "medium"
            requires_human = True
            reasoning = (
                f"Moderate fall probability ({event.fall_score:.2f}) detected for ID {event.track_id}. "
                f"Posture transition to horizontal occurred, but velocity or keypoint clarity was borderline. "
                f"Prolonged ground time ({event.ground_position_duration:.1f}s) warrants inspection."
            )
            alt = [
                "Intentional lying down on floor/mat",
                "Bending down or reaching under low furniture",
            ]
            action = "Perform remote audio or video check; inspect if person does not stand up within 15 seconds."
        else:
            classification = "controlled_lying"
            risk_level = "low"
            requires_human = False
            reasoning = (
                f"Kinematic transition for ID {event.track_id} exhibits low drop velocity. "
                f"Likely a controlled movement to the floor or resting position."
            )
            alt = ["Intentional resting", "Sitting or kneeling down"]
            action = "Continue standard monitoring."

        if reason:
            reasoning += f" [System Note: {reason}]"

        return LLMIncidentAnalysis(
            event_id=event.event_id,
            track_id=event.track_id,
            classification=classification,
            risk_level=risk_level,
            fall_probability_assessed=event.fall_score,
            reasoning=reasoning,
            alternative_explanations=alt,
            recommended_action=action,
            requires_human_verification=requires_human,
            model_name="deterministic_cv_fallback",
            inference_duration_s=round(duration, 2),
            raw_llm_response="",
            status="FALLBACK",
        )
