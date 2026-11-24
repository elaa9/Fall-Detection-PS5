"""
Asynchronous Background Analyst.
Manages a thread-safe event queue and background daemon to ensure
Ollama inference never blocks the real-time computer vision pipeline.
"""

from collections import OrderedDict
import logging
import queue
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from core.telemetry import FallDetectionEvent, LLMIncidentAnalysis
from reasoning.ollama_service import OllamaService

logger = logging.getLogger(__name__)


class AsyncIncidentAnalyst:
    """Thread-safe background queue and dispatcher for LLM reasoning."""

    def __init__(
        self,
        ollama_service: Optional[OllamaService] = None,
        max_queue_size: int = 50,
        on_complete_callback: Optional[Callable[[LLMIncidentAnalysis], None]] = None,
    ):
        self.service = ollama_service or OllamaService()
        self.queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self.callback = on_complete_callback

        # Thread-safe storage for incidents: event_id -> (event, analysis_or_None)
        self._lock = threading.Lock()
        self._incidents: OrderedDict[str, Tuple[FallDetectionEvent, Optional[LLMIncidentAnalysis]]] = (
            OrderedDict()
        )
        self._in_flight: set = set()
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

        self.start()

    def start(self):
        """Starts the background worker thread."""
        if self._running:
            return
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name="OllamaAnalystThread",
        )
        self._worker_thread.start()
        logger.info("Ollama background analyst worker started.")

    def stop(self):
        """Stops the worker cleanly."""
        self._running = False
        self.queue.put(None)  # Sentinel to unblock get()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        logger.info("Ollama background analyst worker stopped.")

    def submit_event(self, event: FallDetectionEvent) -> bool:
        """
        Submits an event for asynchronous LLM analysis.
        Avoids duplicates if event_id is already enqueued or analyzed.
        """
        with self._lock:
            if event.event_id in self._incidents:
                return False  # Already submitted
            self._incidents[event.event_id] = (event, None)
            self._in_flight.add(event.event_id)

        try:
            self.queue.put_nowait(event)
            return True
        except queue.Full:
            logger.warning("Incident telemetry queue full. Dropping event: %s", event.event_id)
            with self._lock:
                self._in_flight.discard(event.event_id)
            return False

    def _worker_loop(self):
        """Worker thread processing events one by one."""
        while self._running:
            try:
                event = self.queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if event is None:
                break

            try:
                # Perform LLM reasoning via Ollama (or fallback)
                analysis = self.service.analyze_event(event)

                with self._lock:
                    self._incidents[event.event_id] = (event, analysis)
                    self._in_flight.discard(event.event_id)

                if self.callback:
                    try:
                        self.callback(analysis)
                    except Exception as cb_err:
                        logger.error("Callback error in incident analysis: %s", cb_err)

            except Exception as e:
                logger.error("Unexpected error in LLM worker loop: %s", e)
                with self._lock:
                    self._in_flight.discard(event.event_id)
            finally:
                self.queue.task_done()

    def get_analysis(self, event_id: str) -> Optional[LLMIncidentAnalysis]:
        with self._lock:
            pair = self._incidents.get(event_id)
            return pair[1] if pair else None

    def get_all_incidents(
        self,
    ) -> List[Tuple[FallDetectionEvent, Optional[LLMIncidentAnalysis]]]:
        """Returns all recorded incidents in reverse chronological order."""
        with self._lock:
            return list(reversed(list(self._incidents.values())))

    def has_pending(self) -> bool:
        with self._lock:
            return len(self._in_flight) > 0 or not self.queue.empty()

    def clear(self):
        with self._lock:
            self._incidents.clear()
            self._in_flight.clear()
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except Exception:
                break
