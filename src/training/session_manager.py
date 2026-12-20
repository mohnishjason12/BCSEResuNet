"""
Kaggle GPU Session and Deadline Manager
Monitors GPU runtime limits and initiates graceful stopping before session timeouts.
"""

import time
import os
import json
from typing import Dict, Any


class SessionManager:
    def __init__(
        self,
        deadline_minutes: float = 510.0, # 8.5 hours
        safety_margin_minutes: float = 30.0,
        session_id: str = "kaggle_session",
    ):
        self.session_id = session_id
        self.deadline_seconds = (deadline_minutes - safety_margin_minutes) * 60.0
        self.start_time = time.time()
        self.interrupted = False

    def get_elapsed_seconds(self) -> float:
        return time.time() - self.start_time

    def get_elapsed_minutes(self) -> float:
        return self.get_elapsed_seconds() / 60.0

    def is_near_deadline(self) -> bool:
        """Return True if session runtime exceeds configured safety deadline."""
        return self.get_elapsed_seconds() >= self.deadline_seconds

    def export_session_status(self, output_path: str, extra_data: Dict[str, Any] = None) -> None:
        """Export session metrics and remaining time to a JSON log."""
        status = {
            "session_id": self.session_id,
            "elapsed_minutes": round(self.get_elapsed_minutes(), 2),
            "deadline_minutes": round(self.deadline_seconds / 60.0, 2),
            "is_near_deadline": self.is_near_deadline(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        if extra_data:
            status.update(extra_data)

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)
