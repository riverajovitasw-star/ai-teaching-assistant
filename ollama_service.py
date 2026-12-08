#!/usr/bin/env python3
"""
Ollama Service Manager - Handles Ollama lifecycle and requests
"""

import requests
import subprocess
import time
from datetime import datetime
from typing import Optional, Dict


class OllamaService:
    def __init__(self, host="http://localhost:11434", model="llama3.2:3b"):
        self.host = host
        self.model = model
        self.last_response_time = None
        self.is_healthy = False
        self._check_health()

    def _check_health(self) -> bool:
        """Check if Ollama is running and responsive."""
        try:
            response = requests.get(f"{self.host}/api/tags", timeout=2)
            self.is_healthy = response.status_code == 200
            return self.is_healthy
        except:
            self.is_healthy = False
            return False

    def ensure_running(self) -> bool:
        """Ensure Ollama service is running, start if needed."""
        if self._check_health():
            return True

        # Try to start Ollama service (Windows)
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=(
                    subprocess.CREATE_NO_WINDOW
                    if hasattr(subprocess, "CREATE_NO_WINDOW")
                    else 0
                ),
            )
            time.sleep(2)  # Give it time to start
            return self._check_health()
        except:
            return False

    def generate(
        self, prompt: str, max_tokens: int = 150, timeout: int = 8
    ) -> Optional[str]:
        """
        Generate response from Ollama with strict constraints.

        Args:
            prompt: Input prompt (should be pre-truncated)
            max_tokens: Maximum tokens to generate
            timeout: Request timeout in seconds

        Returns:
            Generated text or None if failed
        """
        if not self.ensure_running():
            return None

        start_time = time.time()

        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "num_predict": max_tokens,
                        "top_p": 0.9,
                        "stop": ["\n\n", "━━━"],
                    },
                },
                timeout=timeout,
            )

            if response.status_code == 200:
                result = response.json()
                answer = result.get("response", "").strip()

                self.last_response_time = time.time() - start_time

                # Validate response
                if len(answer) > 20:  # Minimum meaningful answer
                    return answer

            return None

        except requests.Timeout:
            print(f"Ollama timeout after {timeout}s")
            return None
        except Exception as e:
            print(f"Ollama error: {e}")
            return None

    def get_status(self) -> Dict:
        """Get service status for health check endpoint."""
        return {
            "running": self.is_healthy,
            "host": self.host,
            "model": self.model,
            "last_response_time": self.last_response_time,
            "last_check": datetime.now().isoformat(),
        }


# Global instance
_ollama_service = None


def get_ollama_service() -> OllamaService:
    """Get or create global Ollama service instance."""
    global _ollama_service
    if _ollama_service is None:
        _ollama_service = OllamaService()
    return _ollama_service
