"""Model-agnostic VLM/LLM client adapters for RoboBrain and RoboChecker.

Supports:
- Any OpenAI-compatible HTTP endpoint (OpenAI GPT-4o/4.1/o3, DeepSeek, Qwen-VL,
  OpenRouter, local vLLM/SGLang/Ollama) with zero mandatory third-party SDK lock-in
  (uses ``openai`` if installed, otherwise falls back to Python stdlib ``urllib``).
- Custom Python callables for testing, scripted ablations, or custom providers.
- Clean multimodal image encoding (numpy RGB arrays -> base64 PNG/JPEG).
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np


def encode_rgb_to_data_url(rgb: np.ndarray, fmt: str = "PNG") -> str:
    """Encode an ``(H, W, 3)`` uint8 RGB numpy array into a base64 data URI."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format=fmt)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
        return f"data:{mime};base64,{b64}"
    except ImportError:
        pass

    try:
        import cv2

        ext = ".png" if fmt.upper() == "PNG" else ".jpg"
        ok, encoded = cv2.imencode(ext, arr[:, :, ::-1])
        if ok:
            b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
            mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
            return f"data:{mime};base64,{b64}"
    except ImportError:
        pass

    raise RuntimeError("Either Pillow (PIL) or opencv-python (cv2) is required to encode RGB images.")


def extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly extract the first valid JSON object from an LLM response."""
    text = text.strip()
    # Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fenced code block ```json ... ```
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL):
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Balanced brace scan
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : i + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
        start = text.find("{", start + 1)

    raise ValueError(f"Failed to extract valid JSON object from LLM response:\n{text[:500]}")


class BaseVLMClient(ABC):
    """Abstract interface for Vision-Language / Large Language Models."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[Dict[str, np.ndarray]] = None,
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> str:
        """Return raw model completion text."""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[Dict[str, np.ndarray]] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        raw = self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            images=images,
            temperature=temperature,
            json_mode=True,
        )
        return extract_json_object(raw)


class OpenAICompatibleVLMClient(BaseVLMClient):
    """Client for OpenAI-compatible Chat Completions APIs (GPT-4o, Qwen-VL, DeepSeek, vLLM, etc.).

    Reads ``OPENAI_API_KEY`` and optional ``OPENAI_BASE_URL`` from environment if not passed.
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_tokens: int = 2048,
        send_images: bool = True,
    ):
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.send_images = send_images
        if not self.api_key:
            raise ValueError(
                "No API key provided for OpenAICompatibleVLMClient. "
                "Set OPENAI_API_KEY or pass api_key=..."
            )

    def _build_messages(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[Dict[str, Any]]:
        if images and self.send_images:
            content: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
            for name, img in images.items():
                content.append({"type": "text", "text": f"[Camera view: {name}]"})
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_rgb_to_data_url(img), "detail": "low"},
                    }
                )
        else:
            content = user_prompt  # type: ignore[assignment]
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[Dict[str, np.ndarray]] = None,
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> str:
        messages = self._build_messages(system_prompt, user_prompt, images)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"VLM API HTTP {e.code}: {err_body}") from e

        return body["choices"][0]["message"]["content"]


class CallableVLMClient(BaseVLMClient):
    """Wraps a user-supplied Python callable ``fn(system_prompt, user_prompt, images) -> str``."""

    def __init__(self, fn: Callable[[str, str, Optional[Dict[str, np.ndarray]]], str]):
        self._fn = fn

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[Dict[str, np.ndarray]] = None,
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> str:
        return self._fn(system_prompt, user_prompt, images)
