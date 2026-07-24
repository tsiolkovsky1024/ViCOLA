"""Simplified reference prompt and optional remote verification."""
from __future__ import annotations

import base64
import json
import os
import re
from typing import Any, Dict, List, Protocol

from .config import VLMConfig
from .models import ChunkSketch, QuerySpec, VerificationResult


class Verifier(Protocol):
    def verify(self, spec: QuerySpec, sketch: ChunkSketch) -> VerificationResult:
        ...


def build_reference_prompt(spec: QuerySpec) -> str:
    return (
        "Determine whether the chronological traffic-camera frames contain the requested event: "
        + spec.raw_text
        + ". The object, action, and color must belong to the same target. "
        + 'Return JSON only: {"decision":"YES"|"NO","confidence":0.0-1.0,"reason":"brief evidence"}.'
    )


class ChatCompletionVerifier:
    def __init__(self, config: VLMConfig) -> None:
        self.config = config

    def verify(self, spec: QuerySpec, sketch: ChunkSketch) -> VerificationResult:
        try:
            import requests
        except Exception as exc:
            raise RuntimeError("Remote verification requires requests.") from exc
        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise RuntimeError("Missing credential environment variable: {}".format(self.config.api_key_env))
        base_url = os.environ.get(self.config.base_url_env, "https://api.openai.com/v1").rstrip("/")
        content: List[Dict[str, Any]] = [{"type": "text", "text": build_reference_prompt(spec)}]
        for encoded in _load_keyframes(sketch):
            content.append({"type": "image_url", "image_url": {"url": encoded}})
        response = requests.post(
            base_url + "/chat/completions",
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
            json={
                "model": self.config.model,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": content}],
            },
            timeout=120,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        payload = _parse_json(text)
        accepted = str(payload.get("decision", "NO")).upper() == "YES"
        return VerificationResult(accepted, float(payload.get("confidence", 0.0)), payload)


def _load_keyframes(sketch: ChunkSketch) -> List[str]:
    video_path = sketch.metadata.get("video_path")
    if not video_path:
        return []
    try:
        import cv2  # type: ignore
    except Exception as exc:
        raise RuntimeError("Loading verification frames requires opencv-python.") from exc
    capture = cv2.VideoCapture(str(video_path))
    output = []
    try:
        for frame_id in sketch.keyframe_ids:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_id))
            ok, frame = capture.read()
            if not ok:
                continue
            encoded, buffer = cv2.imencode(".jpg", frame)
            if encoded:
                output.append("data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii"))
    finally:
        capture.release()
    return output


def _parse_json(text: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", str(text), re.DOTALL)
    if not match:
        raise ValueError("VLM response did not contain JSON")
    return dict(json.loads(match.group(0)))
