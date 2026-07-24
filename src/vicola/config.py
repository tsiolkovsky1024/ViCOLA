"""Configuration contracts shared by the pipeline and experiment runners."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional


def _path(value: Any) -> Optional[Path]:
    text = str(value or "").strip()
    return Path(text).expanduser() if text else None


@dataclass(frozen=True)
class DataConfig:
    video_root: Optional[Path] = None
    class_label_root: Optional[Path] = None
    action_label_root: Optional[Path] = None
    offline_index_root: Optional[Path] = None


@dataclass(frozen=True)
class ModelConfig:
    yolo_model: str = "yolov8n.pt"
    openclip_model: str = "ViT-B-32"
    openclip_pretrained: str = "laion2b_s34b_b79k"
    model_cache_root: Optional[Path] = None


@dataclass(frozen=True)
class RuntimeConfig:
    output_root: Path = Path("outputs")
    device: str = "cpu"
    seed: int = 0
    chunk_seconds: float = 4.0
    max_frames: int = 0


@dataclass(frozen=True)
class VLMConfig:
    model: str = "gpt-5-mini"
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: str = "OPENAI_BASE_URL"
    hard_budget: int = 200


@dataclass(frozen=True)
class PipelineConfig:
    data: DataConfig = DataConfig()
    models: ModelConfig = ModelConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    vlm: VLMConfig = VLMConfig()
    experiments: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "PipelineConfig":
        data = dict(raw.get("data", {}) or {})
        models = dict(raw.get("models", {}) or {})
        runtime = dict(raw.get("runtime", {}) or {})
        vlm = dict(raw.get("vlm", {}) or {})
        return cls(
            data=DataConfig(
                video_root=_path(data.get("video_root")),
                class_label_root=_path(data.get("class_label_root")),
                action_label_root=_path(data.get("action_label_root")),
                offline_index_root=_path(data.get("offline_index_root")),
            ),
            models=ModelConfig(
                yolo_model=str(models.get("yolo_model", "yolov8n.pt")),
                openclip_model=str(models.get("openclip_model", "ViT-B-32")),
                openclip_pretrained=str(models.get("openclip_pretrained", "laion2b_s34b_b79k")),
                model_cache_root=_path(models.get("model_cache_root")),
            ),
            runtime=RuntimeConfig(
                output_root=Path(str(runtime.get("output_root", "outputs"))).expanduser(),
                device=str(runtime.get("device", "cpu")),
                seed=int(runtime.get("seed", 0)),
                chunk_seconds=float(runtime.get("chunk_seconds", 4.0)),
                max_frames=int(runtime.get("max_frames", 0)),
            ),
            vlm=VLMConfig(
                model=str(vlm.get("model", "gpt-5-mini")),
                api_key_env=str(vlm.get("api_key_env", "OPENAI_API_KEY")),
                base_url_env=str(vlm.get("base_url_env", "OPENAI_BASE_URL")),
                hard_budget=int(vlm.get("hard_budget", 200)),
            ),
            experiments=dict(raw.get("experiments", {}) or {}),
        )

    @classmethod
    def load(cls, path: Path) -> "PipelineConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls.from_mapping(json.load(handle))
