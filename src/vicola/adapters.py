"""Lazy real-model adapters plus deterministic offline references."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


class OpenCVVideoReader:
    def read(self, path: Path, *, max_frames: int = 0) -> Tuple[List[np.ndarray], float]:
        try:
            import cv2  # type: ignore
        except Exception as exc:
            raise RuntimeError("Video reading requires opencv-python.") from exc
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError("Cannot open video: {}".format(path))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = []
        try:
            while max_frames <= 0 or len(frames) < max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
        finally:
            capture.release()
        if not frames or fps <= 0:
            raise RuntimeError("Video contains no readable frames or valid FPS: {}".format(path))
        return frames, fps


class YoloByteTrackDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        *,
        confidence: float = 0.3,
        iou: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.device = device
        self._model = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO  # type: ignore
            except Exception as exc:
                raise RuntimeError("Detection requires ultralytics.") from exc
            self._model = YOLO(self.model_path)
        return self._model

    def detect_frames(self, frames: Sequence[np.ndarray]) -> List[List[Dict[str, Any]]]:
        model = self._ensure_model()
        results = model.track(
            source=list(frames),
            persist=True,
            verbose=False,
            conf=self.confidence,
            iou=self.iou,
            tracker="bytetrack.yaml",
            device=self.device,
        )
        output = []
        for frame_index, result in enumerate(results):
            rows = []
            boxes = getattr(result, "boxes", None)
            if boxes is not None:
                names = getattr(result, "names", {})
                xyxy = boxes.xyxy.detach().cpu().numpy()
                classes = boxes.cls.detach().cpu().numpy()
                confidences = boxes.conf.detach().cpu().numpy()
                identities = boxes.id.detach().cpu().numpy() if boxes.id is not None else np.arange(len(xyxy))
                for box, class_id, confidence, track_id in zip(xyxy, classes, confidences, identities):
                    rows.append(
                        {
                            "frame_id": frame_index,
                            "track_id": int(track_id),
                            "class_name": str(names.get(int(class_id), int(class_id))).lower(),
                            "confidence": float(confidence),
                            "bbox": [float(value) for value in box],
                        }
                    )
            output.append(rows)
        return output


class OpenCLIPEncoder:
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        *,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.dimension = 512
        self._runtime = None

    def _ensure_runtime(self) -> Tuple[Any, Any, Any, Any]:
        if self._runtime is None:
            try:
                import open_clip  # type: ignore
                import torch  # type: ignore
                from PIL import Image
            except Exception as exc:
                raise RuntimeError("Embedding requires open-clip-torch, torch, and Pillow.") from exc
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device=self.device,
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(self.model_name)
            self._runtime = (model, preprocess, tokenizer, (torch, Image))
        return self._runtime

    def encode_images(self, images: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        model, preprocess, _tokenizer, runtime = self._ensure_runtime()
        torch, image_type = runtime
        tensors = [preprocess(image_type.fromarray(np.asarray(image)[:, :, ::-1])) for image in images]
        with torch.no_grad():
            values = model.encode_image(torch.stack(tensors).to(self.device))
            values = values / values.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return [row.detach().cpu().numpy().astype(np.float32) for row in values]

    def encode_text(self, text: str) -> np.ndarray:
        model, _preprocess, tokenizer, runtime = self._ensure_runtime()
        torch, _image_type = runtime
        with torch.no_grad():
            value = model.encode_text(tokenizer([text]).to(self.device))
            value = value / value.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return value[0].detach().cpu().numpy().astype(np.float32)


class ReferenceDetector:
    """Deterministic CPU-only detector used by the bundled demo."""

    def detect_frames(self, frames: Sequence[np.ndarray]) -> List[List[Dict[str, Any]]]:
        rows = []
        for index, frame in enumerate(frames):
            mask = np.asarray(frame)[:, :, 2] > 100
            locations = np.argwhere(mask)
            if locations.size == 0:
                rows.append([])
                continue
            y0, x0 = locations.min(axis=0)
            y1, x1 = locations.max(axis=0)
            rows.append(
                [
                    {
                        "track_id": 1,
                        "class_name": "truck",
                        "confidence": 1.0,
                        "bbox": [float(x0), float(y0), float(x1), float(y1)],
                        "color": "red",
                        "action": "turn_left",
                    }
                ]
            )
        return rows


class ReferenceEncoder:
    dimension = 32

    def _encode(self, payload: bytes) -> np.ndarray:
        digest = hashlib.sha256(payload).digest()
        return np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 255.0

    def encode_images(self, images: Sequence[np.ndarray]) -> Sequence[np.ndarray]:
        return [self._encode(np.asarray(image).tobytes()) for image in images]

    def encode_text(self, text: str) -> np.ndarray:
        return self._encode(text.encode("utf-8"))
