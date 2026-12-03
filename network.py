from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

from dataset import Box, CLASSES, PROJECT

DEFAULT_WEIGHTS = PROJECT / "weights" / "breast_ultrasound_e2e.pt"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_THRESHOLD = 0.50
DETECTION_SIZE = 512


def pick_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device is unavailable: {value}")
        return torch.device("cuda", index)
    if device.type != "cpu":
        raise ValueError("Choose auto, cpu, cuda, or cuda:N")
    return device


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    @property
    def bounds(self) -> Box:
        return self.left, self.top, self.left + self.resized_width, self.top + self.resized_height

    def to_network(self, box: Box) -> Box:
        sx, sy = self.resized_width / self.width, self.resized_height / self.height
        x1, y1, x2, y2 = box
        return x1 * sx + self.left, y1 * sy + self.top, x2 * sx + self.left, y2 * sy + self.top

    def to_original(self, box: Box) -> Box:
        sx, sy = self.width / self.resized_width, self.height / self.resized_height
        x1, y1, x2, y2 = box
        return (
            max(0, (x1 - self.left) * sx), max(0, (y1 - self.top) * sy),
            min(self.width, (x2 - self.left) * sx), min(self.height, (y2 - self.top) * sy),
        )


def prepare_image(image: Image.Image) -> tuple[torch.Tensor, Letterbox]:
    width, height = image.size
    ratio = DETECTION_SIZE / max(width, height)
    rw, rh = max(1, round(width * ratio)), max(1, round(height * ratio))
    geometry = Letterbox(width, height, rw, rh, (DETECTION_SIZE - rw) // 2, (DETECTION_SIZE - rh) // 2)
    canvas = Image.new("RGB", (DETECTION_SIZE, DETECTION_SIZE), (114, 114, 114))
    canvas.paste(image.resize((rw, rh), Image.Resampling.BILINEAR), (geometry.left, geometry.top))
    pixels = np.array(canvas, copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1).contiguous(), geometry


class BreastUltrasoundNet(nn.Module):
    def __init__(self, detector: DetectionModel, roi: dict):
        super().__init__()
        self.detector = detector
        self.detector.end2end = True
        self.classifier = convnext_tiny(weights=None)
        self.classifier.classifier[2] = nn.Linear(self.classifier.classifier[2].in_features, 2)
        self.roi = roi
        self.register_buffer("mean", torch.tensor(roi["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(roi["std"]).view(1, 3, 1, 1))
        centers = (torch.arange(roi["img_size"], dtype=torch.float32) + 0.5) / roi["img_size"]
        self.register_buffer("centers", centers, persistent=False)

    @classmethod
    def initialize(cls, detector_path: Path, classifier_path: Path, epochs: int):
        detector = YOLO(str(detector_path), task="detect").model.float()
        head = detector.model[-1]
        if head.nc != 1 or head.cv2 is None or getattr(head, "one2one_cv2", None) is None:
            raise ValueError("Expected an unfused, single-class YOLO26n detection checkpoint")
        for name, parameter in detector.named_parameters():
            parameter.requires_grad_(not name.endswith("dfl.conv.weight"))
        detector.args = get_cfg(overrides={"epochs": epochs, "single_cls": True})
        # The original mu training checkpoint stores its validation AUC as a NumPy scalar.
        checkpoint = torch.load(classifier_path, map_location="cpu", weights_only=False)
        if checkpoint["class_to_idx"] != CLASSES:
            raise ValueError("ConvNeXt must map benign=0 and malignant=1")
        net = cls(detector, {key: checkpoint[key] for key in ("img_size", "margin", "mean", "std")})
        net.classifier.load_state_dict(checkpoint["model"])
        return net

    @classmethod
    def from_checkpoint(cls, path: Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["class_to_idx"] != CLASSES or checkpoint["format"] != 1:
            raise ValueError("Unsupported unified checkpoint")
        state = checkpoint["model"]
        # Ultralytics can retain the COCO classifier's inner width when remapping to one class.
        width = next(value.shape[0] for key, value in state.items()
                     if key.startswith("detector.") and key.endswith(".cv3.0.0.1.conv.weight"))
        detector = DetectionModel(cfg=dict(checkpoint["detector_yaml"], nc=width), verbose=False)
        head = detector.model[-1]
        for branch in (head.cv3, head.one2one_cv3):
            for block in branch:
                block[-1] = nn.Conv2d(block[-1].in_channels, 1, kernel_size=1)
        head.nc, head.no = 1, 1 + 4 * head.reg_max
        detector.yaml["nc"] = 1
        detector.names = {0: "nodule"}
        model = cls(detector, checkpoint["roi"])
        model.load_state_dict(state, strict=True)
        return model

    def save(self, path: Path, epoch: int):
        pending = path.with_suffix(".tmp")
        torch.save({
            "format": 1, "epoch": epoch, "class_to_idx": CLASSES,
            "detector_yaml": self.detector.yaml, "roi": self.roi, "model": self.state_dict(),
        }, pending)
        pending.replace(path)

    def forward(self, images: torch.Tensor, bounds: torch.Tensor):
        normalized = images.float() / 255.0
        detection = self.detector(normalized)
        raw = detection if self.training else detection[1]
        # The one-to-many head sees connected feature maps during training.
        decoded = self.detector.model[-1]._inference(raw["one2many"])
        scores = decoded[:, 4]
        index = scores.argmax(dim=1)
        batch = torch.arange(scores.shape[0], device=scores.device)
        confidence = scores[batch, index].float()
        chosen = decoded[:, :4].transpose(1, 2)[batch, index].float()
        boxes = torch.maximum(torch.minimum(chosen, bounds[:, [2, 3, 2, 3]]), bounds[:, [0, 1, 0, 1]])
        area = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0)
        margin = area * self.roi["margin"]
        start = torch.maximum(boxes[:, :2] - margin, bounds[:, :2])
        end = torch.minimum(boxes[:, 2:] + margin, bounds[:, 2:])
        end = torch.maximum(end, start)
        xy = start[:, :, None] + (end - start)[:, :, None] * self.centers
        x = xy[:, 0, None, :].expand(-1, self.centers.numel(), -1)
        y = xy[:, 1, :, None].expand(-1, -1, self.centers.numel())
        grid = torch.stack((x, y), dim=-1) * (2.0 / DETECTION_SIZE) - 1.0
        # Grid gradients reach box coordinates, the detection head and the YOLO backbone.
        crops = F.grid_sample(normalized, grid, mode="bilinear", padding_mode="border", align_corners=False)
        logits = self.classifier((crops - self.mean) / self.std)
        return boxes, confidence, logits, raw


@dataclass(frozen=True)
class Lesion:
    box_xyxy: Box
    detection_confidence: float
    malignant_probability: float
    label: str


class Predictor:
    def __init__(self, weights: Path, device: str, confidence: float, threshold: float):
        if not (0 < confidence <= 1 and 0 < threshold < 1):
            raise ValueError("Choose detector confidence in (0, 1] and classifier threshold in (0, 1)")
        self.device = pick_device(device)
        self.confidence = confidence
        self.threshold = threshold
        self.model = BreastUltrasoundNet.from_checkpoint(weights).to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Lesion | None:
        pixels, geometry = prepare_image(image)
        bounds = torch.tensor([geometry.bounds], dtype=torch.float32, device=self.device)
        boxes, scores, logits, _ = self.model(pixels[None].to(self.device), bounds)
        confidence = scores[0].item()
        box = geometry.to_original(tuple(boxes[0].tolist()))
        if confidence < self.confidence or box[2] <= box[0] or box[3] <= box[1]:
            return None
        probability = logits.float().softmax(dim=1)[0, CLASSES["malignant"]].item()
        return Lesion(box, confidence, probability, "malignant" if probability >= self.threshold else "benign")
