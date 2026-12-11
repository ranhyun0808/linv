"""
[블록 2] FOD 탐지·분류부 (종류·크기·위치)

카메라 영상에서 FOD 를 탐지하고 종류를 분류한 뒤,
지면 호모그래피를 이용해 버티포트 좌표계 상의 중심 위치와 실제 크기[m]로 환산한다.

두 가지 백엔드를 지원한다.
    YOLODetector  : 학습된 YOLO 가중치 사용 (runs/detect/train-2/weights/best.pt)
    ScriptedDetector : 사전 정의된 FOD 배치로 동작하는 시험용 탐지부
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .camera_input import GroundProjector
from .schemas import CameraDetection, CameraFrame


class BaseFODDetector:
    """FOD 탐지·분류부 인터페이스."""

    def detect(self, frame: CameraFrame, projector: GroundProjector) -> list:
        raise NotImplementedError


class YOLODetector(BaseFODDetector):
    """학습된 YOLO 모델 기반 FOD 탐지·분류부."""

    def __init__(self, weights: str | Path, conf: float = 0.35, iou: float = 0.5,
                 device: str | None = None, imgsz: int = 640):
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("YOLODetector 사용에는 ultralytics 패키지가 필요합니다.") from exc

        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(f"가중치 파일이 없습니다: {weights}")
        self.model = YOLO(str(weights))
        self.conf = conf
        self.iou = iou
        self.device = device
        self.imgsz = imgsz

    def detect(self, frame: CameraFrame, projector: GroundProjector) -> list:
        kwargs = dict(conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False)
        if self.device is not None:
            kwargs["device"] = self.device
        results = self.model(frame.image, **kwargs)

        detections = []
        for res in results:
            names = res.names
            if res.boxes is None:
                continue
            for box in res.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                cls_id = int(box.cls[0])
                center_m, size_m = projector.bbox_to_ground((x1, y1, x2, y2))
                detections.append(
                    CameraDetection(
                        class_name=names.get(cls_id, str(cls_id)),
                        confidence=float(box.conf[0]),
                        bbox_px=(x1, y1, x2, y2),
                        center_xy_m=center_m,
                        size_wh_m=size_m,
                    )
                )
        return detections


class ScriptedDetector(BaseFODDetector):
    """시험/시뮬레이션용 탐지부.

    지면 좌표계에 FOD 를 직접 배치해 두면 매 프레임 동일하게 반환한다.
    카메라·LiDAR 하드웨어 없이 경로 예측 - 충돌 분석 - 위험도 - 의사결정
    전 구간을 검증할 때 사용한다.

    Args:
        objects : [{"class_name":..., "xy":(x,y), "size":(w,h), "conf":0.9}, ...]
        noise_std_m : 매 프레임 위치에 가하는 관측 잡음 [m]
    """

    def __init__(self, objects: list, noise_std_m: float = 0.0, seed: int | None = 0):
        self.objects = list(objects)
        self.noise_std_m = float(noise_std_m)
        self._rng = np.random.default_rng(seed)

    def detect(self, frame: CameraFrame, projector: GroundProjector) -> list:
        detections = []
        for obj in self.objects:
            xy = np.asarray(obj["xy"], dtype=float)
            if self.noise_std_m > 0:
                xy = xy + self._rng.normal(0.0, self.noise_std_m, size=2)
            size = tuple(float(v) for v in obj.get("size", (0.05, 0.05)))
            # 지면 좌표를 역투영하여 픽셀 바운딩박스도 함께 생성한다.
            half = np.array([size[0] / 2.0, size[1] / 2.0])
            corners_m = np.array([xy - half, xy + half])
            corners_px = projector.ground_to_pixel(corners_m)
            x1, y1 = corners_px.min(axis=0)
            x2, y2 = corners_px.max(axis=0)
            detections.append(
                CameraDetection(
                    class_name=obj.get("class_name", "unknown"),
                    confidence=float(obj.get("conf", 0.9)),
                    bbox_px=(float(x1), float(y1), float(x2), float(y2)),
                    center_xy_m=(float(xy[0]), float(xy[1])),
                    size_wh_m=size,
                )
            )
        return detections


def build_detector(weights: str | Path | None = None, **kwargs) -> BaseFODDetector:
    """가중치가 있으면 YOLO, 없으면 빈 ScriptedDetector 를 만든다."""
    if weights is not None and Path(weights).exists():
        return YOLODetector(weights, **kwargs)
    return ScriptedDetector(objects=[])
