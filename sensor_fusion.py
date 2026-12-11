"""
[블록 4] 센서 정보 융합부

카메라 탐지 결과(종류·크기·위치)와 LiDAR 측정 결과(거리·돌출 높이)를
지면 좌표계상의 거리로 정합하여 하나의 FOD 객체로 통합한다.

    - 카메라 O / LiDAR O : 완전 융합 객체 (fused=True)
    - 카메라 O / LiDAR X : 높이 정보를 종류별 기본값으로 추정
    - 카메라 X / LiDAR O : 종류 미상(unknown) 이지만 물리적 돌출물로 등록
                           (야간·역광 등 영상 실패 상황을 LiDAR 가 보완)
"""

from __future__ import annotations

import numpy as np

from .config import DEFAULT_CONFIG, SystemConfig
from .schemas import CameraDetection, FODObject, LidarMeasurement

# 카메라만 탐지된 경우 사용할 종류별 대표 돌출 높이 [m]
CLASS_DEFAULT_HEIGHT_M = {
    "leaf": 0.004,
    "Leaf": 0.004,
    "paper": 0.003,
    "plastic": 0.010,
    "branch": 0.020,
    "small_rock": 0.030,
    "screw": 0.012,
    "metal": 0.015,
    "driver": 0.020,
    "FOD": 0.020,
}
FALLBACK_HEIGHT_M = 0.020


def _greedy_match(cam_xy: np.ndarray, lidar_xy: np.ndarray, gate_m: float) -> list:
    """게이트 거리 내에서 최근접 쌍부터 탐욕적으로 1:1 매칭한다.

    Returns:
        [(cam_idx, lidar_idx), ...]
    """
    if cam_xy.size == 0 or lidar_xy.size == 0:
        return []

    cost = np.linalg.norm(cam_xy[:, None, :] - lidar_xy[None, :, :], axis=2)
    pairs = []
    used_c, used_l = set(), set()

    # 거리 오름차순으로 순회하며 사용되지 않은 쌍을 확정한다.
    order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
    for ci, li in order:
        if cost[ci, li] > gate_m:
            break
        if ci in used_c or li in used_l:
            continue
        pairs.append((int(ci), int(li)))
        used_c.add(int(ci))
        used_l.add(int(li))
    return pairs


class SensorFusion:
    """센서 정보 융합부."""

    def __init__(self, config: SystemConfig = DEFAULT_CONFIG):
        self.config = config
        self._next_id = 0

    def reset_ids(self):
        self._next_id = 0

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    # ------------------------------------------------------------------
    def fuse(self, detections: list, measurements: list,
             keep_lidar_only: bool = True) -> list:
        """카메라 검출과 LiDAR 측정을 융합한다.

        Args:
            detections      : CameraDetection[]
            measurements    : LidarMeasurement[]
            keep_lidar_only : 카메라가 놓친 LiDAR 단독 객체를 유지할지 여부
        Returns:
            FODObject[]
        """
        cam_xy = np.array([d.center_xy_m for d in detections], dtype=float) if detections else np.empty((0, 2))
        lid_xy = np.array([m.center_xy_m for m in measurements], dtype=float) if measurements else np.empty((0, 2))
        pairs = _greedy_match(cam_xy, lid_xy, self.config.fusion_gate_m)

        matched_cam = {c for c, _ in pairs}
        matched_lid = {l for _, l in pairs}
        objects = []

        # 1) 완전 융합 객체
        for ci, li in pairs:
            det: CameraDetection = detections[ci]
            mea: LidarMeasurement = measurements[li]
            # 위치는 두 센서의 평균, 크기는 두 관측 중 큰 값(보수적)
            center = 0.5 * (np.asarray(det.center_xy_m) + np.asarray(mea.center_xy_m))
            size = (max(det.size_wh_m[0], mea.footprint_m[0]),
                    max(det.size_wh_m[1], mea.footprint_m[1]))
            objects.append(
                FODObject(
                    obj_id=self._new_id(),
                    class_name=det.class_name,
                    confidence=det.confidence,
                    center_xy_m=(float(center[0]), float(center[1])),
                    size_wh_m=size,
                    height_m=mea.height_m,
                    range_m=mea.range_m,
                    fused=True,
                )
            )

        # 2) 카메라 단독 객체 (높이는 종류별 기본값으로 추정)
        for ci, det in enumerate(detections):
            if ci in matched_cam:
                continue
            objects.append(
                FODObject(
                    obj_id=self._new_id(),
                    class_name=det.class_name,
                    confidence=det.confidence,
                    center_xy_m=det.center_xy_m,
                    size_wh_m=det.size_wh_m,
                    height_m=CLASS_DEFAULT_HEIGHT_M.get(det.class_name, FALLBACK_HEIGHT_M),
                    range_m=float("nan"),
                    fused=False,
                )
            )

        # 3) LiDAR 단독 객체 (종류 미상)
        if keep_lidar_only:
            for li, mea in enumerate(measurements):
                if li in matched_lid:
                    continue
                objects.append(
                    FODObject(
                        obj_id=self._new_id(),
                        class_name="unknown",
                        confidence=0.5,
                        center_xy_m=mea.center_xy_m,
                        size_wh_m=mea.footprint_m,
                        height_m=mea.height_m,
                        range_m=mea.range_m,
                        fused=False,
                    )
                )

        return objects

    # ------------------------------------------------------------------
    def filter_to_pad(self, objects: list) -> list:
        """FATO(착륙 구역) 반경 밖의 객체를 제외한다."""
        r = self.config.fato_radius_m
        return [o for o in objects if float(np.linalg.norm(o.xy)) <= r]
