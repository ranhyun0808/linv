"""
[블록 8] FOD 충돌 가능성 분석부 (거리·중첩 정도·충돌 확률 계산)

각 FOD 에 대하여 랜딩기어 예상 접촉 영역과의
    1) 최단 거리      distance_m     (음수이면 이미 중첩)
    2) 중첩 정도      overlap_ratio  (명목 접촉 영역 ∩ FOD 면적 / FOD 면적)
    3) 충돌 확률      collision_prob (접지점·방위 불확실성을 반영한 확률)
를 계산한다. 이것이 특허 기술의 특징 1·3번의 핵심 연산이다.

충돌 확률은 몬테카를로로 산출한다.
접지점 오차와 기수 방위각 오차를 함께 표본화하여 각 기어의 접촉 중심을 만든 뒤,
    ||c_i - p_fod|| <= r_gear + r_fod
를 만족하는 표본의 비율을 확률로 본다. 기체가 통째로 움직이므로 기어 간
상관관계가 유지되며, "적어도 하나의 기어가 닿을 확률"을 정확히 계산할 수 있다.
"""

from __future__ import annotations

import numpy as np

from .config import DEFAULT_CONFIG, SystemConfig
from .gear_contact import GearContactGenerator
from .schemas import CollisionAnalysis, FODObject, GearSpec, LandingPath


def circle_overlap_area(r1: float, r2: float, d: float) -> float:
    """반경 r1, r2 인 두 원의 중심 거리 d 에서의 교차 면적 [m^2]."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return float(np.pi * min(r1, r2) ** 2)
    a1 = r1 ** 2 * np.arccos((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * r1))
    a2 = r2 ** 2 * np.arccos((d ** 2 + r2 ** 2 - r1 ** 2) / (2 * d * r2))
    a3 = 0.5 * np.sqrt(max((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2), 0.0))
    return float(a1 + a2 - a3)


class CollisionAnalyzer:
    """FOD 충돌 가능성 분석부."""

    def __init__(self, config: SystemConfig = DEFAULT_CONFIG):
        self.config = config
        self._generator = GearContactGenerator(config)

    # ------------------------------------------------------------------
    def analyze(self, objects: list, path: LandingPath, gear_spec: GearSpec,
                zones: list | None = None) -> list:
        """FOD 목록에 대한 충돌 분석을 수행한다.

        Args:
            objects   : FODObject[]
            path      : 예측된 착륙 경로
            gear_spec : 기체 랜딩기어 제원
            zones     : 미리 생성된 ContactZone[] (없으면 내부 생성)
        Returns:
            CollisionAnalysis[]  (objects 와 같은 순서)
        """
        if not objects:
            return []
        if zones is None:
            zones = self._generator.generate(path, gear_spec)

        geo = self.config.geometry
        rng = np.random.default_rng(geo.mc_seed)

        # (N, G, 2) 접촉 중심 표본
        samples = self._generator.sample_contact_centers(path, gear_spec, geo.mc_samples, rng)

        zone_centers = np.array([z.center_xy_m for z in zones])       # (G,2)
        gear_radius = float(gear_spec.contact_radius_m)
        gear_names = [z.gear_name for z in zones]

        results = []
        for obj in objects:
            p = obj.xy                                               # (2,)
            r_fod = max(obj.radius_m, 1e-4)
            hit_radius = gear_radius + r_fod

            # --- 충돌 확률 (몬테카를로) --------------------------------
            d_samples = np.linalg.norm(samples - p[None, None, :], axis=2)   # (N,G)
            hit_per_gear = d_samples <= hit_radius                            # (N,G)
            prob_any = float(hit_per_gear.any(axis=1).mean())
            per_gear = {name: float(hit_per_gear[:, i].mean())
                        for i, name in enumerate(gear_names)}

            # --- 최단 거리 및 중첩 정도 (명목 위치 기준) ----------------
            d_nominal = np.linalg.norm(zone_centers - p[None, :], axis=1)     # (G,)
            k = int(np.argmin(d_nominal))
            distance = float(d_nominal[k] - hit_radius)

            fod_area = float(np.pi * r_fod ** 2)
            overlap = circle_overlap_area(gear_radius, r_fod, float(d_nominal[k]))
            overlap_ratio = float(np.clip(overlap / fod_area, 0.0, 1.0)) if fod_area > 0 else 0.0

            results.append(
                CollisionAnalysis(
                    obj_id=obj.obj_id,
                    nearest_gear=gear_names[k],
                    distance_m=distance,
                    overlap_ratio=overlap_ratio,
                    collision_prob=prob_any,
                    per_gear_prob=per_gear,
                )
            )
        return results

    # ------------------------------------------------------------------
    def analyze_one(self, obj: FODObject, path: LandingPath, gear_spec: GearSpec) -> CollisionAnalysis:
        """단일 FOD 분석 편의 함수."""
        return self.analyze([obj], path, gear_spec)[0]
