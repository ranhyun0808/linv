"""
[블록 7] 랜딩기어 예상 접촉 영역 생성부

예측된 접지점과 기체별 랜딩기어 배치 정보를 결합하여,
각 랜딩기어가 지면에 닿을 것으로 예상되는 영역을 생성한다.

    접촉 중심 c_i = TD + R(heading) · offset_i
        TD       : 예상 접지점
        R(psi)   : 기수 방위각 회전 행렬
        offset_i : i 번째 기어의 기체 중심 기준 오프셋

접촉 영역의 불확실성은
    - 접지점 위치 불확실성 (경로 예측부에서 전달)
    - 기수 방위각 불확실성 × 기어 암 길이 (회전에 의한 위치 변동)
두 성분을 합성하여 산출한다. 기체 외곽 기어일수록 방위 오차의 영향이 커진다.

generate() 는 "지금 예측한 접지 시점" 하나의 접촉 영역을 만들고,
generate_sequence() 는 접근 경로상 여러 시점의 접촉 영역을 시간 순으로 만든다.
후자는 접근이 진행될수록 영역이 좁아지는 깔때기형 궤적을 하나의 산출물로 남긴다.
"""

from __future__ import annotations

import numpy as np

from .config import DEFAULT_CONFIG, SystemConfig
from .landing_path import LandingPathPredictor, propagate_state
from .schemas import AircraftState, ContactSequenceStep, ContactZone, GearSpec, LandingPath


def rotation_matrix(theta: float) -> np.ndarray:
    """+x 기준 반시계 회전 행렬."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class GearContactGenerator:
    """랜딩기어 예상 접촉 영역 생성부."""

    def __init__(self, config: SystemConfig = DEFAULT_CONFIG):
        self.config = config

    # ------------------------------------------------------------------
    def generate(self, path: LandingPath, gear_spec: GearSpec) -> list:
        """예상 접촉 영역을 생성한다.

        Returns:
            ContactZone[]
        """
        td = np.asarray(path.touchdown_xy_m, dtype=float)
        R = rotation_matrix(path.heading_rad)

        # 접지점 위치 불확실성 : 공분산의 등가 반경 (평균 표준편차)
        eigvals = np.linalg.eigvalsh(path.touchdown_cov)
        pos_sigma = float(np.sqrt(max(np.mean(eigvals), 1e-12)))

        zones = []
        for name, offset in zip(gear_spec.gear_names, gear_spec.gear_offsets_m):
            off = np.asarray(offset, dtype=float)
            center = td + R @ off

            # 방위각 오차에 의한 접촉점 변위 = 암 길이 × 방위각 sigma
            arm = float(np.linalg.norm(off))
            yaw_sigma = arm * path.heading_sigma_rad

            sigma = float(np.sqrt(pos_sigma ** 2 + yaw_sigma ** 2))
            zones.append(
                ContactZone(
                    gear_name=name,
                    center_xy_m=center,
                    radius_m=float(gear_spec.contact_radius_m),
                    uncertainty_sigma_m=sigma,
                )
            )
        return zones

    # ------------------------------------------------------------------
    def generate_sequence(self, state: AircraftState, gear_spec: GearSpec,
                          n_steps: int = 6,
                          predictor: LandingPathPredictor | None = None,
                          commanded_touchdown_xy_m: tuple | None = None) -> list:
        """접근 경로상 여러 시점의 예상 접촉 영역을 시간 순으로 생성한다.

        [수정 이유 - 예측부의 시간축 구체화]
          종전에는 "지금 예측한 접지 시점" 하나의 접촉 영역만 산출물로 남았다.
          그러나 본 발명의 예측부는 접근이 진행될수록 접지점 불확실성이 줄어
          예상 접촉 영역이 점차 좁아진다는 점에 특징이 있다.
          그 축소 과정을 하나의 시퀀스 자료구조로 만들어,
          예측부 도면과 청구항의 "시간에 따라 축소되는 예상 접촉 영역" 표현에
          직접 대응하는 근거를 남긴다.

        구현 방침 : sigma(t) 를 여기서 다시 계산하지 않는다.
          기체 상태만 propagate_state() 로 미래 시점으로 옮긴 뒤,
          불확실성 산출은 LandingPathPredictor.predict() 에 그대로 맡긴다.
          예측식을 한 곳에만 두어 두 계산이 어긋나지 않게 하기 위함이다.

        Args:
            state       : 현재 기체 상태
            gear_spec   : 기체 랜딩기어 제원
            n_steps     : 생성할 시점 수 (현재 시점 ~ 접지 시점을 균등 분할)
            predictor   : 사용할 경로 예측부. None 이면 기본 설정으로 생성
            commanded_touchdown_xy_m : 버티포트가 지시한 목표 접지점
        Returns:
            ContactSequenceStep[] (시간 오름차순, 마지막 원소가 접지 시점)
        """
        predictor = predictor or LandingPathPredictor(self.config)

        def _make_step(t_s: float, st: AircraftState) -> ContactSequenceStep:
            path = predictor.predict(
                st, commanded_touchdown_xy_m=commanded_touchdown_xy_m)
            eigvals = np.linalg.eigvalsh(path.touchdown_cov)
            return ContactSequenceStep(
                t_s=float(t_s),
                time_to_touchdown_s=float(path.time_to_touchdown_s),
                altitude_m=float(st.altitude_m),
                path=path,
                zones=self.generate(path, gear_spec),
                sigma_m=float(np.sqrt(max(np.mean(eigvals), 1e-12))),
            )

        base = predictor.predict(
            state, commanded_touchdown_xy_m=commanded_touchdown_xy_m)

        # 접지 시점을 확정할 수 없으면(호버링 등) 현재 시점 하나만 돌려준다.
        if not base.valid or not np.isfinite(base.time_to_touchdown_s):
            return [_make_step(0.0, state)]

        ttd0 = float(base.time_to_touchdown_s)
        n = max(int(n_steps), 1)
        if n == 1 or ttd0 <= 0.0:
            return [_make_step(0.0, state)]

        steps = []
        for k in range(n):
            frac = k / (n - 1)
            dt = ttd0 * frac
            steps.append(_make_step(dt, propagate_state(state, dt)))
        return steps

    # ------------------------------------------------------------------
    def sample_contact_centers(self, path: LandingPath, gear_spec: GearSpec,
                               n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """몬테카를로용 접촉 중심 표본을 생성한다.

        접지점 위치 오차와 기수 방위각 오차를 함께 표본화하므로,
        기어들 사이의 상관관계(같은 기체이므로 함께 움직임)가 보존된다.

        Returns:
            (n_samples, n_gear, 2) 배열
        """
        td = np.asarray(path.touchdown_xy_m, dtype=float)
        offsets = np.asarray(gear_spec.gear_offsets_m, dtype=float)  # (G,2)

        # 접지점 표본 : 다변량 정규분포
        L = np.linalg.cholesky(path.touchdown_cov + np.eye(2) * 1e-12)
        td_samples = td + rng.standard_normal((n_samples, 2)) @ L.T   # (N,2)

        # 방위각 표본
        psi = path.heading_rad + rng.normal(0.0, path.heading_sigma_rad, n_samples)
        c, s = np.cos(psi), np.sin(psi)
        # (N,2,2) 회전 행렬을 오프셋에 적용
        rot_x = np.stack([c, -s], axis=1)   # (N,2)
        rot_y = np.stack([s, c], axis=1)    # (N,2)
        gx = offsets @ rot_x.T              # (G,N)
        gy = offsets @ rot_y.T              # (G,N)
        rotated = np.stack([gx.T, gy.T], axis=2)  # (N,G,2)

        return td_samples[:, None, :] + rotated

    # ------------------------------------------------------------------
    @staticmethod
    def hull_radius(zones: list) -> float:
        """모든 접촉 영역을 포함하는 스크리닝 반경 (접지점 기준)."""
        if not zones:
            return 0.0
        return float(max(np.linalg.norm(z.center_xy_m) + z.effective_radius_m for z in zones))
