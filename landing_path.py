"""
[블록 6] 착륙 예정 경로 예측부

기체의 위치·속도·이동 방향으로부터 착륙 예정 경로와 예상 접지점(touchdown point)을
산출하고, 그 불확실성(공분산)을 함께 추정한다.

예측 방식
    1) 현재 하강률로 지면(z=0)에 도달하기까지의 시간 t_td 를 구한다.
    2) 수평 속도를 적분하여 접지점을 예측한다.
       버티포트가 목표 접지점을 지시한 경우 두 Gaussian estimate를
       역공분산(precision) 가중으로 융합한다.
    3) 접지점 불확실성을 유도 비행체 포화 모델로 산출한다.
       sigma(t) = sqrt(sigma0^2 + sigma_inf^2 * (1 - exp(-t/tau)))

접지점 불확실성은 뒤이어 랜딩기어 예상 접촉 영역의 크기를 결정하고,
최종적으로 충돌 확률 계산에 그대로 반영된다.
"""

from __future__ import annotations

import numpy as np

from .config import DEFAULT_CONFIG, SystemConfig
from .schemas import AircraftState, LandingPath


def propagate_state(state: AircraftState, dt: float) -> AircraftState:
    """기체 상태를 dt 초 뒤로 전파한다 (등속 가정).

    [수정 이유 - 시간축 접촉영역 시퀀스 지원]
      접근이 진행될수록 접지점 불확실성이 줄어드는 "깔때기형" 궤적을 만들려면
      여러 미래 시점의 기체 상태가 필요하다. 이때 sigma(t) 를 시점마다 다시
      구현하면 예측식이 두 벌이 되어 어긋날 위험이 있다.
      따라서 상태만 전파하고 불확실성 산출은 LandingPathPredictor.predict() 에
      그대로 맡긴다. 전파 모델(등속)은 predict() 가 접지점을 외삽할 때 쓰는
      가정과 동일하므로 두 계산이 일관된다.

    Args:
        state : 현재 기체 상태
        dt    : 전파할 시간 [s]
    Returns:
        dt 초 뒤의 AircraftState (고도는 0 미만으로 내려가지 않는다)
    """
    pos = np.asarray(state.position_m, dtype=float)
    vel = np.asarray(state.velocity_mps, dtype=float)
    new_pos = pos + vel * float(dt)
    new_pos[2] = max(float(new_pos[2]), 0.0)
    return AircraftState(
        position_m=(float(new_pos[0]), float(new_pos[1]), float(new_pos[2])),
        velocity_mps=tuple(float(v) for v in vel),
        heading_rad=float(state.heading_rad),
        airframe_id=state.airframe_id,
    )


class LandingPathPredictor:
    """착륙 예정 경로 예측부."""

    def __init__(self, config: SystemConfig = DEFAULT_CONFIG,
                 min_descent_rate_mps: float = 0.05):
        """
        [수정 이유 - 외부 인터페이스에서 탄도 파라미터 제거]
          종전 생성자는 accel_noise_mps2 / wind_drift_mps 를 받았다.
          이 둘은 자유낙하체의 탄도 분산을 규정하는 값으로, 유도 루프가 닫힌
          UAM 에는 물리적 의미가 맞지 않는다. 또한 호출부마다 임의로 조정되면서
          같은 시스템 안에서 예측 모델이 사실상 여러 벌로 갈라져 있었다.
          이제 불확실성은 config.geometry 의 (sigma0, sigma_inf, tau) 로만
          규정되며, 이 셋은 유도 시스템의 제원이므로 기체·인프라 단위로
          한 번 정해지고 호출부가 임의로 바꾸지 않는다.
        """
        self.config = config
        self.min_descent_rate = float(min_descent_rate_mps)

    # ------------------------------------------------------------------
    def touchdown_sigma(self, t_td: float) -> float:
        """잔여 착륙시간 t_td 에서의 접지점 불확실성 1 sigma [m] 을 산출한다.

        [수정 이유 - 유도 비행체 포화 모델]
          sigma(t) = sqrt(sigma0^2 + sigma_inf^2 * (1 - exp(-t/tau)))

          유도 루프가 닫힌 기체는 오차를 되먹여 계속 수정하므로 분산이
          발산하지 않는다. t -> inf 에서 sqrt(sigma0^2 + sigma_inf^2) 로
          수렴하는 유계 모델이며, t -> 0 에서는 종말 정확도 sigma0 로 간다.

        Args:
            t_td : 잔여 착륙시간 [s]
        """
        geo = self.config.geometry
        tau = max(float(geo.guidance_tau_s), 1e-6)
        growth = 1.0 - np.exp(-max(float(t_td), 0.0) / tau)
        return float(np.sqrt(geo.touchdown_sigma_xy_m ** 2
                             + geo.guidance_sigma_inf_m ** 2 * growth))

    @staticmethod
    def _fuse_gaussians(mu_path: np.ndarray, cov_path: np.ndarray,
                        mu_cmd: np.ndarray, cov_cmd: np.ndarray) -> tuple:
        """Two independent 2-D Gaussian estimates are fused by precision.

        [수정 이유 - 작업 7]
          기존에는 운동학적 접지점 예측과 버티포트 지시 접지점을
          시간 기반의 임의 가중치로 혼합했다. 이는 시간에 따른 공분산의
          비단조 현상을 만들 수 있고 평균과 공분산 결합의 통계적 근거가
          부족했다. 따라서 두 추정치를 독립 Gaussian estimate로 정의하고
          각 공분산에 따른 역공분산 가중 융합으로 변경했다.

        ``solve``로 precision을 구해 명시적인 역행렬 반복을 피한다.
        """
        eye = np.eye(2)
        precision_path = np.linalg.solve(cov_path, eye)
        precision_cmd = np.linalg.solve(cov_cmd, eye)
        precision = precision_path + precision_cmd
        cov_fused = np.linalg.solve(precision, eye)
        mu_fused = np.linalg.solve(
            precision, precision_path @ mu_path + precision_cmd @ mu_cmd)
        # 부동소수점 연산으로 생길 수 있는 미세한 비대칭만 제거한다.
        cov_fused = 0.5 * (cov_fused + cov_fused.T)
        return mu_fused, cov_fused

    # ------------------------------------------------------------------
    def predict(self, state: AircraftState, n_waypoints: int = 20,
                commanded_touchdown_xy_m: tuple | None = None) -> LandingPath:
        """착륙 예정 경로를 예측한다.

        Args:
            state : 현재 기체 상태
            commanded_touchdown_xy_m :
                버티포트가 지시한 목표 접지점. 주어지면 운동학 예측과
                Gaussian precision fusion으로 결합한다.
        """
        pos = np.asarray(state.position_m, dtype=float)
        vel = np.asarray(state.velocity_mps, dtype=float)
        alt = float(pos[2])
        descent = state.descent_rate_mps

        # --- 1) 접지까지 남은 시간 -------------------------------------
        if alt <= 1e-3:
            t_td = 0.0
            valid, note = True, "이미 접지 고도"
        elif descent < self.min_descent_rate:
            # 하강하지 않는 상태(호버링/상승)에서는 접지 시점을 확정할 수 없다.
            t_td = float("inf")
            valid, note = False, "하강률 부족 - 접지 시점 예측 불가"
        else:
            t_td = alt / descent
            valid, note = True, ""

        if not np.isfinite(t_td):
            # 호버링 중이면 현재 수직 하방을 잠정 접지점으로 사용한다.
            td_xy = pos[:2].copy()
            cov = np.eye(2) * (self.config.geometry.touchdown_sigma_xy_m ** 2) * 4.0
            waypoints = np.array([pos, [td_xy[0], td_xy[1], 0.0]], dtype=float)
            return LandingPath(
                waypoints_m=waypoints,
                touchdown_xy_m=(float(td_xy[0]), float(td_xy[1])),
                time_to_touchdown_s=float("inf"),
                touchdown_cov=cov,
                heading_rad=state.heading_rad,
                heading_sigma_rad=self.config.geometry.heading_sigma_rad * 2.0,
                valid=False,
                note=note,
            )

        # --- 2) 예상 접지점 -------------------------------------------
        mu_path = pos[:2] + vel[:2] * t_td

        # --- 3) 경로점 -------------------------------------------------
        ts = np.linspace(0.0, t_td, max(int(n_waypoints), 2))
        wp_xy = pos[:2][None, :] + vel[:2][None, :] * ts[:, None]
        # --- 4) 접지점 불확실성 (유도 비행체 포화 모델) ----------------
        sigma = self.touchdown_sigma(t_td)

        # 진행 방향(along-track)은 속도 오차의 영향을 더 크게 받으므로 이방성 부여
        course = np.arctan2(vel[1], vel[0]) if np.hypot(vel[0], vel[1]) > 1e-6 else state.heading_rad
        c, s = np.cos(course), np.sin(course)
        R = np.array([[c, -s], [s, c]])
        along = (sigma * 1.35) ** 2
        cross = (sigma * 0.85) ** 2
        cov_path = R @ np.diag([along, cross]) @ R.T

        if commanded_touchdown_xy_m is None:
            td_xy, cov = mu_path, cov_path
        else:
            mu_cmd = np.asarray(commanded_touchdown_xy_m, dtype=float)
            if mu_cmd.shape != (2,) or not np.all(np.isfinite(mu_cmd)):
                raise ValueError("commanded_touchdown_xy_m must contain two finite values")
            # sigma_cmd는 관제가 지정한 목표점 자체의 설정/좌표 불확실성이다.
            # 기체 위치 센서 오차와 동일한 값이 아니다.
            sigma_cmd = float(self.config.geometry.commanded_sigma_m)
            if not np.isfinite(sigma_cmd) or sigma_cmd <= 0.0:
                raise ValueError("geometry.commanded_sigma_m must be positive and finite")
            cov_cmd = np.eye(2) * sigma_cmd ** 2
            td_xy, cov = self._fuse_gaussians(mu_path, cov_path, mu_cmd, cov_cmd)

        if commanded_touchdown_xy_m is not None:
            # 접지점 보정량을 시간에 비례해 경로 전체에 분배
            corr = td_xy - mu_path
            wp_xy = wp_xy + corr[None, :] * (ts / max(t_td, 1e-6))[:, None]
        wp_z = np.clip(alt - descent * ts, 0.0, None)
        waypoints = np.column_stack([wp_xy, wp_z])

        heading_sigma = self.config.geometry.heading_sigma_rad * (1.0 + 0.05 * t_td)

        return LandingPath(
            waypoints_m=waypoints,
            touchdown_xy_m=(float(td_xy[0]), float(td_xy[1])),
            time_to_touchdown_s=float(t_td),
            touchdown_cov=cov,
            heading_rad=float(state.heading_rad),
            heading_sigma_rad=float(heading_sigma),
            valid=valid,
            note=note,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def is_within_pad(path: LandingPath, pad_radius_m: float) -> bool:
        """예상 접지점이 착륙 패드 내부인지 확인한다."""
        return float(np.linalg.norm(path.touchdown_xy_m)) <= pad_radius_m
