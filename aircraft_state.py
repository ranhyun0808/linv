"""
[블록 5] 기체 운항정보 입력부 (위치·속도·이동 방향)

접근 중인 UAM 기체의 텔레메트리(위치·속도·기수방위)를 수신하고,
기체 형식별 랜딩기어 배치 정보(GearSpec)를 조회한다.

랜딩기어 배치 정보는 특허 기술의 특징 2번
"기체별 랜딩기어 배치 정보를 이용하여 예상 접촉 영역을 생성한다"의 근거 데이터이다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schemas import AircraftState, GearSpec

# ---------------------------------------------------------------------------
# 기체 형식별 랜딩기어 제원 데이터베이스
#   gear_offsets_m     : 기체 중심 기준 (x=전방, y=좌측) 오프셋 [m]
#   contact_radius_m   : 접지 풋프린트 등가 반경 [m]
#   ground_clearance_m : 지상에 선 상태에서 기체 최하단과 지면 사이 여유 높이 [m]
#
# [수정 이유 - 지상고(ground clearance) 축 도입]
#   FOD 의 돌출 높이는 절대값만으로 위협도를 말해 주지 않는다.
#   같은 3 cm 돌이라도 지상고 8 cm 인 소형 기체에게는 여유의 38 % 를 잠식하지만,
#   지상고 38 cm 인 대형 eVTOL 에게는 8 % 여서 타고 넘을 수 있다.
#   따라서 기체마다 지상고를 등록해 두고, 위험도 산출부가
#   "측정된 돌출 높이 / 해당 기체의 지상고" 로 상대 위협도를 계산하게 한다.
#   이것이 선행문헌2(FOD 를 정량화해 DB 로 축적)와 구별되는 지점이다.
#   문헌2 는 값을 기록하는 데서 끝나지만, 본 발명은 그 값을
#   착륙하려는 특정 기체의 제원에 비추어 해석한다.
#
#   아래 지상고 값은 각 형식의 대표적인 기체 하부 여유를 기준으로 한 것이며,
#   실제 운용 기체의 실측값으로 교체할 것.
# ---------------------------------------------------------------------------
GEAR_DATABASE = {
    # 시험용 쿼드로터 (본 과제 모형 기체)
    "generic_quad": GearSpec(
        airframe_id="generic_quad",
        gear_offsets_m=((0.22, 0.22), (0.22, -0.22), (-0.22, 0.22), (-0.22, -0.22)),
        contact_radius_m=0.035,
        # 짧은 랜딩 레그를 단 소형 쿼드로터. 하부 배터리팩까지 여유가 거의 없다.
        ground_clearance_m=0.08,
        gear_names=("FL", "FR", "RL", "RR"),
    ),
    # 스키드형 기체 (좌우 2개의 긴 접지면을 3점씩 근사)
    "skid_type": GearSpec(
        airframe_id="skid_type",
        gear_offsets_m=((0.8, 0.6), (0.0, 0.6), (-0.8, 0.6),
                        (0.8, -0.6), (0.0, -0.6), (-0.8, -0.6)),
        contact_radius_m=0.06,
        # 스키드 높이만큼 동체가 떠 있어 소형기보다 여유가 크다.
        ground_clearance_m=0.25,
        gear_names=("L1", "L2", "L3", "R1", "R2", "R3"),
    ),
    # eVTOL 급 3점식 랜딩기어 (전륜 1 + 주륜 2)
    "evtol_tricycle": GearSpec(
        airframe_id="evtol_tricycle",
        gear_offsets_m=((1.85, 0.0), (-0.95, 1.30), (-0.95, -1.30)),
        contact_radius_m=0.12,
        # 대형 랜딩기어를 가진 전륜식 eVTOL. 하부 여유가 가장 크다.
        ground_clearance_m=0.38,
        gear_names=("NOSE", "MAIN_L", "MAIN_R"),
    ),
    # eVTOL 급 4점식
    "evtol_quad": GearSpec(
        airframe_id="evtol_quad",
        gear_offsets_m=((1.40, 1.10), (1.40, -1.10), (-1.40, 1.10), (-1.40, -1.10)),
        contact_radius_m=0.11,
        # 4점식 eVTOL. 동체 하부에 배터리팩이 있어 전륜식보다는 낮다.
        ground_clearance_m=0.32,
        gear_names=("FL", "FR", "RL", "RR"),
    ),
}


def get_gear_spec(airframe_id: str) -> GearSpec:
    """기체 형식 ID 로 랜딩기어 제원을 조회한다. 미등록 시 기본형을 반환."""
    return GEAR_DATABASE.get(airframe_id, GEAR_DATABASE["generic_quad"])


def register_gear_spec(spec: GearSpec):
    """신규 기체 형식을 데이터베이스에 등록한다."""
    GEAR_DATABASE[spec.airframe_id] = spec


def load_gear_database(path: str | Path):
    """JSON 파일로부터 기체 제원을 추가 등록한다.

    JSON 형식 예:
        [{"airframe_id": "my_uam",
          "gear_offsets_m": [[1.5,0.0],[-1.0,1.2],[-1.0,-1.2]],
          "contact_radius_m": 0.10,
          "ground_clearance_m": 0.35,
          "gear_names": ["NOSE","MAIN_L","MAIN_R"]}]

    [수정 이유] ground_clearance_m 은 위험도 산출부가 돌출 높이를 기체별
      상대 위협도로 환산할 때 쓰는 값이므로, 외부 제원 파일에서도 등록할 수
      있어야 한다. 키가 없으면 GearSpec 의 기본값(0.06 m)이 적용되는데,
      이는 소형기 기준의 보수적인 값이라 실제보다 위험도를 높게 산출한다.
      대형 기체를 등록할 때는 반드시 명시할 것.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in data:
        register_gear_spec(
            GearSpec(
                airframe_id=item["airframe_id"],
                gear_offsets_m=tuple(tuple(o) for o in item["gear_offsets_m"]),
                contact_radius_m=float(item.get("contact_radius_m", 0.09)),
                ground_clearance_m=float(item.get("ground_clearance_m", 0.06)),
                gear_names=tuple(item.get("gear_names", ())),
            )
        )


class AircraftStateInput:
    """기체 운항정보 입력부.

    실 운용에서는 MAVLink/ADS-B 등으로부터 상태를 갱신하고,
    시험에서는 update() 로 직접 주입하거나 SimulatedApproach 를 사용한다.
    """

    def __init__(self, airframe_id: str = "generic_quad"):
        self.airframe_id = airframe_id
        self._state: AircraftState | None = None

    def update(self, position_m: tuple, velocity_mps: tuple, heading_rad: float) -> AircraftState:
        self._state = AircraftState(
            position_m=tuple(float(v) for v in position_m),
            velocity_mps=tuple(float(v) for v in velocity_mps),
            heading_rad=float(heading_rad),
            airframe_id=self.airframe_id,
        )
        return self._state

    def update_from_mavlink(self, msg: dict) -> AircraftState:
        """MAVLink LOCAL_POSITION_NED + ATTITUDE 형태의 dict 를 상태로 변환.

        NED(북-동-하) 좌표를 버티포트 ENU(동-북-상) 좌표로 변환한다.
        """
        x_ned, y_ned, z_ned = msg["x"], msg["y"], msg["z"]
        vx, vy, vz = msg["vx"], msg["vy"], msg["vz"]
        yaw_ned = msg.get("yaw", 0.0)  # 북 기준 시계방향
        return self.update(
            position_m=(y_ned, x_ned, -z_ned),
            velocity_mps=(vy, vx, -vz),
            heading_rad=float(np.pi / 2.0 - yaw_ned),
        )

    @property
    def state(self) -> AircraftState | None:
        return self._state

    @property
    def gear_spec(self) -> GearSpec:
        return get_gear_spec(self.airframe_id)


class SimulatedApproach:
    """접근-착륙 시나리오 생성기 (시험용).

    지정한 시작 위치에서 목표 접지점까지 등속 접근 + 일정 하강률로 강하하는
    기체 상태를 시간 순서대로 생성한다.
    """

    def __init__(self, start_position_m=(-25.0, -8.0, 30.0), touchdown_xy_m=(0.0, 0.0),
                 approach_speed_mps: float = 6.0, descent_rate_mps: float = 2.0,
                 heading_rad: float | None = None, airframe_id: str = "evtol_quad"):
        self.start = np.asarray(start_position_m, dtype=float)
        self.target = np.asarray(touchdown_xy_m, dtype=float)
        self.approach_speed = float(approach_speed_mps)
        self.descent_rate = float(descent_rate_mps)
        self.airframe_id = airframe_id

        delta = self.target - self.start[:2]
        self.course = float(np.arctan2(delta[1], delta[0]))
        self.heading = self.course if heading_rad is None else float(heading_rad)

    def state_at(self, t: float) -> AircraftState:
        """t 초 시점의 기체 상태."""
        horiz_dir = np.array([np.cos(self.course), np.sin(self.course)])
        pos_xy = self.start[:2] + horiz_dir * self.approach_speed * t
        alt = max(self.start[2] - self.descent_rate * t, 0.0)
        vel = (horiz_dir[0] * self.approach_speed,
               horiz_dir[1] * self.approach_speed,
               -self.descent_rate if alt > 0 else 0.0)
        return AircraftState(
            position_m=(float(pos_xy[0]), float(pos_xy[1]), float(alt)),
            velocity_mps=vel,
            heading_rad=self.heading,
            airframe_id=self.airframe_id,
        )

    def sequence(self, dt: float = 0.5, until_altitude_m: float = 0.0) -> list:
        """접지까지의 상태 시퀀스를 생성한다."""
        states, t = [], 0.0
        while True:
            s = self.state_at(t)
            states.append(s)
            if s.altitude_m <= until_altitude_m:
                break
            t += dt
            if t > 600:  # 안전 장치
                break
        return states
