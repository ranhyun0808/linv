"""
시스템 전체에서 주고받는 데이터 구조 정의.

특허 도면의 각 블록은 아래 자료구조를 입력/출력으로 연결된다.

    카메라 영상 입력부 -> CameraFrame
    FOD 탐지·분류부   -> CameraDetection[]
    LiDAR 측정부      -> LidarMeasurement[]
    센서 정보 융합부   -> FODObject[]
    기체 운항정보 입력 -> AircraftState
    착륙 예정 경로 예측부 -> LandingPath
    랜딩기어 예상 접촉 영역 생성부 -> ContactZone[]
    FOD 충돌 가능성 분석부 -> CollisionAnalysis[]
    위험도 산출부      -> RiskAssessment
    착륙 의사결정부    -> LandingDecision
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


# ---------------------------------------------------------------------------
# 1. 카메라 영상 입력부 산출물
# ---------------------------------------------------------------------------
@dataclass
class CameraFrame:
    """카메라 1 프레임."""

    image: np.ndarray            # HxWx3 BGR
    timestamp: float = field(default_factory=time.time)
    frame_id: int = 0
    source: str = "camera"


@dataclass
class CameraDetection:
    """FOD 탐지·분류부 출력 : FOD 의 종류·크기·위치."""

    class_name: str              # FOD 종류
    confidence: float            # 신뢰도 0~1
    bbox_px: tuple               # (x1, y1, x2, y2) 픽셀 좌표
    center_xy_m: tuple           # 버티포트 좌표계 중심 (x, y) [m]
    size_wh_m: tuple             # 지면 투영 크기 (w, h) [m]

    @property
    def max_dim_m(self) -> float:
        return float(max(self.size_wh_m))

    @property
    def radius_m(self) -> float:
        """FOD 를 원으로 근사했을 때의 반경 [m]."""
        return 0.5 * float(np.hypot(*self.size_wh_m)) if any(self.size_wh_m) else 0.0


# ---------------------------------------------------------------------------
# 2. LiDAR 측정부 산출물
# ---------------------------------------------------------------------------
@dataclass
class LidarMeasurement:
    """LiDAR 측정부 출력 : 객체의 거리 및 돌출 높이."""

    center_xy_m: tuple           # 클러스터 중심 (x, y) [m]
    range_m: float               # 센서로부터의 거리 [m]
    height_m: float              # 지면 평면 대비 돌출 높이 [m]
    footprint_m: tuple           # 클러스터 XY 크기 (w, h) [m]
    point_count: int = 0


# ---------------------------------------------------------------------------
# 3. 센서 정보 융합부 산출물
# ---------------------------------------------------------------------------
@dataclass
class FODObject:
    """융합된 FOD 객체. 종류·크기·위치(카메라) + 거리·돌출 높이(LiDAR)."""

    obj_id: int
    class_name: str
    confidence: float
    center_xy_m: tuple           # (x, y) [m]
    size_wh_m: tuple             # (w, h) [m]
    height_m: float              # 돌출 높이 [m]
    range_m: float               # LiDAR 거리 [m]
    fused: bool = False          # 카메라-LiDAR 양쪽에서 관측되었는지

    @property
    def radius_m(self) -> float:
        return 0.5 * float(np.hypot(*self.size_wh_m))

    @property
    def max_dim_m(self) -> float:
        return float(max(self.size_wh_m))

    @property
    def xy(self) -> np.ndarray:
        return np.asarray(self.center_xy_m, dtype=float)


# ---------------------------------------------------------------------------
# 4. 기체 운항정보 입력부 산출물
# ---------------------------------------------------------------------------
@dataclass
class AircraftState:
    """기체의 위치·속도·이동 방향."""

    position_m: tuple            # (x, y, z) [m], z 는 지면 기준 고도
    velocity_mps: tuple          # (vx, vy, vz) [m/s]
    heading_rad: float           # 기수 방위각 [rad], +x(East) 기준 반시계
    airframe_id: str = "generic_quad"
    timestamp: float = field(default_factory=time.time)

    @property
    def altitude_m(self) -> float:
        return float(self.position_m[2])

    @property
    def ground_speed_mps(self) -> float:
        return float(np.hypot(self.velocity_mps[0], self.velocity_mps[1]))

    @property
    def descent_rate_mps(self) -> float:
        """하강률 [m/s] (양수 = 하강 중)."""
        return -float(self.velocity_mps[2])


@dataclass
class GearSpec:
    """기체별 랜딩기어 배치 정보 (기술의 특징 2번)."""

    airframe_id: str
    # 기체 중심(무게중심) 기준 각 기어의 접지점 오프셋 [(x_front, y_left), ...] [m]
    # x : 기수 방향(+전방), y : 좌현 방향(+좌측)
    gear_offsets_m: tuple
    # 각 기어의 접지 풋프린트 반경 [m] (타이어 접지면/스키드 폭의 등가 반경)
    contact_radius_m: float = 0.09
    # 랜딩기어로 지상에 선 상태에서 기체 최하단(동체 하부·배터리팩 등)과
    # 지면 사이의 여유 높이 [m]
    #
    # [수정 이유 - 선행문헌2 차별화]
    #   선행문헌2는 FOD 의 종류·위치·크기를 "정량화"하고 DB 로 축적하는 데 그친다.
    #   돌출 높이 3 cm 라는 수치는 그 자체로는 위협도를 뜻하지 않는다.
    #   지상고 8 cm 인 소형 기체에게는 높이의 38 % 를 잠식하는 심각한 장애물이지만,
    #   지상고 38 cm 인 대형 eVTOL 에게는 8 % 에 불과해 타고 넘을 수 있다.
    #   즉 동일한 측정값이라도 "어느 기체가 착륙하는가"에 따라 위협도가 달라진다.
    #   본 필드는 그 판단 기준(기체별 상대 척도)을 제공하며,
    #   위험도 산출부의 clearance_ratio 계산에 사용된다.
    ground_clearance_m: float = 0.06
    # 기어 이름 (보고용)
    gear_names: tuple = ()

    def __post_init__(self):
        if not self.gear_names:
            self.gear_names = tuple(f"GEAR{i + 1}" for i in range(len(self.gear_offsets_m)))


# ---------------------------------------------------------------------------
# 5. 착륙 예정 경로 예측부 산출물
# ---------------------------------------------------------------------------
@dataclass
class LandingPath:
    """예측된 착륙 예정 경로."""

    waypoints_m: np.ndarray      # (N,3) 예측 경로점
    touchdown_xy_m: tuple        # 예상 접지점 (x, y) [m]
    time_to_touchdown_s: float   # 접지까지 남은 시간 [s]
    touchdown_cov: np.ndarray    # (2,2) 접지점 위치 공분산 [m^2]
    heading_rad: float           # 접지 시 예상 기수 방위각 [rad]
    heading_sigma_rad: float     # 방위각 불확실성 [rad]
    valid: bool = True
    note: str = ""


# ---------------------------------------------------------------------------
# 6. 랜딩기어 예상 접촉 영역 생성부 산출물
# ---------------------------------------------------------------------------
@dataclass
class ContactZone:
    """랜딩기어 1개의 예상 접촉 영역 (원 근사 + 불확실성)."""

    gear_name: str
    center_xy_m: np.ndarray      # 명목 접촉 중심 (2,)
    radius_m: float              # 접지 풋프린트 반경 [m]
    uncertainty_sigma_m: float   # 위치 불확실성 1 sigma [m]

    @property
    def effective_radius_m(self) -> float:
        """3 sigma 를 포함한 유효 접촉 반경 (시각화/스크리닝용)."""
        return self.radius_m + 3.0 * self.uncertainty_sigma_m


@dataclass
class ContactSequenceStep:
    """접근 경로상 한 시점의 랜딩기어 예상 접촉 영역 스냅샷.

    [수정 이유 - 예측부의 시간축 표현]
      종전 산출물은 "최종 접지 시점 하나"의 접촉 영역뿐이어서,
      접근이 진행될수록 불확실성이 줄어드는 과정이 자료구조에 남지 않았다.
      이 스냅샷을 시간 순으로 모으면 접촉 영역이 점차 좁아지는
      깔때기형 궤적이 하나의 산출물이 되며, 예측부 도면과
      청구항의 "시간에 따라 축소되는 예상 접촉 영역" 표현에 그대로 대응한다.
    """

    t_s: float                   # 현재 시점 기준 경과 시간 [s]
    time_to_touchdown_s: float   # 그 시점의 잔여 착륙시간 [s]
    altitude_m: float            # 그 시점의 기체 고도 [m]
    path: LandingPath            # 그 시점에 예측한 착륙 예정 경로
    zones: list                  # ContactZone[] - 그 시점의 예상 접촉 영역
    sigma_m: float               # 접지점 위치 불확실성 등가 1 sigma [m]


# ---------------------------------------------------------------------------
# 7. FOD 충돌 가능성 분석부 산출물
# ---------------------------------------------------------------------------
@dataclass
class CollisionAnalysis:
    """FOD 1개와 랜딩기어 예상 접촉 영역 사이의 분석 결과 (기술의 특징 3번)."""

    obj_id: int
    nearest_gear: str            # 가장 가까운 기어 이름
    distance_m: float            # 접촉 영역 경계까지의 최단 거리 [m] (음수 = 이미 중첩)
    overlap_ratio: float         # 명목 접촉 영역과의 중첩 면적 / FOD 면적 (0~1)
    collision_prob: float        # 접촉 확률 (0~1)
    per_gear_prob: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 8. 위험도 산출부 산출물
# ---------------------------------------------------------------------------
@dataclass
class ObjectRisk:
    """FOD 1개의 위험도 상세."""

    obj_id: int
    class_name: str
    severity: float              # 종류 가중치
    size_term: float             # 크기 항
    height_term: float           # 돌출 높이 항
    collision_prob: float        # 충돌 확률
    distance_m: float
    overlap_ratio: float
    risk: float                  # 최종 개별 위험도 0~1
    # 돌출 높이가 해당 기체의 지상고에서 차지하는 비율 (height_m / ground_clearance_m)
    #
    # [수정 이유] height_term 은 하한/상한으로 잘린 값이라 판정 근거로 읽기 어렵다.
    #   1.0 을 넘으면 "기체 최하단보다 높은 장애물"이라는 뜻이므로,
    #   자르기 전의 원 비율을 그대로 남겨 명세서·사후분석이 참조하게 한다.
    clearance_ratio: float = 0.0

    # --- 손상 경로 2채널 (작업 6) --------------------------------------
    #
    # [수정 이유] 종전에는 개별 위험도가 하나의 곱셈식으로만 산출되어,
    #   그 값이 "동체 하부를 때릴 위험"인지 "타이어를 관통할 위험"인지
    #   구별할 수 없었다. 두 경로는 물리적 기전도, 필요한 대응도 다르다.
    #   (전자는 기체 하부 점검, 후자는 타이어 점검·교체)
    #   따라서 채널별 값과 지배 경로를 함께 남겨, 판정 근거와 정비 지시가
    #   어느 손상 기전에서 나온 것인지 추적 가능하게 한다.
    risk_fuselage: float = 0.0   # 동체 하부 접촉 채널 (지상고 기반)
    risk_tire: float = 0.0       # 타이어·랜딩기어 손상 채널 (경도 기반)
    hardness: float = 0.0        # 재질 경도계수
    damage_path: str = "none"    # 지배적 손상 경로 : "fuselage" / "tire" / "none"

    def to_dict(self) -> dict:
        return {
            "obj_id": self.obj_id,
            "class": self.class_name,
            "severity": round(self.severity, 4),
            "size_term": round(self.size_term, 4),
            "height_term": round(self.height_term, 4),
            "clearance_ratio": round(self.clearance_ratio, 4),
            "hardness": round(self.hardness, 4),
            "risk_fuselage": round(self.risk_fuselage, 4),
            "risk_tire": round(self.risk_tire, 4),
            "damage_path": self.damage_path,
            "collision_prob": round(self.collision_prob, 4),
            "distance_m": round(self.distance_m, 4),
            "overlap_ratio": round(self.overlap_ratio, 4),
            "risk": round(self.risk, 4),
        }


@dataclass
class RiskAssessment:
    """착륙 구역 전체의 종합 위험도."""

    total_risk: float                     # 0~1
    object_risks: list                    # ObjectRisk[]
    dominant_obj_id: int | None = None    # 위험도 최대 객체
    ignored_obj_ids: list = field(default_factory=list)  # 경로와 무관하여 제외된 객체


# ---------------------------------------------------------------------------
# 9. 착륙 의사결정부 산출물
# ---------------------------------------------------------------------------
class DecisionStage(str, Enum):
    """판정 단계.

    [수정 이유 - 2단 판정 구조]
      착륙 판정은 잔여 착륙시간(TTD)에 따라 성격이 완전히 달라진다.

      PRELIMINARY (사전 판정, TTD >= stage_switch_ttd_s)
        접지점이 아직 실측 운동학보다 버티포트가 지시한 목표 접지점에
        더 의존하는 구간이다. 동시에 지상 청소로 위험을 해소할 시간도
        남아 있으므로, 이 단계의 결론은 주로 청소 요청과 재검사다.
        이 단계의 승인은 확정이 아니라 잠정이다.

      FINAL (확정 판정, TTD < stage_switch_ttd_s)
        접지점이 실측 운동학으로 좁혀져 충돌 확률이 뚜렷해지는 구간이다.
        반면 지상 조치는 더 이상 시간 안에 끝나지 않으므로,
        남은 선택지는 기체 측 조치(착륙 승인 또는 보류/복행)뿐이다.

      두 단계를 구분해 기록해야, 같은 CLEAN_REQUEST 라도 "아직 치울 수 있어서
      내린 지시"인지 "이미 늦었지만 위험을 알린 것"인지 사후에 구별할 수 있다.
    """

    PRELIMINARY = "PRELIMINARY"   # 사전 판정 (지상 조치 가능 구간)
    FINAL = "FINAL"               # 확정 판정 (기체 조치만 가능한 구간)


class DecisionType(str, Enum):
    APPROVE = "APPROVE"          # 착륙 승인
    REINSPECT = "REINSPECT"      # 재검사
    HOLD = "HOLD"                # 착륙 보류
    CLEAN_REQUEST = "CLEAN_REQUEST"  # 청소 요청


@dataclass
class LandingDecision:
    """최종 의사결정 결과 (기술의 특징 5번)."""

    decision: DecisionType
    total_risk: float
    reason: str
    thresholds: dict
    # 판정 단계 (사전 / 확정) - DecisionStage 참조
    stage: DecisionStage = DecisionStage.FINAL
    assessment: RiskAssessment | None = None
    timestamp: float = field(default_factory=time.time)
    # 청소 요청 시 우선 제거 대상 (발명의 효과 : 청소 우선순위 설정)
    cleaning_priority: list = field(default_factory=list)
    # TTC(잔여 착륙시간) 기반 판정의 시간 수지 내역
    #
    # [수정 이유] 판정이 "위험도 임계값 초과" 하나로 결정되지 않고
    #   TTD(잔여 착륙시간)와 제거 소요시간의 비교로 갈리게 되었으므로,
    #   그 비교 근거를 구조화된 형태로 남긴다. reason 문자열은 사람이 읽는 용도이고
    #   이 필드는 운영 시스템·명세서 작성·사후 분석이 수치로 참조하는 용도이다.
    #   키 : ttd_s, required_s, removal_s, response_delay_s, verify_scan_s,
    #        safety_margin_s, n_targets, time_feasible, per_object
    timing: dict = field(default_factory=dict)

    def summary(self) -> str:
        return (f"[{self.decision.value}] risk={self.total_risk:.3f} "
                f"({self.stage.value}) :: {self.reason}")
