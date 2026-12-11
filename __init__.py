"""
linv_patent
===========
착륙 예정 경로기반 FOD 위험도 예측 및 착륙승인 시스템
(Landing Path-Based FOD Risk Prediction and Landing Approval System)

옴니아이 버티비전 컨소시엄 (KNUIS + ARION) / 특허 출원용 참조 구현

모듈 구성 (특허 대표도면의 블록 순서와 1:1 대응)
    config.py             전역 설정 및 위험도 기준
    schemas.py            블록 간 데이터 구조
    camera_input.py       [1] 카메라 영상 입력부 + 지면 좌표 변환
    fod_detector.py       [2] FOD 탐지·분류부 (종류·크기·위치)
    lidar_module.py       [3] LiDAR 측정부 (거리·돌출 높이)
    sensor_fusion.py      [4] 센서 정보 융합부
    aircraft_state.py     [5] 기체 운항정보 입력부 + 랜딩기어 제원 DB
    landing_path.py       [6] 착륙 예정 경로 예측부
    gear_contact.py       [7] 랜딩기어 예상 접촉 영역 생성부
    collision_analysis.py [8] FOD 충돌 가능성 분석부
    risk_calculator.py    [9] 위험도 산출부
    decision.py           [10] 착륙 의사결정부
    feedback_store.py     [11] 착륙 결과 저장 및 기준 보정부
    system.py             전체 통합 오케스트레이터
    run_demo.py           콘솔 데모 시나리오 실행기
    live_demo.py          실시간 웹캠 시연 프로그램 (발표용)
    visualize.py          판정 결과 시각화
"""

from .config import (DEFAULT_CONFIG, CleaningParams, RiskParams, SystemConfig,
                     Thresholds, hardness_of, normalize_class_key, removal_time_of,
                     severity_of)
from .schemas import (
    AircraftState,
    CameraDetection,
    CollisionAnalysis,
    ContactSequenceStep,
    ContactZone,
    DecisionStage,
    DecisionType,
    FODObject,
    GearSpec,
    LandingDecision,
    LandingPath,
    LidarMeasurement,
    ObjectRisk,
    RiskAssessment,
)
from .camera_input import CameraInput, GroundProjector
from .fod_detector import ScriptedDetector, YOLODetector, build_detector
from .lidar_module import LidarModule, synthesize_point_cloud
from .sensor_fusion import SensorFusion
from .aircraft_state import AircraftStateInput, SimulatedApproach, get_gear_spec, register_gear_spec
from .landing_path import LandingPathPredictor, propagate_state
from .gear_contact import GearContactGenerator
from .collision_analysis import CollisionAnalyzer
from .risk_calculator import RiskCalculator
from .decision import LandingDecisionMaker
from .feedback_store import (
    OUTCOME_ABORTED,
    OUTCOME_CONTACT,
    OUTCOME_DAMAGE,
    OUTCOME_SAFE,
    FeedbackStore,
)
from .system import CycleResult, LandingApprovalSystem

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_CONFIG", "SystemConfig", "RiskParams", "Thresholds", "CleaningParams",
    "severity_of", "hardness_of", "removal_time_of", "normalize_class_key",
    "AircraftState", "CameraDetection", "CollisionAnalysis", "ContactZone",
    "ContactSequenceStep",
    "DecisionStage", "DecisionType", "FODObject", "GearSpec", "LandingDecision", "LandingPath",
    "LidarMeasurement", "ObjectRisk", "RiskAssessment",
    "CameraInput", "GroundProjector",
    "ScriptedDetector", "YOLODetector", "build_detector",
    "LidarModule", "synthesize_point_cloud",
    "SensorFusion",
    "AircraftStateInput", "SimulatedApproach", "get_gear_spec", "register_gear_spec",
    "LandingPathPredictor", "propagate_state", "GearContactGenerator", "CollisionAnalyzer",
    "RiskCalculator", "LandingDecisionMaker",
    "FeedbackStore", "OUTCOME_SAFE", "OUTCOME_CONTACT", "OUTCOME_DAMAGE", "OUTCOME_ABORTED",
    "LandingApprovalSystem", "CycleResult",
]
