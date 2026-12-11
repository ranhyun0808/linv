"""
착륙 예정 경로기반 FOD 위험도 예측 및 착륙승인 시스템 - 통합 오케스트레이터

특허 도면(대표도면)의 전체 처리 흐름을 그대로 코드로 구현한 상위 모듈이다.

    카메라 영상 입력부 ─┐
                        ├→ 센서 정보 융합부 → 착륙 예정 경로 예측부
    LiDAR 측정부      ─┘                      → 랜딩기어 예상 접촉 영역 생성부
    기체 운항정보 입력 ┘                      → FOD 충돌 가능성 분석부
                                              → 위험도 산출부
                                              → 착륙 의사결정부
                                              → (착륙 결과 저장 / 기준 보정)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .aircraft_state import get_gear_spec
from .camera_input import CameraInput
from .collision_analysis import CollisionAnalyzer
from .config import DEFAULT_CONFIG, SystemConfig
from .decision import LandingDecisionMaker
from .fod_detector import BaseFODDetector, ScriptedDetector
from .feedback_store import FeedbackStore
from .gear_contact import GearContactGenerator
from .landing_path import LandingPathPredictor
from .lidar_module import LidarModule
from .risk_calculator import RiskCalculator
from .schemas import AircraftState, LandingDecision
from .sensor_fusion import SensorFusion


@dataclass
class CycleResult:
    """1회 판정 사이클의 전체 산출물 (디버깅/시각화/보고서용)."""

    detections: list = field(default_factory=list)
    measurements: list = field(default_factory=list)
    objects: list = field(default_factory=list)
    path: object = None
    zones: list = field(default_factory=list)
    analyses: list = field(default_factory=list)
    assessment: object = None
    decision: LandingDecision | None = None

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON 직렬화 가능한 요약."""
        d = {
            "n_camera_detections": len(self.detections),
            "n_lidar_measurements": len(self.measurements),
            "objects": [
                {
                    "obj_id": o.obj_id,
                    "class": o.class_name,
                    "xy_m": [round(v, 4) for v in o.center_xy_m],
                    "size_m": [round(v, 4) for v in o.size_wh_m],
                    "height_m": round(float(o.height_m), 4),
                    "fused": o.fused,
                }
                for o in self.objects
            ],
        }
        if self.path is not None:
            d["landing_path"] = {
                "touchdown_xy_m": [round(v, 4) for v in self.path.touchdown_xy_m],
                "time_to_touchdown_s": (round(self.path.time_to_touchdown_s, 3)
                                        if np.isfinite(self.path.time_to_touchdown_s) else None),
                "heading_deg": round(float(np.rad2deg(self.path.heading_rad)), 2),
                "sigma_m": round(float(np.sqrt(np.mean(np.linalg.eigvalsh(self.path.touchdown_cov)))), 4),
                "valid": self.path.valid,
            }
        if self.zones:
            d["contact_zones"] = [
                {
                    "gear": z.gear_name,
                    "center_xy_m": [round(float(v), 4) for v in z.center_xy_m],
                    "radius_m": round(z.radius_m, 4),
                    "sigma_m": round(z.uncertainty_sigma_m, 4),
                }
                for z in self.zones
            ]
        if self.analyses:
            d["collision"] = [
                {
                    "obj_id": a.obj_id,
                    "nearest_gear": a.nearest_gear,
                    "distance_m": round(a.distance_m, 4),
                    "overlap_ratio": round(a.overlap_ratio, 4),
                    "collision_prob": round(a.collision_prob, 4),
                }
                for a in self.analyses
            ]
        if self.assessment is not None:
            d["risk"] = {
                "total": round(self.assessment.total_risk, 4),
                "objects": [r.to_dict() for r in self.assessment.object_risks],
                "ignored_obj_ids": self.assessment.ignored_obj_ids,
            }
        if self.decision is not None:
            d["decision"] = {
                "type": self.decision.decision.value,
                "reason": self.decision.reason,
                "thresholds": self.decision.thresholds,
                # TTC 기반 판정의 시간 수지 (TTD vs 제거 소요시간)
                "timing": self.decision.timing,
                "cleaning_priority": self.decision.cleaning_priority,
            }
        return d

    def save_json(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


class LandingApprovalSystem:
    """전체 시스템."""

    def __init__(self,
                 camera: CameraInput | None = None,
                 detector: BaseFODDetector | None = None,
                 lidar: LidarModule | None = None,
                 config: SystemConfig = DEFAULT_CONFIG,
                 feedback: FeedbackStore | None = None):
        self.config = config
        self.camera = camera or CameraInput.simulated()
        self.detector = detector or ScriptedDetector(objects=[])
        self.lidar = lidar or LidarModule()

        self.fusion = SensorFusion(config)
        self.path_predictor = LandingPathPredictor(config)
        self.contact_generator = GearContactGenerator(config)
        self.collision_analyzer = CollisionAnalyzer(config)
        self.risk_calculator = RiskCalculator(config)
        self.decision_maker = LandingDecisionMaker(config)
        self.feedback = feedback

        # 피드백 저장소가 있으면 시작 시 임계값을 보정된 값으로 맞춘다.
        if self.feedback is not None:
            th, _ = self.feedback.calibrate(config.thresholds)
            self.decision_maker.set_thresholds(th)

    # ------------------------------------------------------------------
    def run_cycle(self, aircraft: AircraftState,
                  point_cloud: np.ndarray | None = None,
                  commanded_touchdown_xy_m: tuple | None = None) -> CycleResult:
        """1회 판정 사이클을 수행한다.

        Args:
            aircraft    : 기체 운항정보 (위치·속도·방향)
            point_cloud : (N,3) LiDAR 포인트 클라우드. None 이면 카메라 단독 운용
            commanded_touchdown_xy_m : 버티포트가 지시한 목표 접지점
        Returns:
            CycleResult
        """
        result = CycleResult()

        # --- 1. 카메라 영상 입력부 + FOD 탐지·분류부 ---------------------
        frame = self.camera.read()
        if frame is not None:
            result.detections = self.detector.detect(frame, self.camera.projector)

        # --- 2. LiDAR 측정부 -------------------------------------------
        if point_cloud is not None:
            result.measurements = self.lidar.measure(point_cloud)

        # --- 3. 센서 정보 융합부 ----------------------------------------
        self.fusion.reset_ids()
        objects = self.fusion.fuse(result.detections, result.measurements)
        result.objects = self.fusion.filter_to_pad(objects)

        # --- 4. 착륙 예정 경로 예측부 -----------------------------------
        result.path = self.path_predictor.predict(
            aircraft, commanded_touchdown_xy_m=commanded_touchdown_xy_m)

        # --- 5. 랜딩기어 예상 접촉 영역 생성부 ---------------------------
        gear_spec = get_gear_spec(aircraft.airframe_id)
        result.zones = self.contact_generator.generate(result.path, gear_spec)

        # --- 6. FOD 충돌 가능성 분석부 ----------------------------------
        result.analyses = self.collision_analyzer.analyze(
            result.objects, result.path, gear_spec, zones=result.zones)

        # --- 7. 위험도 산출부 -------------------------------------------
        # 지상고 대비 상대 위협도를 계산하기 위해 기체 제원을 함께 전달한다.
        result.assessment = self.risk_calculator.assess(
            result.objects, result.analyses, gear_spec)

        # --- 8. 착륙 의사결정부 -----------------------------------------
        result.decision = self.decision_maker.decide(result.assessment, result.path)

        return result

    # ------------------------------------------------------------------
    def run_approach(self, states: list, point_cloud: np.ndarray | None = None,
                     commanded_touchdown_xy_m: tuple | None = None,
                     verbose: bool = True) -> list:
        """접근 구간 전체(고고도 -> 접지)에 대해 반복 판정한다.

        접지가 가까워질수록 경로 불확실성이 줄어들어 위험도가 수렴하는 과정을
        관찰할 수 있다.
        """
        results = []
        for st in states:
            res = self.run_cycle(st, point_cloud, commanded_touchdown_xy_m)
            results.append(res)
            if verbose:
                ttd = res.path.time_to_touchdown_s
                ttd_s = f"{ttd:5.1f}s" if np.isfinite(ttd) else "  inf"
                print(f"  alt={st.altitude_m:5.1f}m  TTD={ttd_s}  "
                      f"TD=({res.path.touchdown_xy_m[0]:+.2f},{res.path.touchdown_xy_m[1]:+.2f})  "
                      f"risk={res.assessment.total_risk:.3f}  -> {res.decision.decision.value}")
        return results

    # ------------------------------------------------------------------
    def report_outcome(self, decision: LandingDecision, outcome: str,
                       aircraft_id: str = "", recalibrate: bool = True) -> dict:
        """착륙 결과를 저장하고 필요 시 판정 기준을 재보정한다.

        [수정 이유 - 2층 자기보정의 연결]
          종전에는 임계값(Thresholds)만 재보정했다. 이제 위험도 산식의
          종류별 심각도(severity_table)까지 함께 보정하여,
          "어디서 자를 것인가"(경계선)와 "무엇을 얼마나 위험하게 볼 것인가"(산식)가
          모두 운용 결과로 갱신되게 한다.

          두 보정은 같은 SystemConfig 인스턴스를 갱신하며, RiskCalculator 와
          LandingDecisionMaker 가 그 인스턴스를 참조하고 있으므로
          다음 판정 사이클부터 즉시 반영된다.
        """
        if self.feedback is None:
            raise RuntimeError("FeedbackStore 가 설정되지 않았습니다.")
        rec = self.feedback.record(decision, outcome, aircraft_id)
        info = {"record": rec}

        if recalibrate:
            # 1층 : 판정 경계선 보정
            th, cal = self.feedback.calibrate(self.decision_maker.thresholds)
            self.decision_maker.set_thresholds(th)
            info["calibration"] = cal

            # 2층 : 위험도 산식(종류별 심각도) 보정
            new_risk, sev_cal = self.feedback.calibrate_severity(self.config.risk)
            self.config.risk = new_risk
            info["severity_calibration"] = sev_cal

        return info
