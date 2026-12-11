"""
실시간 웹캠 시연 프로그램

노트북 웹캠으로 착륙 패드를 내려다보는 상황을 모사한다.
    화면 전체 = 버티포트 착륙 패드
    화면에 놓인 물체 = FOD

물체를 랜딩기어 예상 접촉 영역 안팎으로 움직이면
판정(APPROVE / REINSPECT / HOLD / CLEAN_REQUEST)이 실시간으로 바뀐다.
이것이 특허의 핵심 주장 -- "FOD의 존재 여부"가 아니라
"착륙 예정 경로와의 충돌 가능성"으로 판단한다 -- 을 눈으로 보여준다.

실행:
    python3 -m linv_patent.live_demo

사용 순서:
    1) 빈 바닥(패드)이 화면에 보이는 상태에서 [B] 를 눌러 배경 등록
    2) 바닥에 물체를 놓는다 -> 자동 탐지
    3) 물체를 초록 원(랜딩기어 접촉 영역) 안팎으로 옮겨 본다
    4) [A] 로 기체 접근 시뮬레이션 (고도가 낮아지며 위험도가 수렴)
"""

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from .aircraft_state import get_gear_spec
from .camera_input import GroundProjector
from .collision_analysis import CollisionAnalyzer
from .config import SystemConfig
from .decision import LandingDecisionMaker
from .gear_contact import GearContactGenerator
from .landing_path import LandingPathPredictor
from .risk_calculator import RiskCalculator
from .schemas import AircraftState, CameraDetection, DecisionType
from .sensor_fusion import SensorFusion

# ---------------------------------------------------------------------------
# 화면 구성
# ---------------------------------------------------------------------------
PANEL_W = 560                    # 우측 정보 패널 폭
BG_COLOR = (18, 18, 18)          # 패널 배경
FG = (235, 235, 235)             # 기본 글자색
DIM = (150, 150, 150)            # 흐린 글자색
ACCENT = (0, 215, 255)           # 강조 (노랑)

# 판정별 색상 (BGR)
DECISION_COLOR = {
    DecisionType.APPROVE: (90, 220, 90),
    DecisionType.REINSPECT: (0, 215, 255),
    DecisionType.HOLD: (0, 150, 255),
    DecisionType.CLEAN_REQUEST: (60, 60, 255),
}

# [1]~[4] 키로 지정하는 FOD 종류
CLASS_CYCLE = [
    ("metal", 0.030),
    ("small_rock", 0.035),
    ("branch", 0.020),
    ("leaf", 0.004),
]


# ---------------------------------------------------------------------------
class BackgroundDiffDetector:
    """빈 착륙 패드 영상과의 차분으로 FOD 를 찾는 탐지부.

    고정 카메라가 빈 패드를 내려다보는 버티포트 상황에 그대로 맞는 방식이다.
    학습된 YOLO 가 없어도 동작하므로 시연에 안정적이다.
    """

    def __init__(self, threshold: int = 32, min_area_px: int = 250):
        self.threshold = int(threshold)
        self.min_area_px = int(min_area_px)
        self.background: np.ndarray | None = None

    def set_background(self, frame: np.ndarray):
        """현재 화면을 '빈 패드' 기준으로 등록한다."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.background = cv2.GaussianBlur(gray, (7, 7), 0)

    def detect(self, frame: np.ndarray, projector: GroundProjector,
               class_name: str) -> tuple:
        """FOD 를 탐지해 CameraDetection 목록과 마스크를 반환한다."""
        if self.background is None:
            return [], None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 0)

        diff = cv2.absdiff(self.background, gray)
        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            area = cv2.contourArea(c)
            if area < self.min_area_px:
                continue
            x, y, w, h = cv2.boundingRect(c)
            center_m, size_m = projector.bbox_to_ground((x, y, x + w, y + h))
            detections.append(
                CameraDetection(
                    class_name=class_name,
                    confidence=float(min(0.99, 0.5 + area / 20000.0)),
                    bbox_px=(float(x), float(y), float(x + w), float(y + h)),
                    center_xy_m=center_m,
                    size_wh_m=size_m,
                )
            )
        return detections, mask


# ---------------------------------------------------------------------------
class LiveDemo:
    """실시간 시연 애플리케이션."""

    def __init__(self, device: int = 0, pad_width_m: float = 1.2,
                 airframe: str = "generic_quad", width: int = 960, height: int = 720):
        self.cap = cv2.VideoCapture(device)
        if not self.cap.isOpened():
            raise SystemExit(f"카메라를 열 수 없습니다 (device={device}). "
                             f"--device 1 등 다른 번호로 시도해 보세요.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        ok, frame = self.cap.read()
        if not ok:
            raise SystemExit("카메라에서 프레임을 읽지 못했습니다.")

        # 웹캠 해상도와 무관하게 표시 크기를 고정한다.
        # (640x480 웹캠에서도 우측 패널 레이아웃이 동일하게 유지된다)
        self.view_w, self.view_h = 960, 720

        # 화면 가로 폭이 pad_width_m 에 해당하도록 지면 변환을 만든다.
        #   ground_width = 2 * h * tan(fov/2),  fov=90도 이면 h = width/2
        self.pad_width_m = float(pad_width_m)
        self.projector = GroundProjector.from_nadir_camera(
            (self.view_w, self.view_h), height_m=self.pad_width_m / 2.0, fov_deg=90.0)

        # --- 특허 파이프라인 구성 요소 -------------------------------
        self.config = SystemConfig()
        self.config.fato_radius_m = self.pad_width_m / 2.0
        # 소형 모형 기체는 eVTOL 실기보다 접지 정밀도가 높고 유도 오차도 작다.
        # [수정 이유] 종전에는 예측부 생성자에 탄도 파라미터를 직접 넘겨
        #   호출부마다 예측 모델이 갈라졌다. 이제 유도 제원을 config 에 두어
        #   예측식은 한 벌만 유지하고 값만 기체 규모에 맞게 조정한다.
        self.config.geometry.touchdown_sigma_xy_m = 0.06
        self.config.geometry.guidance_sigma_inf_m = 0.25
        self.config.geometry.guidance_tau_s = 2.5
        self.config.geometry.commanded_sigma_m = 0.10
        self.fusion = SensorFusion(self.config)
        self.predictor = LandingPathPredictor(self.config)
        self.contact_gen = GearContactGenerator(self.config)
        self.analyzer = CollisionAnalyzer(self.config)
        self.risk_calc = RiskCalculator(self.config)
        self.decider = LandingDecisionMaker(self.config)

        # 실시간 처리를 위해 몬테카를로 표본을 줄인다 (정확도 영향 미미)
        self.config.geometry.mc_samples = 4096

        self.airframe = airframe
        self.gear_spec = get_gear_spec(airframe)

        self.detector = BackgroundDiffDetector()

        # --- 기체 상태 ------------------------------------------------
        self.altitude_m = 1.0        # 접지 직전 상태에서 시작
        self.heading_deg = 0.0
        self.descent_rate = 2.0
        self.approach_mode = False   # [A] 자동 접근 시뮬레이션
        self.class_idx = 1           # 기본 small_rock

        self.show_mask = False
        self.fps = 0.0
        self._t_prev = time.time()

    # ------------------------------------------------------------------
    def aircraft_state(self) -> AircraftState:
        """현재 기체 상태를 만든다 (패드 중앙으로 수직 하강)."""
        return AircraftState(
            position_m=(0.0, 0.0, float(self.altitude_m)),
            velocity_mps=(0.0, 0.0, -float(self.descent_rate)),
            heading_rad=float(np.deg2rad(self.heading_deg)),
            airframe_id=self.airframe,
        )

    # ------------------------------------------------------------------
    def run_pipeline(self, frame: np.ndarray) -> dict:
        """특허 파이프라인 한 사이클을 실행한다."""
        class_name, height_m = CLASS_CYCLE[self.class_idx]
        detections, mask = self.detector.detect(frame, self.projector, class_name)

        # [4] 센서 정보 융합부 (카메라 단독 운용 -- LiDAR 미장착)
        self.fusion.reset_ids()
        objects = self.fusion.fuse(detections, [])
        for o in objects:
            o.height_m = height_m          # 종류별 대표 돌출 높이
        objects = self.fusion.filter_to_pad(objects)

        state = self.aircraft_state()

        # [6] 착륙 예정 경로 예측부
        path = self.predictor.predict(state)
        # [7] 랜딩기어 예상 접촉 영역 생성부
        zones = self.contact_gen.generate(path, self.gear_spec)
        # [8] FOD 충돌 가능성 분석부
        analyses = self.analyzer.analyze(objects, path, self.gear_spec, zones=zones)
        # [9] 위험도 산출부
        # 지상고 대비 상대 위협도 계산을 위해 기체 제원을 전달
        assessment = self.risk_calc.assess(objects, analyses, self.gear_spec)
        # [10] 착륙 의사결정부
        decision = self.decider.decide(assessment, path)

        return dict(objects=objects, path=path, zones=zones, analyses=analyses,
                    assessment=assessment, decision=decision, mask=mask, state=state)

    # ------------------------------------------------------------------
    def draw_overlay(self, frame: np.ndarray, res: dict) -> np.ndarray:
        """카메라 영상 위에 착륙 패드/기어 접촉 영역/FOD 를 그린다."""
        vis = frame.copy()
        overlay = vis.copy()

        def to_px(xy):
            p = self.projector.ground_to_pixel(np.asarray(xy, dtype=float))[0]
            return int(round(p[0])), int(round(p[1]))

        def m_to_px_len(meters: float) -> int:
            """지면 거리[m] -> 픽셀 길이."""
            return max(int(round(meters / self.pad_width_m * self.view_w)), 1)

        # --- FATO 착륙 구역 ------------------------------------------
        cv2.circle(vis, to_px((0, 0)), m_to_px_len(self.config.fato_radius_m),
                   (200, 140, 60), 2, cv2.LINE_AA)

        # --- 랜딩기어 예상 접촉 영역 ----------------------------------
        for z in res["zones"]:
            c = to_px(z.center_xy_m)
            cv2.circle(overlay, c, m_to_px_len(z.radius_m), (90, 200, 90), -1, cv2.LINE_AA)
            # 접지점 불확실성까지 고려한 접촉 가능 범위 (2 sigma)
            cv2.circle(vis, c, m_to_px_len(z.radius_m + 2.0 * z.uncertainty_sigma_m),
                       (90, 200, 90), 1, cv2.LINE_AA)
            cv2.putText(vis, z.gear_name, (c[0] + 8, c[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 230, 120), 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)

        # --- 예상 접지점 ----------------------------------------------
        td = to_px(res["path"].touchdown_xy_m)
        cv2.drawMarker(vis, td, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 22, 2, cv2.LINE_AA)

        # 기수 방향 화살표
        hd = np.deg2rad(self.heading_deg)
        arm = 0.14 * self.pad_width_m / 1.2
        tip = to_px((arm * np.cos(hd), arm * np.sin(hd)))
        cv2.arrowedLine(vis, td, tip, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)
        cv2.putText(vis, "NOSE", (tip[0] + 8, tip[1] + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)

        # --- 탐지된 FOD ------------------------------------------------
        risk_by_id = {r.obj_id: r.risk for r in res["assessment"].object_risks}
        prob_by_id = {a.obj_id: a.collision_prob for a in res["analyses"]}

        for obj in res["objects"]:
            risk = risk_by_id.get(obj.obj_id, 0.0)
            prob = prob_by_id.get(obj.obj_id, 0.0)
            th = self.config.thresholds
            color = ((60, 60, 255) if risk > th.reinspect_max
                     else ((0, 165, 255) if risk > th.approve_max else (170, 170, 170)))

            c = to_px(obj.center_xy_m)
            r_px = m_to_px_len(max(obj.radius_m, 0.03))
            cv2.circle(vis, c, r_px, color, 2, cv2.LINE_AA)

            # 라벨이 화면 밖으로 잘리지 않도록 위치를 가둔다.
            lx = int(np.clip(c[0] - r_px, 6, self.view_w - 190))
            ly = int(np.clip(c[1] - r_px - 18, 20, self.view_h - 10))
            cv2.putText(vis, f"#{obj.obj_id} {obj.class_name}", (lx, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
            cv2.putText(vis, f"P={prob:.2f} R={risk:.3f}", (lx, ly + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # --- 배경 미등록 안내 -----------------------------------------
        if self.detector.background is None:
            box = vis.copy()
            cv2.rectangle(box, (0, self.view_h // 2 - 60), (self.view_w, self.view_h // 2 + 30),
                          (0, 0, 0), -1)
            cv2.addWeighted(box, 0.6, vis, 0.4, 0, vis)
            cv2.putText(vis, "PRESS [B] TO SET EMPTY PAD AS BACKGROUND",
                        (28, self.view_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 215, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, "(clear the floor first, then press B)",
                        (28, self.view_h // 2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (200, 200, 200), 1, cv2.LINE_AA)

        return vis

    # ------------------------------------------------------------------
    def draw_panel(self, res: dict) -> np.ndarray:
        """우측 정보 패널을 그린다."""
        panel = np.full((self.view_h, PANEL_W, 3), BG_COLOR, np.uint8)
        y = [40]

        def line(text, color=FG, size=0.5, dy=24, bold=1, x=24):
            cv2.putText(panel, text, (x, y[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        size, color, bold, cv2.LINE_AA)
            y[0] += dy

        def section(title):
            y[0] += 8
            cv2.line(panel, (24, y[0] - 14), (PANEL_W - 24, y[0] - 14), (70, 70, 70), 1)
            line(title, ACCENT, 0.52, 26, 1)

        decision = res["decision"]
        path = res["path"]
        assessment = res["assessment"]

        line("LANDING APPROVAL SYSTEM", FG, 0.64, 20, 2)
        line("Landing Path-Based FOD Risk Prediction", DIM, 0.4, 20)
        cv2.putText(panel, f"FPS {self.fps:4.1f}", (PANEL_W - 96, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, DIM, 1, cv2.LINE_AA)

        # --- 기체 -----------------------------------------------------
        section("[ AIRCRAFT ]")
        line(f"Airframe   : {self.airframe}", FG)
        line(f"Altitude   : {self.altitude_m:5.2f} m"
             + ("   [APPROACHING]" if self.approach_mode else ""),
             ACCENT if self.approach_mode else FG)
        ttd = path.time_to_touchdown_s
        line(f"Time to TD : {ttd:5.2f} s" if np.isfinite(ttd) else "Time to TD :   inf")
        line(f"Heading    : {self.heading_deg:+6.1f} deg")
        sigma = float(np.sqrt(np.mean(np.linalg.eigvalsh(path.touchdown_cov))))
        line(f"TD Sigma   : {sigma:5.3f} m")

        # --- 탐지 -----------------------------------------------------
        section("[ FOD DETECTION ]")
        cls_name, cls_h = CLASS_CYCLE[self.class_idx]
        line(f"Sensor     : CAMERA only (no LiDAR)", DIM)
        line(f"Class set  : {cls_name}  (h={cls_h*1000:.0f} mm)")
        line(f"Detected   : {len(res['objects'])}")

        for obj in res["objects"][:3]:
            risk = next((r.risk for r in assessment.object_risks if r.obj_id == obj.obj_id), 0.0)
            ana = next((a for a in res["analyses"] if a.obj_id == obj.obj_id), None)
            th = self.config.thresholds
            color = ((60, 60, 255) if risk > th.reinspect_max
                     else ((0, 165, 255) if risk > th.approve_max else DIM))
            line(f"#{obj.obj_id} ({obj.center_xy_m[0]:+.2f},{obj.center_xy_m[1]:+.2f})m "
                 f"{obj.max_dim_m*100:4.1f}cm", color, 0.45, 19)
            if ana is not None:
                line(f"     -> {ana.nearest_gear}  d={ana.distance_m:+.3f}m  "
                     f"P={ana.collision_prob:.3f}", color, 0.45, 21)

        if assessment.ignored_obj_ids:
            line(f"Off-path (ignored) : {assessment.ignored_obj_ids}", DIM, 0.44, 21)

        # --- 위험도 ---------------------------------------------------
        section("[ RISK ]")
        risk = assessment.total_risk
        rcolor = DECISION_COLOR[decision.decision]
        line(f"Total Risk : {risk:.4f}", rcolor, 0.56, 26, 2)

        # 위험도 막대
        bx, bw, bh = 24, PANEL_W - 48, 14
        cv2.rectangle(panel, (bx, y[0]), (bx + bw, y[0] + bh), (60, 60, 60), -1)
        fill = int(bw * min(risk / 0.25, 1.0))
        cv2.rectangle(panel, (bx, y[0]), (bx + fill, y[0] + bh), rcolor, -1)
        for t, c in ((self.config.thresholds.approve_max, (90, 220, 90)),
                     (self.config.thresholds.reinspect_max, (0, 215, 255)),
                     (self.config.thresholds.hold_max, (0, 150, 255))):
            tx = bx + int(bw * min(t / 0.25, 1.0))
            cv2.line(panel, (tx, y[0] - 3), (tx, y[0] + bh + 3), c, 1)
        y[0] += bh + 26

        # --- 판정 -----------------------------------------------------
        section("[ DECISION ]")
        cv2.rectangle(panel, (20, y[0] - 22), (PANEL_W - 20, y[0] + 16), rcolor, 2)
        line(decision.decision.value, rcolor, 0.82, 34, 2, x=32)

        # 판정을 한 줄로 요약 (긴 사유는 잘라서 표시)
        if decision.decision == DecisionType.APPROVE:
            line("No FOD on the predicted landing path.", DIM, 0.43, 20)
        else:
            top = assessment.object_risks[0] if assessment.object_risks else None
            if top is not None:
                line(f"Cause: #{top.obj_id} {top.class_name}  P={top.collision_prob:.2f}",
                     DIM, 0.43, 20)
        if decision.cleaning_priority:
            first = decision.cleaning_priority[0]
            line(f"Clean first: #{first['obj_id']} {first['class']} (R={first['risk']})",
                 rcolor, 0.44, 22)

        # --- 조작키 (남은 공간에 그린다) --------------------------------
        y[0] = max(y[0] + 10, self.view_h - 108)
        cv2.line(panel, (24, y[0] - 16), (PANEL_W - 24, y[0] - 16), (70, 70, 70), 1)
        line("[B] background   [A] approach sim   [R] reset", DIM, 0.42, 19)
        line("[W/S] altitude   [,/.] heading", DIM, 0.42, 19)
        line("[1]metal [2]rock [3]branch [4]leaf", DIM, 0.42, 19)
        line("[-/+] sensitivity   [M] mask   [Q] quit", DIM, 0.42, 19)

        return panel

    # ------------------------------------------------------------------
    def handle_key(self, key: int, frame: np.ndarray) -> bool:
        """키 입력 처리. 종료해야 하면 False 를 반환한다."""
        if key in (ord("q"), 27):
            return False
        if key == ord("b"):
            self.detector.set_background(frame)
        elif key == ord("a"):
            self.approach_mode = not self.approach_mode
            if self.approach_mode:
                self.altitude_m = 8.0
        elif key == ord("w"):
            self.altitude_m = min(self.altitude_m + 0.5, 30.0)
        elif key == ord("s"):
            self.altitude_m = max(self.altitude_m - 0.5, 0.0)
        elif key == ord(","):
            self.heading_deg = (self.heading_deg + 15) % 360
        elif key == ord("."):
            self.heading_deg = (self.heading_deg - 15) % 360
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            self.class_idx = key - ord("1")
        elif key in (ord("-"), ord("_")):
            self.detector.threshold = min(self.detector.threshold + 4, 120)
        elif key in (ord("="), ord("+")):
            self.detector.threshold = max(self.detector.threshold - 4, 8)
        elif key == ord("m"):
            self.show_mask = not self.show_mask
        elif key == ord("r"):
            self.detector.background = None
            self.altitude_m = 1.0
            self.heading_deg = 0.0
            self.approach_mode = False
        return True

    # ------------------------------------------------------------------
    def run(self):
        win = "LINV-PATENT | Landing Path-Based FOD Risk Prediction"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, self.view_w + PANEL_W, self.view_h)

        print("=" * 70)
        print(" 착륙 예정 경로기반 FOD 위험도 예측 및 착륙승인 시스템 - 실시간 시연")
        print("=" * 70)
        print("  1) 빈 바닥이 보이는 상태에서 [B] 를 눌러 배경 등록")
        print("  2) 바닥에 물체를 놓으면 자동 탐지")
        print("  3) 물체를 초록 원(랜딩기어 접촉 영역) 안팎으로 옮겨 보세요")
        print("  4) [A] 로 기체 접근 시뮬레이션, [Q] 로 종료")
        print("=" * 70)

        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)   # 거울 모드 (물체를 옮기기 직관적)
                frame = cv2.resize(frame, (self.view_w, self.view_h))

                if self.approach_mode:
                    self.altitude_m -= self.descent_rate * 0.06
                    if self.altitude_m <= 0.0:
                        self.altitude_m = 8.0     # 반복 시연

                res = self.run_pipeline(frame)

                view = self.draw_overlay(frame, res)
                if self.show_mask and res["mask"] is not None:
                    small = cv2.resize(res["mask"], (self.view_w // 4, self.view_h // 4))
                    view[8:8 + small.shape[0], 8:8 + small.shape[1]] = \
                        cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)

                canvas = np.hstack([view, self.draw_panel(res)])
                cv2.imshow(win, canvas)

                now = time.time()
                self.fps = 0.85 * self.fps + 0.15 / max(now - self._t_prev, 1e-6)
                self._t_prev = now

                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not self.handle_key(key, frame):
                    break
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.cap.release()
            cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="착륙 경로 기반 FOD 위험도 예측 시스템 - 실시간 웹캠 시연")
    ap.add_argument("--device", type=int, default=0, help="카메라 장치 번호")
    ap.add_argument("--pad-width", type=float, default=1.2,
                    help="화면 가로가 대응하는 착륙 패드 폭 [m]")
    ap.add_argument("--airframe", type=str, default="generic_quad",
                    help="기체 형식 (generic_quad / skid_type / evtol_tricycle / evtol_quad)")
    args = ap.parse_args()

    LiveDemo(device=args.device, pad_width_m=args.pad_width,
             airframe=args.airframe).run()


if __name__ == "__main__":
    main()
