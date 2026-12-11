"""
데모 실행기 - 특허 기술의 동작을 시나리오로 검증한다.

실행:
    python -m linv_patent.run_demo                 # 전체 시나리오
    python -m linv_patent.run_demo --scenario path # 개별 시나리오
    python -m linv_patent.run_demo --plot out/     # 결과 그림 저장

시나리오
    path      : 같은 FOD 라도 착륙 경로 위/밖이면 판정이 달라짐 (발명의 핵심)
    approach  : 접근 고도가 낮아질수록 위험도가 수렴하는 과정
    types     : FOD 종류·크기·높이에 따른 위험도 차이
    feedback  : 착륙 결과 누적에 의한 판정 기준 자동 보정
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from .aircraft_state import SimulatedApproach, get_gear_spec
from .camera_input import CameraInput
from .config import SystemConfig
from .feedback_store import OUTCOME_DAMAGE, OUTCOME_SAFE, FeedbackStore
from .fod_detector import ScriptedDetector
from .lidar_module import LidarModule, synthesize_point_cloud
from .schemas import AircraftState
from .system import LandingApprovalSystem


BAR = "=" * 74


def _banner(text: str):
    print(f"\n{BAR}\n {text}\n{BAR}")


def _build_system(fod_layout: list, config: SystemConfig | None = None,
                  feedback: FeedbackStore | None = None) -> tuple:
    """지정한 FOD 배치로 시스템과 포인트 클라우드를 구성한다."""
    cfg = config or SystemConfig()
    camera = CameraInput.simulated(image_size_px=(1280, 720), height_m=8.0, fov_deg=100.0)
    detector = ScriptedDetector(objects=fod_layout, noise_std_m=0.01, seed=3)
    lidar = LidarModule(sensor_position_m=(0.0, 0.0, 8.0), min_height_m=0.008)
    cloud = synthesize_point_cloud(fod_layout, pad_radius_m=cfg.fato_radius_m,
                                   slope=(0.004, -0.002), seed=11)
    system = LandingApprovalSystem(camera=camera, detector=detector, lidar=lidar,
                                   config=cfg, feedback=feedback)
    return system, cloud


def _print_decision(result):
    d = result.decision
    print(f"\n  판정 : {d.summary()}")
    if result.assessment.object_risks:
        print(f"  {'obj':>4} {'종류':<12} {'거리[m]':>9} {'중첩':>7} {'충돌확률':>9} {'위험도':>8}")
        for r in result.assessment.object_risks:
            print(f"  {r.obj_id:>4} {r.class_name:<12} {r.distance_m:>9.3f} "
                  f"{r.overlap_ratio:>7.2f} {r.collision_prob:>9.3f} {r.risk:>8.3f}")
    if result.assessment.ignored_obj_ids:
        print(f"  경로 무관으로 제외된 객체 : {result.assessment.ignored_obj_ids}")
    if d.cleaning_priority:
        top = d.cleaning_priority[0]
        print(f"  청소 우선순위 1위 : obj#{top['obj_id']} {top['class']} (위험도 {top['risk']})")


# ---------------------------------------------------------------------------
def scenario_path(plot_dir: Path | None = None):
    """[핵심] 동일한 FOD 라도 착륙 예정 경로와의 관계에 따라 판정이 달라진다."""
    _banner("시나리오 1 : 착륙 예정 경로 기반 판정 (발명의 핵심)")

    # 접지점 (0,0), 기수 동쪽(0 rad), evtol_quad -> 기어는 (±1.4, ±1.1)
    # 접지 0.5 초 전 상태 : 위치 (-1,0,1) m, 속도 (2,0,-2) m/s -> 예상 접지점 (0,0)
    aircraft = AircraftState(position_m=(-1.0, 0.0, 1.0), velocity_mps=(2.0, 0.0, -2.0),
                             heading_rad=0.0, airframe_id="evtol_quad")

    common = dict(class_name="metal", size=(0.09, 0.07), height=0.030)

    # (A) 우측 후방 기어 접촉 예상 지점 바로 위에 금속 파편
    on_path = [dict(xy=(-1.40, -1.10), **common)]
    # (B) 완전히 동일한 금속 파편이지만 착륙 구역 가장자리(경로 밖)에 위치
    off_path = [dict(xy=(5.60, 4.20), **common)]

    print("\n[A] 금속 파편이 랜딩기어 예상 접촉 지점에 있는 경우")
    sys_a, cloud_a = _build_system(on_path)
    res_a = sys_a.run_cycle(aircraft, cloud_a)
    _print_decision(res_a)

    print("\n[B] 동일한 금속 파편이 착륙 경로 밖(패드 가장자리)에 있는 경우")
    sys_b, cloud_b = _build_system(off_path)
    res_b = sys_b.run_cycle(aircraft, cloud_b)
    _print_decision(res_b)

    print("\n  -> 기존의 단순 FOD 탐지 방식은 [A]와 [B] 모두 '이물질 발견'으로 동일 경보를 낸다.")
    print("     본 발명은 착륙 예정 경로와의 충돌 가능성을 계산하므로 "
          f"[A]={res_a.decision.decision.value}, [B]={res_b.decision.decision.value} 로 구분한다.")

    if plot_dir:
        from .visualize import plot_cycle
        plot_cycle(res_a, save_path=plot_dir / "scenario_path_on.png", title="경로 상 FOD")
        plot_cycle(res_b, save_path=plot_dir / "scenario_path_off.png", title="경로 밖 FOD")
        print(f"  그림 저장 : {plot_dir}")
    return res_a, res_b


def scenario_approach(plot_dir: Path | None = None):
    """접근 고도가 낮아질수록 경로 불확실성이 줄어 판정이 수렴한다."""
    _banner("시나리오 2 : 접근 전 구간 연속 판정 (불확실성 수렴)")

    layout = [
        dict(xy=(-1.35, -1.05), class_name="small_rock", size=(0.07, 0.06), height=0.035),
        dict(xy=(3.20, 2.40), class_name="Leaf", size=(0.10, 0.08), height=0.004),
    ]
    system, cloud = _build_system(layout)

    approach = SimulatedApproach(start_position_m=(-40.0, 0.0, 24.0), touchdown_xy_m=(0.0, 0.0),
                                 approach_speed_mps=5.0, descent_rate_mps=3.0,
                                 heading_rad=0.0, airframe_id="evtol_quad")
    states = approach.sequence(dt=1.0)

    print(f"\n  기체 : evtol_quad, 접근속도 5 m/s, 하강률 3 m/s, 판정 주기 1 s")
    print(f"  FOD  : 돌(경로상), 낙엽(경로밖)\n")
    results = system.run_approach(states, cloud, commanded_touchdown_xy_m=(0.0, 0.0))

    final = results[-1]
    _print_decision(final)
    print("\n  -> 고고도에서는 접지점 불확실성이 커 위험도가 분산되지만,")
    print("     접지가 임박할수록 충돌 확률이 뚜렷해져 판정이 확정된다.")

    # 접근 경로상 예상 접촉 영역의 시간축 시퀀스 (예측부 도면용 산출물)
    gear_spec = get_gear_spec("evtol_quad")
    sequence = system.contact_generator.generate_sequence(
        states[0], gear_spec, n_steps=6,
        predictor=system.path_predictor, commanded_touchdown_xy_m=(0.0, 0.0))

    print("\n  예상 접촉 영역의 시간축 축소 (깔때기형 궤적)")
    print(f"    {'t[s]':>6}{'고도[m]':>9}{'TTD[s]':>8}{'접지오차σ[m]':>13}{'접촉반경2σ[m]':>15}")
    for st in sequence:
        z = st.zones[0]
        print(f"    {st.t_s:>6.1f}{st.altitude_m:>9.1f}{st.time_to_touchdown_s:>8.2f}"
              f"{st.sigma_m:>13.3f}{z.radius_m + 2.0 * z.uncertainty_sigma_m:>15.3f}")
    first_r = sequence[0].zones[0].radius_m + 2.0 * sequence[0].zones[0].uncertainty_sigma_m
    last_r = sequence[-1].zones[0].radius_m + 2.0 * sequence[-1].zones[0].uncertainty_sigma_m
    print(f"    -> 접촉 가능 범위가 {first_r:.2f} m 에서 {last_r:.2f} m 로 "
          f"{first_r / max(last_r, 1e-6):.1f}배 좁아진다.")

    if plot_dir:
        from .visualize import plot_contact_sequence, plot_cycle
        plot_cycle(results[0], save_path=plot_dir / "approach_far.png", title="고고도 (불확실성 큼)")
        plot_cycle(final, save_path=plot_dir / "approach_near.png", title="접지 직전 (판정 확정)")
        plot_contact_sequence(sequence, objects=final.objects,
                              save_path=plot_dir / "approach_funnel.png")
        print(f"  그림 저장 : {plot_dir}")
    return results, sequence


def scenario_types(plot_dir: Path | None = None):
    """FOD 종류·크기·돌출 높이에 따른 위험도 차이."""
    _banner("시나리오 3 : FOD 종류·크기·높이별 위험도")

    aircraft = AircraftState(position_m=(-1.0, 0.0, 1.0), velocity_mps=(2.0, 0.0, -2.0),
                             heading_rad=0.0, airframe_id="evtol_quad")
    # 모두 동일 위치(우측 후방 기어 접촉점)에 놓고 종류만 바꾼다.
    spot = (-1.40, -1.10)
    cases = [
        ("낙엽 (소, 저)",     dict(class_name="Leaf", size=(0.08, 0.06), height=0.004)),
        ("플라스틱 (중)",     dict(class_name="plastic", size=(0.08, 0.06), height=0.015)),
        ("돌 (중, 돌출)",     dict(class_name="small_rock", size=(0.07, 0.06), height=0.040)),
        ("금속 파편 (대)",    dict(class_name="metal", size=(0.13, 0.10), height=0.035)),
    ]

    print(f"\n  {'케이스':<18} {'충돌확률':>9} {'심각도':>8} {'크기항':>8} {'높이항':>8} {'위험도':>8}  판정")
    outs = []
    for label, spec in cases:
        system, cloud = _build_system([dict(xy=spot, **spec)])
        res = system.run_cycle(aircraft, cloud)
        r = res.assessment.object_risks[0] if res.assessment.object_risks else None
        if r is None:
            print(f"  {label:<18} {'-':>9} {'-':>8} {'-':>8} {'-':>8} "
                  f"{res.assessment.total_risk:>8.3f}  {res.decision.decision.value}")
        else:
            print(f"  {label:<18} {r.collision_prob:>9.3f} {r.severity:>8.2f} "
                  f"{r.size_term:>8.2f} {r.height_term:>8.2f} {r.risk:>8.3f}  "
                  f"{res.decision.decision.value}")
        outs.append(res)

    print("\n  -> 동일한 위치·동일한 충돌 확률이어도 종류·크기·돌출 높이에 따라")
    print("     위험도와 최종 판정이 달라진다 (기술의 특징 4번).")
    return outs


def scenario_feedback():
    """착륙 결과 누적에 의한 판정 기준 자동 보정."""
    _banner("시나리오 4 : 착륙 결과 축적에 의한 위험도 기준 보정")

    tmp = Path(tempfile.mkdtemp(prefix="linv_feedback_")) / "landing_records.jsonl"
    store = FeedbackStore(path=tmp, min_records=10, max_step=0.05)

    aircraft = AircraftState(position_m=(-1.0, 0.0, 1.0), velocity_mps=(2.0, 0.0, -2.0),
                             heading_rad=0.0, airframe_id="evtol_quad")

    cfg = SystemConfig()
    print(f"\n  초기 임계값 : {cfg.thresholds.as_dict()}")

    system, cloud = _build_system(
        [dict(xy=(2.8, 2.2), class_name="screw", size=(0.03, 0.02), height=0.010)],
        config=cfg, feedback=store)

    rng = np.random.default_rng(0)
    # 승인 판정 12건 중 2건에서 실제 접촉 손상이 발생한 상황을 모사한다.
    for i in range(12):
        res = system.run_cycle(aircraft, cloud)
        res.decision.total_risk = float(rng.uniform(0.002, 0.018))  # 승인 구간의 위험도 분포
        outcome = OUTCOME_DAMAGE if i in (4, 9) else OUTCOME_SAFE
        system.report_outcome(res.decision, outcome, aircraft_id="UAM-001", recalibrate=False)

    th, info = store.calibrate(cfg.thresholds)
    stats = info["stats"]
    print(f"  누적 기록 : {stats['n']}건, 승인 {stats['approved']}건, "
          f"미탐 {stats['false_negative']}건 (미탐율 {stats['fn_rate']:.2%})")
    print(f"  보정 전 : {info['before']}")
    print(f"  보정 후 : {info['after']}")
    print("\n  -> 미탐이 발생하면 승인 기준을 자동으로 낮춰 보수적으로 전환한다.")
    print(f"     기록 파일 : {tmp}")
    return th, info


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="착륙 경로 기반 FOD 위험도 예측 시스템 데모")
    ap.add_argument("--scenario", choices=["all", "path", "approach", "types", "feedback"],
                    default="all", help="실행할 시나리오")
    ap.add_argument("--plot", type=str, default=None, help="결과 그림을 저장할 디렉터리")
    args = ap.parse_args()

    plot_dir = Path(args.plot) if args.plot else None
    if plot_dir:
        plot_dir.mkdir(parents=True, exist_ok=True)

    if args.scenario in ("all", "path"):
        scenario_path(plot_dir)
    if args.scenario in ("all", "approach"):
        scenario_approach(plot_dir)
    if args.scenario in ("all", "types"):
        scenario_types(plot_dir)
    if args.scenario in ("all", "feedback"):
        scenario_feedback()

    print(f"\n{BAR}\n 데모 완료\n{BAR}")


if __name__ == "__main__":
    main()
