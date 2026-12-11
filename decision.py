"""
[블록 10] 착륙 의사결정부

산출된 위험도와 잔여 착륙시간(TTD)에 따라
착륙 승인 / 재검사 / 착륙 보류 / 청소 요청 중 하나의 의사결정을 자동 수행한다.
(특허 기술의 특징 5번)

    risk <= approve_max     -> APPROVE       착륙 승인
    risk <= reinspect_max   -> REINSPECT     재검사 (추가 스캔 후 재판정)
    risk <= hold_max        -> HOLD          착륙 보류 (선회 대기)
    risk >  hold_max        -> TTD 기반 분기 (아래 참조)

임계값은 FeedbackStore 가 실제 착륙 결과로 보정한 값을 사용할 수 있다.
(특허 기술의 특징 6번)


================================================================================
[수정 이유 - 선행문헌 차별화 : TTC(잔여 착륙시간) 기반 판정 도입]
================================================================================

종전 구현의 문제
    decide() 가 total_risk 라는 스칼라 하나만 임계값과 비교했다.
    이 구조는 선행문헌3(기체 탑재형 착륙 보조 장치)이 이미 보유한
    "위험도 레벨 판단부"(장애물-기체 간 거리·속도로 레벨을 산출)와
    형태가 동일하다. 즉 "위험을 점수화하고 구간을 나눈다"는 점에서
    차별성을 주장하기 어려웠다.

본 수정이 도입하는 차별점
    판정의 입력에 **시간축**을 명시적으로 추가한다.
    구체적으로 다음 두 값을 비교하여 판정을 분기한다.

        TTD        : 착륙 예정 경로 예측부가 산출한 잔여 착륙시간 [s]
        required_s : 위험 FOD 를 실제로 제거하는 데 필요한 시간 [s]
                     = 청소반 도달 지연 + 제거 작업 + 제거 후 재스캔 + 안전 여유

    위험도가 hold_max 를 초과할 때 무조건 청소를 요청하는 것이 아니라,

        TTD >= required_s  ->  CLEAN_REQUEST
              지금 청소를 지시하면 이 기체가 접지하는 시점에는
              착륙 구역이 안전해진다. 착륙 계획을 유지한 채 지상 조치를 건다.

        TTD <  required_s  ->  HOLD
              제거가 접지 시점까지 끝나지 않는다. 청소를 지시해도 소용이 없으므로
              기체를 선회 대기시키거나 복행(go-around)시켜 시간을 벌어야 한다.

    선행문헌과의 대비
      - 문헌1(드론 격자순찰 후 청소팀 투입) : 청소팀 투입은 탐지의 사후 조치일 뿐,
        그 소요시간이 착륙 가부 판단으로 되먹임되지 않는다.
      - 문헌2(UAV 로 FOD 를 정량화하고 DB 구축) : 종류·위치·크기를 수치화하지만
        그것이 특정 기체의 착륙 타이밍과 결부되지 않는다.
      - 문헌3(기체 탑재형 위험도 레벨 판단부) : 판단 입력이 공중(기체) 측
        물리량(거리·속도)에 한정되며, 지상 대응 자원의 처리 시간 개념이 없다.

    본 발명은 "공중의 잔여시간(TTD)"과 "지상의 처리시간(required_s)"을
    같은 시간축에서 비교하여 착륙 가부를 결정한다는 점에서 세 문헌 모두와
    구성 및 작용효과가 구별된다.
================================================================================


================================================================================
[수정 이유 - 2단 판정 구조 (사전 판정 / 확정 판정)]
================================================================================

    TTD 는 판정의 분기 조건일 뿐 아니라 판정의 "성격"도 바꾼다.

      TTD >= stage_switch_ttd_s  ->  PRELIMINARY (사전 판정)
        이 구간의 접지점은 실측 운동학보다 버티포트가 지시한 목표 접지점에
        더 의존한다(경로 예측부의 가중치 w 가 최대). 즉 판정의 근거가
        "이 기체가 어디에 내리라고 지시받았는가"이다.
        동시에 지상 청소로 위험을 해소할 시간이 남아 있으므로,
        결론은 주로 청소 요청(CLEAN_REQUEST)과 재검사(REINSPECT)가 된다.
        위험도가 보류 구간에 들어가더라도, 치울 시간이 있다면 기체를
        붙잡는 대신 청소를 지시하는 것이 운항 효율에 맞는다.

      TTD <  stage_switch_ttd_s  ->  FINAL (확정 판정)
        접지점이 실측 운동학으로 좁혀져 충돌 확률이 뚜렷해진다.
        반면 지상 조치는 시간 안에 끝나지 않으므로 선택지는
        착륙 승인(APPROVE)과 보류/복행(HOLD)뿐이다.

    이 2단 구조는 "지상 인프라가 기체의 배정 접지점을 미리 알고 있다"는
    전제 위에서만 성립한다. 기체 탑재형 장치(선행문헌3)는 자기 위치와
    장애물의 상대 관계만 볼 수 있어, 접근 초기에 지상 자원을 동원해
    위험을 미리 제거한다는 개념 자체가 성립하지 않는다.
================================================================================
"""

from __future__ import annotations

import math

from .config import DEFAULT_CONFIG, SystemConfig, Thresholds, removal_time_of
from .risk_calculator import RiskCalculator
from .schemas import (DecisionStage, DecisionType, LandingDecision, LandingPath,
                      RiskAssessment)


class LandingDecisionMaker:
    """착륙 의사결정부."""

    def __init__(self, config: SystemConfig = DEFAULT_CONFIG):
        self.config = config
        self._risk_calc = RiskCalculator(config)

    @property
    def thresholds(self) -> Thresholds:
        return self.config.thresholds

    def set_thresholds(self, thresholds: Thresholds):
        """FeedbackStore 가 보정한 임계값을 적용한다."""
        self.config.thresholds = thresholds

    # ------------------------------------------------------------------
    def estimate_removal_time(self, assessment: RiskAssessment) -> dict:
        """위험 FOD 를 모두 제거하는 데 필요한 시간을 추정한다.

        [수정 이유] TTC 기반 판정의 비교 대상(required_s)을 만드는 함수다.
          선행문헌들이 "무엇이 있는가"까지만 산출하는 데 비해, 본 발명은
          "그것을 치우는 데 얼마나 걸리는가"를 판단부의 입력으로 정량화한다.

        계산식
            removal_s  = ( Σ 종류별 제거시간 + 대상간 이동시간 ) / 동시 작업 인원수
            required_s = 도달 지연 + removal_s + 제거 후 재스캔 + 안전 여유

        제거 대상은 RiskAssessment.object_risks 로 한정한다. 이 목록은
        충돌 확률 하한(collision_prob_cutoff)을 넘긴, 즉 착륙 예정 경로와
        실제로 관련된 FOD 만 담고 있다. 경로와 무관한 FOD 는 착륙 전에
        치울 필요가 없으므로 시간 수지에서 제외되며, 이것이 불필요한
        지상 작업과 착륙 지연을 함께 줄이는 근거가 된다.

        Args:
            assessment : 위험도 산출 결과
        Returns:
            {"n_targets", "removal_s", "response_delay_s", "verify_scan_s",
             "safety_margin_s", "required_s", "per_object"}
        """
        cfg = self.config.cleaning
        workers = max(int(cfg.parallel_workers), 1)
        targets = list(assessment.object_risks)

        per_object, base_s = [], 0.0
        for r in targets:
            t_rm = removal_time_of(r.class_name)
            base_s += t_rm
            per_object.append({
                "obj_id": r.obj_id,
                "class": r.class_name,
                "removal_s": round(t_rm, 1),
            })

        # 2개째부터 대상 간 이동시간을 가산한다.
        move_s = cfg.per_object_move_s * max(len(targets) - 1, 0)
        removal_s = (base_s + move_s) / workers if targets else 0.0
        required_s = (cfg.response_delay_s + removal_s
                      + cfg.verify_scan_s + cfg.safety_margin_s) if targets else 0.0

        return {
            "n_targets": len(targets),
            "removal_s": round(removal_s, 2),
            "response_delay_s": cfg.response_delay_s,
            "verify_scan_s": cfg.verify_scan_s,
            "safety_margin_s": cfg.safety_margin_s,
            "required_s": round(required_s, 2),
            "per_object": per_object,
        }

    # ------------------------------------------------------------------
    def decide(self, assessment: RiskAssessment, path: LandingPath | None = None) -> LandingDecision:
        """위험도와 잔여 착륙시간(TTD)으로부터 최종 의사결정을 내린다.

        [수정 이유] path 를 "있으면 참고하는 보조 인자"에서
          "TTD 를 공급하는 필수 판정 입력"으로 격상했다. TTD 없이는
          청소 요청과 착륙 보류를 구분할 수 없기 때문이다.
          path 가 None 인 경우(단위 시험 등)는 TTD 를 무한대로 두어
          종전과 동일하게 동작시킨다.
        """
        th = self.thresholds
        risk = assessment.total_risk

        # --- 판정 단계 결정 -------------------------------------------
        ttd_s = float(path.time_to_touchdown_s) if path is not None else float("inf")
        stage = (DecisionStage.PRELIMINARY
                 if ttd_s >= self.config.stage_switch_ttd_s
                 else DecisionStage.FINAL)

        # 경로 예측이 무효인 경우(하강률 부족 등)는 판정을 보류한다.
        if path is not None and not path.valid:
            return LandingDecision(
                decision=DecisionType.HOLD,
                total_risk=risk,
                reason=f"착륙 경로 예측 무효 ({path.note}) - 판정 보류",
                thresholds=th.as_dict(),
                stage=stage,
                assessment=assessment,
            )

        # 예상 접지점이 착륙 패드를 벗어난 경우
        if path is not None and (path.touchdown_xy_m[0] ** 2 + path.touchdown_xy_m[1] ** 2) ** 0.5 > self.config.fato_radius_m:
            return LandingDecision(
                decision=DecisionType.HOLD,
                total_risk=risk,
                reason="예상 접지점이 착륙 구역(FATO) 밖 - 접근 재수행 필요",
                thresholds=th.as_dict(),
                stage=stage,
                assessment=assessment,
            )

        # --- 시간 수지 계산 -------------------------------------------
        timing = self.estimate_removal_time(assessment)
        timing["ttd_s"] = round(ttd_s, 2) if math.isfinite(ttd_s) else None
        # TTD 가 무한대(호버링 등)이면 시간 제약이 없는 것으로 본다.
        timing["time_feasible"] = bool(ttd_s >= timing["required_s"])

        dominant = self._dominant_text(assessment)

        # --- 위험도 구간 판정 -----------------------------------------
        if risk <= th.approve_max:
            decision = DecisionType.APPROVE
            reason = f"위험도 {risk:.3f} <= {th.approve_max:.3f} : 착륙 승인"
        elif risk <= th.reinspect_max:
            decision = DecisionType.REINSPECT
            reason = f"위험도 {risk:.3f} : 재검사 필요{dominant}"
        elif risk <= th.hold_max:
            # [수정 이유 - 사전 판정 단계에서는 보류 대신 청소 지시]
            #   지상 조치로 해소할 시간이 남아 있는데 기체부터 붙잡는 것은
            #   운항 효율을 불필요하게 떨어뜨린다. 치울 수 있으면 치운다.
            if stage is DecisionStage.PRELIMINARY and timing["time_feasible"]:
                decision = DecisionType.CLEAN_REQUEST
                reason = (f"위험도 {risk:.3f} : 사전 청소 요청 "
                          f"(TTD {ttd_s:.1f}s >= 소요 {timing['required_s']:.1f}s)"
                          f"{dominant}")
            else:
                decision = DecisionType.HOLD
                reason = f"위험도 {risk:.3f} : 착륙 보류{dominant}"
        else:
            # --- TTC 기반 분기 (본 발명의 핵심 판정 로직) ---------------
            decision, reason = self._decide_by_time(risk, timing, dominant)

        # --- 청소 우선순위 (TTD 를 반영해 정렬) -------------------------
        priority = []
        if decision in (DecisionType.HOLD, DecisionType.CLEAN_REQUEST, DecisionType.REINSPECT):
            priority = self._risk_calc.cleaning_priority(assessment, ttd_s)

        # 판정 단계를 reason 앞머리에 명시한다 (요구사항 : reason 에 단계 노출).
        stage_label = "사전 판정" if stage is DecisionStage.PRELIMINARY else "확정 판정"
        reason = f"[{stage_label}] {reason}"

        return LandingDecision(
            decision=decision,
            total_risk=risk,
            reason=reason,
            thresholds=th.as_dict(),
            stage=stage,
            assessment=assessment,
            cleaning_priority=priority,
            timing=timing,
        )

    # ------------------------------------------------------------------
    def _decide_by_time(self, risk: float, timing: dict, dominant: str) -> tuple:
        """위험도가 hold_max 를 초과할 때 TTD 로 청소 요청 / 착륙 보류를 가른다.

        [수정 이유] 종전에는 이 구간이 무조건 CLEAN_REQUEST 였다.
          그러나 접지 3초 전에 "청소하라"는 지시는 물리적으로 이행 불가능하며,
          그 사이 기체는 그대로 내려온다. 위험을 인지하고도 실효 없는 지시를
          내리는 것은 안전 시스템으로서 결함이다.
          따라서 이행 가능성(TTD vs required_s)을 확인하여,
          이행 불가능하면 기체 측 조치(HOLD / 복행)로 전환한다.

        Returns:
            (DecisionType, reason 문자열)
        """
        ttd_s = timing["ttd_s"]
        required_s = timing["required_s"]
        ttd_txt = f"{ttd_s:.1f}s" if ttd_s is not None else "무한(호버링)"

        # 시간 수지 근거를 reason 에 명시한다 (요구사항 4).
        budget = (f"TTD {ttd_txt} vs 소요 {required_s:.1f}s"
                  f"(도달 {timing['response_delay_s']:.0f} + 제거 {timing['removal_s']:.1f}"
                  f" + 재스캔 {timing['verify_scan_s']:.0f}"
                  f" + 여유 {timing['safety_margin_s']:.0f}, 대상 {timing['n_targets']}개)")

        if timing["time_feasible"]:
            return (
                DecisionType.CLEAN_REQUEST,
                f"위험도 {risk:.3f} : 잔여시간 충분 -> 청소 요청 후 착륙 속행 "
                f"[{budget}]{dominant}",
            )

        shortfall = required_s - (ttd_s if ttd_s is not None else 0.0)
        return (
            DecisionType.HOLD,
            f"위험도 {risk:.3f} : 잔여시간 부족({shortfall:.1f}s 초과) -> "
            f"착륙 보류/복행 후 청소 [{budget}]{dominant}",
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _dominant_text(assessment: RiskAssessment) -> str:
        if not assessment.object_risks:
            return ""
        top = assessment.object_risks[0]
        # [수정 이유] 지배적 손상 경로를 함께 표기한다. 같은 위험도라도
        #   동체 하부 접촉인지 타이어 관통인지에 따라 후속 정비 지시가 다르다.
        path_ko = {"fuselage": "동체하부", "tire": "타이어"}.get(top.damage_path, "-")
        return (f" (주요인 obj#{top.obj_id} {top.class_name}, 손상경로 {path_ko}, "
                f"충돌확률 {top.collision_prob:.2f}, 이격 {top.distance_m:+.3f} m)")
