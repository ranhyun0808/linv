"""
[블록 9] 위험도 산출부

FOD 의 종류·크기·높이와 충돌 확률을 종합하여 위험도를 산출한다.
(특허 기술의 특징 4번 : "FOD의 종류, 크기, 높이, 위치 및 충돌 확률을 종합한
 위험도 산출 방식을 적용한다")

개별 FOD 위험도 (손상 경로 2채널의 최댓값)
    R_fuselage = severity · clearance_term      동체 하부 접촉 경로
    R_tire     = severity · size_term · hardness 타이어·랜딩기어 손상 경로
    R_j        = P_collision · max(R_fuselage, R_tire)


[수정 이유 - 손상 경로 2채널 분리]
    작업 2 에서 도입한 지상고 축은 "동체 하부 접촉" 경로만 표현한다.
    그러나 실제 FOD 사고의 지배적 유형은 타이어 관통과 랜딩기어 손상이고,
    이 경로는 돌출 높이가 낮아도 성립한다. 단일 채널로 두면
    돌출 1 cm 짜리 나사가 타이어를 관통하는 위험이 거의 0 으로 산출된다.
    (지상고 32 cm 인 eVTOL 기준 19 cm 짜리 돌이라야 청소 요청이 나왔다.)

    두 경로는 물리적 기전이 다르므로 각각 산출한 뒤 최댓값을 취한다.
    합이 아니라 최댓값인 이유는, 한 FOD 가 두 경로로 동시에 사고를 일으키는
    것이 아니라 둘 중 먼저 성립하는 기전으로 손상이 발생하기 때문이다.

      동체 하부 접촉 : 돌출 높이가 지상고를 잠식할수록 위험 (높이 지배)
      타이어 손상   : 재질이 단단하고 클수록 위험 (경도·크기 지배, 높이 무관)

    severity     : 종류별 심각도 (금속 1.0 ~ 낙엽 0.12)
    size_term    : min(max_dim / size_ref, 1) 을 하한 floor 로 클리핑
    height_term  : min(height / ground_clearance, 1) 을 하한 floor 로 클리핑
                   ※ 기준이 고정 상수가 아니라 "착륙하려는 기체의 지상고"이다.
    P_collision  : 충돌 가능성 분석부가 계산한 접촉 확률


[수정 이유 - 선행문헌2 차별화 : 지상고 대비 상대 위협도]
    종전 height_term 은 height_m / height_ref_m 이라는 고정 상수 정규화였다.
    이는 "돌출 높이를 수치화한다"는 점에서 선행문헌2(UAV 로 공항 FOD 를 검출해
    종류·위치·크기를 정량화하고 DB 를 구축)와 동일한 수준에 머문다.
    측정값을 기록할 뿐, 그 값이 위협인지 아닌지는 판단하지 못하기 때문이다.

    본 수정은 정규화 기준을 고정 상수에서 "착륙하려는 기체의 지상고"로 바꾼다.
        clearance_ratio = 돌출 높이 / 해당 기체의 ground_clearance_m
    돌출 높이가 지상고에 근접하거나 초과하면 기체 최하단(동체·배터리팩)에
    직접 접촉하므로 항이 1.0 으로 포화한다.

    그 결과 동일한 FOD 측정값이라도 착륙 기체에 따라 위험도가 달라진다.
        돌출 3 cm 의 돌
          - generic_quad  (지상고 0.08 m) -> 비율 0.38, 여유를 크게 잠식
          - evtol_tricycle(지상고 0.38 m) -> 비율 0.08, 타고 넘을 수 있음
    측정값을 기체 제원에 비추어 해석한다는 점에서 문헌2 와 구성이 구별된다.

종합 위험도 (독립 사건 가정)
    R_total = 1 - Π_j (1 - R_j)

핵심은 P_collision 이 곱해진다는 점이다. 착륙 예정 경로에서 벗어난 FOD 는
아무리 크고 위험한 재질이어도 위험도가 0 에 수렴하므로,
"단순한 FOD 존재 여부"가 아닌 "실제 착륙 경로와의 충돌 가능성"이 평가된다.
"""

from __future__ import annotations

import numpy as np

from .config import (DEFAULT_CONFIG, SystemConfig, hardness_of, removal_time_of,
                     severity_of)
from .schemas import CollisionAnalysis, FODObject, GearSpec, ObjectRisk, RiskAssessment


class RiskCalculator:
    """위험도 산출부."""

    def __init__(self, config: SystemConfig = DEFAULT_CONFIG):
        self.config = config

    # ------------------------------------------------------------------
    def _size_term(self, obj: FODObject) -> float:
        p = self.config.risk
        return float(np.clip(obj.max_dim_m / p.size_ref_m, p.floor, 1.0))

    def _clearance_ratio(self, obj: FODObject, gear_spec: GearSpec | None) -> float:
        """돌출 높이가 해당 기체의 지상고에서 차지하는 비율 (클리핑 전 원값).

        [수정 이유] 판정 근거로 남기기 위해 자르기 전의 비율을 따로 계산한다.
          1.0 을 넘으면 "기체 최하단보다 높은 장애물"이라는 뜻이며,
          이 경우 랜딩기어 접촉 여부와 무관하게 동체 하부 손상 위험이 있다.

        gear_spec 이 없으면(단위 시험 등) 종전 방식대로 config 의 고정 기준
        height_ref_m 을 사용한다.
        """
        h = 0.0 if not np.isfinite(obj.height_m) else float(obj.height_m)
        ref = (gear_spec.ground_clearance_m if gear_spec is not None
               else self.config.risk.height_ref_m)
        return h / max(float(ref), 1e-6)

    def _height_term(self, obj: FODObject, gear_spec: GearSpec | None = None) -> float:
        """돌출 높이 항을 산출한다.

        [수정 이유] 시그니처에 gear_spec 을 추가했다.
          돌출 높이의 위협도는 절대값이 아니라 "착륙하려는 기체의 지상고 대비
          비율"로 결정되기 때문이다. 지상고를 초과하면 1.0 으로 포화한다.
        """
        p = self.config.risk
        return float(np.clip(self._clearance_ratio(obj, gear_spec), p.floor, 1.0))

    # ------------------------------------------------------------------
    def assess(self, objects: list, analyses: list,
               gear_spec: GearSpec | None = None) -> RiskAssessment:
        """FOD 목록과 충돌 분석 결과로부터 종합 위험도를 산출한다.

        [수정 이유] gear_spec 을 인자로 받도록 시그니처를 변경했다.
          돌출 높이 항을 "착륙하려는 기체의 지상고 대비 비율"로 계산하려면
          위험도 산출부가 기체 제원을 알아야 하기 때문이다.
          gear_spec 이 None 이면 종전과 동일하게 config.risk.height_ref_m 을
          고정 기준으로 사용한다(하위 호환).

        Args:
            objects   : FODObject[]
            analyses  : CollisionAnalysis[] (obj_id 로 매칭)
            gear_spec : 착륙하려는 기체의 랜딩기어 제원 (지상고 포함)
        """
        p = self.config.risk
        by_id = {a.obj_id: a for a in analyses}

        risks, ignored = [], []
        for obj in objects:
            ana: CollisionAnalysis | None = by_id.get(obj.obj_id)
            if ana is None:
                continue

            if ana.collision_prob < p.collision_prob_cutoff:
                # 착륙 예정 경로와 무관한 객체 -> 위험도 산출에서 제외
                ignored.append(obj.obj_id)
                continue

            # 운용 결과로 보정된 심각도 표를 참조하도록 config 를 전달한다.
            sev = severity_of(obj.class_name, self.config.risk)
            hard = hardness_of(obj.class_name, self.config.risk)
            size_term = self._size_term(obj)
            clearance_ratio = self._clearance_ratio(obj, gear_spec)
            height_term = self._height_term(obj, gear_spec)

            # --- 채널 1 : 동체 하부 접촉 (돌출 높이가 지상고를 잠식) -----
            risk_fuselage = (sev ** p.w_severity) * (height_term ** p.w_height)

            # --- 채널 2 : 타이어·랜딩기어 손상 (경도·크기 지배) ---------
            #   돌출 높이에 의존하지 않는다. 노면에 붙어 있는 나사도
            #   타이어가 밟으면 관통하기 때문이다.
            risk_tire = (sev ** p.w_severity) * (size_term ** p.w_size) * hard

            # 두 경로 중 먼저 성립하는 기전이 손상을 일으킨다 -> 최댓값
            base = max(risk_fuselage, risk_tire)
            damage_path = "fuselage" if risk_fuselage >= risk_tire else "tire"

            risk = float(np.clip(base * ana.collision_prob, 0.0, 1.0))

            risks.append(
                ObjectRisk(
                    obj_id=obj.obj_id,
                    class_name=obj.class_name,
                    severity=sev,
                    size_term=size_term,
                    height_term=height_term,
                    collision_prob=ana.collision_prob,
                    distance_m=ana.distance_m,
                    overlap_ratio=ana.overlap_ratio,
                    risk=risk,
                    clearance_ratio=clearance_ratio,
                    risk_fuselage=float(risk_fuselage * ana.collision_prob),
                    risk_tire=float(risk_tire * ana.collision_prob),
                    hardness=hard,
                    damage_path=damage_path,
                )
            )

        # 종합 위험도 : 어느 하나라도 사고를 유발할 확률
        if risks:
            total = 1.0 - float(np.prod([1.0 - r.risk for r in risks]))
            dominant = max(risks, key=lambda r: r.risk).obj_id
        else:
            total, dominant = 0.0, None

        risks.sort(key=lambda r: r.risk, reverse=True)
        return RiskAssessment(
            total_risk=float(np.clip(total, 0.0, 1.0)),
            object_risks=risks,
            dominant_obj_id=dominant,
            ignored_obj_ids=ignored,
        )

    # ------------------------------------------------------------------
    def cleaning_priority(self, assessment: RiskAssessment,
                          time_to_touchdown_s: float = float("inf"),
                          top_k: int = 5) -> list:
        """청소 우선순위 목록을 생성한다.

        (발명의 효과 : "착륙 구역의 청소 및 정비 작업 우선순위를 효율적으로 설정")

        [수정 이유 - 선행문헌 차별화 / "분석 및 판단부" 구체화]
          종전 구현은 위험도 내림차순으로만 정렬했다. 그러나 위험도만으로 정렬하면
          "가장 위험하지만 제거에 가장 오래 걸리는 대상"을 먼저 붙잡게 되어,
          잔여 착륙시간(TTD) 안에 아무것도 끝내지 못하는 경우가 생긴다.
          선행문헌1(드론 순찰 후 청소팀 투입)·문헌2(FOD 정량화 및 DB 구축)는
          탐지 결과를 목록화할 뿐 "남은 시간 안에 무엇을 치울 수 있는가"라는
          시간 제약 하의 선택 문제를 다루지 않는다.

          본 구현은 TTD 를 인자로 받아 다음 두 가지를 정렬 기준에 반영한다.
            (1) 시간당 위험도 감소 효율  eff = risk / removal_time
                -> 제한된 시간에 총 위험도를 가장 빨리 낮추는 순서 (탐욕적 배낭 해법)
            (2) 잔여 시간 내 처리 가능 여부 feasible
                -> 누적 소요시간이 가용 시간을 넘어서는 대상은 후순위로 밀어낸다.

          그 결과 청소반은 "지금 이 착륙 전에 실제로 끝낼 수 있는 작업"부터
          순서대로 지시받는다.

        Args:
            assessment          : 위험도 산출 결과
            time_to_touchdown_s : 잔여 착륙시간 [s] (LandingPath 에서 전달)
            top_k               : 반환할 최대 항목 수
        Returns:
            [{"rank", "obj_id", "class", "risk", "collision_prob", "distance_m",
              "removal_s", "cumulative_s", "feasible"}, ...]
        """
        cfg = self.config.cleaning
        workers = max(int(cfg.parallel_workers), 1)

        # 실제 제거 작업에 쓸 수 있는 시간
        #   = TTD - (도달 지연 + 제거 후 재스캔 + 안전 여유)
        available_s = float(time_to_touchdown_s) - cfg.fixed_overhead_s()

        # (1) 시간당 위험도 감소 효율 순으로 정렬
        candidates = []
        for r in assessment.object_risks:
            t_rm = removal_time_of(r.class_name)
            candidates.append((r, t_rm, r.risk / max(t_rm, 1e-6)))
        candidates.sort(key=lambda c: c[2], reverse=True)

        # (2) 누적 소요시간을 쌓아가며 잔여 시간 내 처리 가능 여부를 표시
        scored, elapsed_raw = [], 0.0
        for idx, (r, t_rm, eff) in enumerate(candidates):
            elapsed_raw += t_rm + (cfg.per_object_move_s if idx > 0 else 0.0)
            cumulative = elapsed_raw / workers
            scored.append((r, t_rm, eff, cumulative, cumulative <= available_s))

        # 처리 가능한 대상을 앞으로, 그 안에서는 효율 순을 유지
        scored.sort(key=lambda x: (not x[4], -x[2]))

        items = []
        for rank, (r, t_rm, _eff, cumulative, feasible) in enumerate(scored[:top_k], start=1):
            items.append({
                "rank": rank,
                "obj_id": r.obj_id,
                "class": r.class_name,
                "risk": round(r.risk, 4),
                "collision_prob": round(r.collision_prob, 4),
                "distance_m": round(r.distance_m, 3),
                "damage_path": r.damage_path,
                "removal_s": round(t_rm, 1),
                "cumulative_s": round(cumulative, 1),
                "feasible": bool(feasible),
            })
        return items
