"""
[블록 11] 착륙 결과 저장 및 위험도 기준 보정부

착륙 후 결과 데이터를 축적하여 위험도 판정 기준(임계값)을 지속적으로 보정한다.
(특허 기술의 특징 6번, 발명의 효과 "축적된 결과로 위험도 평가 기준을 지속적으로 개선")

저장 형식은 JSONL 이며 1행 1착륙 기록이다.
    {"ts":..., "decision":"APPROVE", "risk":0.07, "outcome":"safe", ...}

보정 논리
    - 미탐(false negative) : 승인했는데 실제로 FOD 접촉/손상이 발생
        -> 승인 임계값을 낮춰 더 보수적으로 만든다.
    - 오경보(false positive) : 보류/청소 요청했으나 실제로는 무해했음
        -> 임계값을 완화해 불필요한 지연을 줄인다.
    보정량은 각 사건 비율에 비례하되, 안전 여유를 위해 강화(하향)는 크게,
    완화(상향)는 작게 적용하는 비대칭 갱신을 사용한다.


[수정 이유 - 선행문헌1 차별화 : 보정 대상을 산식 계수까지 확장]
    종전에는 calibrate() 가 판정 경계선(Thresholds)만 조정했다.
    경계선만 움직이면 "어디서 자를 것인가"는 학습되지만
    "무엇을 얼마나 위험하게 볼 것인가"라는 산식 자체는 고정된 채로 남는다.

    선행문헌1 은 탐지 결과를 "AI 학습용으로 저장"한다고만 기재되어 있어,
    저장된 데이터가 어떤 파라미터를 어떤 규칙으로 갱신하는지 특정되지 않는다.
    본 발명은 보정 대상을 두 층으로 명확히 나누고 각각의 갱신 규칙을 특정한다.

        1층  calibrate()          : 판정 경계선 Thresholds
              입력 = 미탐율/오경보율 -> 승인·재검사·보류 경계선을 이동
        2층  calibrate_severity() : 위험도 산식의 종류별 심각도 계수
              입력 = 사고를 유발한 FOD 종류의 이력 -> severity_table 갱신

    2층이 있어야 "낙엽은 무해하다고 보았는데 실제로는 흡입 사고를 냈다"와 같은
    최초 설계 가정의 오류가 운용 중에 교정된다. 경계선만 움직여서는
    특정 종류에 대한 과소평가를 바로잡을 수 없다.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import (DEFAULT_SEVERITY_TABLE, RiskParams, Thresholds,
                     normalize_class_key)
from .schemas import LandingDecision

# 착륙 결과 라벨
OUTCOME_SAFE = "safe"        # 무사고 착륙
OUTCOME_CONTACT = "contact"  # FOD 접촉 발생 (손상 유무 무관)
OUTCOME_DAMAGE = "damage"    # FOD 로 인한 기체 손상 발생
OUTCOME_ABORTED = "aborted"  # 착륙 미실시 (보류/불허가 수행됨)


class FeedbackStore:
    """착륙 결과 저장소 및 임계값 보정기."""

    def __init__(self, path: str | Path = "landing_records.jsonl",
                 min_records: int = 20, max_step: float = 0.05,
                 severity_up_max: float = 0.15, severity_down_max: float = 0.03,
                 severity_floor: float = 0.05, min_class_samples: int = 10):
        self.path = Path(path)
        self.min_records = int(min_records)   # 보정을 시작할 최소 기록 수
        self.max_step = float(max_step)       # 1회 보정 최대 변화량

        # --- 심각도 보정 파라미터 (calibrate_severity) --------------------
        # [수정 이유] 임계값 보정과 동일한 비대칭 철학을 심각도에도 적용한다.
        #   상향(강화)은 크게, 하향(완화)은 작게. 사고를 낸 종류를 빠르게
        #   위험하게 재평가하는 것이 안전 측이고, 무사고 이력만으로 위험도를
        #   낮추는 것은 표본이 충분해도 신중해야 하기 때문이다.
        self.severity_up_max = float(severity_up_max)      # 1회 상향 최대폭
        self.severity_down_max = float(severity_down_max)  # 1회 하향 최대폭
        self.severity_floor = float(severity_floor)        # 하향 하한
        # 무사고 이력만으로 하향하려면 이만큼의 표본이 필요하다.
        self.min_class_samples = int(min_class_samples)

    # ------------------------------------------------------------------
    def record(self, decision: LandingDecision, outcome: str,
               aircraft_id: str = "", extra: dict | None = None) -> dict:
        """1회 착륙 결과를 저장한다.

        Args:
            decision : 시스템이 내렸던 의사결정
            outcome  : OUTCOME_* 중 하나 (실제 착륙 결과)
        """
        top = decision.assessment.object_risks[0] if (
            decision.assessment and decision.assessment.object_risks) else None

        rec = {
            "ts": time.time(),
            "aircraft_id": aircraft_id,
            "decision": decision.decision.value,
            "risk": round(float(decision.total_risk), 6),
            "outcome": outcome,
            "thresholds": decision.thresholds,
            "n_objects": len(decision.assessment.object_risks) if decision.assessment else 0,
            "dominant": top.to_dict() if top else None,
        }
        if extra:
            rec["extra"] = extra

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    # ------------------------------------------------------------------
    def load(self) -> list:
        """저장된 모든 기록을 읽는다."""
        if not self.path.exists():
            return []
        records = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    # ------------------------------------------------------------------
    def statistics(self) -> dict:
        """누적 기록의 판정 성능 통계."""
        records = self.load()
        n = len(records)
        if n == 0:
            return {"n": 0}

        approved = [r for r in records if r["decision"] == "APPROVE"]
        blocked = [r for r in records if r["decision"] in ("HOLD", "CLEAN_REQUEST")]

        fn = [r for r in approved if r["outcome"] in (OUTCOME_CONTACT, OUTCOME_DAMAGE)]
        fp = [r for r in blocked if r["outcome"] == OUTCOME_SAFE]

        return {
            "n": n,
            "approved": len(approved),
            "blocked": len(blocked),
            "false_negative": len(fn),
            "false_positive": len(fp),
            "fn_rate": len(fn) / len(approved) if approved else 0.0,
            "fp_rate": len(fp) / len(blocked) if blocked else 0.0,
            "mean_risk_safe": float(np.mean([r["risk"] for r in records
                                             if r["outcome"] == OUTCOME_SAFE])) if any(
                r["outcome"] == OUTCOME_SAFE for r in records) else float("nan"),
            "mean_risk_incident": float(np.mean([r["risk"] for r in records
                                                 if r["outcome"] in (OUTCOME_CONTACT, OUTCOME_DAMAGE)])) if any(
                r["outcome"] in (OUTCOME_CONTACT, OUTCOME_DAMAGE) for r in records) else float("nan"),
        }

    # ------------------------------------------------------------------
    def calibrate(self, current: Thresholds, target_fn_rate: float = 0.01,
                  target_fp_rate: float = 0.20) -> tuple:
        """누적 결과로 임계값을 보정한다.

        Returns:
            (보정된 Thresholds, 보정 내역 dict)
        """
        stats = self.statistics()
        info = {"applied": False, "stats": stats}

        if stats.get("n", 0) < self.min_records:
            info["reason"] = f"기록 {stats.get('n', 0)}건 < 최소 {self.min_records}건 - 보정 보류"
            return current, info

        approve = current.approve_max
        reinspect = current.reinspect_max
        hold = current.hold_max

        fn_rate, fp_rate = stats["fn_rate"], stats["fp_rate"]

        # 1) 미탐이 목표를 초과하면 승인 기준을 강하게 낮춘다 (안전 우선).
        if fn_rate > target_fn_rate:
            step = min(self.max_step, (fn_rate - target_fn_rate) * 1.5)
            approve = max(approve - step, 0.002)
            # 강화 시에는 재검사 기준도 함께 낮춘다. 승인선과 최소 간격은 유지하되,
            # 하한 때문에 오히려 기준이 완화되는 일이 없도록 원래 값으로 상한을 건다.
            reinspect = min(reinspect, max(reinspect - step * 0.5, approve + 0.01))
            info["tighten"] = round(step, 5)

        # 2) 미탐이 없고 오경보가 과다하면 기준을 조금씩 완화한다.
        elif fp_rate > target_fp_rate:
            step = min(self.max_step * 0.4, (fp_rate - target_fp_rate) * 0.3)
            # [수정 이유] 종전에는 reinspect - 0.05 라는 고정 간격을 썼는데,
            #   작업 6 의 재튜닝으로 reinspect_max 가 0.05 가 되면서
            #   이 식이 approve 를 항상 0 으로 떨어뜨리게 되었다.
            #   임계값 스케일이 바뀌어도 성립하도록 비율 기반으로 바꾼다.
            #   (승인선은 재검사선의 절반을 넘지 않는다)
            approve = min(approve + step, reinspect * 0.5)
            hold = min(hold + step, 0.9)
            info["relax"] = round(step, 5)

        # 3) 사고 발생 시 위험도 분포로 승인 기준의 상한을 직접 제한한다.
        if np.isfinite(stats.get("mean_risk_incident", float("nan"))):
            incident_records = [r["risk"] for r in self.load()
                                if r["outcome"] in (OUTCOME_CONTACT, OUTCOME_DAMAGE)]
            if incident_records:
                # 사고가 발생했던 최저 위험도보다 확실히 아래에 승인선을 둔다.
                safe_cap = max(min(incident_records) * 0.7, 0.002)
                if approve > safe_cap:
                    approve = safe_cap
                    info["capped_by_incident"] = round(safe_cap, 5)

        # Thresholds 는 생성 시 approve < reinspect < hold 불변식을 검증하므로,
        # 보정 결과를 넘기기 전에 유효 범위로 정리한다.
        #
        # [수정 이유] 완화 분기의 approve = min(approve + step, reinspect - 0.05) 는
        #   reinspect 가 이미 0.05 아래로 강화된 상태에서 음수를 만들 수 있다.
        #   approve_max 가 음수가 되면 위험도 0(=FOD 없음)조차 승인되지 않으므로,
        #   불변식 예외로 운용이 중단되기 전에 여기서 하한을 건다.
        approve = max(float(approve), 0.0)
        reinspect = max(float(reinspect), approve + 0.02)
        hold = max(float(hold), reinspect + 0.02)

        new_th = Thresholds(
            approve_max=round(approve, 5),
            reinspect_max=round(reinspect, 5),
            hold_max=round(hold, 5),
        )
        info["applied"] = new_th.as_dict() != current.as_dict()
        info["before"] = current.as_dict()
        info["after"] = new_th.as_dict()
        return new_th, info

    # ------------------------------------------------------------------
    def class_statistics(self) -> dict:
        """FOD 종류별 사고 이력을 집계한다.

        [수정 이유] 심각도 보정의 근거 데이터를 만든다.
          기록의 dominant(위험도 최대 객체)를 그 착륙의 대표 원인으로 본다.
          위험도 산출부가 위험도 내림차순으로 정렬해 두므로 object_risks[0]
          이 곧 그 판정을 좌우한 FOD 이며, 사고가 났다면 그 종류를
          우선 의심하는 것이 타당하다.

        Returns:
            {표준키: {"seen", "contact", "damage", "incident", "incident_rate"}}
        """
        agg: dict = {}
        for rec in self.load():
            dom = rec.get("dominant")
            if not dom or not dom.get("class"):
                continue
            key = normalize_class_key(dom["class"])
            e = agg.setdefault(key, {"seen": 0, "contact": 0, "damage": 0})
            e["seen"] += 1
            if rec.get("outcome") == OUTCOME_DAMAGE:
                e["damage"] += 1
            elif rec.get("outcome") == OUTCOME_CONTACT:
                e["contact"] += 1

        for e in agg.values():
            # 손상은 접촉보다 무겁게 센다 (접촉했으나 무손상인 경우가 있으므로).
            e["incident"] = e["damage"] + 0.5 * e["contact"]
            e["incident_rate"] = e["incident"] / e["seen"] if e["seen"] else 0.0
        return agg

    # ------------------------------------------------------------------
    def calibrate_severity(self, risk_params: RiskParams,
                           baseline_table: dict | None = None) -> tuple:
        """누적 결과로 위험도 산식의 종류별 심각도를 보정한다.

        [수정 이유 - 선행문헌1 차별화]
          판정 경계선이 아니라 위험도 산식의 계수 자체를 운용 결과로 갱신한다.
          "저장한다"에 그치지 않고, 저장된 결과가 어느 계수를 어떤 규칙으로
          바꾸는지를 구체적으로 특정하기 위한 구현이다.

        갱신 규칙 (비대칭 : 강화는 크게, 완화는 작게)
          - 사고를 반복 유발한 종류
                new = min(baseline + up, 1.0),  up = severity_up_max * incident_rate
                최초 설계에서 과소평가한 종류를 빠르게 끌어올린다.
          - 사고 이력이 전혀 없고 표본이 min_class_samples 이상인 종류
                new = max(baseline - down, severity_floor)
                down = severity_down_max * (표본 충분도, 최대 1.0)
                불필요한 경보와 지연을 줄이되, 하한 아래로는 내리지 않는다.
          - 표본이 부족한 종류는 손대지 않는다.

        [수정 이유 - 보정의 멱등성 확보]
          보정량을 "현재 심각도"가 아니라 "기준선(baseline)"에 더한다.
          현재값에 누적하면 같은 사고 이력으로도 호출할 때마다 값이 계속 올라간다.
          report_outcome() 이 착륙 1회마다 이 메서드를 호출하므로,
          누적 방식에서는 사고 이력이 한 번이라도 있는 종류가 몇 번의 착륙 만에
          상한 1.0 으로 포화되어 종류 간 변별력이 사라진다.
          기준선에 대한 절대 보정으로 두면, 보정 결과가 "호출 횟수"가 아니라
          "축적된 증거의 양"에만 의존하므로 재현 가능하고 설명 가능하다.

        Args:
            risk_params    : 현재 위험도 파라미터
            baseline_table : 보정의 기준이 되는 심각도 표.
                             None 이면 설계 초기값(DEFAULT_SEVERITY_TABLE)을 쓴다.
        Returns:
            (보정된 RiskParams, 보정 내역 dict)
        """
        stats = self.class_statistics()
        info = {"applied": False, "class_stats": stats, "changes": {}}

        total = sum(e["seen"] for e in stats.values())
        if total < self.min_records:
            info["reason"] = (f"종류별 기록 {total}건 < 최소 {self.min_records}건 "
                              f"- 심각도 보정 보류")
            return risk_params, info

        base = baseline_table if baseline_table is not None else DEFAULT_SEVERITY_TABLE
        table = dict(risk_params.severity_table)
        before = dict(table)

        for key, e in stats.items():
            current = float(table.get(key, risk_params.default_severity))
            # 보정은 현재값이 아니라 기준선에 대해 계산한다 (멱등성 확보).
            baseline = float(base.get(key, risk_params.default_severity))

            if e["incident"] > 0:
                # 사고 이력 있음 -> 상향 (강화는 크게)
                up = self.severity_up_max * min(e["incident_rate"], 1.0)
                new = round(min(baseline + up, 1.0), 4)
                direction = "up"

            elif e["seen"] >= self.min_class_samples:
                # 무사고 이력 + 표본 충분 -> 소폭 하향 (완화는 작게)
                confidence = min(e["seen"] / (self.min_class_samples * 2.0), 1.0)
                down = self.severity_down_max * confidence
                new = round(max(baseline - down, self.severity_floor), 4)
                direction = "down"

            else:
                # 표본 부족 -> 손대지 않는다.
                continue

            if new != current:
                table[key] = new
                info["changes"][key] = {
                    "direction": direction,
                    "baseline": round(baseline, 4),
                    "before": round(current, 4),
                    "after": new,
                    "incident": e["incident"],
                    "seen": e["seen"],
                }

        new_params = replace(risk_params, severity_table=table)
        info["applied"] = bool(info["changes"])
        info["before"] = before
        info["after"] = table
        return new_params, info
