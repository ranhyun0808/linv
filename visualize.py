"""
판정 결과 시각화 (선택 기능, matplotlib 필요)

착륙 패드 평면도에 다음을 그린다.
    - FATO 착륙 구역 경계
    - 착륙 예정 경로와 예상 접지점 (불확실성 타원 포함)
    - 랜딩기어 예상 접촉 영역 (명목 원 + 3 sigma 원)
    - FOD 객체 (위험도에 따라 색상 구분)

plot_contact_sequence() 는 접근 경로상 여러 시점의 접촉 영역을 겹쳐 그려,
접지가 임박할수록 영역이 좁아지는 깔때기형 궤적을 한 장에 보여준다.

특허 명세서 도면 및 과제 보고서용 그림을 만들 때 사용한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# 그래프에 쓸 한글 폰트 후보 (설치된 것 중 처음 발견되는 것을 사용)
# Noto Sans CJK 는 JP/SC/TC 판본에도 한글 글리프가 포함되어 있어 대체 폰트로 쓸 수 있다.
_KOREAN_FONTS = ("Malgun Gothic", "AppleGothic", "NanumGothic",
                 "Noto Sans CJK KR", "Noto Sans KR", "Noto Serif CJK KR",
                 "Noto Sans CJK JP", "Noto Sans CJK SC", "Noto Serif CJK JP")


def setup_korean_font():
    """matplotlib 한글 폰트를 설정한다 (없으면 조용히 넘어간다)."""
    try:
        import matplotlib
        from matplotlib import font_manager
    except ImportError:
        return None
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in _KOREAN_FONTS:
        if name in installed:
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    return None


def plot_cycle(result, config=None, save_path: str | Path | None = None,
               show: bool = False, title: str | None = None):
    """CycleResult 를 평면도로 시각화한다.

    Args:
        result    : system.CycleResult
        save_path : 저장 경로 (png)
    """
    try:
        import matplotlib
        if save_path is not None and not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle, Ellipse
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("시각화에는 matplotlib 이 필요합니다: pip install matplotlib") from exc

    from .config import DEFAULT_CONFIG
    cfg = config or DEFAULT_CONFIG
    setup_korean_font()

    fig, ax = plt.subplots(figsize=(8, 8))

    # --- 착륙 구역 ---------------------------------------------------
    ax.add_patch(Circle((0, 0), cfg.fato_radius_m, fill=False, ls="--",
                        color="#3b6ea5", lw=1.5, label="FATO 경계"))

    # --- 착륙 예정 경로 ----------------------------------------------
    path = result.path
    if path is not None:
        wp = np.asarray(path.waypoints_m)
        ax.plot(wp[:, 0], wp[:, 1], "-", color="#7a7a7a", lw=1.2, label="착륙 예정 경로")
        td = np.asarray(path.touchdown_xy_m)
        ax.plot(*td, "x", color="#111111", ms=11, mew=2.2, label="예상 접지점")

        # 접지점 불확실성 타원 (2 sigma)
        vals, vecs = np.linalg.eigh(path.touchdown_cov)
        ang = np.rad2deg(np.arctan2(vecs[1, -1], vecs[0, -1]))
        ax.add_patch(Ellipse(td, 2 * 2 * np.sqrt(vals[-1]), 2 * 2 * np.sqrt(vals[0]),
                             angle=ang, fill=False, color="#111111", ls=":", lw=1.0))

    # --- 랜딩기어 예상 접촉 영역 --------------------------------------
    for i, z in enumerate(result.zones or []):
        ax.add_patch(Circle(z.center_xy_m, z.radius_m, color="#2e7d32", alpha=0.45,
                            label="랜딩기어 접촉 영역" if i == 0 else None))
        ax.add_patch(Circle(z.center_xy_m, z.effective_radius_m, fill=False,
                            color="#2e7d32", ls=":", lw=1.0,
                            label="접촉 영역 3σ" if i == 0 else None))
        ax.annotate(z.gear_name, z.center_xy_m, fontsize=8,
                    xytext=(4, 4), textcoords="offset points", color="#1b5e20")

    # --- FOD ----------------------------------------------------------
    risk_by_id = {}
    if result.assessment is not None:
        risk_by_id = {r.obj_id: r.risk for r in result.assessment.object_risks}

    # 색상 기준은 현재 의사결정 임계값을 그대로 따른다.
    th = cfg.thresholds
    for obj in result.objects or []:
        risk = risk_by_id.get(obj.obj_id, 0.0)
        color = ("#c62828" if risk > th.reinspect_max
                 else ("#ef6c00" if risk > th.approve_max else "#9e9e9e"))
        ax.add_patch(Circle(obj.center_xy_m, max(obj.radius_m, 0.05), color=color, alpha=0.85))
        ax.annotate(f"#{obj.obj_id} {obj.class_name}\nR={risk:.2f}",
                    obj.center_xy_m, fontsize=8, xytext=(6, -12),
                    textcoords="offset points", color=color)

    # --- 판정 결과 ----------------------------------------------------
    if result.decision is not None:
        d = result.decision
        head = title or f"{d.decision.value}   위험도 {d.total_risk:.3f}"
        ax.set_title(head, fontsize=13)

    lim = cfg.fato_radius_m * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_contact_sequence(steps, config=None, objects=None,
                          save_path: str | Path | None = None,
                          show: bool = False, title: str | None = None):
    """접근 경로상 예상 접촉 영역의 시간축 시퀀스를 겹쳐 그린다.

    [수정 이유 - 예측부 도면 대응]
      GearContactGenerator.generate_sequence() 가 만든 시퀀스를 한 장에 겹쳐
      "접근이 진행될수록 예상 접촉 영역이 좁아진다"는 예측부의 특징을
      시각적으로 드러낸다. 잔여 착륙시간이 짧은 시점일수록 진하고 좁게 그려
      깔때기 형상이 보이도록 했다.

    Args:
        steps     : ContactSequenceStep[] (generate_sequence 산출물)
        objects   : FODObject[] (선택) - 함께 표시할 FOD
        save_path : 저장 경로 (png)
    """
    try:
        import matplotlib
        if save_path is not None and not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("시각화에는 matplotlib 이 필요합니다: pip install matplotlib") from exc

    from .config import DEFAULT_CONFIG
    cfg = config or DEFAULT_CONFIG
    setup_korean_font()

    if not steps:
        raise ValueError("빈 시퀀스입니다.")

    fig, ax = plt.subplots(figsize=(8.5, 8.5))

    # --- 착륙 구역 ---------------------------------------------------
    ax.add_patch(Circle((0, 0), cfg.fato_radius_m, fill=False, ls="--",
                        color="#3b6ea5", lw=1.5, label="FATO 경계"))

    n = len(steps)
    cmap = plt.get_cmap("viridis_r")

    # --- 시점별 접촉 영역 (뒤 시점일수록 진하고 좁다) -----------------
    for i, st in enumerate(steps):
        frac = i / max(n - 1, 1)
        color = cmap(0.15 + 0.8 * frac)
        alpha = 0.12 + 0.5 * frac
        lw = 0.9 + 1.4 * frac

        for j, z in enumerate(st.zones):
            # 접지점 오차를 포함한 접촉 가능 범위 (2 sigma)
            r2 = z.radius_m + 2.0 * z.uncertainty_sigma_m
            label = None
            if j == 0 and (i == 0 or i == n - 1):
                ttd = st.time_to_touchdown_s
                label = f"TTD {ttd:.1f}s (고도 {st.altitude_m:.0f} m)"
            ax.add_patch(Circle(z.center_xy_m, r2, fill=False, color=color,
                                lw=lw, alpha=min(alpha + 0.25, 1.0), label=label))
            # 접지 시점의 명목 풋프린트만 채워 그린다.
            if i == n - 1:
                ax.add_patch(Circle(z.center_xy_m, z.radius_m,
                                    color=color, alpha=0.85))
                ax.annotate(z.gear_name, z.center_xy_m, fontsize=8,
                            xytext=(5, 5), textcoords="offset points", color=color)

        # 예상 접지점 추이
        ax.plot(*st.path.touchdown_xy_m, "o", color=color, ms=3 + 3 * frac,
                alpha=min(alpha + 0.4, 1.0))

    # --- 최종 접지점 --------------------------------------------------
    final = steps[-1]
    ax.plot(*final.path.touchdown_xy_m, "x", color="#111111", ms=12, mew=2.2,
            label="최종 예상 접지점")

    # --- FOD (선택) ---------------------------------------------------
    for obj in objects or []:
        ax.add_patch(Circle(obj.center_xy_m, max(obj.radius_m, 0.05),
                            color="#c62828", alpha=0.9))
        ax.annotate(f"#{obj.obj_id} {obj.class_name}", obj.center_xy_m, fontsize=8,
                    xytext=(6, -12), textcoords="offset points", color="#c62828")

    head = title or (f"랜딩기어 예상 접촉 영역의 시간축 축소 "
                     f"(TTD {steps[0].time_to_touchdown_s:.1f}s → "
                     f"{final.time_to_touchdown_s:.1f}s)")
    ax.set_title(head, fontsize=12)

    # 축 범위는 첫 시점(가장 넓은 영역)에 맞춘다.
    span = max(
        max(abs(z.center_xy_m[0]) + z.radius_m + 2.0 * z.uncertainty_sigma_m
            for z in steps[0].zones),
        max(abs(z.center_xy_m[1]) + z.radius_m + 2.0 * z.uncertainty_sigma_m
            for z in steps[0].zones),
    )
    lim = min(max(span * 1.15, 1.0), cfg.fato_radius_m * 1.15)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
