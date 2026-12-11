"""
착륙 예정 경로 기반 FOD 위험도 예측 및 착륙승인 시스템 - 전역 설정

발명의 명칭 : 착륙 예정 경로기반 FOD 위험도 예측 및 착륙승인 시스템
              (Landing Path-Based FOD Risk Prediction and Landing Approval System)

이 파일의 값들이 특허 청구항의 "위험도 산출 기준"에 해당한다.
운용 중 FeedbackStore 에 의해 THRESHOLDS 가 자동 보정된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 좌표계 정의
# ---------------------------------------------------------------------------
# 버티포트 지역 ENU 좌표계를 사용한다.
#   원점 : FATO(최종 접근 및 이륙 구역) 중심
#   x    : East  [m]
#   y    : North [m]
#   z    : Up    [m]  (지면 = 0)
# 모든 모듈은 이 좌표계를 공유한다.

FATO_RADIUS_M = 7.5  # 착륙 구역 반경 [m], 이 밖의 FOD 는 위험도 산출에서 제외


# ---------------------------------------------------------------------------
# FOD 종류별 심각도 가중치 (기술의 특징 4번 : FOD 종류를 반영한 위험도)
# ---------------------------------------------------------------------------
# 랜딩기어/타이어/기체 하부에 주는 손상 정도를 0~1 로 정규화한 값.
# 금속류는 타이어 관통·로터 흡입 위험이 가장 크고, 낙엽류는 거의 무해하다.
#
# [수정 이유 - 선행문헌1 차별화 : 산식 파라미터의 런타임 보정]
#   이 표는 종전에 모듈 전역 상수(FOD_SEVERITY)였다. 전역 상수는 운용 중
#   변경할 수 없으므로, 자기보정은 판정 경계선(Thresholds)에만 적용되고
#   위험도 산식 자체는 고정된 채로 남았다.
#   선행문헌1 은 탐지 결과를 "AI 학습용으로 저장"한다고만 기재되어 있어,
#   저장된 데이터가 어떤 파라미터를 어떤 규칙으로 갱신하는지가 특정되지 않는다.
#   본 발명은 이 표를 RiskParams 의 필드(severity_table)로 이관하여
#   운용 결과(착륙 후 실제 사고 이력)로 종류별 심각도 자체가 보정되게 한다.
#   즉 "무엇을 저장하는가"가 아니라 "저장된 것이 산식의 어느 계수를
#   어떻게 바꾸는가"를 구체적으로 특정한다. (FeedbackStore.calibrate_severity)
#
#   아래 값은 초기값(공장 출하값)일 뿐이며, 실제 운용에서는 보정된 값이 쓰인다.
#
# [수정 이유 - 키 표기 통일]
#   종전에는 "FOD"(대문자)와 "leaf"(소문자)가 한 표에 섞여 있어, 조회 시
#   대소문자 이중 조회(get(lower) or get(original))로 얼버무리고 있었다.
#   런타임 보정이 들어오면 보정 결과가 어느 키에 쌓이는지 모호해지므로,
#   모든 키를 소문자로 통일하고 normalize_class_key() 한 곳에서만
#   데이터셋 표기 -> 표준 키 변환을 수행하도록 정리했다.
DEFAULT_SEVERITY_TABLE = {
    "metal": 1.00,       # 금속 파편
    "screw": 0.95,       # 나사, 볼트
    "driver": 0.90,      # 드라이버 등 공구
    "small_rock": 0.80,  # 돌
    "branch": 0.55,      # 나뭇가지
    "plastic": 0.45,     # 플라스틱
    "paper": 0.20,       # 종이
    "leaf": 0.12,        # 낙엽
    "fod": 0.70,         # 종류 미상 (데이터셋의 일반 FOD 클래스)
    "unknown": 0.70,
}
DEFAULT_SEVERITY = 0.70


# ---------------------------------------------------------------------------
# FOD 재질별 경도계수 (타이어 손상 채널)
# ---------------------------------------------------------------------------
# [수정 이유 - 손상 경로가 두 갈래이기 때문]
#   작업 2 에서 도입한 지상고(ground clearance) 축은 "동체 하부 접촉" 손상
#   경로만 표현한다. 그러나 실제 FOD 사고의 지배적 유형은 타이어 관통과
#   랜딩기어 손상이며, 이는 돌출 높이가 낮아도 발생한다.
#   지상고 축만 쓰면 지상고 32 cm 인 eVTOL 기준으로 19 cm 짜리 돌이라야
#   청소 요청이 나오고, 3.5 cm 돌이 랜딩기어 바로 아래 있어도 승인이 나온다.
#   타이어를 관통하는 나사는 돌출 1 cm 면 충분한데도 위험도가 거의 0 이 된다.
#
#   따라서 손상 경로를 두 채널로 분리하고, 타이어 채널의 지배 인자로
#   재질의 경도(관통력)를 도입한다. 금속·나사는 타이어를 관통하지만
#   같은 크기의 낙엽은 밟고 지나가도 무해하다는 물리적 차이를 반영한다.
#
#   severity_table 이 "닿으면 얼마나 위험한가"라면
#   이 표는 "얼마나 파고드는가"를 나타낸다.
DEFAULT_HARDNESS_TABLE = {
    "metal": 1.00,       # 금속 파편 - 타이어 관통
    "screw": 1.00,       # 나사, 볼트 - 관통력 최대
    "driver": 0.95,      # 공구류
    "small_rock": 0.80,  # 돌 - 타이어 압착 손상
    "branch": 0.40,      # 나뭇가지 - 부러짐
    "plastic": 0.30,     # 플라스틱 - 변형 흡수
    "paper": 0.08,       # 종이
    "leaf": 0.05,        # 낙엽
    "fod": 0.60,         # 종류 미상
    "unknown": 0.60,
}
DEFAULT_HARDNESS = 0.60

# 학습 데이터셋(DATASET TEST2.yolov8)의 클래스명 -> 표준 키(소문자) 매핑
DATASET_CLASS_ALIAS = {
    "FOD": "fod",
    "Leaf": "leaf",
    "branch": "branch",
    "small_rock": "small_rock",
}


def normalize_class_key(class_name: str) -> str:
    """데이터셋 클래스명을 표준 키(소문자)로 정규화한다.

    [수정 이유] 심각도 표·제거시간 표·보정 통계가 모두 같은 키 공간을
      쓰도록 정규화 지점을 한 곳으로 모았다. 종전처럼 각 조회 함수가
      제각기 대소문자를 처리하면, 운용 결과로 심각도를 보정할 때
      "metal" 과 "Metal" 이 서로 다른 항목으로 쌓이는 사고가 난다.
    """
    key = DATASET_CLASS_ALIAS.get(class_name, class_name)
    return str(key).strip().lower()


# ---------------------------------------------------------------------------
# FOD 종류별 제거 소요시간 [s]
# ---------------------------------------------------------------------------
# [수정 이유 - 선행문헌 차별화]
#   선행문헌3(기체 탑재형 착륙 보조 장치)은 "장애물과 기체의 거리·속도"만으로
#   위험도 레벨을 판단한다. 즉 판단의 입력이 공중(기체) 측 물리량에 한정된다.
#   본 발명은 여기에 "지상 측 대응 자원의 시간축"을 판단 입력으로 추가한다.
#   즉 위험한 FOD 를 발견했을 때 그것을 "착륙 시점까지 제거할 수 있는가"를
#   함께 계산하여, 같은 위험도라도 청소 요청과 착륙 보류를 구분한다.
#   이 테이블은 그 계산의 기초 데이터이다.
#
# 값의 근거 : 버티포트 상시 대기형 자동 청소 장비(패드 청소 로봇)가
#             대상 1개를 파지·수거하는 데 걸리는 시간을 기준으로 한다.
#             금속·나사류는 날카롭거나 노면에 박힐 수 있어 취급 시간이 길고,
#             낙엽·종이류는 흡입만으로 제거되므로 짧다.
#             실측 후 현장 값으로 교체할 것.
FOD_REMOVAL_TIME_S = {
    "metal": 9.0,        # 금속 파편 (날카로움, 파지 주의)
    "screw": 7.0,        # 나사, 볼트 (소형, 탐색 시간)
    "driver": 7.0,       # 공구류
    "small_rock": 6.0,   # 돌
    "branch": 5.0,       # 나뭇가지
    "plastic": 4.0,      # 플라스틱
    "paper": 3.0,        # 종이
    "leaf": 2.0,         # 낙엽 (흡입 제거)
    "fod": 7.0,          # 종류 미상
    "unknown": 7.0,
}
DEFAULT_REMOVAL_TIME_S = 7.0


# ---------------------------------------------------------------------------
# 위험도 산출 파라미터
# ---------------------------------------------------------------------------
@dataclass
class RiskParams:
    """위험도 산출부에서 사용하는 정규화 상수."""

    # 크기 정규화 기준 [m] : 이 값 이상이면 크기 항이 포화(=1.0)
    size_ref_m: float = 0.12
    # 돌출 높이 정규화 기준 [m] : 타이어 반경 대비 위협이 되는 높이
    height_ref_m: float = 0.05
    # 크기/높이 항의 하한 (아주 작아도 완전한 0 은 아님)
    floor: float = 0.05

    # 종합 위험도 산출 시 각 항의 지수 가중 (클수록 해당 항에 민감)
    w_severity: float = 1.0
    w_size: float = 0.7
    w_height: float = 0.9

    # 충돌 확률이 이 값 미만인 FOD 는 "경로와 무관한 객체"로 보고
    # 종합 위험도에서 제외한다. (발명의 효과 : 불필요한 경보 감소)
    collision_prob_cutoff: float = 0.005

    # FOD 종류별 심각도 표 (키는 소문자 표준 키)
    #
    # [수정 이유] 전역 상수에서 이 위치로 이관했다. 위험도 산식의 계수를
    #   인스턴스 필드로 두어야 FeedbackStore 가 운용 결과에 따라
    #   런타임에 갱신할 수 있다. (calibrate_severity 참조)
    severity_table: dict = field(default_factory=lambda: dict(DEFAULT_SEVERITY_TABLE))
    # 표에 없는 종류에 적용할 기본 심각도
    default_severity: float = DEFAULT_SEVERITY

    # FOD 재질별 경도계수 표 (타이어 손상 채널의 지배 인자)
    #
    # [수정 이유] severity_table 과 마찬가지로 인스턴스 필드로 두어
    #   FeedbackStore 가 운용 결과로 보정할 수 있게 한다.
    #   재질별 관통력은 실제 타이어 손상 이력으로 교정되는 것이 타당하다.
    hardness_table: dict = field(default_factory=lambda: dict(DEFAULT_HARDNESS_TABLE))
    # 표에 없는 종류에 적용할 기본 경도계수
    default_hardness: float = DEFAULT_HARDNESS


@dataclass
class GeometryParams:
    """접촉 영역/충돌 분석 기하 파라미터.

    [수정 이유 - 유도 비행체 불확실성 모델로 교체]
      종전 접지점 불확실성은
          sigma(t) = sqrt(sigma0^2 + (0.5*accel_noise*t^2)^2 + (wind_drift*t)^2)
      로, 미지 가속도를 받는 자유낙하체의 탄도 분산 모델이었다.
      t^2 항 때문에 잔여시간이 길어질수록 분산이 무한히 발산하여,
      TTD 20 초 시점에 접지 오차가 18 m 로 산출되는 비현실적 결과를 냈다.

      UAM 은 유도 루프가 닫힌 기체다. 유도 시스템이 오차를 계속 되먹여
      수정하므로 분산은 발산하지 않고 유도 시스템의 능력 한계로 수렴한다.
      따라서 포화 모델로 교체한다.

          sigma(t) = sqrt(sigma0^2 + sigma_inf^2 * (1 - exp(-t/tau)))

        sigma0    : 종말 접지 정확도 (t -> 0 에서의 하한)
        sigma_inf : 유도 오차 한계 (t -> inf 에서의 상한, 유계)
        tau       : 수렴 시상수

      이 모델은 t 가 커져도 sqrt(sigma0^2 + sigma_inf^2) 이하로 유계이므로,
      "접근 초기에도 접지 예정 구역을 유의미하게 특정할 수 있다"는
      본 발명의 전제가 성립한다.
    """

    # 종말 접지 정확도 [m] (1 sigma). 접지 직전의 하한값.
    # RTK-GNSS + 비전 기반 정밀 착륙 유도의 접지 정확도를 기준으로 한다.
    touchdown_sigma_xy_m: float = 0.20
    # 유도 오차 한계 [m] (1 sigma). 잔여시간이 길어져도 이 이상 커지지 않는다.
    guidance_sigma_inf_m: float = 1.2
    # 유도 오차의 수렴 시상수 [s]. 접지 t 초 전에 오차가 얼마나 남아 있는지를 정한다.
    guidance_tau_s: float = 4.0
    # 버티포트가 지시한 목표 접지점의 설정/좌표 불확실성 [m] (1 sigma).
    # 기체 위치 센서 오차와 동일한 값이 아니며, 운동학 예측과 역공분산
    # 가중으로 융합된다.
    commanded_sigma_m: float = 0.30
    # 기수 방위각 불확실성 [rad] (1 sigma)
    heading_sigma_rad: float = 0.05
    # 몬테카를로 충돌 확률 추정 샘플 수
    mc_samples: int = 8192
    # 난수 시드 (재현성 확보, None 이면 매번 다름)
    mc_seed: int | None = 7


@dataclass
class Thresholds:
    """착륙 의사결정 임계값. FeedbackStore 가 운용 결과로 보정한다.

    위험도는 "기대 손상도(= 심각도 x 충돌 확률)"의 스케일이므로 값 자체가 작다.
    랜딩기어 접지 풋프린트(반경 약 0.1 m)에 비해 접지점 오차(1 sigma 약 0.2 m)가
    크기 때문에, 경로 상의 FOD 라도 실제 접촉 확률은 수십 % 수준이다.
    따라서 임계값도 항공 안전 기준에 맞추어 낮게 설정한다.

    [수정 이유 - 손상 경로 2채널 도입에 따른 재튜닝]
      타이어 손상 채널이 추가되면서 위험도 분포가 바뀌었다.
      종전에는 동체 하부 채널만 있어 단단하지만 낮은 FOD(나사·작은 돌)의
      위험도가 0 에 가깝게 산출되었으나, 이제 경도·크기로 평가된다.

      아래 값은 "랜딩기어 바로 아래(충돌확률 0.35)" 기준 실측 분포를 보고
      각 FOD 가 상식적인 대응 구간에 들어가도록 정한 것이다.

        낙엽 0.003 / 종이 0.005           -> APPROVE       (무해)
        플라스틱 0.036                     -> REINSPECT     (재확인)
        나뭇가지 0.077 / 1cm 나사 0.095    -> HOLD          (착륙 보류)
        3.5cm 돌 0.154 / 20cm 금속 0.350   -> CLEAN_REQUEST (청소 요청)

      경계선은 이 분포의 자연스러운 간격 사이에 두었다.
        approve_max   0.010 : 종이(0.005)와 플라스틱(0.036) 사이
        reinspect_max 0.050 : 플라스틱(0.036)과 나뭇가지(0.077) 사이
        hold_max      0.150 : 1cm 나사(0.095)와 3.5cm 돌(0.154) 사이
    """

    approve_max: float = 0.010   # 이하 -> 착륙 승인
    reinspect_max: float = 0.050  # 이하 -> 재검사
    hold_max: float = 0.150      # 이하 -> 착륙 보류 / 초과 -> 청소 요청

    def __post_init__(self):
        """판정 경계선의 불변식을 검증한다.

        [수정 이유] FeedbackStore 가 운용 결과로 임계값을 자동 보정하게 되면서,
          보정식의 계수나 하한 설정이 잘못될 경우 경계선이 뒤집힌 채로
          운용에 들어갈 수 있게 되었다. 경계선이 뒤집히면
          "위험도가 높은데 승인" 같은 판정이 조용히 발생한다.
          따라서 생성 시점에 즉시 실패시켜, 잘못된 보정 결과가
          운용 계통으로 흘러드는 것을 막는다.

          approve_max 의 하한을 0 으로 두는 이유 : 위험도는 0 이상이므로
          approve_max 가 음수이면 위험도 0(=FOD 없음)조차 승인되지 않는다.
        """
        if self.approve_max < 0.0:
            raise ValueError(
                f"approve_max 는 0 이상이어야 합니다 (현재 {self.approve_max})")
        if not (self.approve_max < self.reinspect_max < self.hold_max):
            raise ValueError(
                "판정 임계값은 approve_max < reinspect_max < hold_max 여야 합니다 "
                f"(현재 approve={self.approve_max}, reinspect={self.reinspect_max}, "
                f"hold={self.hold_max})")

    def as_dict(self) -> dict:
        return {
            "approve_max": self.approve_max,
            "reinspect_max": self.reinspect_max,
            "hold_max": self.hold_max,
        }


@dataclass
class CleaningParams:
    """청소 작업 소요시간 모델 파라미터.

    [수정 이유 - "분석 및 판단부"의 구체화]
      착륙 의사결정부가 TTD(잔여 착륙시간)와 비교할 "필요 시간"을 산출하기 위한
      상수 묶음이다. 선행문헌1(드론 순찰 후 청소팀 투입)은 청소팀 투입을
      탐지 결과의 사후 조치로만 다루며, 그 소요시간을 착륙 가부 판단에
      되먹임하지 않는다. 본 발명은 청소 소요시간을 판단부의 입력으로 삼는다.
    """

    # 청소 지시를 받고 청소 장비/인력이 착륙 구역에 도달하기까지의 지연 [s]
    response_delay_s: float = 6.0
    # 제거 완료 후 재스캔으로 제거 여부를 확인하는 데 걸리는 시간 [s]
    verify_scan_s: float = 3.0
    # 판단에 적용할 안전 여유 [s] (추정 오차 흡수)
    safety_margin_s: float = 3.0
    # 대상 간 이동에 걸리는 추가 시간 [s] (2개째부터 대상당 가산)
    per_object_move_s: float = 2.0
    # 동시에 투입 가능한 청소 장비/인력 수 (병렬 처리 시 시간 단축)
    parallel_workers: int = 1

    def fixed_overhead_s(self) -> float:
        """제거 작업 자체를 제외한 고정 소요시간 [s]."""
        return self.response_delay_s + self.verify_scan_s + self.safety_margin_s


@dataclass
class SystemConfig:
    """시스템 전체 설정 묶음."""

    risk: RiskParams = field(default_factory=RiskParams)
    geometry: GeometryParams = field(default_factory=GeometryParams)
    thresholds: Thresholds = field(default_factory=Thresholds)
    cleaning: CleaningParams = field(default_factory=CleaningParams)
    fato_radius_m: float = FATO_RADIUS_M

    # 판정 단계 전환 기준 [s]
    #
    # [수정 이유 - 2단 판정 구조]
    #   잔여 착륙시간(TTD)이 이 값 이상이면 "사전 판정" 단계로 본다.
    #   이 구간에서는 접지점이 아직 실측 운동학보다 버티포트가 지시한
    #   목표 접지점에 더 의존하며, 지상 청소로 위험을 해소할 시간도 남아 있다.
    #   이 값 미만이면 "확정 판정" 단계로, 접지점이 실측 운동학으로 좁혀지고
    #   지상 조치는 더 이상 불가능하여 기체 측 조치(승인/보류)만 남는다.
    stage_switch_ttd_s: float = 15.0

    # 센서 융합 시 카메라 검출과 LiDAR 클러스터를 같은 객체로 볼 최대 거리 [m]
    fusion_gate_m: float = 0.35


DEFAULT_CONFIG = SystemConfig()


def severity_of(class_name: str, risk_params: RiskParams | None = None) -> float:
    """FOD 클래스명으로부터 심각도 가중치를 얻는다.

    [수정 이유] 조회 대상을 전역 상수에서 RiskParams 인스턴스의
      severity_table 로 옮겼다. 운용 결과로 보정된 심각도가 즉시
      위험도 산출에 반영되게 하기 위해서다.
      risk_params 를 주지 않으면 DEFAULT_CONFIG 의 값을 쓴다(하위 호환).

    Args:
        class_name  : FOD 클래스명 (데이터셋 표기 허용)
        risk_params : 참조할 위험도 파라미터. None 이면 DEFAULT_CONFIG.risk
    """
    params = risk_params if risk_params is not None else DEFAULT_CONFIG.risk
    return float(params.severity_table.get(
        normalize_class_key(class_name), params.default_severity))


def hardness_of(class_name: str, risk_params: RiskParams | None = None) -> float:
    """FOD 클래스명으로부터 경도계수(타이어 관통력)를 얻는다.

    [수정 이유] 손상 경로 2채널 분리에 따라 도입했다.
      severity_of() 가 "닿으면 얼마나 위험한가"를, 이 함수가
      "얼마나 파고드는가"를 준다. 타이어 손상 채널은 돌출 높이보다
      재질 경도와 크기에 지배되므로 별도의 계수가 필요하다.
    """
    params = risk_params if risk_params is not None else DEFAULT_CONFIG.risk
    return float(params.hardness_table.get(
        normalize_class_key(class_name), params.default_hardness))


def removal_time_of(class_name: str) -> float:
    """FOD 클래스명으로부터 1개당 제거 소요시간 [s] 을 얻는다.

    [수정 이유] 착륙 의사결정부가 "지금 치우면 착륙 시점까지 안전해지는가"를
    계산하려면 종류별 제거 난이도를 시간으로 환산해야 한다. severity_of() 가
    "닿으면 얼마나 위험한가"를 주는 것과 대칭으로, 이 함수는
    "치우는 데 얼마나 걸리는가"를 준다.
    """
    return float(FOD_REMOVAL_TIME_S.get(
        normalize_class_key(class_name), DEFAULT_REMOVAL_TIME_S))
