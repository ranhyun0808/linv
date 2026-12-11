# linv_patent 사용 매뉴얼

**착륙 예정 경로기반 FOD 위험도 예측 및 착륙승인 시스템**
(Landing Path-Based FOD Risk Prediction and Landing Approval System)

특허 출원 대상 기술의 참조 구현이다. 특허 대표도면의 각 블록이
그대로 하나의 파이썬 모듈로 대응된다.

---

## 0. 이 기술이 무엇인가

기존 FOD 탐지 시스템은 **"이물질이 있는가"**만 본다.
이 발명은 **"그 이물질이 지금 착륙하는 기체의 랜딩기어에 실제로 닿는가"**를 계산한다.

같은 금속 파편이라도

| 위치 | 기존 방식 | 본 발명 |
|---|---|---|
| 랜딩기어가 닿을 자리 | 경보 | 위험도에 비례한 조치 (`REINSPECT` ~ `CLEAN_REQUEST`) |
| 패드 가장자리 | 경보 (동일) | `APPROVE` (착륙 승인) |

로 갈린다. 그래서 **불필요한 경보와 지연을 줄이면서, 실제 위험은 놓치지 않는다.**

직접 확인해 보려면:
```bash
cd ~/Desktop/지역혁신/fod_test2
python3 -m linv_patent.run_demo --scenario path
```

---

## 1. 설치

```bash
pip install numpy                # 필수 (이것만으로 핵심 기능 전부 동작)
pip install opencv-python        # 실 카메라 입력을 쓸 때
pip install ultralytics          # 학습된 YOLO 모델을 쓸 때
pip install matplotlib           # 결과 시각화를 쓸 때
```

핵심 연산(경로 예측 → 접촉 영역 → 충돌 확률 → 위험도 → 판정)은
**numpy만 있으면 하드웨어 없이 전부 돌아간다.**

---

## 2. 데모 실행

### 2.1 실시간 웹캠 시연 ★발표용

노트북 웹캠으로 착륙 패드를 내려다보는 상황을 모사한다.
**화면 전체 = 착륙 패드**, **화면에 놓인 물체 = FOD** 로 매핑된다.

```bash
python3 -m linv_patent.live_demo
```

**진행 순서**

| 단계 | 조작 | 화면에서 일어나는 일 |
|---|---|---|
| 1 | 책상 위를 비우고 **[B]** | 현재 화면을 "빈 착륙 패드"로 등록 |
| 2 | 물체를 하나 올려놓는다 | 자동 탐지되어 원과 라벨이 붙는다 |
| 3 | 물체를 **초록 원 위로** 이동 | `HOLD` / `CLEAN_REQUEST` (주황·빨강) — 착륙 불가 |
| 4 | 물체를 **초록 원 밖으로** 이동 | `APPROVE` (초록) — 착륙 승인 |
| 5 | **[A]** | 기체 접근 시뮬레이션. 고도가 낮아지며 판정이 확정되는 과정 |

3번과 4번이 이 발명의 핵심이다. **물체는 그대로인데 위치만 바뀌었을 뿐인데
판정이 정반대로 갈린다.** 기존 FOD 탐지 시스템은 둘 다 똑같이 경보를 낸다.

**화면 구성**

- 파란 큰 원 : FATO 착륙 구역 경계
- 진한 초록 원 : 랜딩기어 접지 풋프린트 (FL/FR/RL/RR)
- 옅은 초록 원 : 접지점 오차를 고려한 접촉 가능 범위 (2σ)
- 흰 X + NOSE 화살표 : 예상 접지점과 기수 방향
- 물체 테두리 색 : 회색(무해) → 주황(주의) → 빨강(위험)

**조작키**

| 키 | 기능 |
|---|---|
| `B` | 빈 패드를 배경으로 등록 (**맨 처음 필수**) |
| `A` | 기체 접근 시뮬레이션 켜기/끄기 (고도 8m → 0m 반복) |
| `W` / `S` | 고도 수동 증가 / 감소 |
| `,` / `.` | 기수 방위 회전 (기어 배치가 함께 회전) |
| `1` `2` `3` `4` | FOD 종류 지정 (금속 / 돌 / 나뭇가지 / 낙엽) |
| `-` / `+` | 탐지 민감도 조절 (탐지가 안 되거나 과할 때) |
| `M` | 탐지 마스크 보기 |
| `R` | 초기화 |
| `Q` / `ESC` | 종료 |

**옵션**

```bash
python3 -m linv_patent.live_demo --device 1        # 다른 카메라
python3 -m linv_patent.live_demo --pad-width 2.0   # 화면 = 2.0 m 패드
python3 -m linv_patent.live_demo --airframe evtol_quad
```

`--pad-width` 는 화면 가로가 실제 몇 미터에 해당하는지를 정한다.
기본값 1.2 m는 소형 모형 기체(`generic_quad`, 기어 간격 0.44 m) 기준이며,
이때 화면에 놓인 5~10 cm 물체가 현실적인 FOD 크기로 계산된다.

> **시연 팁**
> - 배경 등록 후에는 카메라나 책상을 움직이지 말 것 (배경 차분 방식)
> - 조명이 갑자기 바뀌면 **[B]** 로 배경을 다시 등록
> - 물체가 안 잡히면 **[+]** 로 민감도를 올린다
> - 어두운 물체를 밝은 바닥에 놓으면 가장 잘 잡힌다

### 2.2 콘솔 시나리오 데모

```bash
python3 -m linv_patent.run_demo                    # 전체 4개 시나리오
python3 -m linv_patent.run_demo --scenario path    # 개별
python3 -m linv_patent.run_demo --plot out/        # 결과 그림 저장
```

| 시나리오 | 무엇을 보여주나 |
|---|---|
| `path` | 같은 FOD라도 경로 위/밖이면 판정이 달라짐 (**발명의 핵심**) |
| `approach` | 접근 고도가 낮아질수록 위험도가 수렴하는 과정 |
| `types` | FOD 종류·크기·높이에 따른 위험도 차이 |
| `feedback` | 착륙 결과 누적에 의한 판정 기준 자동 보정 |

**`path` 시나리오 실제 출력**
```
[A] 금속 파편이 랜딩기어 예상 접촉 지점에 있는 경우
  판정 : [REINSPECT] risk=0.044 (FINAL) :: [확정 판정] 위험도 0.044 : 재검사 필요
         (주요인 obj#1 metal, 손상경로 타이어, 충돌확률 0.05, 이격 -0.150 m)
   obj 종류         거리[m]     중첩    충돌확률    위험도
     1 metal        -0.150    1.00     0.053    0.044

[B] 동일한 금속 파편이 착륙 경로 밖에 있는 경우
  판정 : [APPROVE] risk=0.000 (FINAL) :: 착륙 승인
  경로 무관으로 제외된 객체 : [1]
```

**`types` 시나리오 출력** — 같은 위치, 같은 충돌확률인데 종류가 다를 때
```
케이스              충돌확률   심각도   크기항   높이항   위험도  판정
낙엽 (소, 저)         0.048   0.12    0.67    0.05   0.000  APPROVE
플라스틱 (중)          0.048   0.45    0.67    0.06   0.005  APPROVE
돌 (중, 돌출)         0.045   0.80    0.58    0.14   0.020  REINSPECT
금속 파편 (대)         0.072   1.00    1.00    0.12   0.072  HOLD
```

> 위 표의 "높이항"은 동체 하부 접촉 채널의 값이다. 실제 판정을 지배한 것은
> 타이어 손상 채널이며, 각 객체의 지배 손상 경로는 `damage_path` 로 확인한다.

---

## 3. 기본 사용법

### 3.1 가장 짧은 예제

```python
from linv_patent import (
    AircraftState, CameraInput, LandingApprovalSystem,
    LidarModule, ScriptedDetector, synthesize_point_cloud,
)

# 착륙 구역에 놓인 FOD (실제로는 카메라가 탐지)
fod = [dict(xy=(-1.40, -1.10), class_name="metal",
            size=(0.09, 0.07), height=0.030)]

system = LandingApprovalSystem(
    camera=CameraInput.simulated(height_m=8.0, fov_deg=100.0),
    detector=ScriptedDetector(objects=fod),
    lidar=LidarModule(sensor_position_m=(0, 0, 8.0)),
)

# 접근 중인 기체 (버티포트 ENU 좌표계)
state = AircraftState(
    position_m=(-1.0, 0.0, 1.0),      # 동, 북, 고도 [m]
    velocity_mps=(2.0, 0.0, -2.0),    # [m/s]
    heading_rad=0.0,                  # 기수 방위 (+East 기준 반시계)
    airframe_id="evtol_quad",
)

cloud = synthesize_point_cloud(fod)   # 실제로는 LiDAR 입력
result = system.run_cycle(state, cloud)

print(result.decision.summary())
# [REINSPECT] risk=0.045 (FINAL) :: [확정 판정] 위험도 0.045 : 재검사 필요
#   (주요인 obj#1 metal, 손상경로 타이어, 충돌확률 0.05, 이격 -0.148 m)

# 판정 근거 상세
print(result.assessment.object_risks[0].to_dict())
# {'class': 'metal', 'risk_fuselage': 0.0073, 'risk_tire': 0.0447,
#  'damage_path': 'tire', 'hardness': 1.0, 'clearance_ratio': 0.106, ...}
```

### 3.2 학습된 YOLO 모델 사용

```python
from linv_patent import CameraInput, YOLODetector

camera = CameraInput.from_device(0, height_m=8.0, fov_deg=100.0)
detector = YOLODetector("weights/best.pt", conf=0.35)

system = LandingApprovalSystem(camera=camera, detector=detector)
```

### 3.3 실 기체 텔레메트리 연결

```python
from linv_patent import AircraftStateInput

telemetry = AircraftStateInput(airframe_id="evtol_quad")

# 직접 주입
state = telemetry.update(position_m=(-1, 0, 1),
                         velocity_mps=(2, 0, -2), heading_rad=0.0)

# MAVLink 메시지에서 변환 (NED → ENU 자동 변환)
state = telemetry.update_from_mavlink({
    "x": 0.0, "y": -1.0, "z": -1.0,     # LOCAL_POSITION_NED
    "vx": 0.0, "vy": 2.0, "vz": 2.0,
    "yaw": 1.5708,                       # ATTITUDE
})
```

---

## 4. 좌표계

**버티포트 지역 ENU 좌표계**를 쓴다. 모든 모듈이 이 좌표계를 공유한다.

```
원점 : FATO(착륙 구역) 중심
  x  : East  [m]
  y  : North [m]
  z  : Up    [m]   (지면 = 0)
```

기체 좌표(랜딩기어 오프셋)만 별도다.
```
  x : 기수 방향 (+전방)
  y : 좌현 방향 (+좌측)
```

---

## 5. 기체 랜딩기어 제원 등록 ★중요

위험도 계산의 정확도는 **랜딩기어 배치 정보의 정확도**에 직결된다.
실험에 쓸 모형 기체의 실측값을 반드시 등록해야 한다.

### 5.1 코드로 등록

```python
from linv_patent import GearSpec, register_gear_spec

register_gear_spec(GearSpec(
    airframe_id="KNUIS-TESTBED",
    # 기체 중심 기준 각 기어 접지점 (x=전방, y=좌측) [m]
    gear_offsets_m=((0.25, 0.25), (0.25, -0.25),
                    (-0.25, 0.25), (-0.25, -0.25)),
    contact_radius_m=0.04,      # 접지 풋프린트 등가 반경 [m]
    ground_clearance_m=0.08,    # 기체 최하단과 지면 사이 여유 [m]
    gear_names=("FL", "FR", "RL", "RR"),
))
```

### 5.2 JSON 파일로 등록

```json
[{
  "airframe_id": "KNUIS-TESTBED",
  "gear_offsets_m": [[0.25,0.25],[0.25,-0.25],[-0.25,0.25],[-0.25,-0.25]],
  "contact_radius_m": 0.04,
  "ground_clearance_m": 0.08,
  "gear_names": ["FL","FR","RL","RR"]
}]
```
```python
from linv_patent.aircraft_state import load_gear_database
load_gear_database("gears.json")
```

### 5.3 기본 제공 제원

| ID | 형식 | 기어 수 | 접지 반경 | 지상고 |
|---|---|---|---|---|
| `generic_quad` | 시험용 쿼드로터 | 4 | 0.035 m | 0.08 m |
| `skid_type` | 스키드형 | 6점 근사 | 0.06 m | 0.25 m |
| `evtol_tricycle` | eVTOL 3점식 | 3 | 0.12 m | 0.38 m |
| `evtol_quad` | eVTOL 4점식 | 4 | 0.11 m | 0.32 m |

**측정 방법** — 기체를 지면에 놓고 각 접지점의 중심을 기체 무게중심 기준으로
줄자 측정한다. `contact_radius_m`은 타이어 접지면(또는 스키드 폭)을
원으로 근사한 등가 반경이고, `ground_clearance_m`은 기체 최하단
(동체 하부·배터리팩 등)과 지면 사이의 여유 높이다.

지상고는 **동체 하부 접촉 손상 경로**의 판단 기준이 되므로 실측이 중요하다.
같은 3 cm 돌이라도 지상고 8 cm 기체에는 여유의 38 %를 잠식하지만
지상고 38 cm 기체에는 8 %에 불과하다.

---

## 6. 모듈별 개별 사용

각 블록은 독립적으로도 쓸 수 있다.

### 6.1 카메라 지면 좌표 변환

```python
from linv_patent import GroundProjector

# 천정 설치 카메라 (높이 8 m, 화각 100도)
proj = GroundProjector.from_nadir_camera((1280, 720), height_m=8.0, fov_deg=100.0)

center_m, size_m = proj.bbox_to_ground((612, 388, 671, 441))
print(center_m, size_m)   # (-1.42, -1.08)  (0.079, 0.071)

# 현장 실측 대응점으로 캘리브레이션 (더 정확)
proj = GroundProjector.from_point_correspondence(
    pixel_pts=[[100,100],[1180,100],[1180,620],[100,620]],
    ground_pts=[[-5,3],[5,3],[5,-3],[-5,-3]],
)
```

> 실제 설치 후에는 반드시 `from_point_correspondence`로 캘리브레이션할 것.
> 렌즈 왜곡과 설치 각도 오차 때문에 이론값과 차이가 난다.

### 6.2 LiDAR 측정

```python
from linv_patent import LidarModule
import numpy as np

lidar = LidarModule(sensor_position_m=(0, 0, 8.0), min_height_m=0.008)
measurements = lidar.measure(point_cloud)   # (N,3) 배열

for m in measurements:
    print(f"위치 {m.center_xy_m}  거리 {m.range_m:.2f} m  높이 {m.height_m*1000:.1f} mm")

print(lidar.ground_plane)   # 추정된 지면 평면 (RANSAC)
```

### 6.3 경로 예측만 따로

```python
from linv_patent import LandingPathPredictor

predictor = LandingPathPredictor()
path = predictor.predict(state, commanded_touchdown_xy_m=(0.0, 0.0))

print(path.touchdown_xy_m)         # 예상 접지점
print(path.time_to_touchdown_s)    # 접지까지 남은 시간
print(path.touchdown_cov)          # 2x2 위치 공분산
```

### 6.4 위험도만 따로

```python
from linv_patent import CollisionAnalyzer, RiskCalculator, get_gear_spec

gear = get_gear_spec("evtol_quad")
analyses = CollisionAnalyzer().analyze(objects, path, gear)
assessment = RiskCalculator().assess(objects, analyses)

print(assessment.total_risk)
for r in assessment.object_risks:
    print(r.to_dict())
```

---

## 7. 설정 조정 — `config.py`

### 7.1 FOD 종류별 심각도

```python
FOD_SEVERITY = {
    "metal": 1.00, "screw": 0.95, "driver": 0.90,
    "small_rock": 0.80, "branch": 0.55, "plastic": 0.45,
    "paper": 0.20, "leaf": 0.12, "FOD": 0.70,
}
```
새 클래스를 추가하면 여기에 심각도를 넣고, 학습 데이터셋의 클래스명이
다르면 `DATASET_CLASS_ALIAS`에 매핑을 추가한다.

### 7.2 위험도 정규화 기준

```python
size_ref_m = 0.12      # 이 크기 이상이면 크기항 포화
height_ref_m = 0.05    # 이 높이 이상이면 높이항 포화
collision_prob_cutoff = 0.005   # 이 미만은 "경로 무관"으로 제외
```

### 7.3 접지 정밀도

```python
touchdown_sigma_xy_m = 0.20   # 종말 접지 정확도 1σ [m]
guidance_sigma_inf_m = 1.2    # 유도 오차 한계 1σ [m] (유계)
guidance_tau_s = 4.0          # 유도 오차 수렴 시상수 [s]
commanded_sigma_m = 0.30      # 지시 접지점 설정/좌표 불확실성 1σ [m]
heading_sigma_rad = 0.05      # 기수 방위 오차 1σ
mc_samples = 8192             # 몬테카를로 표본 수
```

접지점 불확실성은 유도 비행체 포화 모델을 쓴다.

```
σ_path(t) = sqrt(σ0² + σ_inf² · (1 - exp(-t/τ)))
```

유도 루프가 닫힌 기체는 오차를 되먹여 수정하므로 잔여시간이 길어져도
분산이 발산하지 않고 `sqrt(σ0² + σ_inf²)` 로 수렴한다.

`commanded_touchdown_xy_m` 이 있으면 운동학 예측과 관제 목표점을
각각 독립인 2차원 Gaussian estimate로 두고 역공분산으로 융합한다.

```
Σ_fused = (Σ_path⁻¹ + Σ_cmd⁻¹)⁻¹
μ_fused = Σ_fused(Σ_path⁻¹μ_path + Σ_cmd⁻¹μ_cmd)
Σ_cmd   = diag(commanded_sigma_m², commanded_sigma_m²)
```

이전의 `w = clip(t_td / 10, 0, 0.85)` 시간 가중치는 사용하지 않는다.
`commanded_sigma_m`은 관제가 지정한 목표 접지점 자체의 설정/좌표
불확실성이며 기체 위치 센서 오차와 동일한 값이 아니다. 지시점이
없으면 μ_path와 Σ_path를 그대로 사용한다.

아래는 기본 설정에서 실행한 수치다. `σ_fused`는 공분산 고유값 두 개의
평균에 제곱근을 취한 등가 1σ이다.

| TTD [s] | σ_path [m] | along σ [m] | cross σ [m] | σ_fused [m] |
|---:|---:|---:|---:|---:|
| 20.0 | 1.213 | 1.637 | 1.031 | 0.292 |
| 15.0 | 1.203 | 1.623 | 1.022 | 0.291 |
| 10.0 | 1.167 | 1.575 | 0.992 | 0.291 |
| 5.0 | 1.033 | 1.395 | 0.878 | 0.289 |
| 2.0 | 0.779 | 1.051 | 0.662 | 0.281 |
| 0.5 | 0.457 | 0.617 | 0.389 | 0.254 |
| 0.0 | 0.200 | 0.270 | 0.170 | 0.176 |

TTD가 줄어들면 융합 불확실성도 단조로 줄어든다. 0.5 s의 등가
`σ_fused=0.254 m`는 `1.3 × σ0 = 0.260 m` 이하다.

**`touchdown_sigma_xy_m`는 실측으로 정해야 한다.** 착륙 시험을 반복해
실제 접지점의 산포를 측정한 뒤 그 표준편차를 넣는다.

### 7.4 판정 임계값

```python
approve_max = 0.010     # 이하 → 승인
reinspect_max = 0.050   # 이하 → 재검사
hold_max = 0.150        # 이하 → 보류, 초과 → 청소 요청
```

값이 작아 보이지만 스케일이 맞다. 위험도는 **"기대 손상도"**이고,
접지점 오차가 접지 풋프린트(반경 약 0.1 m)보다 크기 때문에
경로 상의 FOD라도 실제 접촉 확률은 수 %~30% 수준이다.

경계선은 랜딩기어 바로 아래(충돌확률 0.35) 기준 실측 분포에 맞추었다.

| FOD | 위험도 | 판정 |
|---|---|---|
| 낙엽 / 종이 | 0.003 / 0.005 | `APPROVE` |
| 플라스틱 조각 | 0.036 | `REINSPECT` |
| 나뭇가지 / 1cm 나사 | 0.077 / 0.095 | `HOLD` |
| 3.5cm 돌 / 20cm 금속 | 0.154 / 0.350 | `CLEAN_REQUEST` |

```python
from linv_patent import SystemConfig, Thresholds

cfg = SystemConfig()
cfg.thresholds = Thresholds(approve_max=0.01, reinspect_max=0.04, hold_max=0.10)
system = LandingApprovalSystem(config=cfg)
```

---

## 8. 착륙 결과 피드백 (기술의 특징 6번)

착륙 결과를 쌓아 판정 기준을 자동 보정한다.

```python
from linv_patent import FeedbackStore, OUTCOME_SAFE, OUTCOME_DAMAGE

store = FeedbackStore("landing_records.jsonl", min_records=20)
system = LandingApprovalSystem(feedback=store)

result = system.run_cycle(state, cloud)

# 실제 착륙 후 결과를 보고
system.report_outcome(result.decision, OUTCOME_SAFE, aircraft_id="UAM-001")

print(store.statistics())
# {'n': 45, 'approved': 38, 'false_negative': 1, 'fn_rate': 0.026, ...}
```

**결과 라벨**
| 값 | 의미 |
|---|---|
| `OUTCOME_SAFE` | 무사고 착륙 |
| `OUTCOME_CONTACT` | FOD 접촉 발생 (손상 없음) |
| `OUTCOME_DAMAGE` | FOD로 인한 기체 손상 |
| `OUTCOME_ABORTED` | 착륙 미실시 (보류/불허 수행) |

**보정 논리** — 안전 방향으로 치우친 비대칭 갱신이다.
- 미탐(승인했는데 사고) 발생 → 승인 기준을 **크게** 낮춤
- 오경보(막았는데 무해) 과다 → 기준을 **조금** 완화
- 추가로, 사고가 났던 최저 위험도의 70% 아래로 승인선을 강제 제한

기록은 JSONL 한 줄에 착륙 1건이라 엑셀/pandas로 바로 분석할 수 있다.

---

## 9. 결과 시각화

```bash
python -m linv_patent.run_demo --scenario path --plot out/
```

```python
from linv_patent.visualize import plot_cycle

plot_cycle(result, save_path="landing.png", title="착륙 판정")
```

평면도에 다음이 그려진다.
- FATO 착륙 구역 경계
- 착륙 예정 경로 + 예상 접지점 + 불확실성 타원(2σ)
- 랜딩기어 예상 접촉 영역 (명목 원 + 3σ 원)
- FOD (위험도에 따라 회색/주황/빨강)

한글 폰트는 설치된 것을 자동 탐색한다(Malgun Gothic, NanumGothic, Noto Sans CJK 등).

---

## 10. 결과 저장

```python
result.save_json("cycle.json")     # 사이클 전체 상세를 JSON으로
print(result.to_dict())
```

저장되는 내용: 카메라 검출 수, LiDAR 측정 수, 융합 객체 목록,
착륙 경로(접지점·TTD·σ), 접촉 영역, 충돌 분석(거리·중첩·확률),
위험도 상세, 최종 판정과 청소 우선순위.

---

## 11. 모듈 구성 (특허 도면 대응)

| 파일 | 특허 도면 블록 |
|---|---|
| `camera_input.py` | 카메라 영상 입력부 |
| `fod_detector.py` | FOD 탐지·분류부 (종류·크기·위치) |
| `lidar_module.py` | LiDAR 측정부 (거리·돌출높이) |
| `sensor_fusion.py` | 센서 정보 융합부 |
| `aircraft_state.py` | 기체 운항정보 입력부 (위치·속도·방향) |
| `landing_path.py` | 착륙 예정 경로 예측부 |
| `gear_contact.py` | 랜딩기어 예상 접촉 영역 생성부 |
| `collision_analysis.py` | FOD 충돌 가능성 분석부 |
| `risk_calculator.py` | 위험도 산출부 |
| `decision.py` | 착륙 의사결정부 |
| `feedback_store.py` | 착륙 결과 저장·기준 보정 (기술의 특징 6번) |
| `system.py` | 전체 통합 |
| `schemas.py` | 블록 간 데이터 구조 |
| `config.py` | 위험도 산출 기준 |
| `visualize.py` | 판정 결과 시각화 |
| `run_demo.py` | 데모 시나리오 |

---

## 12. 특허 기술의 특징과 구현 대응

발명내용 설명서의 "기술의 특징" 6개 항목이 어디에 구현되어 있는지.

| # | 기술의 특징 | 구현 위치 |
|---|---|---|
| 1 | 단순한 FOD 존재 여부가 아닌 실제 착륙 경로와의 충돌 가능성 기반 위험도 평가 | `risk_calculator.py` (충돌확률을 곱함), `collision_analysis.py` |
| 2 | 기체별 랜딩기어 배치 정보로 예상 접촉 영역 생성 | `gear_contact.py`, `aircraft_state.GEAR_DATABASE` |
| 3 | FOD와 접촉 영역 간 거리 및 중첩 정도 계산 | `collision_analysis.py` (`distance_m`, `overlap_ratio`) |
| 4 | 종류·크기·높이·위치·충돌확률을 종합한 위험도 산출 | `risk_calculator.assess()` |
| 5 | 위험도에 따라 승인/보류/재검사/청소 요청 자동 결정 | `decision.py` |
| 6 | 착륙 결과 저장으로 위험도 기준 보정 및 정확도 향상 | `feedback_store.py` |

**선행기술 대비 보강한 구성** (상세는 [DIFFERENTIATION.md](DIFFERENTIATION.md))

| 축 | 내용 | 구현 위치 |
|---|---|---|
| 시간축 | 잔여 착륙시간(TTD)과 FOD 제거 소요시간을 비교해 청소요청/보류 분기 | `decision.estimate_removal_time()`, `_decide_by_time()` |
| 기체 제원축 | 돌출 높이를 기체 지상고 대비 비율로 해석 | `risk_calculator._clearance_ratio()` |
| 손상 경로축 | 동체 하부 접촉과 타이어 손상을 2채널로 분리 | `risk_calculator.assess()`, `config.hardness_table` |
| 자기보정축 | 판정 경계선과 위험도 산식 계수를 2층으로 보정 | `feedback_store.calibrate()`, `calibrate_severity()` |
| 예측 시간축 | 접촉영역의 깔때기형 축소 시퀀스 | `gear_contact.generate_sequence()` |
| 정보원축 | 지상 관제만 보유한 지시 접지점을 예측 공분산에 반영 | `landing_path.touchdown_sigma()` |
| 판정 단계축 | TTD 기준 사전 판정 / 확정 판정 2단 구조 | `decision.decide()`, `DecisionStage` |

---

## 13. 자주 겪는 문제

| 증상 | 원인과 해결 |
|---|---|
| 위험도가 항상 0 | 접지점이 FOD에서 멀거나 `touchdown_sigma_xy_m`가 과도하게 큼 |
| 모든 FOD가 "경로 무관"으로 제외됨 | 같은 원인. 기체 상태의 하강률·속도가 맞는지 확인 |
| 판정이 항상 HOLD | 경로 예측 무효(하강률 < 0.05 m/s)이거나 접지점이 FATO 밖 |
| 충돌 확률이 들쭉날쭉 | `mc_samples`를 늘린다 (기본 8192 → 32768) |
| 지면 좌표가 이상함 | 카메라 높이/화각이 실제와 다름. 대응점 캘리브레이션 권장 |
| LiDAR가 FOD를 못 잡음 | `min_height_m`(기본 8 mm)이 FOD 높이보다 큼. 낮춘다 |
| 그래프 한글이 □로 나옴 | 한글 폰트 설치 (`sudo apt install fonts-nanum`) |
