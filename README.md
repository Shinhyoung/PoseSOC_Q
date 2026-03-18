# PoseOSC

RealSense D435/D455 또는 웹카메라로 YOLO26 Pose 모델을 이용해 인체 17개 관절 키포인트를 실시간 추출하고, OSC 프로토콜로 송신하는 프로그램입니다. 다인원 트래킹을 지원합니다.

## 주요 기능

- **YOLO26 Pose** 기반 실시간 포즈 추정 (COCO 17 키포인트)
- **다인원 트래킹** — BotSORT 기반 ID 추적
- **RealSense 3D 좌표** — Depth 정렬로 실제 미터 단위 XYZ 좌표 산출
- **웹카메라 지원** — RealSense 없이도 정규화된 2D 좌표(0~1)로 동작
- **칼만 필터** — 관절 좌표 지터 제거 (3D/2D 모두 적용)
- **누락 관절 보간** — 짧은 시간 미검출된 관절을 캐시로 보간
- **OSC Bundle 송신** — 한 사람의 관절을 Bundle로 묶어 효율적 전송
- **GPU/CPU 전환** — 실행 중 즉시 전환 가능
- **모델 전환** — Nano(빠름) / Medium(정확) 실행 중 전환
- **IR 모드** — RealSense IR 영상으로 포즈 추정 (도트 프로젝터 제어 포함)
- **OSC 데이터 녹화** — txt 파일로 관절 데이터 저장

## 설치

```bash
conda create -n d455_env python=3.10
conda activate d455_env
pip install ultralytics python-osc pyrealsense2 opencv-python numpy

# GPU 사용 시 (선택)
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

> `pyrealsense2`는 웹카메라만 사용할 경우 설치하지 않아도 됩니다.

## 실행

```bash
conda activate d455_env
python d455_yolo26_osc.py
```

### 시작 설정 창

프로그램 실행 시 GUI 설정 창이 표시됩니다:

| 항목 | 설명 | 기본값 |
|------|------|--------|
| **카메라** | 연결된 RealSense / 웹카메라 선택 | 첫 번째 감지 카메라 |
| **OSC IP** | OSC 수신 대상 IP | `127.0.0.1` |
| **OSC Port** | OSC 수신 대상 포트 (1~65535) | `9000` |
| **입력 영상** | Color(기본) 또는 IR (RealSense만) | Color |
| **IR 도트 프로젝터 OFF** | IR 모드 시 도트 프로젝터 끄기 (RealSense만, D435 제외) | OFF |

설정 후 **시작** 버튼 또는 `Enter` 키로 실행합니다.

## 실행 중 키보드 단축키

| 키 | 기능 | 비고 |
|----|------|------|
| `q` | 프로그램 종료 | |
| `k` | 칼만 필터 ON/OFF 전환 | 기본 ON |
| `]` | 칼만 Q값 증가 (×2) | 반응↑ 스무딩↓ (최대 0.5) |
| `[` | 칼만 Q값 감소 (÷2) | 반응↓ 스무딩↑ (최소 0.001) |
| `n` | YOLO26 Nano 모델로 전환 | 빠름, 정확도 보통 |
| `m` | YOLO26 Medium 모델로 전환 | 느림, 정확도 높음 |
| `g` | GPU ↔ CPU 전환 | GPU 있을 때만 |
| `i` | Color ↔ IR 입력 전환 | RealSense만 |
| `+` / `=` | IR 노출 증가 | RealSense IR 모드만 |
| `-` | IR 노출 감소 | RealSense IR 모드만 |
| `a` | IR 자동/수동 노출 전환 | RealSense IR 모드만 |
| `r` | 녹화 시작/중지 | `recordings/` 폴더에 저장 |

## 화면 표시 정보

- **좌하단**: FPS, 추론 시간(ms)
- **하단**: 모델명, 디바이스, 입력소스, OSC 대상, 검출 인원수
- **우상단**: 칼만 필터 상태, 디바이스, Q값, 입력소스, 녹화 상태, IR 노출
- **관절 위치**: 각 사람의 ID별 색상으로 스켈레톤과 좌표 표시
- **송신 상태 배지**: 각 사람 옆에 `SEND` (초록) 또는 `BLOCK` (빨강) 표시

## OSC 메시지 형식

### 주소 패턴

```
/pose/{trackID}/{jointName}
```

### 인수

```
float x, float y, float z
```

- **RealSense**: 카메라 원점 기준 미터(m) 단위 3D 좌표
- **웹카메라**: 정규화된 2D 좌표 (x: 0~1, y: 0~1, z: 0)

### 전송 조건

- 17개 관절 중 **70% 이상** (12개) 유효해야 전송
- 필수 관절(양쪽 어깨, 팔꿈치, 손목, 엉덩이, 무릎)이 **모두** 있어야 전송
- 조건 미충족 시 해당 사람의 데이터는 송신되지 않음 (`BLOCK` 표시)

### 관절 이름 (COCO 17 Keypoints)

| 인덱스 | 이름 | 인덱스 | 이름 |
|--------|------|--------|------|
| 0 | `Nose` | 9 | `L_Wrist` |
| 1 | `L_Eye` | 10 | `R_Wrist` |
| 2 | `R_Eye` | 11 | `L_Hip` |
| 3 | `L_Ear` | 12 | `R_Hip` |
| 4 | `R_Ear` | 13 | `L_Knee` |
| 5 | `L_Shoulder` | 14 | `R_Knee` |
| 6 | `R_Shoulder` | 15 | `L_Ankle` |
| 7 | `L_Elbow` | 16 | `R_Ankle` |
| 8 | `R_Elbow` | | |

### OSC 수신 예시 (Python)

```python
from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer

def pose_handler(address, x, y, z):
    print(f"{address} → x={x:.3f}, y={y:.3f}, z={z:.3f}")

dispatcher = Dispatcher()
dispatcher.map("/pose/*", pose_handler)

server = BlockingOSCUDPServer(("0.0.0.0", 9000), dispatcher)
server.serve_forever()
```

## 녹화

`r` 키로 녹화를 시작/중지합니다. `recordings/` 폴더에 타임스탬프 파일명으로 저장됩니다.

**파일 형식** (`osc_stream_YYYYMMDD_HHMMSS.txt`):

```
# OSC Data Recording — 20260317_143000
# Format: timestamp(s) address x y z
# Coordinate: RealSense camera origin (m)

0.0000	/pose/1/Nose	0.012345	-0.234567	1.500000
0.0000	/pose/1/L_Shoulder	-0.150000	-0.100000	1.480000
...
```

## 칼만 필터 파라미터

| 파라미터 | 기본값 | 설명 |
|----------|--------|------|
| Q (프로세스 노이즈) | 0.01 | 클수록 빠른 움직임 추적, 작을수록 스무딩 강화 |
| R (측정 노이즈) | 0.02 | 측정 불확실성 (고정) |
| Q 범위 | 0.001 ~ 0.5 | `[` `]` 키로 ×2 / ÷2 조절 |

## 카메라별 차이점

| 기능 | RealSense D435/D455 | 웹카메라 |
|------|---------------------|----------|
| 좌표 | 3D (미터) | 2D 정규화 (0~1) |
| Depth 맵 | O (JET 컬러맵 표시) | X |
| IR 모드 | O | X |
| 도트 프로젝터 제어 | O (D435는 항상 ON) | X |

## 빌드 (exe)

```bash
python build_yolo26_release.py
```

## 안정성

- **USB 끊김 대응**: RealSense 프레임 수신 실패 시 최대 5회 재시도 후 자동 재연결 (최대 10회)
- **메모리 관리**: 사라진 트래킹 ID의 칼만 필터/캐시를 5초 후 자동 정리
- **GPU 메모리**: 100프레임마다 CUDA 캐시 정리
