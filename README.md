# PoseOSC

RealSense D435/D455 또는 웹카메라로 YOLO26 Pose 모델을 이용해 인체 17개 관절 키포인트를 실시간 추출하고, OSC 프로토콜로 3D 좌표 또는 뼈 회전(Quaternion)을 송신하는 프로그램입니다. 다인원 트래킹, Mirror 모드, Unity/Unreal 연동을 지원합니다.

## 주요 기능

- **YOLO26 Pose** 기반 실시간 포즈 추정 (COCO 17 키포인트)
- **다인원 트래킹** — BotSORT 기반 ID 추적
- **RealSense 3D 좌표** — Depth 정렬로 실제 미터 단위 XYZ 좌표 산출
- **뼈 회전(Quaternion) 전송** — Unity/Unreal용 로컬 쿼터니언 계산
- **Mirror 모드** — 거울처럼 좌우 반전 동작 (아바타 리타게팅용)
- **웹카메라 지원** — RealSense 없이도 정규화된 2D 좌표(0~1)로 동작
- **칼만 필터** — 관절 좌표 지터 제거 (3D/2D 모두 적용)
- **쿼터니언 스무딩** — SLERP 기반 회전 저역 필터
- **누락 관절 보간** — 짧은 시간 미검출된 관절을 캐시로 보간
- **가림(Occlusion) 처리** — bbox IOU 기반 다인원 가림 감지, 고스트 예측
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
| **도트 프로젝터 OFF** | IR 모드 시 도트 프로젝터 끄기 | OFF |
| **전송 모드** | 3D 좌표 / Unity / Unreal | Unity |
| **Mirror** | 거울 모드 (좌우 반전) | OFF |

설정 후 **시작** 버튼 또는 `Enter` 키로 실행합니다.

## 전송 모드

### 3D 좌표 모드

관절별 3D 위치를 전송합니다 (RealSense: 미터 단위, 웹카메라: 0~1 정규화).

### Unity / Unreal 모드

뼈 계층 구조의 **로컬 쿼터니언 회전**을 전송합니다:

```
Hips (위치: x,y,z)
└─ Hips_Rot      ← 골반 3축 회전 (yaw 포함)
   ├─ Spine      ← 상체 회전
   │  ├─ Head
   │  ├─ L_UpperArm → L_LowerArm
   │  └─ R_UpperArm → R_LowerArm
   ├─ L_UpperLeg → L_LowerLeg
   └─ R_UpperLeg → R_LowerLeg
```

Unity 수신 측에서는 `bone.localRotation = receivedQuat` 로 적용합니다.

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
- **송신 상태 배지**: `SEND` (초록) / `BLOCK` (빨강) / `OCCLUDE` (노랑) / `GHOST` (주황)

## OSC 메시지 형식

### 3D 좌표 모드

```
/pose/{trackID}/{jointName}   float:x  float:y  float:z
```

### 회전 모드 (Unity/Unreal)

```
/pose/{trackID}/Hips          float:x  float:y  float:z           (위치)
/pose/{trackID}/Hips_Rot      float:qx float:qy float:qz float:qw (회전)
/pose/{trackID}/Spine          float:qx float:qy float:qz float:qw
/pose/{trackID}/L_UpperArm     float:qx float:qy float:qz float:qw
...
```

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

def pose_handler(address, *args):
    if len(args) == 3:
        print(f"{address} → x={args[0]:.3f}, y={args[1]:.3f}, z={args[2]:.3f}")
    elif len(args) == 4:
        print(f"{address} → qx={args[0]:.3f}, qy={args[1]:.3f}, qz={args[2]:.3f}, qw={args[3]:.3f}")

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
# Format: timestamp(s) address values...

0.0000	/pose/1/Nose	0.012345	-0.234567	1.500000
0.0000	/pose/1/L_Shoulder	-0.150000	-0.100000	1.480000
...
```

## 빌드 (EXE)

```bash
# GPU 빌드 (onedir, CUDA 포함, ~4.7GB)
build.bat

# CPU-only 빌드 (onefile, ~335MB)
build_cpu.bat

# 빌드 산출물 정리
build_clean.bat
```

빌드 전용 pip venv를 자동 생성합니다 (conda 개발환경과 분리).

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
| 뼈 회전 | O (3D 기반 정확) | 제한적 (Z=0) |

## 안정성

- **USB 끊김 대응**: RealSense 프레임 수신 실패 시 최대 5회 재시도 후 자동 재연결 (최대 10회)
- **가림 처리**: 다인원 겹침 시 bbox IOU 기반 감지, 최대 3초 고스트 예측
- **메모리 관리**: 사라진 트래킹 ID의 칼만 필터/캐시를 5초 후 자동 정리
- **GPU 메모리**: 100프레임마다 CUDA 캐시 정리
- **180° 회전 안정성**: T-pose Side 보정으로 정면 시 identity 회전 (특이점 회피)
