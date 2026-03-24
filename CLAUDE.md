# PoseOSC_Q (multiRetargeting_d455) 프로젝트 명세서

## 개요

Intel RealSense D455 깊이 카메라 + YOLO26 Pose 모델을 이용하여 다인원 전신 관절을 실시간 추적하고, OSC 프로토콜로 3D 좌표 또는 뼈 회전(Quaternion)을 Unity/Unreal 등 외부 엔진에 전송하는 파이프라인.

## 핵심 기능

- **다인원 포즈 추적**: YOLO26 Pose (COCO 17 키포인트) + BoTSORT ID 추적
- **3D 좌표 복원**: RealSense depth + rs2_deproject로 픽셀 → 3D 변환
- **뼈 회전 계산**: 관절 위치 → 로컬 쿼터니언 (Unity/Unreal 좌표계)
- **OSC 실시간 전송**: 관절별 3D 좌표 또는 뼈별 qx,qy,qz,qw
- **Mirror 모드**: X축 반전 + L↔R 스왑으로 거울 동작
- **칼만 필터**: 2D 픽셀 + 3D 좌표 이중 필터링
- **가림(Occlusion) 처리**: bbox IOU 기반 감지, 고스트 예측
- **관절 보간**: 캐시 기반 누락 관절 보간
- **웹카메라 폴백**: RealSense 없이 2D 모드 동작

## 디렉토리 구조

```
PoseOSC_Q/
├── d455_yolo26_osc.py      # 엔트리 포인트 (main)
├── poselib/                # 핵심 모듈 패키지
│   ├── __init__.py
│   ├── camera.py           # RealSense/웹카메라 초기화, 재연결
│   ├── constants.py        # 상수 (칼만, YOLO, 키포인트, 가림 등)
│   ├── interpolation.py    # 관절 보간, 가림 감지, 프레임 판정
│   ├── kalman.py           # 1D/3D 칼만 필터
│   ├── main_loop.py        # 메인 루프 (캡처→추론→시각화→전송)
│   ├── model.py            # YOLO 모델 로딩, GPU 감지
│   ├── osc.py              # OSC 번들 송신 (3D / 회전)
│   ├── recording.py        # CSV 녹화
│   ├── rotation.py         # 3D 위치 → 쿼터니언 변환 (핵심)
│   ├── settings_gui.py     # tkinter 설정 다이얼로그
│   └── state.py            # AppState 데이터클래스
├── botsort.yaml            # BoTSORT 트래커 설정
├── yolo26n-pose.pt         # YOLO26 Nano 모델 (gitignored)
├── yolo26m-pose.pt         # YOLO26 Medium 모델 (gitignored)
├── build.bat               # GPU EXE 빌드 (onedir)
├── build_cpu.bat            # CPU-only EXE 빌드 (onefile)
├── build_clean.bat          # 빌드 산출물 정리
└── .gitignore
```

## 좌표계 변환

```
RealSense:  X-right, Y-down,    Z-forward  (오른손 좌표계)
Unity:      X-right, Y-up,      Z-forward  (왼손 좌표계)
Unreal:     X-forward, Y-right, Z-up       (왼손 좌표계)

RS → Unity:   (x, -y, z)    ← convert_position()
RS → Unreal:  (z, x, -y)
```

## 뼈 회전 시스템 (rotation.py)

### 계층 구조

```
Hips (위치: x,y,z)
└─ Hips_Rot      ← 골반 3축 회전 (frame-based: L/R_Hip + Shoulder)
   ├─ Spine      ← 상체 3축 회전 (frame-based: L/R_Shoulder + Hip→Shoulder)
   │  ├─ Head         ← Shoulder_Center → Nose
   │  ├─ L_UpperArm   ← L_Shoulder → L_Elbow
   │  │  └─ L_LowerArm ← L_Elbow → L_Wrist
   │  └─ R_UpperArm   ← R_Shoulder → R_Elbow
   │     └─ R_LowerArm ← R_Elbow → R_Wrist
   ├─ L_UpperLeg  ← L_Hip → L_Knee
   │  └─ L_LowerLeg ← L_Knee → L_Ankle
   └─ R_UpperLeg  ← R_Hip → R_Knee
      └─ R_LowerLeg ← R_Knee → R_Ankle
```

### 로컬 회전 계산 방식

- **Frame-based** (Hips_Rot, Spine): up + side 두 벡터로 3x3 회전행렬 → 쿼터니언. Yaw 포함.
- **Direction-based** (나머지): 뼈 방향을 부모 로컬 공간으로 변환 후 T-pose 대비 회전 계산.

```python
# frame-based
q_local = inv(q_parent) * q_world

# direction-based
bone_dir_local = rotate(bone_dir, inv(q_parent))
q_local = quat_from_two_vectors(tpose_local_ref, bone_dir_local)
```

### T-pose 기준

- `_TPOSE_SIDE = (-1, 0, 0)` → 카메라 정면 시 Hips_Rot = identity (안정, 180° 특이점 회피)
- `TPOSE_LOCAL_REFS`: 부모 로컬 공간 기준 T-pose 방향 (로컬 회전 계산용)
- `TPOSE_REFS`: 카메라 공간 기준 T-pose 방향 (월드 계산 중간값용)

## OSC 메시지 형식

### 3D 좌표 모드 (raw)
```
/pose/{track_id}/{joint_name}  float:x  float:y  float:z
```

### 회전 모드 (Unity/Unreal)
```
/pose/{track_id}/Hips       float:x  float:y  float:z      (위치)
/pose/{track_id}/Hips_Rot   float:qx float:qy float:qz float:qw  (회전)
/pose/{track_id}/Spine       float:qx float:qy float:qz float:qw
/pose/{track_id}/L_UpperArm  float:qx float:qy float:qz float:qw
...
```

## 키보드 단축키 (실행 중)

| 키 | 기능 |
|---|---|
| q | 종료 |
| k | 칼만 필터 ON/OFF |
| [ ] | 칼만 Q값 조절 |
| i | IR/Color 전환 (RealSense) |
| + - | IR 노출 조절 |
| a | IR 자동노출 토글 |
| n | YOLO Nano 모델 |
| m | YOLO Medium 모델 |
| g | GPU/CPU 전환 |
| r | CSV 녹화 시작/정지 |

## 의존성

```
ultralytics, python-osc, pyrealsense2, opencv-python, numpy, torch, torchvision
```

## 빌드

- `build.bat` — GPU (CUDA) onedir 빌드 → `dist/D455_YOLO26_PoseOSC/`
- `build_cpu.bat` — CPU-only onefile 빌드 → `dist/D455_YOLO26_PoseOSC_CPU.exe`
- 빌드 전용 pip venv 사용 (conda 개발환경과 분리)

## 주의사항

- `.pt` 모델 파일은 gitignored — 별도 다운로드 필요
- `build_venv/`, `build_venv_cpu/`는 빌드 전용이므로 git에 포함하지 않음
- Mirror 모드는 RealSense 좌표계(X축)에서 처리 후 엔진 좌표 변환
- 쿼터니언 스무딩(SLERP)은 OSC 전송 직전에 적용
