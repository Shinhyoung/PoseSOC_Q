"""
d455_yolo26_osc.py
RealSense D455 + YOLO26 Pose → 전신 관절 OSC 송신 (다인원 지원, ID 추적)

YOLO26 Pose는 COCO 17 키포인트를 검출합니다:
  Nose, L_Eye, R_Eye, L_Ear, R_Ear,
  L_Shoulder, R_Shoulder, L_Elbow, R_Elbow, L_Wrist, R_Wrist,
  L_Hip, R_Hip, L_Knee, R_Knee, L_Ankle, R_Ankle

OSC 메시지 형식:
  주소: /pose/<track_id>/<joint_name>
  인수: float x, float y, float z  (단위: m, 카메라 기준 좌표)

필요 패키지:
  pip install ultralytics python-osc pyrealsense2 opencv-python numpy
"""
import sys

from poselib.camera import detect_cameras, init_camera
from poselib.settings_gui import show_settings_dialog
from poselib.state import create_from_settings
from poselib.model import detect_gpu, load_model
from poselib.osc import create_osc_client
from poselib.main_loop import run


def main():
    # ── 카메라 감지 ──
    print("[CAM] 연결된 카메라 탐색 중...")
    cameras = detect_cameras()
    for c in cameras:
        print(f"  - [{c['type'].upper()}] {c['name']}")
    if not cameras:
        print("[오류] 연결된 카메라를 찾을 수 없습니다")

    # ── 설정 다이얼로그 ──
    settings = show_settings_dialog(cameras)
    if not settings["ok"]:
        print("[취소] 프로그램 종료")
        sys.exit(0)

    # ── 상태 초기화 ──
    state = create_from_settings(settings)
    engine_label = {"raw": "3D좌표", "unity": "Unity(Quat)",
                    "unreal": "Unreal(Quat)"}
    rot_label = (f"  회전={state.rotation_space.upper()}"
                 if state.engine_type != "raw" else "")
    mirror_label = "  Mirror=ON" if state.mirror else ""
    print(f"[설정] 카메라={state.selected_camera['name']}  "
          f"OSC={state.osc_ip}:{state.osc_port}  "
          f"모드={engine_label.get(state.engine_type, state.engine_type)}"
          f"{rot_label}{mirror_label}"
          + (f"  입력={'IR' if state.use_ir else 'Color'}"
             + ("  도트OFF" if state.dot_projector_off else "")
             if state.use_realsense else ""))

    # ── GPU 감지 & 모델 로딩 ──
    state.gpu_available, _, state.current_device = detect_gpu()
    load_model(state, state.current_model_key, state.current_device)

    # ── OSC 클라이언트 ──
    state.osc_client = create_osc_client(state.osc_ip, state.osc_port)

    # ── 카메라 초기화 ──
    init_camera(state)

    # ── 메인 루프 ──
    run(state)


if __name__ == "__main__":
    main()
