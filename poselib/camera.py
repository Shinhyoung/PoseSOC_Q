"""
camera.py — 카메라 감지, 초기화, IR 노출 제어
"""
import cv2

try:
    import pyrealsense2 as rs
    RS_AVAILABLE = True
except ImportError:
    RS_AVAILABLE = False

from .constants import IR_EXPOSURE_MIN, IR_EXPOSURE_MAX


def detect_cameras() -> list:
    """연결된 카메라를 감지하여 목록 반환"""
    cameras = []

    if RS_AVAILABLE:
        try:
            ctx = rs.context()
            for dev in ctx.query_devices():
                cam_name = dev.get_info(rs.camera_info.name)
                serial = dev.get_info(rs.camera_info.serial_number)
                cameras.append({
                    "type": "realsense",
                    "name": cam_name,
                    "serial": serial,
                })
        except Exception:
            pass

    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            cameras.append({
                "type": "webcam",
                "name": f"Webcam {idx}",
                "index": idx,
            })
            cap.release()

    return cameras


def init_camera(state):
    """카메라 하드웨어 초기화 (RealSense 또는 웹카메라)"""
    if state.use_realsense:
        _init_realsense(state)
    else:
        _init_webcam(state)


def _init_realsense(state):
    """RealSense 카메라 초기화"""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)

    state.align = rs.align(rs.stream.color)
    state.profile = pipeline.start(config)
    state.pipeline = pipeline

    rs_device = state.profile.get_device()
    cam_name = rs_device.get_info(rs.camera_info.name)
    state.is_d435 = "D435" in cam_name
    print(f"[CAM] RealSense: {cam_name}")

    # IR 도트 프로젝터 제어
    if state.is_d435:
        for sensor in rs_device.sensors:
            if sensor.supports(rs.option.emitter_enabled):
                sensor.set_option(rs.option.emitter_enabled, 1)
                print("[IR] D435 감지 → 도트 프로젝터 ON (depth 필수)")
    elif state.dot_projector_off:
        for sensor in rs_device.sensors:
            if sensor.supports(rs.option.emitter_enabled):
                sensor.set_option(rs.option.emitter_enabled, 0)
                print("[IR] 도트 프로젝터 OFF")

    # IR 센서 참조
    for sensor in rs_device.sensors:
        if sensor.get_info(rs.camera_info.name) == "Stereo Module":
            state.ir_sensor = sensor

    # Color intrinsics
    color_stream = state.profile.get_stream(rs.stream.color)
    intr = color_stream.as_video_stream_profile().get_intrinsics()
    state.color_intrinsics = intr


def _init_webcam(state):
    """웹카메라 초기화"""
    idx = state.selected_camera.get("index", 0)
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        print(f"[오류] 웹카메라 {idx} 열기 실패")
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print(f"[CAM] Webcam: index={idx}")
    state.webcam_cap = cap


def reconnect_realsense(state) -> bool:
    """RealSense 카메라 재연결 시도"""
    state.rs_reconnect_count += 1
    print(f"[RealSense] 카메라 재연결 시도 ({state.rs_reconnect_count}/{state.rs_reconnect_count})...")
    try:
        if state.pipeline:
            try:
                state.pipeline.stop()
            except Exception:
                pass
        _init_realsense(state)
        state.rs_retry_count = 0
        print("[RealSense] 재연결 성공!")
        return True
    except Exception as e:
        print(f"[RealSense] 재연결 실패: {e}")
        return False


def set_ir_exposure(state, value: float):
    """IR 센서 노출 설정"""
    if state.ir_sensor is None:
        return
    value = max(IR_EXPOSURE_MIN, min(IR_EXPOSURE_MAX, value))
    try:
        state.ir_sensor.set_option(rs.option.enable_auto_exposure, 0)
        state.ir_sensor.set_option(rs.option.exposure, value)
        state.ir_auto_exposure = False
        state.ir_exposure_val = int(value)
    except Exception as e:
        print(f"[IR] 노출 설정 오류: {e}")


def toggle_ir_auto_exposure(state):
    """IR 자동/수동 노출 토글"""
    if state.ir_sensor is None:
        return
    try:
        if state.ir_auto_exposure:
            state.ir_sensor.set_option(rs.option.enable_auto_exposure, 0)
            state.ir_sensor.set_option(rs.option.exposure, state.ir_exposure_val)
            state.ir_auto_exposure = False
        else:
            state.ir_sensor.set_option(rs.option.enable_auto_exposure, 1)
            state.ir_auto_exposure = True
    except Exception as e:
        print(f"[IR] 자동노출 전환 오류: {e}")


def cleanup(state):
    """카메라 리소스 정리"""
    if state.pipeline is not None:
        try:
            state.pipeline.stop()
        except RuntimeError:
            pass
    if state.webcam_cap is not None:
        state.webcam_cap.release()
