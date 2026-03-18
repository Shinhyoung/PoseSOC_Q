"""
main_loop.py — 메인 루프: 프레임 캡처, 추론, 시각화, 키보드 제어
"""
import time
import numpy as np
import cv2
import torch

try:
    import pyrealsense2 as rs
except ImportError:
    rs = None

from .constants import (
    CONF_THRESHOLD, KEYPOINT_NAMES, DISPLAY_JOINTS, SKELETON,
    PERSON_COLORS, REQUIRED_JOINTS, MIN_JOINT_RATIO,
    DEPTH_MIN, DEPTH_MAX, MAX_RS_RETRIES, MAX_RS_RECONNECTS,
    KALMAN_Q_MAX, KALMAN_Q_MIN, KALMAN_Q_STEP,
    IR_EXPOSURE_STEP,
)
from .kalman import _KF1D, JointKalmanFilter, update_all_kalman_q, cleanup_stale_filters
from .interpolation import is_person_in_frame, fill_missing_joints, cleanup_joint_cache
from .osc import send_osc_bundle
from .recording import start_recording, stop_recording, record_osc_data
from .camera import reconnect_realsense, set_ir_exposure, toggle_ir_auto_exposure
from .model import load_model


def run(state):
    """메인 루프 실행"""
    use_ir = state.use_ir

    # 시작 메시지
    if state.use_realsense:
        print("[시작] 'q' 종료 | 'k' 칼만 | '[' ']' Q값 | 'i' IR전환 | "
              "'+' '-' IR노출 | 'a' 자동노출 | 'n' Nano | 'm' Medium | "
              "'g' GPU/CPU | 'r' 녹화")
    else:
        print("[시작] 'q' 종료 | 'k' 칼만 | '[' ']' Q값 | 'n' Nano | "
              "'m' Medium | 'g' GPU/CPU | 'r' 녹화  (웹카메라: IR/Depth 비활성)")

    # FPS 측정
    fps_start = time.time()
    fps_count = 0
    current_fps = 0.0
    infer_time_ms = 0.0

    try:
        while True:
            # ── 프레임 캡처 ──
            depth_frame = None
            ir_frame = None

            if state.use_realsense and state.pipeline:
                try:
                    frames = state.pipeline.wait_for_frames(5000)
                    state.rs_retry_count = 0
                except RuntimeError as e:
                    state.rs_retry_count += 1
                    print(f"[RealSense] 프레임 수신 실패 "
                          f"({state.rs_retry_count}/{MAX_RS_RETRIES}): {e}")
                    if state.rs_retry_count >= MAX_RS_RETRIES:
                        if state.rs_reconnect_count >= MAX_RS_RECONNECTS:
                            print(f"[RealSense] 재연결 {MAX_RS_RECONNECTS}회 초과 "
                                  "— 프로그램 종료")
                            break
                        if not reconnect_realsense(state):
                            continue
                    continue

                aligned = state.align.process(frames)
                color_frame = aligned.get_color_frame()
                depth_frame = aligned.get_depth_frame()
                ir_frame = frames.get_infrared_frame(1)

                if not color_frame or not depth_frame:
                    continue

                # intrinsics 업데이트
                cs = state.profile.get_stream(rs.stream.color)
                state.color_intrinsics = (
                    cs.as_video_stream_profile().get_intrinsics()
                )

                color_image = np.asanyarray(color_frame.get_data())
                depth_image = np.asanyarray(depth_frame.get_data())

                # depth 갱신 진단 (100프레임마다)
                if state.frame_count % 100 == 0:
                    d_valid = depth_image[depth_image > 0]
                    if len(d_valid) > 0:
                        print(f"[Depth] frame#{state.frame_count} "
                              f"valid={len(d_valid)} "
                              f"min={d_valid.min()} max={d_valid.max()} "
                              f"median={int(np.median(d_valid))}")
                    else:
                        print(f"[Depth] frame#{state.frame_count} "
                              f"유효 depth 없음 (전체 0)")

                if use_ir and ir_frame:
                    ir_image = np.asanyarray(ir_frame.get_data())
                    input_image = cv2.cvtColor(ir_image, cv2.COLOR_GRAY2BGR)
                else:
                    input_image = color_image.copy()

            elif state.webcam_cap is not None:
                ret, frame = state.webcam_cap.read()
                if not ret:
                    continue
                input_image = frame
                color_image = frame
                depth_image = None
            else:
                break

            h, w = input_image.shape[:2]
            display_image = input_image.copy()

            # ── YOLO 추론 ──
            t0 = time.time()
            results = state.model.track(
                input_image, persist=True, tracker="botsort.yaml",
                conf=CONF_THRESHOLD, verbose=False,
            )
            infer_time_ms = (time.time() - t0) * 1000

            # ── Depth 컬러맵 ──
            depth_colormap = None
            if depth_image is not None:
                valid_mask = depth_image > 0
                clipped = np.clip(depth_image, DEPTH_MIN, DEPTH_MAX).astype(np.float32)
                normalized = ((clipped - DEPTH_MIN) / (DEPTH_MAX - DEPTH_MIN) * 255
                              ).astype(np.uint8)
                normalized[~valid_mask] = 0
                depth_colormap = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
                depth_colormap[~valid_mask] = 0

            # ── 사람 처리 ──
            detected_count = 0
            result = results[0]

            if result.keypoints is not None and len(result.keypoints) > 0:
                keypoints_data = result.keypoints.data
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.int().cpu().tolist()
                else:
                    track_ids = list(range(len(keypoints_data)))

                for person_idx, (kps, track_id) in enumerate(
                        zip(keypoints_data, track_ids)):
                    detected_count += 1
                    color = PERSON_COLORS[track_id % len(PERSON_COLORS)]
                    kps_np = kps.cpu().numpy()

                    # 바운딩 박스 저장
                    if (result.boxes.xyxy is not None
                            and person_idx < len(result.boxes.xyxy)):
                        bbox = result.boxes.xyxy[person_idx].cpu().numpy()
                        state.last_bboxes[track_id] = tuple(bbox)

                    # 칼만 필터 딕셔너리 초기화
                    if track_id not in state.kalman_filters:
                        state.kalman_filters[track_id] = {}
                    if track_id not in state.kalman_filters_2d:
                        state.kalman_filters_2d[track_id] = {}

                    # ── 2D 픽셀 좌표 칼만 필터 ──
                    filtered_px = []
                    kf2d = state.kalman_filters_2d[track_id]
                    for idx in range(17):
                        raw_x, raw_y, conf = kps_np[idx]
                        if state.kalman_enabled and conf > 0.3:
                            if idx not in kf2d:
                                kf2d[idx] = (_KF1D(state.kalman_q, 0.02),
                                             _KF1D(state.kalman_q, 0.02))
                            fx, fy = kf2d[idx]
                            raw_x = fx.update(raw_x)
                            raw_y = fy.update(raw_y)
                        filtered_px.append((int(raw_x), int(raw_y), conf))

                    # ── 스켈레톤 연결선 ──
                    for (i, j) in SKELETON:
                        if filtered_px[i][2] > 0.3 and filtered_px[j][2] > 0.3:
                            pt1 = (filtered_px[i][0], filtered_px[i][1])
                            pt2 = (filtered_px[j][0], filtered_px[j][1])
                            cv2.line(display_image, pt1, pt2, color, 2)

                    # ── 랜드마크 점 ──
                    for idx, (px, py, conf) in enumerate(filtered_px):
                        if conf > 0.3:
                            cv2.circle(display_image, (px, py), 4, color, -1)

                    # ── 3D 좌표 계산 + OSC 송신 ──
                    joint_data = {}
                    y_offset = 25 + person_idx * 170

                    for idx, name in enumerate(KEYPOINT_NAMES):
                        px, py, conf = filtered_px[idx]
                        if conf < 0.3:
                            continue

                        px_c = max(0, min(px, w - 1))
                        py_c = max(0, min(py, h - 1))

                        if state.use_realsense and depth_frame is not None:
                            depth_val = depth_frame.get_distance(px_c, py_c)
                            point_3d = rs.rs2_deproject_pixel_to_point(
                                state.color_intrinsics, [px_c, py_c], depth_val)
                            x3, y3, z3 = point_3d
                            valid = depth_val > 0.0
                        else:
                            x3 = px / w
                            y3 = py / h
                            z3 = 0.0
                            valid = True

                        if not valid:
                            continue

                        # 3D 칼만 필터
                        kf3d = state.kalman_filters[track_id]
                        if state.kalman_enabled:
                            if name not in kf3d:
                                kf3d[name] = JointKalmanFilter(
                                    state.kalman_q, 0.02)
                            x3, y3, z3 = kf3d[name].update(x3, y3, z3)
                        joint_data[name] = (x3, y3, z3)

                        # 화면 좌표 텍스트
                        if name in DISPLAY_JOINTS:
                            text = (f"ID:{track_id} {name}:"
                                    f"({x3:+.2f},{z3:.2f}m)")
                            cv2.putText(display_image, text, (10, y_offset),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                        color, 1)
                            y_offset += 15

                    # ── OSC 송신 ──
                    in_frame = is_person_in_frame(state, track_id, w, h)
                    filled = fill_missing_joints(
                        state, track_id, joint_data, in_frame)
                    num_filled = len(filled)
                    ratio = num_filled / len(KEYPOINT_NAMES)
                    has_required = REQUIRED_JOINTS.issubset(filled.keys())
                    send_ok = ratio >= MIN_JOINT_RATIO and has_required

                    if send_ok:
                        try:
                            send_osc_bundle(state, track_id, filled)
                            record_osc_data(state, track_id, filled)
                        except Exception as e:
                            print(f"[OSC] ID:{track_id} 송신 오류: {e}")

                    # ── 송신 상태 표시 ──
                    nose_px = filtered_px[0]
                    if nose_px[2] > 0.3:
                        badge_x = nose_px[0] + 8
                        badge_y = nose_px[1] + 20
                    else:
                        badge_x = 10
                        badge_y = y_offset + 5

                    missing = REQUIRED_JOINTS - filled.keys()
                    cached_count = num_filled - len(joint_data)

                    if send_ok:
                        status_text = f"SEND {num_filled}/17"
                        status_color = (0, 255, 0)
                        if cached_count > 0:
                            pred_label = ("pred" if (state.kalman_enabled
                                                     and in_frame) else "cache")
                            status_text += f" ({pred_label}:{cached_count})"
                            status_color = (0, 255, 200)
                    else:
                        status_text = f"BLOCK {num_filled}/17"
                        status_color = (0, 0, 255)
                        if missing:
                            miss_str = ",".join(sorted(missing)[:3])
                            if len(missing) > 3:
                                miss_str += f"+{len(missing)-3}"
                            status_text += f" miss:{miss_str}"

                    cv2.putText(display_image, status_text,
                                (badge_x, badge_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                                status_color, 1)

            else:
                cv2.putText(display_image, "No Pose Detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # ── 필터 정리 ──
            current_track_ids = set()
            if result.boxes.id is not None:
                current_track_ids = set(
                    result.boxes.id.int().cpu().tolist())
            cleanup_stale_filters(state, current_track_ids)
            cleanup_joint_cache(state, current_track_ids)

            # ── FPS ──
            state.frame_count += 1
            fps_count += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                current_fps = fps_count / elapsed
                fps_count = 0
                fps_start = time.time()

            # ── GPU 메모리 정리 ──
            if state.frame_count % 100 == 0 and state.current_device == "cuda":
                torch.cuda.empty_cache()

            # ── HUD 표시 ──
            _render_hud(state, display_image, w, h, detected_count,
                        infer_time_ms, current_fps, use_ir)

            # ── 화면 출력 ──
            if depth_colormap is not None:
                display = np.hstack((display_image, depth_colormap))
            else:
                display = display_image
            win_title = ("YOLO26 Pose OSC | 'q' quit  'k' kalman"
                         + ("  'i' IR" if state.use_realsense
                            else "  (Webcam)"))
            cv2.imshow(win_title, display)

            # ── 키보드 입력 ──
            key = cv2.waitKey(1) & 0xFF
            if not _handle_key(state, key, use_ir):
                break
            use_ir = state.use_ir  # 키보드로 변경될 수 있음

    finally:
        _cleanup(state)


def _render_hud(state, img, w, h, detected, infer_ms, fps, use_ir):
    """화면 HUD 오버레이"""
    from .constants import YOLO_MODELS
    model_label = YOLO_MODELS[state.current_model_key]
    device_label = state.current_device.upper()
    input_label = "IR" if use_ir else "Color"

    if state.use_realsense:
        bar = (f"{model_label} ({device_label}) | {input_label} | "
               f"OSC -> {state.osc_ip}:{state.osc_port}  "
               f"Persons:{detected}  [N]ano [M]edium [G]PU [I]R")
    else:
        bar = (f"{model_label} ({device_label}) | Webcam | "
               f"OSC -> {state.osc_ip}:{state.osc_port}  "
               f"Persons:{detected}  [N]ano [M]edium [G]PU")
    cv2.putText(img, bar, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 200, 0), 1)

    # 칼만 상태
    kl = "Kalman: ON  [K]" if state.kalman_enabled else "Kalman: OFF [K]"
    kc = (0, 255, 100) if state.kalman_enabled else (0, 80, 255)
    cv2.putText(img, kl, (w - 175, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, kc, 2)

    # 디바이스
    dc = (0, 255, 100) if state.current_device == "cuda" else (0, 80, 255)
    cv2.putText(img, f"Device: {device_label} [G]", (w - 175, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, dc, 1)

    # Q 값
    if state.kalman_enabled:
        cv2.putText(img, f"Q: {state.kalman_q:.4f} [/]", (w - 175, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    # 입력 소스
    if state.use_realsense:
        ic = (0, 200, 255) if use_ir else (200, 200, 200)
        cv2.putText(img, f"Input: {input_label} [I]", (w - 175, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, ic, 1)
    else:
        cv2.putText(img, "Input: Webcam (2D)", (w - 195, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    # FPS
    fc = ((0, 255, 0) if fps >= 25
          else (0, 200, 255) if fps >= 15
          else (0, 0, 255))
    cv2.putText(img, f"FPS: {fps:.1f}  Infer: {infer_ms:.1f}ms",
                (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fc, 1)

    # 녹화 상태
    if state.recording:
        rec_elapsed = time.time() - state.record_start_time
        rt = f"REC {rec_elapsed:.1f}s  F:{state.record_frame_count} [R]"
        cv2.putText(img, rt, (w - 220, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
    else:
        cv2.putText(img, "REC: OFF [R]", (w - 175, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

    # IR 노출
    if state.use_realsense and use_ir and state.ir_sensor is not None:
        if state.ir_auto_exposure:
            et, ec = "Exp: Auto [A]  [+/-]", (0, 255, 100)
        else:
            et = f"Exp: {state.ir_exposure_val} [A]  [+/-]"
            ec = (0, 200, 255)
        cv2.putText(img, et, (w - 220, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, ec, 1)


def _handle_key(state, key, use_ir) -> bool:
    """키보드 입력 처리. False 반환 시 루프 종료."""
    if key == ord("q"):
        return False
    elif key == ord("k"):
        state.kalman_enabled = not state.kalman_enabled
        if not state.kalman_enabled:
            state.kalman_filters.clear()
            state.kalman_filters_2d.clear()
        print(f"[Kalman] {'ON' if state.kalman_enabled else 'OFF'}")
    elif key == ord("n") and state.current_model_key != "n":
        load_model(state, "n", state.current_device)
        state.kalman_filters.clear()
        state.kalman_filters_2d.clear()
        print(f"[YOLO26] Nano 모델로 전환 ({state.current_device.upper()})")
    elif key == ord("m") and state.current_model_key != "m":
        load_model(state, "m", state.current_device)
        state.kalman_filters.clear()
        state.kalman_filters_2d.clear()
        print(f"[YOLO26] Medium 모델로 전환 ({state.current_device.upper()})")
    elif key == ord("g") and state.gpu_available:
        new_dev = "cpu" if state.current_device == "cuda" else "cuda"
        load_model(state, state.current_model_key, new_dev)
        state.kalman_filters.clear()
        state.kalman_filters_2d.clear()
        print(f"[Device] {state.current_device.upper()} 로 전환")
    elif key == ord("]") and state.kalman_enabled:
        new_q = min(state.kalman_q * KALMAN_Q_STEP, KALMAN_Q_MAX)
        update_all_kalman_q(state, new_q)
        print(f"[Kalman] Q 증가: {state.kalman_q:.4f} (반응↑ 스무딩↓)")
    elif key == ord("[") and state.kalman_enabled:
        new_q = max(state.kalman_q / KALMAN_Q_STEP, KALMAN_Q_MIN)
        update_all_kalman_q(state, new_q)
        print(f"[Kalman] Q 감소: {state.kalman_q:.4f} (반응↓ 스무딩↑)")
    elif key == ord("i") and state.use_realsense:
        state.use_ir = not state.use_ir
        state.kalman_filters.clear()
        state.kalman_filters_2d.clear()
        state.kalman_last_seen.clear()
        label = "IR" if state.use_ir else "Color"
        print(f"[Input] {label} 모드로 전환")
    elif (key in (ord("="), ord("+")) and state.use_realsense
          and use_ir and state.ir_sensor is not None):
        set_ir_exposure(state, state.ir_exposure_val + IR_EXPOSURE_STEP)
        print(f"[IR] 노출 증가: {state.ir_exposure_val}")
    elif (key == ord("-") and state.use_realsense
          and use_ir and state.ir_sensor is not None):
        set_ir_exposure(state, state.ir_exposure_val - IR_EXPOSURE_STEP)
        print(f"[IR] 노출 감소: {state.ir_exposure_val}")
    elif (key == ord("a") and state.use_realsense
          and use_ir and state.ir_sensor is not None):
        toggle_ir_auto_exposure(state)
        label = ("Auto" if state.ir_auto_exposure
                 else f"Manual ({state.ir_exposure_val})")
        print(f"[IR] 노출: {label}")
    elif key == ord("r"):
        if state.recording:
            stop_recording(state)
        else:
            start_recording(state)
    return True


def _cleanup(state):
    """종료 시 리소스 정리"""
    if state.recording:
        stop_recording(state)
    from .camera import cleanup as cam_cleanup
    cam_cleanup(state)
    cv2.destroyAllWindows()
    print("[완료] 프로그램 종료")
