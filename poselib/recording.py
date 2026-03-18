"""
recording.py — OSC 데이터 녹화
"""
import os
import time
import datetime


def start_recording(state):
    """녹화 시작"""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("recordings", exist_ok=True)
    path = os.path.join("recordings", f"pose_{ts}.csv")
    state.record_file = open(path, "w", encoding="utf-8")
    state.record_file.write("timestamp,track_id,joint,x,y,z\n")
    state.recording = True
    state.record_start_time = time.time()
    state.record_frame_count = 0
    print(f"[녹화] 시작: {path}")


def stop_recording(state):
    """녹화 종료"""
    if state.record_file:
        state.record_file.close()
        state.record_file = None
    elapsed = time.time() - state.record_start_time
    print(f"[녹화] 종료: {state.record_frame_count}프레임, {elapsed:.1f}초")
    state.recording = False


def record_osc_data(state, track_id: int, joint_data: dict):
    """현재 프레임 데이터 기록"""
    if not state.recording or not state.record_file:
        return
    ts = time.time()
    for name, (x, y, z) in joint_data.items():
        state.record_file.write(f"{ts:.3f},{track_id},{name},{x:.4f},{y:.4f},{z:.4f}\n")
    state.record_frame_count += 1
