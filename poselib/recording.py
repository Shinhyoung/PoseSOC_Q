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
    if hasattr(state, "engine_type") and state.engine_type != "raw":
        state.record_file.write(f"# engine={state.engine_type}\n")
        state.record_file.write("# Hips=position(x,y,z), others=rotation(qx,qy,qz,qw)\n")
        state.record_file.write("timestamp,track_id,bone,v0,v1,v2,v3\n")
    else:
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


def record_osc_data(state, track_id: int, data: dict):
    """현재 프레임 데이터 기록 (좌표 또는 회전)"""
    if not state.recording or not state.record_file:
        return
    ts = time.time()
    for name, values in data.items():
        vals = ",".join(f"{v:.6f}" for v in values)
        state.record_file.write(f"{ts:.3f},{track_id},{name},{vals}\n")
    state.record_frame_count += 1
