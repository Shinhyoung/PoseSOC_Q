"""
interpolation.py — 누락 관절 보간 및 관절 캐시 관리
"""
import time
from .constants import (
    KEYPOINT_NAMES, FRAME_EDGE_MARGIN,
    JOINT_CACHE_TIMEOUT, OCCLUDE_CACHE_TIMEOUT,
)


def is_person_in_frame(state, track_id: int, frame_w: int, frame_h: int) -> bool:
    """마지막 바운딩 박스가 프레임 내부에 있는지 확인"""
    if track_id not in state.last_bboxes:
        return False
    x1, y1, x2, y2 = state.last_bboxes[track_id]
    m = FRAME_EDGE_MARGIN
    return (x1 > m and y1 > m and x2 < frame_w - m and y2 < frame_h - m)


def fill_missing_joints(state, track_id: int, joint_data: dict,
                        in_frame: bool = True) -> dict:
    """누락 관절을 칼만 예측 또는 캐시로 채움"""
    now = time.time()
    timeout = OCCLUDE_CACHE_TIMEOUT if in_frame else JOINT_CACHE_TIMEOUT

    if track_id not in state.joint_cache:
        state.joint_cache[track_id] = {}
    cache = state.joint_cache[track_id]

    for name, coords in joint_data.items():
        cache[name] = (*coords, now)

    filled = dict(joint_data)
    kf = state.kalman_filters.get(track_id, {})

    for name in KEYPOINT_NAMES:
        if name in filled:
            continue
        if name in cache:
            x, y, z, ts = cache[name]
            if now - ts <= timeout:
                if state.kalman_enabled and name in kf:
                    px, py, pz = kf[name].predict()
                    filled[name] = (px, py, pz)
                    cache[name] = (px, py, pz, ts)
                else:
                    filled[name] = (x, y, z)
            else:
                del cache[name]

    return filled


def cleanup_joint_cache(state, current_ids: set):
    """사라진 트래킹 ID의 관절 캐시 정리"""
    stale = [tid for tid in state.joint_cache if tid not in current_ids]
    for tid in stale:
        state.joint_cache.pop(tid, None)
        state.last_bboxes.pop(tid, None)
