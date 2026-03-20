"""
interpolation.py — 누락 관절 보간, 관절 캐시 관리, 가림(Occlusion) 감지
"""
import time
from .constants import (
    KEYPOINT_NAMES, FRAME_EDGE_MARGIN,
    JOINT_CACHE_TIMEOUT, OCCLUDE_CACHE_TIMEOUT,
    OCCLUSION_IOU_THRESHOLD, OCCLUSION_PREDICT_TIMEOUT,
)


def is_person_in_frame(state, track_id: int, frame_w: int, frame_h: int) -> bool:
    """마지막 바운딩 박스가 프레임 내부에 있는지 확인"""
    if track_id not in state.last_bboxes:
        return False
    x1, y1, x2, y2 = state.last_bboxes[track_id]
    m = FRAME_EDGE_MARGIN
    return (x1 > m and y1 > m and x2 < frame_w - m and y2 < frame_h - m)


def compute_bbox_iou(bbox1, bbox2):
    """두 bbox의 IOU 계산"""
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union = area1 + area2 - inter

    if union <= 0:
        return 0.0
    return inter / union


_OCCLUDE_ENTER_FRAMES = 3   # 가림 진입: 3프레임 연속 감지
_OCCLUDE_EXIT_FRAMES = 5    # 가림 해제: 5프레임 연속 미감지
_occlude_counters = {}       # {track_id: int} 양수=가림, 음수=미가림


def detect_occlusions(state, people_median_depth):
    """
    사람 간 가림 감지: bbox 겹침 + depth 차이 + 히스테리시스(플리커 방지).
    people_median_depth: {track_id: float} — 각 사람의 중앙 depth (미터)
    Returns: {track_id: bool} — True이면 다른 사람에 의해 가려진 상태
    """
    raw_occluded = {tid: False for tid in people_median_depth}
    track_ids = list(people_median_depth.keys())

    for i in range(len(track_ids)):
        for j in range(i + 1, len(track_ids)):
            tid_a, tid_b = track_ids[i], track_ids[j]

            bbox_a = state.last_bboxes.get(tid_a)
            bbox_b = state.last_bboxes.get(tid_b)
            if bbox_a is None or bbox_b is None:
                continue

            iou = compute_bbox_iou(bbox_a, bbox_b)
            if iou < OCCLUSION_IOU_THRESHOLD:
                continue

            depth_a = people_median_depth[tid_a]
            depth_b = people_median_depth[tid_b]
            if depth_a <= 0 or depth_b <= 0:
                continue

            # 더 먼 사람이 가려진 것
            if depth_a > depth_b:
                raw_occluded[tid_a] = True
            else:
                raw_occluded[tid_b] = True

    # 히스테리시스: 플리커 방지
    result = {}
    for tid in people_median_depth:
        if tid not in _occlude_counters:
            _occlude_counters[tid] = 0

        if raw_occluded.get(tid, False):
            _occlude_counters[tid] = max(1, _occlude_counters[tid] + 1)
        else:
            _occlude_counters[tid] = min(-1, _occlude_counters[tid] - 1)

        # 이전에 가림 상태였으면 해제 조건이 엄격
        was_occluded = tid in state.occlusion_state
        if was_occluded:
            result[tid] = _occlude_counters[tid] > -_OCCLUDE_EXIT_FRAMES
        else:
            result[tid] = _occlude_counters[tid] >= _OCCLUDE_ENTER_FRAMES

    # 사라진 ID 정리
    stale = [tid for tid in _occlude_counters if tid not in people_median_depth]
    for tid in stale:
        del _occlude_counters[tid]

    return result


def fill_missing_joints(state, track_id: int, joint_data: dict,
                        in_frame: bool = True, occluded: bool = False) -> dict:
    """누락 관절을 칼만 예측 또는 캐시로 채움"""
    now = time.time()

    if occluded:
        timeout = OCCLUSION_PREDICT_TIMEOUT
    elif in_frame:
        timeout = OCCLUDE_CACHE_TIMEOUT
    else:
        timeout = JOINT_CACHE_TIMEOUT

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
            if in_frame:
                # 프레임 내: 마지막 좋은 포즈 유지 (pose hold)
                filled[name] = (x, y, z)
            elif now - ts <= timeout:
                filled[name] = (x, y, z)
            else:
                del cache[name]

    return filled


def cleanup_joint_cache(state, current_ids: set):
    """사라진 트래킹 ID의 관절 캐시 정리 (가림 고스트 제외)"""
    stale = [tid for tid in state.joint_cache
             if tid not in current_ids and tid not in state.occlusion_state]
    for tid in stale:
        state.joint_cache.pop(tid, None)
        state.last_bboxes.pop(tid, None)
