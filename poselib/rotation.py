"""
rotation.py — 3D 관절 위치 → 뼈 회전(Quaternion) 변환, 좌표계 변환

RealSense 좌표계(X-right, Y-down, Z-forward)에서
Unity(Y-up) 또는 Unreal(Z-up) 좌표계로 변환 후
T-pose 기준 뼈 방향과의 차이를 쿼터니언으로 계산합니다.

전송 형식:
  Hips       — 위치 (x, y, z)             3 float
  나머지 뼈  — 회전 (qx, qy, qz, qw)     4 float
"""
import numpy as np


# ── Mirror: 좌우 관절/뼈 이름 스왑 매핑 ──
_LR_JOINT_SWAP = {}
for _l, _r in [
    ("L_Eye", "R_Eye"), ("L_Ear", "R_Ear"),
    ("L_Shoulder", "R_Shoulder"), ("L_Elbow", "R_Elbow"),
    ("L_Wrist", "R_Wrist"), ("L_Hip", "R_Hip"),
    ("L_Knee", "R_Knee"), ("L_Ankle", "R_Ankle"),
]:
    _LR_JOINT_SWAP[_l] = _r
    _LR_JOINT_SWAP[_r] = _l

_LR_BONE_SWAP = {}
for _l, _r in [
    ("L_UpperArm", "R_UpperArm"), ("L_LowerArm", "R_LowerArm"),
    ("L_UpperLeg", "R_UpperLeg"), ("L_LowerLeg", "R_LowerLeg"),
]:
    _LR_BONE_SWAP[_l] = _r
    _LR_BONE_SWAP[_r] = _l


# ── 뼈 정의: bone_name → (부모 관절, 자식 관절) ──
BONE_DEFS = {
    "Spine":      ("Hip_Center", "Shoulder_Center"),
    "Head":       ("Shoulder_Center", "Nose"),
    "L_UpperArm": ("L_Shoulder", "L_Elbow"),
    "L_LowerArm": ("L_Elbow", "L_Wrist"),
    "R_UpperArm": ("R_Shoulder", "R_Elbow"),
    "R_LowerArm": ("R_Elbow", "R_Wrist"),
    "L_UpperLeg": ("L_Hip", "L_Knee"),
    "L_LowerLeg": ("L_Knee", "L_Ankle"),
    "R_UpperLeg": ("R_Hip", "R_Knee"),
    "R_LowerLeg": ("R_Knee", "R_Ankle"),
}

BONE_NAMES = list(BONE_DEFS.keys())

# ── 뼈 계층: bone → parent_bone (로컬 회전 계산용) ──
BONE_PARENT = {
    "Hips_Rot":   None,
    "Spine":      "Hips_Rot",
    "Head":       "Spine",
    "L_UpperArm": "Spine",
    "L_LowerArm": "L_UpperArm",
    "R_UpperArm": "Spine",
    "R_LowerArm": "R_UpperArm",
    "L_UpperLeg": "Hips_Rot",
    "L_LowerLeg": "L_UpperLeg",
    "R_UpperLeg": "Hips_Rot",
    "R_LowerLeg": "R_UpperLeg",
}

# ── T-pose 기준 방향 (엔진 좌표계, 카메라 시점) ──
#   카메라 정면에서 사람이 T-pose를 했을 때의 뼈 방향
#   RS→Unity:  (x, -y, z) → Y-up, Z-forward, X-right
#   사람의 왼팔: 카메라 오른쪽 = +X, 오른팔: 카메라 왼쪽 = -X
_TPOSE_RAW = {
    "unity": {
        "Spine":      (0, 1, 0),
        "Head":       (0, 1, 0),
        "L_UpperArm": (1, 0, 0),
        "L_LowerArm": (1, 0, 0),
        "R_UpperArm": (-1, 0, 0),
        "R_LowerArm": (-1, 0, 0),
        "L_UpperLeg": (0, -1, 0),
        "L_LowerLeg": (0, -1, 0),
        "R_UpperLeg": (0, -1, 0),
        "R_LowerLeg": (0, -1, 0),
    },
    "unreal": {
        "Spine":      (0, 0, 1),
        "Head":       (0, 0, 1),
        "L_UpperArm": (0, 1, 0),
        "L_LowerArm": (0, 1, 0),
        "R_UpperArm": (0, -1, 0),
        "R_LowerArm": (0, -1, 0),
        "L_UpperLeg": (0, 0, -1),
        "L_LowerLeg": (0, 0, -1),
        "R_UpperLeg": (0, 0, -1),
        "R_LowerLeg": (0, 0, -1),
    },
}

TPOSE_REFS = {}
for _eng, _bones in _TPOSE_RAW.items():
    TPOSE_REFS[_eng] = {k: np.array(v, dtype=np.float64) for k, v in _bones.items()}

# ── 로컬 회전 전용 T-pose refs (부모 로컬 공간) ──
#   _TPOSE_SIDE=(-1,0,0) → 정면 시 부모=identity → local ref = world ref
_TPOSE_LOCAL = {
    "unity": {
        "Spine":      (0, 1, 0),
        "Head":       (0, 1, 0),
        "L_UpperArm": (1, 0, 0),
        "L_LowerArm": (1, 0, 0),
        "R_UpperArm": (-1, 0, 0),
        "R_LowerArm": (-1, 0, 0),
        "L_UpperLeg": (0, -1, 0),
        "L_LowerLeg": (0, -1, 0),
        "R_UpperLeg": (0, -1, 0),
        "R_LowerLeg": (0, -1, 0),
    },
    "unreal": {
        "Spine":      (0, 0, 1),
        "Head":       (0, 0, 1),
        "L_UpperArm": (0, 1, 0),
        "L_LowerArm": (0, 1, 0),
        "R_UpperArm": (0, -1, 0),
        "R_LowerArm": (0, -1, 0),
        "L_UpperLeg": (0, 0, -1),
        "L_LowerLeg": (0, 0, -1),
        "R_UpperLeg": (0, 0, -1),
        "R_LowerLeg": (0, 0, -1),
    },
}
TPOSE_LOCAL_REFS = {}
for _eng, _bones in _TPOSE_LOCAL.items():
    TPOSE_LOCAL_REFS[_eng] = {k: np.array(v, dtype=np.float64) for k, v in _bones.items()}

# ── T-pose 프레임 기준 (Hips/Spine 3축 회전용) ──
#   side = L→R 방향, up = 위쪽 방향
_TPOSE_UP = {
    "unity":  np.array([0, 1, 0], dtype=np.float64),
    "unreal": np.array([0, 0, 1], dtype=np.float64),
}
_TPOSE_SIDE = {
    # 카메라 정면 촬영 시 R-L = -X/-Y → 정면=identity (0° 회전, 안정)
    "unity":  np.array([-1, 0, 0], dtype=np.float64),
    "unreal": np.array([0, -1, 0], dtype=np.float64),
}


# ────────────────────────────────────────────
#  벡터 / 쿼터니언 유틸리티
# ────────────────────────────────────────────

def _norm(v):
    return float(np.linalg.norm(v))


def _rotate_vec(q, v):
    """벡터 v를 쿼터니언 q로 회전. q = (qx, qy, qz, qw)"""
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    xyz = q[:3]
    w = q[3]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def _normalize(v):
    n = _norm(v)
    return v / n if n > 1e-8 else np.zeros(3, dtype=np.float64)


def quat_from_two_vectors(v_from, v_to):
    """v_from → v_to 회전 쿼터니언. 반환: ndarray (qx, qy, qz, qw)"""
    v1 = _normalize(np.asarray(v_from, dtype=np.float64))
    v2 = _normalize(np.asarray(v_to, dtype=np.float64))

    if _norm(v1) < 1e-8 or _norm(v2) < 1e-8:
        return np.array([0, 0, 0, 1], dtype=np.float64)

    dot = float(np.dot(v1, v2))

    if dot > 0.999999:
        return np.array([0, 0, 0, 1], dtype=np.float64)

    if dot < -0.999999:
        ortho = np.array([1, 0, 0]) if abs(v1[0]) < 0.9 else np.array([0, 1, 0])
        axis = _normalize(np.cross(v1, ortho))
        return np.array([axis[0], axis[1], axis[2], 0], dtype=np.float64)

    cross = np.cross(v1, v2)
    w = 1.0 + dot
    q = np.array([cross[0], cross[1], cross[2], w], dtype=np.float64)
    return q / _norm(q)


def quat_from_rotation_matrix(R):
    """3x3 회전행렬 → 쿼터니언 (qx, qy, qz, qw). Shepperd method."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / _norm(q)


def _compute_frame_quat(up_vec, side_vec, engine):
    """up + side 두 벡터로 full 3축 회전 쿼터니언 계산.

    Parameters
    ----------
    up_vec   : 위 방향 벡터 (Hip_Center→Shoulder_Center 등)
    side_vec : 옆 방향 벡터 (L→R 방향)
    engine   : "unity" | "unreal"
    """
    up = _normalize(np.asarray(up_vec, dtype=np.float64))
    side = _normalize(np.asarray(side_vec, dtype=np.float64))

    if _norm(up) < 1e-8 or _norm(side) < 1e-8:
        return np.array([0, 0, 0, 1], dtype=np.float64)

    # 현재 프레임 구축: fwd = cross(side, up), side 재직교화
    fwd = _normalize(np.cross(side, up))
    side = _normalize(np.cross(up, fwd))
    M_c = np.column_stack([side, up, fwd])

    # T-pose 프레임 구축
    t_up = _TPOSE_UP[engine]
    t_side = _TPOSE_SIDE[engine]
    t_fwd = _normalize(np.cross(t_side, t_up))
    t_side = _normalize(np.cross(t_up, t_fwd))
    M_t = np.column_stack([t_side, t_up, t_fwd])

    # 회전 = 현재 프레임 * T-pose 프레임 역
    R = M_c @ M_t.T
    return quat_from_rotation_matrix(R)


def quat_inverse(q):
    """쿼터니언 역 (켤레). 단위 쿼터니언 가정. 반환: ndarray (qx, qy, qz, qw)"""
    q = np.asarray(q, dtype=np.float64)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_multiply(a, b):
    """쿼터니언 곱 a * b. (qx, qy, qz, qw) 형식."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.array([
        a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1],
        a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0],
        a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3],
        a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2],
    ], dtype=np.float64)


def quat_slerp(q1, q2, t):
    """구면 선형 보간 (SLERP)"""
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    d = float(np.dot(q1, q2))

    if d < 0:
        q2 = -q2
        d = -d

    if d > 0.9999:
        result = q1 + t * (q2 - q1)
        return result / _norm(result)

    theta = np.arccos(np.clip(d, -1.0, 1.0))
    sin_t = np.sin(theta)
    if sin_t < 1e-8:
        return q1.copy()

    w1 = np.sin((1.0 - t) * theta) / sin_t
    w2 = np.sin(t * theta) / sin_t
    result = w1 * q1 + w2 * q2
    return result / _norm(result)


# ────────────────────────────────────────────
#  쿼터니언 스무더 (SLERP 로우패스 필터)
# ────────────────────────────────────────────

class QuaternionSmoother:
    """매 프레임 쿼터니언을 SLERP로 보간하여 지터 제거"""
    __slots__ = ("alpha", "prev")

    def __init__(self, alpha=0.5):
        self.alpha = alpha          # 0 = 매우 부드러움, 1 = 필터 없음
        self.prev = None

    def update(self, q):
        q = np.asarray(q, dtype=np.float64)
        if self.prev is None:
            self.prev = q.copy()
            return q
        result = quat_slerp(self.prev, q, self.alpha)
        self.prev = result.copy()
        return result


# ────────────────────────────────────────────
#  좌표계 변환
# ────────────────────────────────────────────

def convert_position(x, y, z, engine):
    """RealSense → 엔진 좌표계 변환
    RS:     X-right, Y-down,  Z-forward (오른손)
    Unity:  X-right, Y-up,    Z-forward (왼손)  → Y만 반전
    Unreal: X-forward, Y-right, Z-up           → 축 재배치
    """
    if engine == "unity":
        return (x, -y, z)
    elif engine == "unreal":
        return (z, x, -y)
    return (x, y, z)


def mirror_joint_data(joint_data):
    """관절 데이터를 미러링 (RealSense 좌표계 기준).
    1) X축 부호 반전 (좌우 뒤집기)
    2) L↔R 관절 이름 스왑

    Parameters
    ----------
    joint_data : dict {joint_name: (x, y, z)} — RealSense 좌표

    Returns
    -------
    dict {joint_name: (x, y, z)} — 미러링된 관절 데이터
    """
    mirrored = {}
    for name, (x, y, z) in joint_data.items():
        new_name = _LR_JOINT_SWAP.get(name, name)
        mirrored[new_name] = (-x, y, z)
    return mirrored


# ────────────────────────────────────────────
#  메인: 관절 위치 → 뼈 회전
# ────────────────────────────────────────────

def compute_bone_rotations(joint_data, engine, mirror=False):
    """
    3D 관절 위치 → 뼈 로컬 회전(Quaternion) 계산.

    Parameters
    ----------
    joint_data      : dict  {joint_name: (x, y, z)}  — RealSense 좌표
    engine          : str   "unity" | "unreal"
    mirror          : bool  True이면 거울 모드 (좌우 반전)

    Returns
    -------
    dict
        "Hips":     (x, y, z)            — Root 위치 (엔진 좌표)
        bone_name:  (qx, qy, qz, qw)    — 회전 (world 또는 local)
    """
    # 미러링 (좌표 변환 전, RealSense 좌표계에서 처리)
    if mirror:
        joint_data = mirror_joint_data(joint_data)

    # 좌표 변환
    conv = {}
    for name, (x, y, z) in joint_data.items():
        conv[name] = np.array(convert_position(x, y, z, engine), dtype=np.float64)

    # 가상 관절 (중점)
    if "L_Hip" in conv and "R_Hip" in conv:
        conv["Hip_Center"] = (conv["L_Hip"] + conv["R_Hip"]) * 0.5
    if "L_Shoulder" in conv and "R_Shoulder" in conv:
        conv["Shoulder_Center"] = (conv["L_Shoulder"] + conv["R_Shoulder"]) * 0.5

    tpose = TPOSE_REFS.get(engine, TPOSE_REFS["unity"])
    tpose_local = TPOSE_LOCAL_REFS.get(engine, TPOSE_LOCAL_REFS["unity"])

    # 월드 회전 계산
    world_quats = {}

    # Hips 3축 회전 (L_Hip↔R_Hip + Hip→Shoulder 로 yaw 포함)
    if ("L_Hip" in conv and "R_Hip" in conv
            and "Hip_Center" in conv and "Shoulder_Center" in conv):
        hip_up = conv["Shoulder_Center"] - conv["Hip_Center"]
        hip_side = conv["R_Hip"] - conv["L_Hip"]
        if _norm(hip_up) > 1e-8 and _norm(hip_side) > 1e-8:
            world_quats["Hips_Rot"] = _compute_frame_quat(
                hip_up, hip_side, engine)

    # Spine 3축 회전 (L_Shoulder↔R_Shoulder + Hip→Shoulder 로 yaw 포함)
    spine_frame_ok = False
    if ("L_Shoulder" in conv and "R_Shoulder" in conv
            and "Hip_Center" in conv and "Shoulder_Center" in conv):
        spine_up = conv["Shoulder_Center"] - conv["Hip_Center"]
        spine_side = conv["R_Shoulder"] - conv["L_Shoulder"]
        if _norm(spine_up) > 1e-8 and _norm(spine_side) > 1e-8:
            world_quats["Spine"] = _compute_frame_quat(
                spine_up, spine_side, engine)
            spine_frame_ok = True

    # 나머지 뼈: 단일 벡터 방식 (Spine은 프레임 방식 실패 시 폴백)
    for bone, (pj, cj) in BONE_DEFS.items():
        if bone == "Spine" and spine_frame_ok:
            continue
        if pj not in conv or cj not in conv:
            continue
        bone_vec = conv[cj] - conv[pj]
        bone_dir = _normalize(bone_vec)
        if _norm(bone_dir) < 1e-8:
            continue
        ref = tpose[bone]
        world_quats[bone] = quat_from_two_vectors(ref, bone_dir)

    result = {}

    # Root 위치
    if "Hip_Center" in conv:
        p = conv["Hip_Center"]
        result["Hips"] = (float(p[0]), float(p[1]), float(p[2]))

    # 뼈 회전 결과 생성
    # frame-based 뼈 목록 (full 3축 방향 — inv*child 공식 사용 가능)
    frame_based = {"Hips_Rot"}
    if spine_frame_ok:
        frame_based.add("Spine")

    # 로컬 회전 계산
    for bone, q_world in world_quats.items():
        parent = BONE_PARENT.get(bone)
        if parent and parent in world_quats:
            q_parent = world_quats[parent]

            if bone in frame_based:
                # 부모·자식 모두 frame-based → inv(parent) * child 정확
                q_local = quat_multiply(quat_inverse(q_parent), q_world)
            elif bone in BONE_DEFS:
                # 단일벡터 뼈: 방향을 부모 로컬 공간으로 변환 후 계산
                pj, cj = BONE_DEFS[bone]
                if pj in conv and cj in conv:
                    bone_dir = _normalize(conv[cj] - conv[pj])
                    if _norm(bone_dir) > 1e-8:
                        bone_dir_local = _rotate_vec(
                            quat_inverse(q_parent), bone_dir)
                        q_local = quat_from_two_vectors(
                            tpose_local[bone], bone_dir_local)
                    else:
                        q_local = np.array([0, 0, 0, 1], dtype=np.float64)
                else:
                    q_local = quat_multiply(
                        quat_inverse(q_parent), q_world)
            else:
                q_local = quat_multiply(quat_inverse(q_parent), q_world)

            n = _norm(q_local)
            if n > 1e-8:
                q_local = q_local / n
            result[bone] = tuple(float(v) for v in q_local)
        else:
            result[bone] = tuple(float(v) for v in q_world)

    return result


def smooth_rotations(smoothers, rotation_data, alpha):
    """
    쿼터니언 SLERP 스무딩 적용.

    Parameters
    ----------
    smoothers      : dict {bone_name: QuaternionSmoother} — 호출자가 관리
    rotation_data  : compute_bone_rotations() 반환값
    alpha          : float — SLERP 보간 계수

    Returns
    -------
    dict — smoothed rotation_data (동일 형식)
    """
    result = {}
    for bone, value in rotation_data.items():
        if bone == "Hips":
            result[bone] = value            # 위치: 3D 칼만이 이미 스무딩
            continue
        if bone not in smoothers:
            smoothers[bone] = QuaternionSmoother(alpha)
        q = smoothers[bone].update(np.array(value, dtype=np.float64))
        result[bone] = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return result
