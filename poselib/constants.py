"""
constants.py — 불변 설정값 및 상수 정의
"""

# ── 칼만 필터 ──
KALMAN_Q_DEFAULT = 0.01
KALMAN_R = 0.02
KALMAN_Q_MIN = 0.0001
KALMAN_Q_MAX = 0.5
KALMAN_Q_STEP = 2.0

# ── 쿼터니언 스무딩 ──
QUAT_SMOOTH_ALPHA = 0.5   # SLERP 보간 계수 (0=매우 부드러움, 1=필터 없음)

# ── YOLO26 모델 ──
YOLO_MODELS = {
    "n": "yolo26n-pose.pt",
    "m": "yolo26m-pose.pt",
}
CONF_THRESHOLD = 0.5

# ── COCO 17 키포인트 ──
KEYPOINT_NAMES = [
    "Nose", "L_Eye", "R_Eye", "L_Ear", "R_Ear",
    "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
    "L_Wrist", "R_Wrist",
    "L_Hip", "R_Hip", "L_Knee", "R_Knee",
    "L_Ankle", "R_Ankle",
]

# 화면 좌표 표시 대상 관절
DISPLAY_JOINTS = {
    "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
    "L_Wrist", "R_Wrist", "L_Hip", "R_Hip",
    "L_Knee", "R_Knee", "L_Ankle", "R_Ankle",
}

# 스켈레톤 연결 쌍
SKELETON = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]

# 사람별 화면 표시 색상 (BGR)
PERSON_COLORS = [
    (0, 255, 255),
    (0, 255, 0),
    (255, 100, 0),
    (255, 0, 255),
    (0, 165, 255),
    (255, 255, 0),
]

# ── 필터/트래킹 ──
STALE_TIMEOUT = 5.0
REQUIRED_JOINTS = {
    "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
    "L_Wrist", "R_Wrist", "L_Hip", "R_Hip",
    "L_Knee", "R_Knee",
}
# 좌/우 분리: 한쪽만 충족해도 전송 허용 (자가 가림 대응)
REQUIRED_JOINTS_CORE = {"L_Hip", "R_Hip"}
REQUIRED_JOINTS_LEFT = {"L_Shoulder", "L_Elbow", "L_Wrist", "L_Knee"}
REQUIRED_JOINTS_RIGHT = {"R_Shoulder", "R_Elbow", "R_Wrist", "R_Knee"}
MIN_JOINT_RATIO = 0.7
JOINT_CACHE_TIMEOUT = 0.5
OCCLUDE_CACHE_TIMEOUT = 2.0
FRAME_EDGE_MARGIN = 30

# ── IR 노출 ──
IR_EXPOSURE_MIN = 1
IR_EXPOSURE_MAX = 165000
IR_EXPOSURE_STEP = 500

# ── Depth 표시 범위 ──
DEPTH_MIN = 300
DEPTH_MAX = 5000

# ── RealSense 재연결 ──
MAX_RS_RETRIES = 5
MAX_RS_RECONNECTS = 10

# ── 가림(Occlusion) 감지 ──
OCCLUSION_IOU_THRESHOLD = 0.15   # bbox IOU 임계값 (겹침 판정)
OCCLUSION_PREDICT_TIMEOUT = 3.0  # 가림 시 예측 유지 시간 (초)
MIN_OCCLUDE_JOINTS = 8           # 가림 시 최소 관절 수 (전송 조건)
