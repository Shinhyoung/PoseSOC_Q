"""
state.py — 런타임 상태를 관리하는 AppState 클래스
"""
from dataclasses import dataclass, field
from .constants import KALMAN_Q_DEFAULT


@dataclass
class AppState:
    """프로그램 전체 런타임 상태"""

    # 사용자 설정
    osc_ip: str = "127.0.0.1"
    osc_port: int = 9000
    use_ir: bool = False
    dot_projector_off: bool = False
    selected_camera: dict = field(default_factory=dict)
    use_realsense: bool = False

    # 카메라 하드웨어
    pipeline: object = None
    align: object = None
    profile: object = None
    color_intrinsics: object = None
    ir_sensor: object = None
    webcam_cap: object = None
    is_d435: bool = False
    depth_scale: float = 0.001
    rs_threshold_filter: object = None
    rs_spatial_filter: object = None
    rs_temporal_filter: object = None
    rs_hole_filling: object = None
    prev_depth_colormap: object = None

    # IR 노출
    ir_auto_exposure: bool = True
    ir_exposure_val: int = 8500

    # YOLO 모델
    model: object = None
    current_model_key: str = "n"
    current_device: str = "cpu"
    gpu_available: bool = False
    loaded_models: dict = field(default_factory=dict)

    # 엔진 / 전송 모드
    engine_type: str = "unity"   # "raw" | "unity" | "unreal"
    rotation_space: str = "world"  # "world" | "local"
    mirror: bool = False

    # OSC
    osc_client: object = None

    # 칼만 필터
    kalman_q: float = KALMAN_Q_DEFAULT
    kalman_enabled: bool = True
    kalman_filters: dict = field(default_factory=dict)
    kalman_filters_2d: dict = field(default_factory=dict)
    kalman_last_seen: dict = field(default_factory=dict)

    # 관절 보간
    joint_cache: dict = field(default_factory=dict)
    last_bboxes: dict = field(default_factory=dict)

    # 쿼터니언 스무더
    quat_smoothers: dict = field(default_factory=dict)

    # 가림(Occlusion) 상태
    occlusion_state: dict = field(default_factory=dict)

    # 녹화
    recording: bool = False
    record_file: object = None
    record_start_time: float = 0.0
    record_frame_count: int = 0

    # 프레임 카운터
    frame_count: int = 0
    rs_retry_count: int = 0
    rs_reconnect_count: int = 0


def create_from_settings(settings: dict) -> AppState:
    """설정 다이얼로그 결과로 AppState 생성"""
    cam = settings["camera"]
    return AppState(
        osc_ip=settings["ip"],
        osc_port=settings["port"],
        use_ir=settings["use_ir"],
        dot_projector_off=settings["dot_off"],
        selected_camera=cam,
        use_realsense=cam["type"] == "realsense",
        engine_type=settings.get("engine", "unity"),
        rotation_space=settings.get("rotation_space", "world"),
        mirror=settings.get("mirror", False),
    )
