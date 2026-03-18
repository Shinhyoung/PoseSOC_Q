"""
model.py — YOLO 모델 로딩 및 GPU 감지
"""
import torch
from ultralytics import YOLO
from .constants import YOLO_MODELS


def detect_gpu() -> tuple:
    """GPU 사용 가능 여부 확인
    Returns: (gpu_available: bool, gpu_name: str, device: str)
    """
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[GPU] 사용 가능: {name}")
        return True, name, "cuda"
    print("[GPU] 사용 불가 → CPU 모드")
    return False, "", "cpu"


def load_model(state, key: str, device: str = None) -> YOLO:
    """YOLO 모델 로드 (캐시 사용)"""
    if device is None:
        device = state.current_device
    cache_key = (key, device)
    if cache_key in state.loaded_models:
        state.model = state.loaded_models[cache_key]
        return state.model

    filename = YOLO_MODELS[key]
    print(f"[YOLO26] 모델 로딩: {filename} → {device.upper()} ...")
    m = YOLO(filename)
    m.to(device)
    state.loaded_models[cache_key] = m
    state.model = m
    state.current_model_key = key
    state.current_device = device
    print(f"[YOLO26] {filename} ({device.upper()}) 로드 완료")
    return m
