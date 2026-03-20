"""
kalman.py — 칼만 필터 클래스 및 필터 관리
"""
import time
from .constants import KALMAN_R, STALE_TIMEOUT


class _KF1D:
    """1축 스칼라 칼만 필터 (2D 픽셀 좌표용)"""
    __slots__ = ("x", "P", "Q", "R", "ready")

    def __init__(self, q: float, r: float):
        self.Q = q
        self.R = r
        self.x = 0.0
        self.P = 1.0
        self.ready = False

    def update(self, z: float) -> float:
        if not self.ready:
            self.x = z
            self.ready = True
            return z
        P_pred = self.P + self.Q
        K = P_pred / (P_pred + self.R)
        self.x += K * (z - self.x)
        self.P = (1.0 - K) * P_pred
        return self.x


class _KF1D_CV:
    """1축 등속도 칼만 필터 (3D 관절 좌표용, 가림 시 예측 가능)"""
    __slots__ = ("x", "v", "P", "Q", "R", "ready", "last_x")

    def __init__(self, q: float, r: float):
        self.Q = q
        self.R = r
        self.x = 0.0
        self.v = 0.0
        self.P = 1.0
        self.ready = False
        self.last_x = 0.0

    def update(self, z: float) -> float:
        if not self.ready:
            self.x = z
            self.last_x = z
            self.ready = True
            return z
        self.v = 0.8 * self.v + 0.2 * (z - self.last_x)
        self.last_x = self.x
        P_pred = self.P + self.Q
        K = P_pred / (P_pred + self.R)
        self.x += K * (z - self.x)
        self.P = (1.0 - K) * P_pred
        return self.x

    def predict_only(self) -> float:
        if not self.ready:
            return 0.0
        self.last_x = self.x
        # 속도 제한: 프레임당 최대 2cm 이동
        step = max(-0.02, min(0.02, self.v))
        self.x += step
        self.v *= 0.90  # 빠른 감쇠로 발산 방지
        self.P += self.Q * 2
        return self.x


class JointKalmanFilter:
    """3D 관절 좌표 칼만 필터 (x, y, z)"""
    __slots__ = ("fx", "fy", "fz")

    def __init__(self, q: float = 0.01, r: float = KALMAN_R):
        self.fx = _KF1D_CV(q, r)
        self.fy = _KF1D_CV(q, r)
        self.fz = _KF1D_CV(q, r)

    def update(self, x: float, y: float, z: float):
        return (self.fx.update(x), self.fy.update(y), self.fz.update(z))

    def predict(self):
        return (self.fx.predict_only(), self.fy.predict_only(),
                self.fz.predict_only())

    def set_q(self, q: float):
        self.fx.Q = q
        self.fy.Q = q
        self.fz.Q = q


def update_all_kalman_q(state, new_q: float):
    """모든 활성 칼만 필터의 Q 값을 갱신"""
    state.kalman_q = new_q
    for per_joint in state.kalman_filters.values():
        for jkf in per_joint.values():
            jkf.set_q(new_q)
    for per_joint in state.kalman_filters_2d.values():
        for fx, fy in per_joint.values():
            fx.Q = new_q
            fy.Q = new_q


def cleanup_stale_filters(state, current_ids: set):
    """일정 시간 미검출된 트래킹 ID의 칼만 필터 정리"""
    now = time.time()
    for tid in current_ids:
        state.kalman_last_seen[tid] = now

    stale = [tid for tid, ts in state.kalman_last_seen.items()
             if now - ts > STALE_TIMEOUT]
    for tid in stale:
        state.kalman_filters.pop(tid, None)
        state.kalman_filters_2d.pop(tid, None)
        state.kalman_last_seen.pop(tid, None)
