"""Constant-velocity Kalman filter on box center + size (6-D state).

Vendored verbatim from ``experiment4_tracking/exp4/kalman.py`` (unchanged -
Experiment 4's exact transition, noise scaling, initialization and update
equations are preserved, per the task's freeze; this is not a replacement
with a different SORT implementation).

State   x = [cx, cy, w, h, vx, vy]^T           (position/size + center velocity)
Meas.   z = [cx, cy, w, h]^T                   (tight box of the matched candidate)
Transition (dt = elapsed frame-index steps since the last predict):
    cx' = cx + vx*dt ;  cy' = cy + vy*dt ;  w' = w ;  h' = h ;  vx' = vx ;  vy' = vy
Process noise Q(dt) = diag([q_pos, q_pos, q_size, q_size, q_vel, q_vel]) * dt
  (a deliberately simple scaling, not a physically-derived piecewise-constant-
  white-acceleration model - documented as an initial default, not tuned).
Measurement noise R = diag([r_pos, r_pos, r_size, r_size]) (constant).
No control input. Implemented directly with numpy (no external tracking
library available in the container image).
"""
from __future__ import annotations

import numpy as np

_H = np.array([
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0, 0],
], dtype=np.float64)
_I6 = np.eye(6)


def _F(dt: float) -> np.ndarray:
    F = np.eye(6)
    F[0, 4] = dt
    F[1, 5] = dt
    return F


class BoxKalmanFilter:
    def __init__(self, z0: np.ndarray, kcfg):
        self.x = np.array([z0[0], z0[1], z0[2], z0[3], 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([kcfg.p0_pos, kcfg.p0_pos, kcfg.p0_size, kcfg.p0_size,
                          kcfg.p0_vel, kcfg.p0_vel]).astype(np.float64)
        self.cfg = kcfg

    def predict(self, dt: float) -> np.ndarray:
        F = _F(dt)
        q = self.cfg
        Q = np.diag([q.q_pos, q.q_pos, q.q_size, q.q_size, q.q_vel, q.q_vel]) * max(dt, 0.0)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x.copy()

    def update(self, z: np.ndarray) -> None:
        q = self.cfg
        R = np.diag([q.r_pos, q.r_pos, q.r_size, q.r_size]).astype(np.float64)
        y = np.asarray(z, dtype=np.float64) - _H @ self.x
        S = _H @ self.P @ _H.T + R
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (_I6 - K @ _H) @ self.P

    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        w = max(w, 1.0)
        h = max(h, 1.0)
        return np.array([cx - (w - 1) / 2.0, cy - (h - 1) / 2.0,
                         cx + (w - 1) / 2.0, cy + (h - 1) / 2.0])
