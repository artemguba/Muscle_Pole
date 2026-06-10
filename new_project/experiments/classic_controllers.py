"""
Классические регуляторы для среды MusclePoleEnv (discrete actions).

Конвенция действий:
- 0..4  : левая мышца, u ∈ {0.2, 0.4, 0.6, 0.8, 1.0}
- 5..9  : правая мышца, u ∈ {0.2, 0.4, 0.6, 0.8, 1.0}
- 10    : покой (u_left=u_right=0)
"""

from __future__ import annotations

import numpy as np


def _strength_index(mag: float) -> int:
    """mag ∈ [0,1] → индекс 0..4 для ступени силы."""
    mag = float(np.clip(mag, 0.0, 1.0))
    return int(min(4, round(mag * 4)))


def continuous_to_action(u: float, deadband: float = 0.08) -> int:
    """
    Перевод непрерывного управления u∈[-∞,∞] в дискретное действие 0..10.
    u<0 → левый привод, u>0 → правый, малая зона → покой (10).
    """
    if abs(u) < deadband:
        return 10
    mag = min(1.0, abs(float(u)))
    idx = _strength_index(mag)
    return idx if u < 0 else 5 + idx


class DiscretePIDController:
    """
    PID по углу: e = -theta.
    Затем дискретизация через continuous_to_action().
    """

    def __init__(
        self,
        kp: float = 28.0,
        kd: float = 4.5,
        ki: float = 2.0,
        deadband: float = 0.07,
        integral_limit: float = 0.4,
        output_limit: float = 1.15,
    ):
        self.kp, self.kd, self.ki = float(kp), float(kd), float(ki)
        self.deadband = float(deadband)
        self.integral_limit = float(integral_limit)
        self.output_limit = float(output_limit)
        self._int = 0.0

    def reset(self):
        self._int = 0.0

    def __call__(self, theta: float, theta_dot: float, dt: float) -> int:
        e = -float(theta)
        self._int = float(np.clip(self._int + e * float(dt), -self.integral_limit, self.integral_limit))
        u = self.kp * e - self.kd * float(theta_dot) + self.ki * self._int
        u = float(np.clip(u, -self.output_limit, self.output_limit))
        return continuous_to_action(u, self.deadband)


def _tri_mu(x: float, a: float, b: float, c: float) -> float:
    if x <= a or x >= c:
        return 0.0
    if x < b:
        return (x - a) / (b - a) if b != a else 0.0
    return (c - x) / (c - b) if c != b else 0.0


class FuzzyBalanceController:
    """
    Минимальный нечёткий регулятор (Mamdani):
    - входы: нормированные theta/theta_threshold и theta_dot/max_angular_velocity
    - 3 терма: N, Z, P
    - 3×3 правила, дефаззификация взвешенным средним
    """

    def __init__(self, deadband: float = 0.06):
        self.deadband = float(deadband)

    def reset(self):
        pass

    def _fuzzify_angle(self, theta: float, th: float) -> dict[str, float]:
        x = float(theta) / float(th) if th != 0 else 0.0
        return {
            "N": _tri_mu(x, -2.0, -1.0, 0.0),
            "Z": _tri_mu(x, -0.7, 0.0, 0.7),
            "P": _tri_mu(x, 0.0, 1.0, 2.0),
        }

    def _fuzzify_vel(self, w: float, wmax: float) -> dict[str, float]:
        x = float(w) / float(wmax) if wmax != 0 else 0.0
        x = float(np.clip(x, -1.5, 1.5))
        return {
            "N": _tri_mu(x, -2.0, -0.6, 0.0),
            "Z": _tri_mu(x, -0.4, 0.0, 0.4),
            "P": _tri_mu(x, 0.0, 0.6, 2.0),
        }

    def __call__(self, theta: float, theta_dot: float, theta_threshold: float, wmax: float) -> int:
        fa = self._fuzzify_angle(theta, theta_threshold)
        fv = self._fuzzify_vel(theta_dot, wmax)

        rules: list[tuple[float, float]] = []
        for an, mn in fa.items():
            for vn, mv in fv.items():
                wfire = min(mn, mv)
                if wfire <= 0:
                    continue
                # знак выхода: упростим — компенсируем наклон + демпфируем скорость
                if an == "N" and vn == "N":
                    out = 0.9
                elif an == "N" and vn == "Z":
                    out = 0.55
                elif an == "N" and vn == "P":
                    out = 0.25
                elif an == "Z" and vn == "N":
                    out = 0.35
                elif an == "Z" and vn == "Z":
                    out = 0.0
                elif an == "Z" and vn == "P":
                    out = -0.35
                elif an == "P" and vn == "N":
                    out = -0.25
                elif an == "P" and vn == "Z":
                    out = -0.55
                else:
                    out = -0.9
                rules.append((wfire, out))

        if not rules:
            return 10
        num = sum(w * o for w, o in rules)
        den = sum(w for w, _ in rules)
        u = num / den if den > 1e-8 else 0.0
        return continuous_to_action(u, self.deadband)

