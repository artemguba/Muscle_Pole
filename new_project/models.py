import numpy as np

class SimpleAdaptedMuscle:
    PARAMETER_SETS = {
        'set1': {'tau_c': 0.014, 'tau_1': 0.0077, 'm': 2.5, 'k': 0.75, 'A': 0.0074},
        'set2': {'tau_c': 0.008, 'tau_1': 0.01, 'm': 2.5, 'k': 0.75, 'A': 0.0074},
        'set3': {'tau_c': 0.0057, 'tau_1': 0.008, 'm': 2.5, 'k': 0.75, 'A': 0.0074},
    }

    def __init__(self, parameter_set='set1', **kwargs):
        params = self.PARAMETER_SETS[parameter_set]
        self.tau_c = params['tau_c']
        self.tau_1 = params['tau_1']
        self.m = params['m']
        self.k = params['k']
        # Параметры масштаба и чувствительности можно менять на лету
        self.A_base = float(params['A'])
        self.N = int(kwargs.get('N', 100))
        self.A = self.A_base * self.N
        self.w = float(kwargs.get('w', 0.5))
        
        self.Cn = 0.0
        self.F = 0.0
        self.x = 0.0
        self.activation = 0.0

    def reset(self):
        self.Cn = 0.0
        self.F = 0.0
        self.x = 0.0
        self.activation = 0.0

    def set_strength(self, *, N: int | None = None, w: float | None = None) -> None:
        """Обновить масштаб силы (N) и/или чувствительность к u (w)."""
        if N is not None:
            self.N = int(max(1, N))
            self.A = self.A_base * self.N
        if w is not None:
            self.w = float(w)

    def step(self, dt: float, u: float) -> float:
        dCn_dt = self.w * u - self.Cn / self.tau_c
        self.Cn += dt * dCn_dt
        self.Cn = max(float(np.real(self.Cn)), 0.0)
        
        if self.Cn > 1e-10:
            base = self.Cn ** self.m
            base = float(np.real(base))
            denom = base + (self.k ** self.m)
            self.x = base / denom
        else:
            self.x = 0.0
            
        self.x = float(np.real(self.x))
        self.x = max(0.0, min(self.x, 1.0))
        
        dF_dt = self.A * self.x - self.F / self.tau_1
        self.F += dt * dF_dt
        self.F = float(np.real(self.F))
        
        self.activation = self.x
        return self.F