import math

class RunningStats:
    """Tracks loss moving statistics and success rate for adaptive noise scaling."""
    
    def __init__(self, beta: float = 0.95) -> None:
        self.beta = beta
        self.mean = None
        self.var = None
        self.success_rate = 0.20
        self.noise_scale_factor = 1.0

    def update(self, loss: float, is_success: bool) -> tuple[float, float]:
        if self.mean is None:
            self.mean = loss
            self.var = 1e-4
        else:
            diff = loss - self.mean
            self.mean = (1.0 - self.beta) * self.mean + self.beta * loss
            self.var = (1.0 - self.beta) * self.var + self.beta * (diff ** 2)
            
        std = math.sqrt(max(self.var, 1e-4))
        
        # 1/5th success rule adaptation
        alpha_succ = 0.05
        self.success_rate = (1.0 - alpha_succ) * self.success_rate + alpha_succ * float(is_success)
        if self.success_rate > 0.20:
            self.noise_scale_factor = min(self.noise_scale_factor * 1.1, 2.0)
        else:
            self.noise_scale_factor = max(self.noise_scale_factor * 0.9, 0.1)
            
        return self.mean, std
