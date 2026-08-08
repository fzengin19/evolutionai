import json
from pathlib import Path

import torch


torch.set_grad_enabled(False)

STATES = 8
DIM = 48
TRAIN_STEPS = 64
TEST_STEPS = 200
FAILURE_THRESHOLD = 0.15
SEEDS = [0, 1, 2]


def cycle_states() -> torch.Tensor:
    return torch.eye(STATES)


def target_for_step(states: torch.Tensor, step: int) -> torch.Tensor:
    return states[(step + 1) % STATES]


def cap_row_norms_(matrix: torch.Tensor, cap: float) -> None:
    """Cap row norms without inflating small rows."""
    row_norms = matrix.norm(2, dim=1, keepdim=True).clamp_min(1e-8)
    scale = torch.clamp(cap / row_norms, max=1.0)
    matrix.mul_(scale)


def make_target_code(states: torch.Tensor, dim: int, active: float = 0.85) -> torch.Tensor:
    codes = torch.zeros(STATES, dim)
    codes[:, :STATES] = states * active
    return codes


def mse_output(output: torch.Tensor, target: torch.Tensor) -> float:
    return torch.mean((output[:STATES] - target) ** 2).item()


class DfaEligibilityPool:
    """V11 local plasticity with corrected synaptic row cap."""

    def __init__(self, seed: int, dim: int = DIM):
        torch.manual_seed(seed)
        self.dim = dim
        self.eta = 0.06
        self.alpha = 0.04
        self.gamma = 0.80
        self.beta = 0.98
        self.row_cap = 0.90
        self.W = torch.randn(dim, dim) * 0.05
        cap_row_norms_(self.W, self.row_cap)
        self.U = torch.randn(dim, STATES) * 0.5
        self.E = torch.randn(dim, STATES) * 0.5
        self.h = torch.zeros(dim)
        self.S = torch.zeros(dim, dim)
        self.firing_ema = torch.zeros(dim)
        self.boredom_ema = torch.zeros(dim)
        self.firing_target = 0.35

    def step(self, x: torch.Tensor, target: torch.Tensor | None, update: bool) -> float:
        h_prev = self.h.clone()
        self.h = torch.tanh(self.W @ h_prev + self.U @ x)
        self.S = self.gamma * self.S + torch.outer(self.h, h_prev)

        self.firing_ema = self.beta * self.firing_ema + (1 - self.beta) * torch.abs(self.h)
        firing_penalty = (self.firing_ema - self.firing_target) ** 2
        self.boredom_ema = self.beta * self.boredom_ema + (1 - self.beta) * torch.abs(self.h - h_prev)
        boredom_penalty = torch.clamp(0.04 - self.boredom_ema, min=0.0) ** 2

        if target is None:
            return 0.0

        output_error = target - self.h[:STATES]
        task_error = torch.mean(output_error ** 2).item()
        error_signal = torch.zeros(self.dim)
        error_signal[:STATES] = output_error
        error_signal[STATES:] = self.E[STATES:] @ output_error
        hormone = (
            task_error
            + 0.4 * torch.mean(firing_penalty).item()
            + 0.4 * torch.mean(boredom_penalty).item()
        )

        if update:
            gated_trace = error_signal.unsqueeze(1) * self.S
            delta_w = self.eta * hormone * (gated_trace - self.alpha * self.W)
            self.W.add_(delta_w)
            cap_row_norms_(self.W, self.row_cap)
        return task_error

    def train(self, states: torch.Tensor, epochs: int = 3000) -> float:
        inputs = [states[0]] + [torch.zeros(STATES) for _ in range(TRAIN_STEPS - 1)]
        self.h.zero_()
        last_error = 0.0
        for _epoch in range(epochs):
            self.S.zero_()
            total = 0.0
            for step, x in enumerate(inputs):
                total += self.step(x, target_for_step(states, step), update=True)
            last_error = total / TRAIN_STEPS
        return last_error


class PredictiveDeltaPool:
    """Local predictive-coding-like delta rule with no BPTT."""

    def __init__(self, seed: int, dim: int = DIM):
        torch.manual_seed(seed)
        self.dim = dim
        self.eta = 0.08
        self.row_cap = 1.25
        self.W = torch.randn(dim, dim) * 0.03
        self.U = torch.randn(dim, STATES) * 0.03
        self.h = torch.zeros(dim)

    def step(self, x: torch.Tensor, desired_code: torch.Tensor | None, update: bool) -> float:
        h_prev = self.h.clone()
        self.h = torch.tanh(self.W @ h_prev + self.U @ x)
        if desired_code is None:
            return 0.0

        error = desired_code - self.h
        if update:
            self.W.add_(self.eta * torch.outer(error, h_prev))
            if torch.any(x != 0):
                self.U.add_(self.eta * torch.outer(error, x))
            cap_row_norms_(self.W, self.row_cap)
            cap_row_norms_(self.U, self.row_cap)
        return torch.mean((self.h[:STATES] - desired_code[:STATES]) ** 2).item()

    def train(self, states: torch.Tensor, epochs: int = 3000) -> float:
        codes = make_target_code(states, self.dim)
        inputs = [states[0]] + [torch.zeros(STATES) for _ in range(TRAIN_STEPS - 1)]
        self.h.zero_()
        last_error = 0.0
        for _epoch in range(epochs):
            total = 0.0
            for step, x in enumerate(inputs):
                target_idx = (step + 1) % STATES
                total += self.step(x, codes[target_idx], update=True)
            last_error = total / TRAIN_STEPS
        return last_error


class EvolutionStrategyPool:
    """Zeroth-order evolutionary search over W and U."""

    def __init__(self, seed: int, dim: int = DIM):
        self.seed = seed
        torch.manual_seed(seed)
        self.dim = dim
        self.row_cap = 1.30
        self.W = torch.randn(dim, dim) * 0.03
        self.U = torch.randn(dim, STATES) * 0.03
        self.h = torch.zeros(dim)

    def project_params(self, W: torch.Tensor, U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        W = W.clone()
        U = U.clone()
        cap_row_norms_(W, self.row_cap)
        cap_row_norms_(U, self.row_cap)
        return W, U

    def clone_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.W.clone(), self.U.clone()

    def set_params(self, W: torch.Tensor, U: torch.Tensor) -> None:
        self.W, self.U = self.project_params(W, U)

    def rollout_loss(self, states: torch.Tensor, W: torch.Tensor, U: torch.Tensor) -> float:
        h = torch.zeros(self.dim)
        loss = 0.0
        for step in range(TRAIN_STEPS):
            x = states[0] if step == 0 else torch.zeros(STATES)
            h = torch.tanh(W @ h + U @ x)
            loss += torch.mean((h[:STATES] - target_for_step(states, step)) ** 2).item()
        return loss / TRAIN_STEPS

    def train(self, states: torch.Tensor, iterations: int = 600, population: int = 12) -> float:
        generator = torch.Generator().manual_seed(self.seed + 10_000)
        sigma = 0.04
        lr = 0.08
        best_loss = self.rollout_loss(states, self.W, self.U)
        for iteration in range(iterations):
            noises_w = []
            noises_u = []
            rewards = []
            for _ in range(population):
                noise_w = torch.randn(self.W.shape, generator=generator) * sigma
                noise_u = torch.randn(self.U.shape, generator=generator) * sigma
                cand_w, cand_u = self.project_params(self.W + noise_w, self.U + noise_u)
                loss = self.rollout_loss(states, cand_w, cand_u)
                noises_w.append(noise_w)
                noises_u.append(noise_u)
                rewards.append(-loss)
                if loss < best_loss:
                    best_loss = loss
                    self.set_params(cand_w, cand_u)

            reward_t = torch.tensor(rewards)
            reward_t = (reward_t - reward_t.mean()) / (reward_t.std().clamp_min(1e-6))
            grad_w = sum(r.item() * n for r, n in zip(reward_t, noises_w)) / (population * sigma)
            grad_u = sum(r.item() * n for r, n in zip(reward_t, noises_u)) / (population * sigma)
            self.set_params(self.W + lr * grad_w, self.U + lr * grad_u)
            if iteration in {199, 399}:
                sigma *= 0.7
                lr *= 0.7
        return best_loss

    def step(self, x: torch.Tensor, target: torch.Tensor | None = None, update: bool = False) -> float:
        self.h = torch.tanh(self.W @ self.h + self.U @ x)
        return 0.0


class BioConstrainedEvolutionPool(EvolutionStrategyPool):
    """Evolutionary search with Dale-style E/I signs and short-term depression."""

    def __init__(self, seed: int, dim: int = DIM):
        super().__init__(seed, dim)
        generator = torch.Generator().manual_seed(seed + 30_000)
        signs = torch.ones(dim)
        inhibitory_count = max(1, dim // 5)
        inhibitory_idx = torch.randperm(dim, generator=generator)[:inhibitory_count]
        signs[inhibitory_idx] = -1.0
        self.column_sign = signs
        self.recovery = 0.10
        self.use = 0.18
        self.dep_floor = 0.20
        self.dep = torch.ones(dim)
        self.set_params(self.W, self.U)

    def project_params(self, W: torch.Tensor, U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        W = W.abs() * self.column_sign.unsqueeze(0)
        U = U.clone()
        cap_row_norms_(W, self.row_cap)
        cap_row_norms_(U, self.row_cap)
        return W, U

    def _bio_step(
        self,
        h: torch.Tensor,
        dep: torch.Tensor,
        x: torch.Tensor,
        W: torch.Tensor,
        U: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        effective_w = W * dep.unsqueeze(0)
        new_h = torch.tanh(effective_w @ h + U @ x)
        new_dep = dep + self.recovery * (1.0 - dep) - self.use * torch.abs(h)
        new_dep = torch.clamp(new_dep, min=self.dep_floor, max=1.0)
        return new_h, new_dep

    def rollout_loss(self, states: torch.Tensor, W: torch.Tensor, U: torch.Tensor) -> float:
        h = torch.zeros(self.dim)
        dep = torch.ones(self.dim)
        loss = 0.0
        for step in range(TRAIN_STEPS):
            x = states[0] if step == 0 else torch.zeros(STATES)
            h, dep = self._bio_step(h, dep, x, W, U)
            loss += torch.mean((h[:STATES] - target_for_step(states, step)) ** 2).item()
        return loss / TRAIN_STEPS

    def step(self, x: torch.Tensor, target: torch.Tensor | None = None, update: bool = False) -> float:
        self.h, self.dep = self._bio_step(self.h, self.dep, x, self.W, self.U)
        return 0.0


def evaluate(pool, states: torch.Tensor, seed: int) -> dict:
    generator = torch.Generator().manual_seed(seed + 20_000)
    pool.h = torch.zeros(pool.dim)
    if hasattr(pool, "dep"):
        pool.dep = torch.ones(pool.dim)
    noisy_a = states[0] + torch.randn(STATES, generator=generator) * 0.2
    noisy_a = noisy_a / noisy_a.norm().clamp_min(1e-8)

    errors = []
    for step in range(TEST_STEPS):
        x = noisy_a if step == 0 else torch.zeros(STATES)
        target = target_for_step(states, step)
        pool.step(x, None, update=False)
        errors.append(mse_output(pool.h, target))

    measured = errors[6:]
    failures = sum(err > FAILURE_THRESHOLD for err in measured)
    return {
        "failure_count": int(failures),
        "failure_denominator": len(measured),
        "failure_rate": float(failures / len(measured)),
        "max_error": float(max(measured)),
        "mean_error": float(sum(measured) / len(measured)),
        "final_abs_mean": float(pool.h[:STATES].abs().mean().item()),
        "step20_error": float(errors[20]),
        "step60_error": float(errors[60]),
        "step199_error": float(errors[199]),
    }


def run_arm(name: str, cls, states: torch.Tensor, seed: int) -> dict:
    pool = cls(seed)
    train_error = pool.train(states)
    test = evaluate(pool, states, seed)
    return {"arm": name, "seed": seed, "train_error": float(train_error), **test}


def summarize(rows: list[dict]) -> dict:
    arms = sorted({row["arm"] for row in rows})
    summary = {}
    for arm in arms:
        arm_rows = [row for row in rows if row["arm"] == arm]
        summary[arm] = {}
        for key in ["train_error", "failure_rate", "max_error", "mean_error", "final_abs_mean"]:
            vals = torch.tensor([row[key] for row in arm_rows], dtype=torch.float32)
            summary[arm][f"{key}_mean"] = float(vals.mean().item())
            summary[arm][f"{key}_std"] = float(vals.std(unbiased=False).item())
    return summary


def main() -> None:
    states = cycle_states()
    arms = [
        ("dfa_trace_row_cap", DfaEligibilityPool),
        ("predictive_delta", PredictiveDeltaPool),
        ("evolution_strategy", EvolutionStrategyPool),
        ("bio_ei_depression_es", BioConstrainedEvolutionPool),
    ]
    rows = []
    for seed in SEEDS:
        print(f"\nseed={seed}")
        for name, cls in arms:
            row = run_arm(name, cls, states, seed)
            rows.append(row)
            print(
                f"  {name:20s} train={row['train_error']:.4f} "
                f"fail={row['failure_count']}/{row['failure_denominator']} "
                f"mean_err={row['mean_error']:.4f} max_err={row['max_error']:.4f}"
            )

    output = {
        "experiment": "neuromodulated_attractor_pool_v12_comparison",
        "stress_test": {
            "states": STATES,
            "train_steps": TRAIN_STEPS,
            "test_steps": TEST_STEPS,
            "failure_threshold": FAILURE_THRESHOLD,
            "post_locking_skip_steps": 6,
        },
        "rows": rows,
        "summary": summarize(rows),
    }
    result_path = Path(__file__).resolve().parents[1] / "results" / "v12_comparison.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nwrote {result_path}")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
