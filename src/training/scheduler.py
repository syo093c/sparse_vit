"""
L0 Annealing Scheduler.

From the paper: "We anneal the L0 from fully dense to the target L0
throughout training."
"""

import math
from typing import Optional


class L0AnnealScheduler:
    """
    L0 Annealing Scheduler.

    Anneals the L0 fraction from 1.0 (fully dense) to target_l0 over
    the first `anneal_frac` of training steps.

    From the paper: The L0 is annealed linearly over the first 50% of
    training (anneal_frac=0.5).

    Args:
        target_l0: Target L0 fraction (e.g., 0.01 for 1% non-zero weights)
        total_steps: Total number of training steps
        anneal_frac: Fraction of training to anneal over (default 0.5)
        warmup_steps: Number of warmup steps before annealing starts
    """

    def __init__(
        self,
        target_l0: float = 0.01,
        total_steps: int = 10000,
        anneal_frac: float = 0.5,
        warmup_steps: int = 0,
    ):
        self.target_l0 = target_l0
        self.total_steps = total_steps
        self.anneal_frac = anneal_frac
        self.warmup_steps = warmup_steps

        # Compute anneal end step
        self.anneal_end_step = int(total_steps * anneal_frac)

    def get_l0_frac(self, step: int) -> float:
        """
        Get the L0 fraction for the current step.

        Args:
            step: Current training step

        Returns:
            L0 fraction (fraction of weights to keep)
        """
        # During warmup, stay fully dense
        if step < self.warmup_steps:
            return 1.0

        # Adjust step for warmup
        adjusted_step = step - self.warmup_steps
        adjusted_anneal_end = self.anneal_end_step - self.warmup_steps

        # After annealing, stay at target
        if adjusted_step >= adjusted_anneal_end:
            return self.target_l0

        # Linear annealing from 1.0 to target_l0
        progress = adjusted_step / adjusted_anneal_end
        l0_frac = 1.0 - (1.0 - self.target_l0) * progress

        return l0_frac

    def get_lr_multiplier(self, step: int) -> float:
        """
        Get learning rate multiplier based on L0 fraction.

        From the paper: "Our lr schedule is defined by the product of a
        normal warmup-decay schedule, and a factor of 1/sqrt(L0), as we
        find smaller L0 requires larger lrs."

        Args:
            step: Current training step

        Returns:
            Learning rate multiplier
        """
        l0_frac = self.get_l0_frac(step)
        # Avoid division by zero
        return 1.0 / math.sqrt(max(l0_frac, 1e-6))


class SharkfinLRScheduler:
    """
    Sharkfin LR Scheduler combining warmup, decay, and L0-based scaling.

    From the paper: The lr schedule combines:
    1. Linear warmup
    2. Cosine decay
    3. 1/sqrt(L0) scaling factor

    Args:
        optimizer: PyTorch optimizer
        total_steps: Total training steps
        warmup_steps: Warmup steps
        min_lr: Minimum learning rate
        l0_scheduler: L0 annealing scheduler
    """

    def __init__(
        self,
        base_lr: float,
        total_steps: int,
        warmup_steps: int,
        min_lr: float = 1e-6,
        l0_scheduler: Optional[L0AnnealScheduler] = None,
    ):
        self.base_lr = base_lr
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
        self.l0_scheduler = l0_scheduler

    def get_lr(self, step: int) -> float:
        """
        Get learning rate for current step.

        Args:
            step: Current training step

        Returns:
            Learning rate
        """
        # Warmup phase
        if step < self.warmup_steps:
            warmup_factor = step / max(1, self.warmup_steps)
            lr = self.base_lr * warmup_factor
        else:
            # Cosine decay phase
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(1.0, progress)
            cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr = self.min_lr + (self.base_lr - self.min_lr) * cosine_factor

        # Apply L0-based scaling
        if self.l0_scheduler is not None:
            lr_mult = self.l0_scheduler.get_lr_multiplier(step)
            # Clamp the multiplier to avoid extreme values
            lr_mult = min(lr_mult, 10.0)
            lr = lr * lr_mult

        return lr
