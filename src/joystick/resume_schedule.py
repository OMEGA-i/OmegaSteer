"""Persisted cosine extension anchored at the restored optimizer learning rate."""
import math


def install():
    from motionbricks.motionlib.train.scheduler import WarmupCosineScheduler
    if getattr(WarmupCosineScheduler, '_joystick_anchored', False):
        return
    original = WarmupCosineScheduler.get_lr

    def get_lr(self):
        if not hasattr(self, 'joystick_anchor_step'):
            return original(self)
        progress = min(1., max(0., (self.last_epoch - self.joystick_anchor_step) /
                              max(1, self.num_training_steps - self.joystick_anchor_step)))
        return [self.final_lr + (lr - self.final_lr) * (1 + math.cos(math.pi * progress)) / 2
                for lr in self.joystick_anchor_lrs]

    WarmupCosineScheduler.get_lr = get_lr
    WarmupCosineScheduler._joystick_anchored = True
