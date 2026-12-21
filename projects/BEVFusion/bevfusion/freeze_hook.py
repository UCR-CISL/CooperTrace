"""Hook that freezes named sub-modules of the model during fine-tuning.

`requires_grad` is switched off once at the start of training. The frozen modules are put back into eval mode
before every training iteration, because the runner calls `model.train()` at the start of each epoch; this also
keeps the BatchNorm statistics fixed.
"""
from mmengine.hooks import Hook

from mmdet3d.registry import HOOKS


@HOOKS.register_module()
class FreezeModulesHook(Hook):
    """Args: modules (list[str]): attribute names of the sub-modules to freeze, e.g. ['pts_backbone']."""

    def __init__(self, modules):
        self.modules = modules

    def _resolve(self, runner):
        model = runner.model
        if hasattr(model, 'module'):
            model = model.module
        return [(n, getattr(model, n)) for n in self.modules
                if getattr(model, n, None) is not None]

    def before_train(self, runner):
        n_p = 0
        for name, m in self._resolve(runner):
            for p in m.parameters():
                p.requires_grad = False
                n_p += 1
        runner.logger.info(
            f'[FreezeModulesHook] froze {self.modules} ({n_p} params)')

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        for _, m in self._resolve(runner):
            m.eval()
