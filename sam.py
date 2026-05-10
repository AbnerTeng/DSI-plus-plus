import torch


class SAM:
    def __init__(self, params, base_optimizer_cls, rho: float = 0.05, **kwargs):
        self.param_groups = list(params)
        if not isinstance(self.param_groups[0], dict):
            self.param_groups = [{"params": self.param_groups}]
        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.rho = rho
        self._e_ws: list = []

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False):
        grad_norm = self._grad_norm()
        scale = self.rho / (grad_norm + 1e-12)
        self._e_ws = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    self._e_ws.append(None)
                    continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)
                self._e_ws.append(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False):
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                e_w = self._e_ws[idx]
                idx += 1
                if e_w is None:
                    continue
                p.sub_(e_w)
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    def step(self, closure):
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def zero_grad(self, set_to_none: bool = True):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict)

    def _grad_norm(self) -> torch.Tensor:
        shared_device = self.param_groups[0]["params"][0].device
        norms = [
            p.grad.norm(p=2).to(shared_device)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        return torch.stack(norms).norm(p=2)
