import math
import torch
from itertools import repeat

class RAMuon(torch.optim.Optimizer):
    """ RAMuon: Row-Adaptive Muon for Accelerating LLM Training.
    
    Arguments:
        muon_params: The parameters to be optimized by RAMuon.
        adamw_params: The parameters to be optimized by AdamW. Any parameters in `muon_params` which are
        {0, 1}-D or are detected as being the embed or lm_head will be optimized by AdamW as well.
        adamw_betas: The betas for the internal AdamW.
        adamw_eps: The epsilon for the internal AdamW.
    """

    def __init__(
        self,
        muon_params=None,
        lr=1e-3,
        wd=0.1,
        betas=(0.9, 0.95),
        gamma=1,
        eps=1e-8,
        ns_steps=6,
        adamw_params=None,
        adamw_betas=(0.9, 0.95),
        adamw_eps=1e-8,
    ):

        defaults = dict(
            lr=lr,
            wd=wd,
            betas=betas,
            gamma=gamma,
            eps=eps,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )

        params = list(muon_params)
        adamw_params = list(adamw_params) if adamw_params is not None else []
        params.extend(adamw_params)
        super().__init__(params, defaults)
        # Sort parameters into those for which we will use Muon, and those for which we will not
        for p in muon_params:
            # Use Muon for every parameter in muon_params which is >= 2D and doesn't look like an embedding or head layer
            assert p.ndim == 2, p.ndim
            self.state[p]["use_muon"] = True
        for p in adamw_params:
            # Do not use Muon for parameters in adamw_params
            self.state[p]["use_muon"] = False

    def adjust_lr_for_muon(self, lr, param_shape):
        A, B = param_shape[:2]
        # We adjust the learning rate and weight decay based on the size of the parameter matrix
        # as describted in the paper
        adjusted_ratio = 0.2 * math.sqrt(max(A, B))
        adjusted_lr = lr * adjusted_ratio
        return adjusted_lr

    def step(self, closure=None):
        """Perform a single optimization step.

        Args:
            closure (Callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:

            ############################
            #           RAMuon           #
            ############################

            params = [p for p in group["params"] if self.state[p]["use_muon"]]
            lr = group["lr"]
            wd = group["wd"]
            beta1, beta2 = group["betas"]
            gamma = group["gamma"]
            eps = group["eps"]

            for p in params:
                g = p.grad
                if g is None:
                    continue

                original_shape = g.shape
                if g.ndim > 2:
                    g = g.view(g.size(0), -1)

                state = self.state[p]

                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(g)
                    state["exp_avg_sq"] = torch.zeros(g.size(0), 1, device=g.device, dtype=g.dtype)
                    state["exp_avg_sq_ortho"] = torch.tensor(0.0, device=g.device, dtype=g.dtype)

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg_sq_ortho = state["exp_avg_sq_ortho"]

                exp_avg.lerp_(g, 1 - beta1)

                ################ RAMuon added ###################
                v_mean = exp_avg.pow(2).mean(dim=-1, keepdim=True)
                exp_avg_sq.lerp_(v_mean, 1 - beta2)
                U_precond = exp_avg / (exp_avg_sq.sqrt() + eps)
                #################################################

                O = PolarExpress(U_precond, steps=group["ns_steps"]).to(g.dtype)

                ################ RAMuon added ###################
                exp_avg_sq_ortho.lerp_(torch.norm(O) ** 2, 1 - beta2)
                m, n = O.shape
                Update_matrix = O * gamma * math.sqrt(max(m, n)) / (exp_avg_sq_ortho.sqrt() + eps)
                #################################################

                if len(original_shape) > 2:
                    Update_matrix = Update_matrix.view(original_shape)


                adjusted_lr = self.adjust_lr_for_muon(lr, p.shape)


                if wd > 0:
                    p.data.mul_(1 - lr * wd)

                p.data.add_(Update_matrix, alpha=-adjusted_lr)


            ############################
            #       AdamW backup       #
            ############################

            params = [p for p in group["params"] if not self.state[p]["use_muon"]]
            adamw_lr = group['lr']
            b1, b2 = group["adamw_betas"]


            for p in params:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if "adamw_step" not in state:
                    state["adamw_step"] = 0
                    state["moment1"] = torch.zeros_like(g)
                    state["moment2"] = torch.zeros_like(g)
                state["adamw_step"] += 1
                adamw_step = state["adamw_step"]
                buf1 = state["moment1"]
                buf2 = state["moment2"]
                buf1.lerp_(g, 1 - b1)
                buf2.lerp_(g.square(), 1 - b2)

                bc1 = 1 - b1 ** adamw_step
                bc2 = 1 - b2 ** adamw_step

                adamw_denom = buf2.sqrt().div_(math.sqrt(bc2)).add_(group["adamw_eps"])
                adamw_step_size = adamw_lr / bc1

                if group["wd"] > 0:
                    p.data.mul_(1 - adamw_lr * group["wd"])
                p.data.addcdiv_(buf1, adamw_denom, value=-adamw_step_size)

        return loss

#@torch.compile
def zeropower_via_newtonschulz5(G, steps):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert len(G.shape) == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    # Ensure spectral norm is at most 1
    X = X / (X.norm() + 1e-7)
    # Perform the NS iterations

    for _ in range(steps):
        A = X @ X.T
        B = (
            b * A + c * A @ A
        )  # adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X

    if G.size(0) > G.size(1):
        X = X.T

    return X.to(G.dtype)



coeffs_list = [
(8.28721201814563,-23.595886519098837, 17.300387312530933),
(4.107059111542203,-2.9478499167379106, 0.5448431082926601),
(3.9486908534822946,-2.908902115962949, 0.5518191394370137),
(3.3184196573706015,-2.488488024314874, 0.51004894012372),
(2.300652019954817,-1.6689039845747493, 0.4188073119525673),
(1.891301407787398,-1.2679958271945868, 0.37680408948524835),
(1.8750014808534479,-1.2500016453999487, 0.3750001645474248),
(1.875,-1.25, 0.375), # subsequent coeffs equal this numerically
]
# safety factor for numerical stability (but exclude last polynomial)
coeffs_list = [(a / 1.01, b / 1.01**3, c / 1.01**5)
               for (a, b, c) in coeffs_list[:-1]] + [coeffs_list[-1]]

#@torch.compile
def PolarExpress(G: torch.Tensor, steps: int) -> torch.Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()  # for speed
    if G.size(-2) > G.size(-1): X = X.mT  # this reduces FLOPs
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
    hs = coeffs_list[:steps] + list(
        repeat(coeffs_list[-1], steps - len(coeffs_list)))
    for a, b, c in hs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X  # X <- aX + bX^3 + cX^5
    if G.size(-2) > G.size(-1): X = X.mT
    return X
