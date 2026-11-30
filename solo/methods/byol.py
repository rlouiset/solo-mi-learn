# Copyright 2023 solo-learn development team.
import copy
import math
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies
# or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
# PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
# FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

from typing import Any, Dict, List, Sequence, Tuple
from scipy.stats import shapiro

import numpy as np
import omegaconf
import torch
import torch.nn as nn
import torch.nn.functional as F
from solo.losses.byol import byol_loss_func
from solo.losses.robyol import uniform_loss_func, align_loss_func
from solo.methods.base import BaseMomentumMethod
from solo.utils.momentum import initialize_momentum_params

from scipy.stats import anderson, normaltest
import math
import copy

import torch.nn.init as init

def kaiming_init(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
        if module.bias is not None:
            init.zeros_(module.bias)

class BYOL(BaseMomentumMethod):
    def __init__(self, cfg: omegaconf.DictConfig):
        """Implements BYOL (https://arxiv.org/abs/2006.07733).

        Extra cfg settings:
            method_kwargs:
                proj_output_dim (int): number of dimensions of projected features.
                proj_hidden_dim (int): number of neurons of the hidden layers of the projector.
                pred_hidden_dim (int): number of neurons of the hidden layers of the predictor.
        """

        super().__init__(cfg)

        proj_hidden_dim: int = cfg.method_kwargs.proj_hidden_dim
        proj_output_dim: int = cfg.method_kwargs.proj_output_dim
        pred_hidden_dim: int = cfg.method_kwargs.pred_hidden_dim

        # projector
        self.projector = nn.Sequential(
            nn.Linear(self.features_dim, proj_hidden_dim),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.ReLU(),
            nn.Linear(proj_hidden_dim, proj_output_dim),
        )

        # momentum projector
        self.momentum_projector = nn.Sequential(
            nn.Linear(self.features_dim, proj_hidden_dim),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.ReLU(),
            nn.Linear(proj_hidden_dim, proj_output_dim),
        )
        initialize_momentum_params(self.projector, self.momentum_projector)

        #self.momentum_backbone.apply(kaiming_init)
        #self.projector.apply(kaiming_init)

        # predictor
        self.predictor = nn.Sequential(
            nn.Linear(proj_output_dim, pred_hidden_dim),
            nn.BatchNorm1d(pred_hidden_dim),
            nn.ReLU(),
            nn.Linear(pred_hidden_dim, proj_output_dim),
        )

    @staticmethod
    def add_and_assert_specific_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
        """Adds method specific default values/checks for config.

        Args:
            cfg (omegaconf.DictConfig): DictConfig object.

        Returns:
            omegaconf.DictConfig: same as the argument, used to avoid errors.
        """

        cfg = super(BYOL, BYOL).add_and_assert_specific_cfg(cfg)

        assert not omegaconf.OmegaConf.is_missing(cfg, "method_kwargs.proj_hidden_dim")
        assert not omegaconf.OmegaConf.is_missing(cfg, "method_kwargs.proj_output_dim")
        assert not omegaconf.OmegaConf.is_missing(cfg, "method_kwargs.pred_hidden_dim")

        return cfg

    @property
    def learnable_params(self) -> List[dict]:
        """Adds projector and predictor parameters to the parent's learnable parameters.

        Returns:
            List[dict]: list of learnable parameters.
        """

        extra_learnable_params = [
            {"name": "projector", "params": self.projector.parameters()},
            {"name": "predictor", "params": self.predictor.parameters()},
        ]
        return super().learnable_params + extra_learnable_params

    @property
    def momentum_pairs(self) -> List[Tuple[Any, Any]]:
        """Adds (projector, momentum_projector) to the parent's momentum pairs.

        Returns:
            List[Tuple[Any, Any]]: list of momentum pairs.
        """

        extra_momentum_pairs = [(self.projector, self.momentum_projector)]
        return super().momentum_pairs + extra_momentum_pairs

    def forward(self, X: torch.Tensor) -> Dict[str, Any]:
        """Performs forward pass of the online backbone, projector and predictor.

        Args:
            X (torch.Tensor): batch of images in tensor format.

        Returns:
            Dict[str, Any]: a dict containing the outputs of the parent and the projected features.
        """

        out = super().forward(X)
        z = self.projector(out["feats"])
        p = self.predictor(z)
        out.update({"z": z, "p": p})
        return out

    def multicrop_forward(self, X: torch.tensor) -> Dict[str, Any]:
        """Performs the forward pass for the multicrop views.

        Args:
            X (torch.Tensor): batch of images in tensor format.

        Returns:
            Dict[]: a dict containing the outputs of the parent
                and the projected features.
        """

        out = super().multicrop_forward(X)
        z = self.projector(out["feats"])
        p = self.predictor(z)
        out.update({"z": z, "p": p})
        return out

    @torch.no_grad()
    def momentum_forward(self, X: torch.Tensor) -> Dict:
        """Performs the forward pass of the momentum backbone and projector.

        Args:
            X (torch.Tensor): batch of images in tensor format.

        Returns:
            Dict[str, Any]: a dict containing the outputs of
                the parent and the momentum projected features.
        """

        out = super().momentum_forward(X)
        z = self.momentum_projector(out["feats"])
        out.update({"z": z})
        return out

class BYOL(BaseMomentumMethod):
    def __init__(self, cfg: omegaconf.DictConfig):
        """Implements BYOL (https://arxiv.org/abs/2006.07733).

        Extra cfg settings:
            method_kwargs:
                proj_output_dim (int): number of dimensions of projected features.
                proj_hidden_dim (int): number of neurons of the hidden layers of the projector.
                pred_hidden_dim (int): number of neurons of the hidden layers of the predictor.
        """

        super().__init__(cfg)

        proj_hidden_dim: int = cfg.method_kwargs.proj_hidden_dim
        proj_output_dim: int = cfg.method_kwargs.proj_output_dim
        pred_hidden_dim: int = cfg.method_kwargs.pred_hidden_dim

        # projector
        self.projector = nn.Sequential(
            nn.Linear(self.features_dim, proj_hidden_dim),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.ReLU(),
            nn.Linear(proj_hidden_dim, proj_output_dim),
        )

        # momentum projector
        self.momentum_projector = nn.Sequential(
            nn.Linear(self.features_dim, proj_hidden_dim),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.ReLU(),
            nn.Linear(proj_hidden_dim, proj_output_dim),
        )
        initialize_momentum_params(self.projector, self.momentum_projector)

        #self.momentum_backbone.apply(kaiming_init)
        #self.projector.apply(kaiming_init)

        # predictor
        self.predictor = nn.Sequential(
            nn.Linear(proj_output_dim, pred_hidden_dim),
            nn.BatchNorm1d(pred_hidden_dim),
            nn.ReLU(),
            nn.Linear(pred_hidden_dim, proj_output_dim),
        )

    @staticmethod
    def add_and_assert_specific_cfg(cfg: omegaconf.DictConfig) -> omegaconf.DictConfig:
        """Adds method specific default values/checks for config.

        Args:
            cfg (omegaconf.DictConfig): DictConfig object.

        Returns:
            omegaconf.DictConfig: same as the argument, used to avoid errors.
        """

        cfg = super(BYOL, BYOL).add_and_assert_specific_cfg(cfg)

        assert not omegaconf.OmegaConf.is_missing(cfg, "method_kwargs.proj_hidden_dim")
        assert not omegaconf.OmegaConf.is_missing(cfg, "method_kwargs.proj_output_dim")
        assert not omegaconf.OmegaConf.is_missing(cfg, "method_kwargs.pred_hidden_dim")

        return cfg

    @property
    def learnable_params(self) -> List[dict]:
        """Adds projector and predictor parameters to the parent's learnable parameters.

        Returns:
            List[dict]: list of learnable parameters.
        """

        extra_learnable_params = [
            {"name": "projector", "params": self.projector.parameters()},
            {"name": "predictor", "params": self.predictor.parameters()},
        ]
        return super().learnable_params + extra_learnable_params

    @property
    def momentum_pairs(self) -> List[Tuple[Any, Any]]:
        """Adds (projector, momentum_projector) to the parent's momentum pairs.

        Returns:
            List[Tuple[Any, Any]]: list of momentum pairs.
        """

        extra_momentum_pairs = [(self.projector, self.momentum_projector)]
        return super().momentum_pairs + extra_momentum_pairs

    def forward(self, X: torch.Tensor) -> Dict[str, Any]:
        """Performs forward pass of the online backbone, projector and predictor.

        Args:
            X (torch.Tensor): batch of images in tensor format.

        Returns:
            Dict[str, Any]: a dict containing the outputs of the parent and the projected features.
        """

        out = super().forward(X)
        z = self.projector(out["feats"])
        p = self.predictor(z)
        out.update({"z": z, "p": p})
        return out

    def multicrop_forward(self, X: torch.tensor) -> Dict[str, Any]:
        """Performs the forward pass for the multicrop views.

        Args:
            X (torch.Tensor): batch of images in tensor format.

        Returns:
            Dict[]: a dict containing the outputs of the parent
                and the projected features.
        """

        out = super().multicrop_forward(X)
        z = self.projector(out["feats"])
        p = self.predictor(z)
        out.update({"z": z, "p": p})
        return out

    @torch.no_grad()
    def momentum_forward(self, X: torch.Tensor) -> Dict:
        """Performs the forward pass of the momentum backbone and projector.

        Args:
            X (torch.Tensor): batch of images in tensor format.

        Returns:
            Dict[str, Any]: a dict containing the outputs of
                the parent and the momentum projected features.
        """

        out = super().momentum_forward(X)
        z = self.momentum_projector(out["feats"])
        out.update({"z": z})
        return out

    # =====================================================================
    # training_step
    # =====================================================================
    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        """BYOL training step with the diagnostics used in the paper.

        Every step (cheap):      entropies, alignments, cross-prediction, uniformity
                                 (MI dynamics, Sec. 4 / 6).
        Every diag_every steps:  drift-matrix decomposition of the teacher step (Sec. 5):
                                 Delta = E[Delta] + M (Z - mu) + xi,  M = Cov(Delta, Z) Sigma^{-1}.
                                 Logs tr M (no squeeze iff >= 0), log|det(I+M)|, squeeze/stretch
                                 rates, and the exact covariance identity as a sanity check.

        Set `self.predictor_free = True` to train BYOL without predictor (Prop. 2 runs).
        """
        out = super().training_step(batch, batch_idx)
        class_loss = out["loss"]
        Z = out["z"]
        P = out["p"]
        Z_momentum = out["momentum_z"]
        predictor_free = getattr(self, "predictor_free", False)

        # ------- BYOL loss -------
        neg_cos_sim = 0
        for v1 in range(self.num_large_crops):
            for v2 in np.delete(range(self.num_crops), v1):
                online = Z[v2] if predictor_free else P[v2]
                neg_cos_sim += byol_loss_func(online, Z_momentum[v1])

        metrics = {"train_neg_cos_sim": neg_cos_sim}

        # =================================================================
        # EVERY STEP: cheap diagnostics (MI dynamics)
        # =================================================================
        # autocast OFF: otherwise matmuls / cdist silently run in fp16 despite .float()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False), full_fp32():
            z0 = F.normalize(Z[0].float(), dim=-1)  # student, view 1
            z1 = F.normalize(Z[1].float(), dim=-1)  # student, view 2
            zm0 = F.normalize(Z_momentum[0].float(), dim=-1)  # teacher, view 1
            zm1 = F.normalize(Z_momentum[1].float(), dim=-1)  # teacher, view 2
            p0 = F.normalize(P[0].float(), dim=-1)  # predictor, view 1
            p1 = F.normalize(P[1].float(), dim=-1)  # predictor, view 2

            # entropies (KDE)
            metrics["h_teacher"] = (kde_entropy(zm0) + kde_entropy(zm1)) / 2
            metrics["h_student"] = (kde_entropy(z0) + kde_entropy(z1)) / 2
            metrics["h_predictor"] = (kde_entropy(p0) + kde_entropy(p1)) / 2

            # alignment = H(Z|X) proxy: E||z(v1) - z(v2)||^2 / 2
            metrics["teacher_alignment"] = (zm0 - zm1).pow(2).sum(1).mean() / 2
            metrics["student_alignment"] = (z0 - z1).pow(2).sum(1).mean() / 2
            metrics["predictor_alignment"] = (p0 - p1).pow(2).sum(1).mean() / 2

            # teacher-student cross-prediction MSE (= BYOL loss up to constants)
            metrics["cross_prediction_mse"] = (
                                                      (zm1 - p0).pow(2).sum(1).mean() + (zm0 - p1).pow(2).sum(
                                                  1).mean()
                                              ) / 2

            # uniformity (entropy surrogate)
            metrics["train_student_uniformity"] = (uniform_loss_func(z0) + uniform_loss_func(z1)) / 2
            metrics["train_teacher_uniformity"] = (uniform_loss_func(zm0) + uniform_loss_func(zm1)) / 2
            metrics["train_predictor_uniformity"] = (uniform_loss_func(p0) + uniform_loss_func(p1)) / 2

        # =================================================================
        # EVERY N STEPS: teacher-step diagnostics (forwards through network copies)
        # =================================================================
        diag_every = getattr(self, "diag_every", 20)
        if batch_idx % diag_every == 0:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False), full_fp32():
                # actual EMA coefficient (solo-learn schedules tau, e.g. 0.99 -> 0.999)
                updater = getattr(self, "momentum_updater", None)
                tau = float(getattr(updater, "cur_tau", 0.99))
                c = 1.0 - tau
                metrics["tau_current"] = tau

                # All diagnostic forwards run on COPIES of the networks, so the live student's
                # BatchNorm buffers (saved by autograd for the backward pass) are never modified.
                #   t = 1 -> teacher,  t = 0 -> student,  t = tau -> next teacher
                def forward_copy(t, X):
                    bb = interpolate_network(self.backbone, self.momentum_backbone, t)
                    prj = interpolate_network(self.projector, self.momentum_projector, t)
                    z = F.normalize(prj(bb(X)), dim=-1)
                    del bb, prj
                    return z

                drift_z, drift_d, step_sizes, rel_errs = [], [], [], []
                for v in range(2):  # both views; each view is a separate crop
                    X_crop = batch[1][v].float()  # same crop for all forwards
                    zt = forward_copy(1.0, X_crop)  # teacher
                    zs = forward_copy(0.0, X_crop)  # student
                    z_next = forward_copy(tau, X_crop)  # actual next teacher
                    delta = z_next - zt  # FULL teacher step (not tangential)

                    drift_z.append(zt)
                    drift_d.append(delta)
                    push_buffer(self, "_drift_buffer", zt, delta)

                    # first-order EMA picture (Delta ~ c * eta), reported for honesty
                    eta_v = zs - (zs * zt).sum(-1, keepdim=True) * zt
                    z_pred = F.normalize(zt + c * eta_v, dim=-1)
                    step = torch.norm(delta, dim=1).mean()
                    step_sizes.append(step)
                    rel_errs.append(torch.norm(z_next - z_pred, dim=1).mean() / (step + 1e-12))

                metrics["a1_step_size"] = torch.stack(step_sizes).mean()
                metrics["a1_rel_err"] = torch.stack(rel_errs).mean()  # ~0 good, ~1 useless

                # (a) exact covariance identity on the current step (consistent teacher state)
                for k, val in drift_stats(torch.cat(drift_z), torch.cat(drift_d)).items():
                    metrics[f"drift_batch_{k}"] = val

                # (b) stable estimate of the drift matrix M on the rolling ~10k buffer
                buf = getattr(self, "_drift_buffer", [])
                n_buf = sum(b[0].shape[0] for b in buf)
                if n_buf >= 0.9 * getattr(self, "r2_samples", 10240):
                    s = drift_stats(torch.cat([b[0] for b in buf]), torch.cat([b[1] for b in buf]))
                    metrics["trM"] = s["trM"]
                    metrics["trM_over_c"] = s["trM"] / c  # comparable across tau values
                    metrics["logdetA"] = s["logdetA"]
                    metrics["squeeze"] = s["squeeze"]
                    metrics["stretch"] = s["stretch"]

        self.log_dict(metrics, on_epoch=True, sync_dist=False)
        return neg_cos_sim + class_loss

# =====================================================================
# Module-level helpers (define once, outside the class)
# =====================================================================
import copy
import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

@contextmanager
def full_fp32():
    """Disable TF32 (on by default for convolutions on A100/H100) during diagnostics only."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old

def kde_entropy(z, sigma=1.0):
    """KDE (resubstitution) entropy estimate on l2-normalized representations.
    H(Z) ~ -1/N sum_i log( 1/(N-1) sum_{j != i} exp(-||z_i - z_j||^2 / (2 sigma^2)) )
    """
    z = z.float()
    dists_sq = torch.cdist(z, z, p=2).pow(2)
    B = z.shape[0]
    mask = ~torch.eye(B, dtype=torch.bool, device=z.device)
    log_density = torch.logsumexp(
        -dists_sq[mask].view(B, B - 1) / (2 * sigma ** 2), dim=1
    ) - math.log(B - 1)
    return -log_density.mean()

def drift_stats(z, delta, ridge=1e-3):
    """Drift-matrix decomposition of the teacher step.
    z: (n, d) teacher outputs, delta: (n, d) FULL step z_next - z (same inputs and crops).
    Delta = E[Delta] + M (Z - mu) + xi,  M = Cov(Delta, Z) Sigma^{-1},  Cov(xi, Z) = 0.
    """
    z, delta = z.double(), delta.double()
    n, d = z.shape
    I = torch.eye(d, dtype=z.dtype, device=z.device)
    zc, dc = z - z.mean(0), delta - delta.mean(0)
    Sigma = zc.T @ zc / (n - 1)
    C = dc.T @ zc / (n - 1)  # Cov(Delta, Z)
    covD = dc.T @ dc / (n - 1)  # Cov(Delta)
    lam = ridge * torch.trace(Sigma) / d
    Sigma_r = Sigma + lam * I  # ridge for a stable inverse
    M = torch.linalg.solve(Sigma_r, C.T).T  # C Sigma^{-1}
    ev = torch.linalg.eigvalsh((M + M.T) / 2)  # stretch (+) / squeeze (-) rates
    Sigma_next = Sigma + C + C.T + covD  # exact: Cov(Z + Delta)
    return {
        "trM": torch.trace(M).item(),  # >= 0 means no squeeze
        "logdetA": torch.linalg.slogdet(I + M)[1].item(),  # volume change from the drift
        "squeeze": ev.clamp(max=0).sum().item(),  # total squeezing (<= 0)
        "stretch": ev.clamp(min=0).sum().item(),  # total stretching (>= 0)
        "dlogdet": (torch.logdet(Sigma_next + lam * I) - torch.logdet(Sigma_r)).item(),
        "dvar": torch.trace(Sigma_next - Sigma).item(),  # actual change of total spread
        "dvar_cross": (2 * torch.trace(C)).item(),  # part due to drift (can be < 0)
        "dvar_noise": torch.trace(covD).item(),  # part due to innovation (>= 0)
    }

def push_buffer(module, name, z, v, max_samples=None):
    """Append (teacher, vector) pairs to a rolling buffer stored on the module."""
    if max_samples is None:
        max_samples = getattr(module, "r2_samples", 10240)
    if not hasattr(module, name):
        setattr(module, name, [])
    buf = getattr(module, name)
    buf.append((z.detach().float(), v.detach().float()))
    while sum(b[0].shape[0] for b in buf) > max_samples:
        buf.pop(0)

@torch.no_grad()
def interpolate_network(online_net: torch.nn.Module, momentum_net: torch.nn.Module, tau: float):
    """Returns a new network with parameters tau * momentum_net + (1 - tau) * online_net."""
    interpolated_net = copy.deepcopy(momentum_net)
    for p_interp, p_mom, p_online in zip(interpolated_net.parameters(),
                                         momentum_net.parameters(),
                                         online_net.parameters()):
        p_interp.data = tau * p_mom.data + (1 - tau) * p_online.data
    return interpolated_net



# =====================================================================
# Module-level helpers (define once, outside the class)
# =====================================================================
import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

@contextmanager
def full_fp32():
    """Disable TF32 (on by default for convolutions on A100/H100) during diagnostics only."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old

def drift_stats(z, delta, ridge=1e-3):
    """Drift-matrix decomposition of the teacher step.
    z: (n,d) teacher outputs, delta: (n,d) FULL step z_next - z (same inputs/crops).
    Delta = E[Delta] + M (Z - mu) + xi,  M = Cov(Delta, Z) Sigma^{-1},  Cov(xi, Z) = 0."""
    z, delta = z.double(), delta.double()
    n, d = z.shape
    I = torch.eye(d, dtype=z.dtype, device=z.device)
    zc, dc = z - z.mean(0), delta - delta.mean(0)
    Sigma = zc.T @ zc / (n - 1)
    C = dc.T @ zc / (n - 1)                                  # Cov(Delta, Z)
    covD = dc.T @ dc / (n - 1)                               # Cov(Delta)
    Sigma_r = Sigma + ridge * torch.trace(Sigma) / d * I     # ridge for a stable inverse
    M = torch.linalg.solve(Sigma_r, C.T).T                   # C Sigma^{-1}
    ev = torch.linalg.eigvalsh((M + M.T) / 2)                # stretch (+) / squeeze (-) rates
    Sigma_next = Sigma + C + C.T + covD                      # exact identity: Cov(Z + Delta)
    return {
        "trM":        torch.trace(M).item(),                 # main quantity: >= 0 means no squeeze
        "logdetA":    torch.linalg.slogdet(I + M)[1].item(), # volume change from the drift
        "squeeze":    ev.clamp(max=0).sum().item(),          # total squeezing (<= 0)
        "stretch":    ev.clamp(min=0).sum().item(),          # total stretching (>= 0)
        "dlogdet":    (torch.logdet(Sigma_next + ridge * torch.trace(Sigma) / d * I)
                       - torch.logdet(Sigma_r)).item(),      # actual change of 2*H_G
        "dvar":       torch.trace(Sigma_next - Sigma).item(),# actual change of total spread
        "dvar_cross": (2 * torch.trace(C)).item(),           # part due to drift (can be < 0)
        "dvar_noise": torch.trace(covD).item(),              # part due to innovation (>= 0)
    }

def kde_entropy(z, sigma=1.0):
    """KDE (resubstitution) entropy estimate on l2-normalized representations.
    H(Z) ~ -1/N sum_i log( 1/(N-1) sum_{j != i} exp(-||z_i - z_j||^2 / (2 sigma^2)) )
    """
    z = z.float()
    dists_sq = torch.cdist(z, z, p=2).pow(2)
    B = z.shape[0]
    mask = ~torch.eye(B, dtype=torch.bool, device=z.device)
    log_density = torch.logsumexp(
        -dists_sq[mask].view(B, B - 1) / (2 * sigma ** 2), dim=1
    ) - math.log(B - 1)
    return -log_density.mean()

def tangential_tsd(z_student, z_teacher):
    """Tangential teacher-student difference: part of the student orthogonal to the teacher.
    eta = Z_phi - <Z_phi, Z_theta> Z_theta   (both inputs l2-normalized)
    """
    return z_student - (z_student * z_teacher).sum(-1, keepdim=True) * z_teacher

def linear_r2(x, y, alpha=1e-3):
    """Held-out fraction of y's variance explained by a linear (ridge) map of x.
    ~0 (or slightly negative): no linear dependence;  1: y is exactly linear in x.
    Needs n >> d (use ~10k samples for d = 256): random 50/50 train/test split."""
    x, y = x.float(), y.float()
    idx = torch.randperm(x.shape[0], device=x.device)
    x, y = x[idx], y[idx]
    n = x.shape[0] // 2
    xtr, xte, ytr, yte = x[:n], x[n:], y[:n], y[n:]
    mx, my = xtr.mean(0), ytr.mean(0)
    Xc, Yc = xtr - mx, ytr - my
    G = Xc.T @ Xc
    lam = alpha * torch.trace(G) / x.shape[1]
    eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    W = torch.linalg.solve(G + lam * eye, Xc.T @ Yc)
    pred = (xte - mx) @ W + my
    return 1 - ((yte - pred) ** 2).sum() / (((yte - yte.mean(0)) ** 2).sum() + 1e-12)

def push_buffer(module, name, z, v, max_samples=None):
    """Append (teacher, vector) pairs to a rolling buffer stored on the module."""
    if max_samples is None:
        max_samples = getattr(module, "r2_samples", 10240)
    if not hasattr(module, name):
        setattr(module, name, [])
    buf = getattr(module, name)
    buf.append((z.detach().float(), v.detach().float()))
    while sum(b[0].shape[0] for b in buf) > max_samples:
        buf.pop(0)

def buffer_r2(module, name):
    """Held-out linear R^2 (teacher -> vector) on a rolling buffer, once it is ~full."""
    buf = getattr(module, name, [])
    if not buf:
        return None
    z = torch.cat([b[0] for b in buf])
    v = torch.cat([b[1] for b in buf])
    if z.shape[0] < 0.9 * getattr(module, "r2_samples", 10240):
        return None
    return linear_r2(z, v)

def rv_coefficient(x, y):
    """RV coefficient in [0, 1]; 0 iff all cross-covariances between x and y vanish."""
    x, y = x.float(), y.float()
    xc, yc = x - x.mean(0), y - y.mean(0)
    Cxy, Cxx, Cyy = xc.T @ yc, xc.T @ xc, yc.T @ yc
    return (Cxy * Cxy).sum() / torch.sqrt((Cxx * Cxx).sum() * (Cyy * Cyy).sum() + 1e-12)

@torch.no_grad()
def interpolate_network(online_net: torch.nn.Module, momentum_net: torch.nn.Module, tau: float):
    """
    Returns a new network whose parameters are interpolated:
        tau * momentum_net + (1 - tau) * online_net
    """
    interpolated_net = copy.deepcopy(momentum_net)
    for p_interp, p_mom, p_online in zip(interpolated_net.parameters(),
                                         momentum_net.parameters(),
                                         online_net.parameters()):
        p_interp.data = tau * p_mom.data + (1 - tau) * p_online.data
    return interpolated_net
