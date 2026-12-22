"""Training-only class consistency and within-class moment objectives.

These are explicit additions to the disclosed GAN objective. The AP scores use
the exact Gaussian-PM times cosine-environment rule used by the generation gate;
neither downstream predictions nor validation rows enter these modules.
"""
from __future__ import annotations

import run_experiment as ex  # sklearn must initialize before torch on this host.
import full_environment_gan as joint
import numpy as np
import torch
from torch import nn


def _safe_sqrt(values):
    """Return zero at zero variance without a sqrt(0) backward singularity."""
    positive = values > 0
    return torch.where(positive,
                       values.clamp_min(torch.finfo(values.dtype).tiny).sqrt(),
                       torch.zeros_like(values))


class APClassConsistency(nn.Module):
    """Differentiable AP margin loss on raw, complete environmental rows.

    ``forward`` returns an unweighted penalty; the trainer controls its weight.
    A fixed per-class margin may be supplied, otherwise it is capped by each
    exemplar's separation: min(margin, margin_fraction * self-vs-other gap).
    The frozen experiment supplies a fold-specific cap from eligible real-row
    score gaps; this generic module does not choose that experimental cap.
    ``hinge_power`` selects linear (1) or squared (2) hinge without changing the
    AP classifier. All buffers are fixed from the training fold.
    """

    def __init__(self, selected, centers, cluster_info, full_names=None,
                 class_margins=None, margin=.01, margin_fraction=.25,
                 hinge_power=2, dtype=torch.float32):
        super().__init__()
        full_names = list(joint.FULL_NAMES if full_names is None else full_names)
        selected = list(selected)
        if not selected or not set(selected).issubset(full_names) or "PM25" not in full_names:
            raise ValueError("Selected environmental columns and PM25 must exist in full_names.")
        if hinge_power not in (1, 2) or margin < 0 or margin_fraction < 0:
            raise ValueError("Use a nonnegative margin and hinge_power 1 or 2.")
        minimum = np.asarray(cluster_info["feature_minimum"], dtype=np.float64)
        span = np.asarray(cluster_info["feature_span"], dtype=np.float64)
        center_env = centers[selected].to_numpy(dtype=np.float64)
        center_pm = centers.PM25.to_numpy(dtype=np.float64)
        sigma = float(cluster_info["sigma_y"])
        if minimum.shape != (len(selected),) or span.shape != minimum.shape:
            raise ValueError("AP normalization arrays must align with selected features.")
        if not len(centers) or not np.isfinite(center_env).all() or not np.isfinite(center_pm).all():
            raise ValueError("Finite training exemplars are required.")
        if not np.isfinite(minimum).all() or not np.isfinite(span).all() or (span <= 0).any():
            raise ValueError("AP feature spans must be finite and positive.")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("The training PM scale must be finite and positive.")
        center_env = (center_env - minimum) / span
        center_env /= np.maximum(np.linalg.norm(center_env, axis=1, keepdims=True), 1e-8)
        center_scores = np.exp(-.5 * ((center_pm[:, None]-center_pm[None, :])/sigma)**2)
        center_scores *= center_env @ center_env.T
        if len(centers) == 1:
            separation = np.zeros(1, dtype=np.float64)
        else:
            wrong_scores = center_scores.copy()
            np.fill_diagonal(wrong_scores, -np.inf)
            separation = np.maximum(np.diag(center_scores)-wrong_scores.max(1), 0.)
        if class_margins is None:
            class_margins = np.minimum(float(margin), float(margin_fraction)*separation)
        else:
            class_margins = np.asarray(class_margins, dtype=np.float64)
        if np.shape(class_margins) != (len(centers),) or not np.isfinite(class_margins).all() or (class_margins < 0).any():
            raise ValueError("Per-class margins must be finite, nonnegative and match exemplars.")
        self.full_names, self.selected = full_names, selected
        self.pm_index = full_names.index("PM25")
        self.hinge_power = int(hinge_power)
        self.n_classes = len(centers)
        self.register_buffer("environment_indices", torch.tensor([full_names.index(c) for c in selected], dtype=torch.long))
        self.register_buffer("feature_minimum", torch.as_tensor(minimum.copy(), dtype=dtype))
        self.register_buffer("feature_span", torch.as_tensor(span.copy(), dtype=dtype))
        self.register_buffer("center_environment_unit", torch.as_tensor(center_env.copy(), dtype=dtype))
        self.register_buffer("center_pm", torch.as_tensor(center_pm.copy(), dtype=dtype))
        self.register_buffer("sigma_y", torch.tensor(sigma, dtype=dtype))
        self.register_buffer("class_margins", torch.as_tensor(np.asarray(class_margins).copy(), dtype=dtype))
        self.register_buffer("center_separation", torch.as_tensor(separation.copy(), dtype=dtype))

    @classmethod
    def from_fold(cls, fold, **kwargs):
        return cls(fold.selected, fold.centers, fold.cluster, **kwargs).to(fold.device)

    def similarity(self, raw_full):
        if raw_full.ndim != 2 or raw_full.shape[1] != len(self.full_names):
            raise ValueError("Raw complete rows must have the declared full_names width.")
        environment = (raw_full[:, self.environment_indices]-self.feature_minimum)/self.feature_span
        environment = environment / torch.linalg.vector_norm(environment, dim=1, keepdim=True).clamp_min(1e-8)
        gaussian = torch.exp(-.5*((raw_full[:, self.pm_index, None]-self.center_pm[None, :])/self.sigma_y).square())
        return gaussian * (environment @ self.center_environment_unit.T)

    def violations(self, raw_full, labels):
        if labels.ndim != 1 or len(labels) != len(raw_full) or labels.dtype != torch.long:
            raise ValueError("One torch.long requested label is required per generated row.")
        scores = self.similarity(raw_full)
        if self.n_classes == 1 or len(raw_full) == 0:
            return raw_full.sum(1)*0.
        correct = scores.gather(1, labels[:, None]).squeeze(1)
        mask = torch.nn.functional.one_hot(labels, self.n_classes).bool()
        wrong = scores.masked_fill(mask, -torch.inf).max(1).values
        return (wrong-correct+self.class_margins[labels]).clamp_min(0.)

    def forward(self, raw_full, labels):
        if not len(raw_full):
            return raw_full.sum()*0.
        violations = self.violations(raw_full, labels)
        return (violations.square() if self.hinge_power == 2 else violations).mean()


class ClassMomentTargets(nn.Module):
    """Quota-weighted moments conditional on training AP class.

    Only classes with at least ``min_real_count`` eligible real endpoints and
    ``min_batch_count`` current generated rows contribute. Real targets use the
    empirical population variance. Generated minibatch variance uses n/(n-1)
    to reduce finite-batch variance bias when estimating that distribution.
    Mean errors scale by global eligible-real standard deviation; std errors
    scale by max(class std, .1*global std, 1e-5). All scales are training-only.
    Quota weights renormalize over contributing classes.
    Dimensions have the disclosed target weighting: PM=.5, others=.5/(K-1).
    """

    def __init__(self, real, labels, quotas, min_real_count=10,
                 min_batch_count=4, dtype=torch.float32):
        super().__init__()
        real = np.asarray(real, dtype=np.float64)
        labels = np.asarray(labels)
        quotas = np.asarray(quotas, dtype=np.float64)
        if real.ndim != 2 or real.shape[1] < 2 or len(real) != len(labels) or not len(quotas):
            raise ValueError("Real rows, endpoint labels and nonempty class quotas must align.")
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Real endpoint labels must be a one-dimensional integer array.")
        if len(labels) and (labels.min() < 0 or labels.max() >= len(quotas)):
            raise ValueError("Endpoint labels must index the quota array.")
        if not np.isfinite(real).all() or not np.isfinite(quotas).all() or (quotas < 0).any():
            raise ValueError("Finite training rows and nonnegative finite quotas are required.")
        if not len(real):
            raise ValueError("At least one eligible real endpoint is required.")
        if min_real_count < 2 or min_batch_count < 2:
            raise ValueError("Unbiased moments require class and batch minima of at least two.")
        self.n_classes, self.dimensions = len(quotas), real.shape[1]
        self.min_real_count, self.min_batch_count = int(min_real_count), int(min_batch_count)
        counts = np.bincount(labels, minlength=self.n_classes)
        means, variances = np.zeros((self.n_classes, self.dimensions)), np.zeros((self.n_classes, self.dimensions))
        for c in range(self.n_classes):
            values = real[labels == c]
            if len(values):
                means[c] = values.mean(0)
            if len(values) >= 2:
                variances[c] = values.var(0, ddof=0)
        global_std = real.std(0, ddof=0)
        mean_scale = np.maximum(global_std, 1e-5)
        std_scale = np.maximum(np.sqrt(variances), np.maximum(.1*global_std, 1e-5))
        target_weights = np.full(self.dimensions, .5/(self.dimensions-1))
        target_weights[0] = .5
        self.register_buffer("real_counts", torch.tensor(counts, dtype=torch.long))
        self.register_buffer("class_means", torch.as_tensor(means, dtype=dtype))
        self.register_buffer("class_variances", torch.as_tensor(variances, dtype=dtype))
        self.register_buffer("class_standard_deviations", torch.as_tensor(np.sqrt(variances), dtype=dtype))
        self.register_buffer("global_real_standard_deviations", torch.as_tensor(global_std, dtype=dtype))
        self.register_buffer("mean_scale", torch.as_tensor(mean_scale, dtype=dtype))
        self.register_buffer("std_scale", torch.as_tensor(std_scale, dtype=dtype))
        self.register_buffer("quotas", torch.as_tensor(quotas.copy(), dtype=dtype))
        self.register_buffer("eligible_classes", torch.tensor((counts >= self.min_real_count)&(quotas > 0), dtype=torch.bool))
        self.register_buffer("target_weights", torch.as_tensor(target_weights, dtype=dtype))

    @classmethod
    def from_fold(cls, fold, quotas, **kwargs):
        return cls(fold.real, fold.labels, quotas, **kwargs).to(fold.device)

    def components(self, fake, labels):
        if fake.ndim != 2 or fake.shape[1] != self.dimensions or labels.ndim != 1 or len(fake) != len(labels):
            raise ValueError("Generated rows and class labels must align with training moment dimensions.")
        if labels.dtype != torch.long:
            raise ValueError("Generated class labels must use torch.long.")
        # Fixed-axis reductions avoid CUDA scatter_add's atomic accumulation
        # order. The largest working tensor is batch x classes x dimensions.
        class_mask = torch.nn.functional.one_hot(labels, self.n_classes)
        counts = class_mask.sum(0)
        mask = class_mask.to(fake.dtype)[:, :, None]
        sums = (fake[:, None, :]*mask).sum(0)
        means = sums/counts.clamp_min(1)[:, None]
        deviations = ((fake[:, None, :]-means[None, :, :]).square()*mask).sum(0)
        variances = deviations/(counts-1).clamp_min(1)[:, None]
        std = _safe_sqrt(variances)
        represented = self.eligible_classes & (counts >= self.min_batch_count)
        weighted_quota = self.quotas*represented.to(self.quotas.dtype)
        quota_mass = weighted_quota.sum()
        weights = weighted_quota/quota_mass.clamp_min(torch.finfo(self.quotas.dtype).tiny)
        mean_errors = (((means-self.class_means)/self.mean_scale).square()*self.target_weights).sum(1)
        std_errors = (((std-self.class_standard_deviations)/self.std_scale).square()*self.target_weights).sum(1)
        mean_loss, std_loss = (weights*mean_errors).sum(), (weights*std_errors).sum()
        return dict(loss=mean_loss+std_loss, mean=mean_loss, std=std_loss,
                    represented_classes=represented.sum(), represented_mask=represented,
                    quota_mass=quota_mass, class_weights=weights,
                    batch_counts=counts, batch_means=means, batch_variances=variances)

    def forward(self, fake, labels):
        return self.components(fake, labels)["loss"]
