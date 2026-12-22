"""Training-only natural-frequency RI and sparse chemical-mean objectives.

The generated proposal follows quota frequencies. Importance weights n_c/q_c
restore the *training endpoint* class frequencies when all classes are sampled
in their quota proportions. A minibatch can omit classes: its weights normalize
over represented rows, and this is a stochastic estimate rather than a claim
that the full natural reference distribution has been observed.

These losses add no DI constraint and no predictor/validation information.
External loss coefficients belong to the experiment runner.
"""
from __future__ import annotations

import run_experiment as ex  # sklearn initializes before torch on this host.
import numpy as np
import torch
from torch import nn


def _index(value, dimensions, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer column index.")
    if value < 0 or value >= dimensions:
        raise ValueError(f"{name} must index the declared full-width rows.")
    return int(value)


def _numpy_labels(labels, n_classes, name="labels", allow_empty=True):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer array.")
    if not allow_empty and not len(labels):
        raise ValueError(f"{name} cannot be empty.")
    if len(labels) and (labels.min() < 0 or labels.max() >= n_classes):
        raise ValueError(f"{name} must index the declared classes.")
    return labels.astype(np.int64, copy=False)


def _quotas(quotas):
    quotas = np.asarray(quotas, dtype=np.float64)
    if quotas.ndim != 1 or not len(quotas) or not np.isfinite(quotas).all() or (quotas <= 0).any():
        raise ValueError("Every declared class needs a finite, strictly positive quota.")
    return quotas


def natural_reference_weights(labels, real_counts, quotas):
    """Normalized NumPy n_c/q_c row weights; empty batches return empty weights.

    Counts describe the actual eligible real training endpoints, not the AP
    pre-window counts. Missing quota support is rejected, never approximated by
    real-row replacement or silent weight clipping.
    """
    quotas = _quotas(quotas)
    counts = np.asarray(real_counts, dtype=np.float64)
    if (counts.shape != quotas.shape or not np.isfinite(counts).all()
            or (counts < 0).any() or (counts != np.floor(counts)).any() or counts.sum() <= 0):
        raise ValueError("Real counts must be nonnegative integer-valued training counts aligned with quotas.")
    labels = _numpy_labels(labels, len(quotas))
    if not len(labels):
        return np.empty(0, dtype=np.float64)
    if (counts[labels] <= 0).any():
        raise ValueError("Generated labels require eligible real training support.")
    weights = counts[labels]/quotas[labels]
    return weights/weights.sum()


def natural_reference_covariance(rows, labels, real_counts, quotas, pm_index, ri_index):
    """Float64 population covariance/correlation and ESS for audit-only rows.

    Correlation is NaN when a weighted marginal has zero variance; covariance
    is zero. These audit statistics do not change the loss's fixed train scale.
    """
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or not rows.shape[1] or not np.isfinite(rows).all():
        raise ValueError("Audit rows must be finite and have a declared matrix width.")
    pm_index = _index(pm_index, rows.shape[1], "pm_index")
    ri_index = _index(ri_index, rows.shape[1], "ri_index")
    if pm_index == ri_index:
        raise ValueError("PM and RI require different column indices.")
    if len(rows) != len(labels):
        raise ValueError("Audit rows and class labels must align.")
    weights = natural_reference_weights(labels, real_counts, quotas)
    if not len(rows):
        return dict(covariance=0., correlation=float("nan"), effective_sample_size=0.,
                    pm_variance=0., ri_variance=0., weights=weights)
    pm, ri = rows[:, pm_index], rows[:, ri_index]
    centered_pm, centered_ri = pm-np.dot(weights, pm), ri-np.dot(weights, ri)
    covariance = float(np.dot(weights, centered_pm*centered_ri))
    pm_variance = float(np.dot(weights, centered_pm**2))
    ri_variance = float(np.dot(weights, centered_ri**2))
    denominator = np.sqrt(pm_variance)*np.sqrt(ri_variance)
    correlation = float(covariance/denominator) if denominator > 0 else float("nan")
    return dict(covariance=covariance, correlation=correlation,
                effective_sample_size=float(1./np.dot(weights, weights)),
                pm_variance=pm_variance, ri_variance=ri_variance, weights=weights)


def _torch_labels(labels, rows, n_classes, device):
    if not isinstance(labels, torch.Tensor) or labels.ndim != 1 or labels.dtype != torch.long or len(labels) != rows:
        raise ValueError("One torch.long class label is required per generated row.")
    if labels.device != device:
        raise ValueError("Generated rows, labels, and module buffers must share a device.")
    if len(labels) and bool(((labels < 0)|(labels >= n_classes)).any()):
        raise ValueError("Generated labels must index the declared classes.")


class NaturalReferenceRI(nn.Module):
    """Soft positive RI covariance under natural training class frequencies.

    ``train_std`` is the fixed full-width real training population standard
    deviation. Its PM and RI entries define the scale (floor 1e-5 per marginal),
    so collapsed fake variance cannot shrink the denominator or create singular
    backward gradients. The 0.01 tolerance is on this fixed-scale covariance,
    not on generated Pearson correlation.
    """
    def __init__(self, real_labels, quotas, train_std, pm_index=0, ri_index=20,
                 tolerance=.01, dtype=torch.float32):
        super().__init__()
        quotas = _quotas(quotas)
        real_labels = _numpy_labels(real_labels, len(quotas), "real_labels", allow_empty=False)
        std = np.asarray(train_std, dtype=np.float64)
        if std.ndim != 1 or len(std) < 2 or not np.isfinite(std).all() or (std < 0).any():
            raise ValueError("Fixed train_std must be a finite, nonnegative full-width vector.")
        self.pm_index = _index(pm_index, len(std), "pm_index")
        self.ri_index = _index(ri_index, len(std), "ri_index")
        if self.pm_index == self.ri_index:
            raise ValueError("PM and RI require different column indices.")
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("The fixed-scale covariance tolerance must be finite and nonnegative.")
        self.dimensions, self.n_classes = len(std), len(quotas)
        counts = np.bincount(real_labels, minlength=self.n_classes)
        # A quota for an unsupported class cannot define an importance proposal.
        if (counts == 0).any():
            raise ValueError("Every quota class requires eligible real training support.")
        self.register_buffer("real_counts", torch.tensor(counts, dtype=torch.long))
        self.register_buffer("quotas", torch.as_tensor(quotas.copy(), dtype=dtype))
        self.register_buffer("class_importance", torch.as_tensor(counts/quotas, dtype=dtype))
        self.register_buffer("natural_class_frequencies", torch.as_tensor(counts/counts.sum(), dtype=dtype))
        self.register_buffer("train_std", torch.as_tensor(std.copy(), dtype=dtype))
        self.register_buffer("fixed_covariance_scale", torch.tensor(max(std[self.pm_index], 1e-5)*max(std[self.ri_index], 1e-5), dtype=dtype))
        self.register_buffer("tolerance", torch.tensor(float(tolerance), dtype=dtype))

    def weights(self, labels):
        _torch_labels(labels, len(labels), self.n_classes, self.class_importance.device)
        if not len(labels):
            return self.class_importance.new_empty(0)
        weights = self.class_importance[labels]
        return weights/weights.sum()

    def components(self, fake, labels):
        if not isinstance(fake, torch.Tensor) or fake.ndim != 2 or fake.shape[1] != self.dimensions or not fake.is_floating_point():
            raise ValueError("Generated rows must be a floating matrix of the declared full width.")
        _torch_labels(labels, len(fake), self.n_classes, fake.device)
        if fake.device != self.class_importance.device:
            raise ValueError("Generated rows and module buffers must share a device.")
        if not bool(torch.isfinite(fake).all()):
            raise ValueError("Generated rows must be finite.")
        weights = self.weights(labels).to(fake.dtype)
        if not len(fake):
            zero = fake.sum()*0.
            return dict(loss=zero, covariance=zero, scaled_covariance=zero,
                        effective_sample_size=zero, weights=weights,
                        represented_classes=torch.zeros((), dtype=torch.long, device=fake.device),
                        represented_natural_mass=zero)
        pm, ri = fake[:, self.pm_index], fake[:, self.ri_index]
        pm_mean, ri_mean = (weights*pm).sum(), (weights*ri).sum()
        covariance = (weights*(pm-pm_mean)*(ri-ri_mean)).sum()
        scaled = covariance/self.fixed_covariance_scale
        represented = torch.nn.functional.one_hot(labels, self.n_classes).sum(0) > 0
        return dict(loss=torch.relu(-scaled-self.tolerance), covariance=covariance,
                    scaled_covariance=scaled, effective_sample_size=1./weights.square().sum(),
                    weights=weights, represented_classes=represented.sum(),
                    represented_natural_mass=(self.natural_class_frequencies*represented).sum())

    def forward(self, fake, labels):
        return self.components(fake, labels)["loss"]


class SparseChemicalMeanTargets(nn.Module):
    """Reliable soft chemical means for real endpoint classes with 2 <= N < 10.

    Inputs are the same normalized full rows as the other moment losses.
    Per-class errors average squared NO2/MDA8 mean deviations scaled by fixed
    global real std (floor 1e-5), then multiply reliability min(N/10, 1).
    Quotas normalize over currently represented eligible sparse classes.
    No within-class standard deviation is imposed on these sparse samples.
    """
    def __init__(self, real, labels, quotas, chemical_indices=(1, 2),
                 rare_threshold=10, min_batch_count=2, dtype=torch.float32):
        super().__init__()
        real = np.asarray(real, dtype=np.float64)
        quotas = _quotas(quotas)
        labels = _numpy_labels(labels, len(quotas), "real_labels", allow_empty=False)
        if real.ndim != 2 or real.shape[1] < 2 or len(real) != len(labels) or not np.isfinite(real).all():
            raise ValueError("Finite real full-width training rows must align with labels.")
        if not isinstance(rare_threshold, (int, np.integer)) or rare_threshold < 3:
            raise ValueError("rare_threshold must be an integer greater than two.")
        if not isinstance(min_batch_count, (int, np.integer)) or min_batch_count < 2:
            raise ValueError("min_batch_count must be an integer of at least two.")
        chemical_indices = tuple(_index(i, real.shape[1], "chemical_index") for i in chemical_indices)
        if len(chemical_indices) != 2 or len(set(chemical_indices)) != 2:
            raise ValueError("Two distinct chemical column indices are required.")
        self.dimensions, self.n_classes = real.shape[1], len(quotas)
        self.rare_threshold, self.min_batch_count = int(rare_threshold), int(min_batch_count)
        counts = np.bincount(labels, minlength=self.n_classes)
        if (counts == 0).any():
            raise ValueError("Every quota class requires eligible real training support.")
        chemicals = real[:, chemical_indices]
        means = np.stack([chemicals[labels == c].mean(0) for c in range(self.n_classes)])
        global_std = chemicals.std(0, ddof=0)
        self.register_buffer("chemical_indices", torch.tensor(chemical_indices, dtype=torch.long))
        self.register_buffer("real_counts", torch.tensor(counts, dtype=torch.long))
        self.register_buffer("class_means", torch.as_tensor(means, dtype=dtype))
        self.register_buffer("global_real_standard_deviations", torch.as_tensor(global_std, dtype=dtype))
        self.register_buffer("mean_scale", torch.as_tensor(np.maximum(global_std, 1e-5), dtype=dtype))
        self.register_buffer("quotas", torch.as_tensor(quotas.copy(), dtype=dtype))
        self.register_buffer("eligible_classes", torch.tensor((counts >= 2)&(counts < rare_threshold), dtype=torch.bool))
        self.register_buffer("reliability", torch.as_tensor(np.minimum(counts/10., 1.), dtype=dtype))

    def components(self, fake, labels):
        if not isinstance(fake, torch.Tensor) or fake.ndim != 2 or fake.shape[1] != self.dimensions or not fake.is_floating_point():
            raise ValueError("Generated rows must be a floating matrix of the declared full width.")
        _torch_labels(labels, len(fake), self.n_classes, fake.device)
        if fake.device != self.quotas.device:
            raise ValueError("Generated rows and module buffers must share a device.")
        if not bool(torch.isfinite(fake).all()):
            raise ValueError("Generated rows must be finite.")
        mask = torch.nn.functional.one_hot(labels, self.n_classes)
        counts = mask.sum(0)
        chemicals = fake[:, self.chemical_indices]
        # Fixed-axis reductions avoid stochastic CUDA scatter atomics.
        means = (chemicals[:, None, :]*mask.to(fake.dtype)[:, :, None]).sum(0)/counts.clamp_min(1)[:, None]
        represented = self.eligible_classes & (counts >= self.min_batch_count)
        weighted_quota = self.quotas*represented.to(self.quotas.dtype)
        quota_mass = weighted_quota.sum()
        weights = weighted_quota/quota_mass.clamp_min(torch.finfo(self.quotas.dtype).tiny)
        errors = ((means-self.class_means)/self.mean_scale).square().mean(1)
        reliable_errors = errors*self.reliability
        loss = (weights*reliable_errors).sum()
        return dict(loss=loss, mean=loss, represented_classes=represented.sum(),
                    represented_mask=represented, quota_mass=quota_mass,
                    class_weights=weights, class_errors=errors,
                    reliable_class_errors=reliable_errors, batch_counts=counts,
                    batch_means=means)

    def forward(self, fake, labels):
        return self.components(fake, labels)["loss"]
