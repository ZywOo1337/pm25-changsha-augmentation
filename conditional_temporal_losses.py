"""Training-only factorial temporal moment targets.

The two factors are raw versus log1p DI, and previous-PM versus fixed observed
training-transition groups. The latter uses known real training endpoint PM
labels, alongside the existing AP conditioning labels; it never uses validation
targets, generated current PM groups, or inference-time current-PM routing.
Moment targets remain population statistics, not pointwise reconstruction.
"""
from __future__ import annotations

import run_experiment as ex  # Initialize sklearn/OpenMP before importing torch.
import full_environment_gan as joint
import numpy as np
import pandas as pd
import torch
from torch import nn


DELTA_NAMES = ["delta_PM25", "delta_log1p_DI", "delta_NO2", "delta_RI_proxy"]
HISTORY_NAMES = ["previous_PM25", "previous_delta_PM25", "previous_log1p_DI", "previous_NO2"]
GROUP_NAMES = ["previous_PM25_le_35", "previous_PM25_gt_35_le_75", "previous_PM25_gt_75"]
TRANSITION_GROUP_NAMES = [
    "previous_PM25_le_75_real_endpoint_PM25_le_75",
    "previous_PM25_le_75_real_endpoint_PM25_gt_75",
    "previous_PM25_gt_75_real_endpoint_PM25_le_75",
    "previous_PM25_gt_75_real_endpoint_PM25_gt_75",
]
VARIANTS = ("log_prev", "raw_prev", "log_transition", "raw_transition")
D_WEIGHTS = np.array([.4, .2, .2, .2], dtype=np.float64)


def _numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _weighted_moments(values, probabilities):
    """Weighted empirical population mean and covariance, not a sample estimate."""
    probabilities = probabilities / probabilities.sum()
    mean = probabilities @ values
    centered = values - mean
    return mean, (centered * probabilities[:, None]).T @ centered


class ConditionalTemporalTargets(nn.Module):
    """Frozen moments of changes and their association with observed histories.

    Eligible positions index ``fold.ids`` (0..N-1), rather than raw training row
    IDs or AP labels. Targets and context fields are registered buffers and the
    constructor uses no random-number generator. Double-precision moment
    arithmetic is the default; casting generated rows remains differentiable.
    """

    def __init__(self, endpoint_fields, previous_fields, previous2_pm, labels,
                 quotas, endpoint_ids, full_names=None, variant="log_prev", min_real_count=20,
                 min_batch_count=6, dtype=torch.float64, source_metadata=None):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}.")
        self.variant = str(variant)
        self.log_di = variant.startswith("log_")
        self.transition_groups = variant.endswith("_transition")
        self.n_groups = 4 if self.transition_groups else 3
        self.group_names = list(TRANSITION_GROUP_NAMES if self.transition_groups else GROUP_NAMES)
        self.delta_names = list(DELTA_NAMES)
        self.history_names = list(HISTORY_NAMES)
        if not self.log_di:
            self.delta_names[1], self.history_names[2] = "delta_DI", "previous_DI"
        self.full_names = list(joint.FULL_NAMES if full_names is None else full_names)
        if len(self.full_names) != len(set(self.full_names)):
            raise ValueError("Full environmental field names must be unique.")
        required = ["PM25", "DI", "NO2", "RI_proxy"]
        if not set(required).issubset(self.full_names):
            raise ValueError("PM25, DI, NO2 and RI_proxy must occur in full_names.")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use float32 or float64 moment buffers.")
        endpoint = np.asarray(_numpy(endpoint_fields), dtype=np.float64)
        previous = np.asarray(_numpy(previous_fields), dtype=np.float64)
        previous2_pm = np.asarray(_numpy(previous2_pm), dtype=np.float64)
        labels, endpoint_ids = _numpy(labels), _numpy(endpoint_ids)
        quotas = np.asarray(_numpy(quotas), dtype=np.float64)
        n = len(endpoint)
        if endpoint.ndim != 2 or endpoint.shape != (n, 4) or previous.shape != (n, 4):
            raise ValueError("Endpoint and previous fields must have columns PM25, DI, NO2, RI_proxy.")
        if n == 0 or previous2_pm.shape != (n,):
            raise ValueError("A nonempty aligned previous2_PM25 vector is required.")
        if labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Each eligible endpoint requires one integer AP label.")
        if endpoint_ids.shape != (n,) or not np.issubdtype(endpoint_ids.dtype, np.integer):
            raise ValueError("Each eligible endpoint requires one integer raw training row ID.")
        if (endpoint_ids < 2).any() or len(np.unique(endpoint_ids)) != n:
            raise ValueError("Endpoint row IDs must be distinct and have two preceding training days.")
        if quotas.ndim != 1 or not len(quotas) or not np.isfinite(quotas).all() or (quotas < 0).any() or quotas.sum() <= 0:
            raise ValueError("Class quotas must be finite, nonnegative and have positive total mass.")
        if (labels < 0).any() or (labels >= len(quotas)).any():
            raise ValueError("Endpoint AP labels must index quotas.")
        if not (np.isfinite(endpoint).all() and np.isfinite(previous).all() and np.isfinite(previous2_pm).all()):
            raise ValueError("Training endpoints and preceding fields must be finite.")
        if (endpoint[:, 1] < 0).any() or (previous[:, 1] < 0).any():
            raise ValueError("DI must be nonnegative for the physical temporal fields.")
        if int(min_real_count) != min_real_count or min_real_count < 2 or int(min_batch_count) != min_batch_count or min_batch_count < 2:
            raise ValueError("Real-group and minibatch minima must be integer counts of at least two.")
        counts = np.bincount(labels, minlength=len(quotas))
        if ((quotas > 0) & (counts == 0)).any():
            raise ValueError("A positive quota cannot be assigned to a class without eligible real rows.")
        unnormalized = quotas[labels] / counts[labels]
        probabilities = unnormalized / unnormalized.sum()
        delta = endpoint - previous
        if self.log_di:
            delta[:, 1] = np.log1p(endpoint[:, 1]) - np.log1p(previous[:, 1])
        history = np.column_stack([previous[:, 0], previous[:, 0]-previous2_pm,
                                   np.log1p(previous[:, 1]) if self.log_di else previous[:, 1], previous[:, 2]])
        delta_mean, delta_cov = _weighted_moments(delta, probabilities)
        history_mean, history_cov = _weighted_moments(history, probabilities)
        delta_std = np.maximum(np.sqrt(np.maximum(np.diag(delta_cov), 0.)), 1e-5)
        history_std = np.maximum(np.sqrt(np.maximum(np.diag(history_cov), 0.)), 1e-5)
        z_delta, z_history = (delta-delta_mean)/delta_std, (history-history_mean)/history_std
        if self.transition_groups:
            # Both flags are observed REAL training labels fixed at calibration.
            # Generated current PM never determines its group membership.
            groups = 2*(previous[:, 0] > 75.).astype(np.int64)+(endpoint[:, 0] > 75.).astype(np.int64)
        else:
            groups = np.where(previous[:, 0] <= 35., 0, np.where(previous[:, 0] <= 75., 1, 2))
        group_counts = np.bincount(groups, minlength=self.n_groups)
        group_masses = np.bincount(groups, weights=probabilities, minlength=self.n_groups)
        group_delta_mean, group_history_mean = np.zeros((self.n_groups, 4)), np.zeros((self.n_groups, 4))
        group_delta_cov, group_history_cov, group_cross_cov = [np.zeros((self.n_groups, 4, 4)) for _ in range(3)]
        for group in range(self.n_groups):
            use = groups == group
            if group_masses[group] <= 0:
                continue
            weights = probabilities[use] / group_masses[group]
            group_delta_mean[group], group_delta_cov[group] = _weighted_moments(z_delta[use], weights)
            group_history_mean[group], group_history_cov[group] = _weighted_moments(z_history[use], weights)
            d_centered = z_delta[use] - group_delta_mean[group]
            h_centered = z_history[use] - group_history_mean[group]
            group_cross_cov[group] = (d_centered*weights[:, None]).T @ h_centered
        self.n_eligible, self.n_classes = n, len(quotas)
        self.min_real_count, self.min_batch_count = int(min_real_count), int(min_batch_count)
        self.pm_index, self.di_index, self.no2_index, self.ri_index = [self.full_names.index(name) for name in required]
        self.source_metadata = dict(source_metadata or {})
        float_buffers = dict(
            quotas=quotas, row_quota_probabilities=probabilities, real_endpoint_pm=endpoint[:, 0],
            previous_fields=previous, previous2_pm=previous2_pm,
            history_raw=history, history_standardized=z_history,
            global_delta_mean=delta_mean, global_delta_std=delta_std,
            global_history_mean=history_mean, global_history_std=history_std,
            group_masses=group_masses, group_delta_means=group_delta_mean,
            group_history_means=group_history_mean, group_delta_covariances=group_delta_cov,
            group_history_covariances=group_history_cov,
            group_delta_history_covariances=group_cross_cov, delta_dimension_weights=D_WEIGHTS)
        for name, values in float_buffers.items():
            self.register_buffer(name, torch.as_tensor(np.array(values, copy=True), dtype=dtype))
        for name, values in dict(class_real_counts=counts, endpoint_ids=endpoint_ids,
                                 endpoint_labels=labels, history_groups=groups,
                                 group_real_counts=group_counts).items():
            self.register_buffer(name, torch.as_tensor(np.array(values, copy=True), dtype=torch.long))
        self.register_buffer("eligible_groups", torch.as_tensor(
            (group_counts >= self.min_real_count) & (group_masses > 0), dtype=torch.bool))
        self.register_buffer("real_endpoint_high", torch.as_tensor(endpoint[:, 0] > 75., dtype=torch.bool))

    @classmethod
    def from_fold(cls, fold, quotas, variant, **kwargs):
        """Calibrate exclusively from the real training prefix and its eligible IDs."""
        full_names = getattr(fold, "full_names", getattr(fold, "fullnames", None))
        if full_names is None:
            full_names = getattr(getattr(fold, "mapping", None), "full_names", joint.FULL_NAMES)
        ids = _numpy(fold.ids)
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not len(ids) or ids.min() < 2 or ids.max() >= len(fold.train):
            raise ValueError("Eligible IDs must address training endpoints with two preceding rows.")
        names = ["PM25", "DI", "NO2", "RI_proxy"]
        raw = fold.train[names].to_numpy(dtype=np.float64)
        source = dict(fold=str(getattr(fold, "name", "")), n_train=int(len(fold.train)),
                      only_real_training_prefix=True, no_validation_target_access=True,
                      eligible_id_semantics="raw zero-based endpoint row within fold.train")
        if "date" in fold.train:
            dates = pd.to_datetime(fold.train.date)
            if dates.isna().any() or not dates.is_monotonic_increasing or dates.duplicated().any():
                raise ValueError("The training prefix must have distinct ordered dates.")
            for offset in (1, 2):
                if not ((dates.iloc[ids].to_numpy()-dates.iloc[ids-offset].to_numpy()) == np.timedelta64(offset, "D")).all():
                    raise ValueError("Eligible temporal contexts require contiguous observed daily histories.")
            train_end = getattr(fold, "train_end", None)
            if train_end is not None and dates.max() > pd.Timestamp(train_end):
                raise ValueError("Training targets may not include dates after fold.train_end.")
            source.update(train_start=str(dates.min().date()), train_end=str(dates.max().date()),
                          maximum_endpoint_date=str(dates.iloc[ids].max().date()),
                          maximum_previous_date=str(dates.iloc[ids-1].max().date()))
        result = cls(raw[ids], raw[ids-1], raw[ids-2, 0], fold.labels, quotas, ids,
                     full_names=full_names, variant=variant, source_metadata=source, **kwargs)
        return result.to(getattr(fold, "device", "cpu"))

    def _validate_tensor_inputs(self, raw_fake, eligible_positions):
        if not isinstance(raw_fake, torch.Tensor) or raw_fake.ndim != 2 or raw_fake.shape[1] != len(self.full_names) or not torch.is_floating_point(raw_fake):
            raise ValueError("raw_fake must be a floating raw environmental tensor with full_names width.")
        if not isinstance(eligible_positions, torch.Tensor) or eligible_positions.ndim != 1 or eligible_positions.dtype != torch.long or len(eligible_positions) != len(raw_fake):
            raise ValueError("One torch.long eligible position is required per generated endpoint.")
        if raw_fake.device != self.previous_fields.device or eligible_positions.device != raw_fake.device:
            raise ValueError("Generated endpoints, positions and temporal buffers must share a device.")
        if len(raw_fake) and bool(((eligible_positions < 0) | (eligible_positions >= self.n_eligible)).any()):
            raise ValueError("Positions must index eligible rows, not raw context IDs or AP labels.")
        if not bool(torch.isfinite(raw_fake).all()) or bool((raw_fake[:, self.di_index] < 0).any()):
            raise ValueError("Generated raw fields must be finite with nonnegative DI.")

    def components(self, raw_fake, eligible_positions):
        """Differentiable sample-moment loss, with generated covariance ddof=1."""
        self._validate_tensor_inputs(raw_fake, eligible_positions)
        fake = raw_fake.to(dtype=self.previous_fields.dtype)
        previous = self.previous_fields[eligible_positions]
        di_delta = (torch.log1p(fake[:, self.di_index])-torch.log1p(previous[:, 1])
                    if self.log_di else fake[:, self.di_index]-previous[:, 1])
        delta = torch.stack([
            fake[:, self.pm_index]-previous[:, 0],
            di_delta,
            fake[:, self.no2_index]-previous[:, 2],
            fake[:, self.ri_index]-previous[:, 3]], dim=1)
        delta = (delta-self.global_delta_mean)/self.global_delta_std
        history = self.history_standardized[eligible_positions]
        groups = self.history_groups[eligible_positions]
        group_mask = torch.nn.functional.one_hot(groups, self.n_groups)
        counts = group_mask.sum(0)
        mask = group_mask.to(fake.dtype)[:, :, None]
        d_means = (delta[:, None, :]*mask).sum(0)/counts.clamp_min(1)[:, None]
        h_means = (history[:, None, :]*mask).sum(0)/counts.clamp_min(1)[:, None]
        d_centered = delta[:, None, :]-d_means[None, :, :]
        h_centered = history[:, None, :]-h_means[None, :, :]
        covariance_dd = (d_centered[:, :, :, None]*d_centered[:, :, None, :]*mask[:, :, :, None]).sum(0)
        covariance_dh = (d_centered[:, :, :, None]*h_centered[:, :, None, :]*mask[:, :, :, None]).sum(0)
        covariance_dd = covariance_dd/(counts-1).clamp_min(1)[:, None, None]
        covariance_dh = covariance_dh/(counts-1).clamp_min(1)[:, None, None]
        represented = self.eligible_groups & (counts >= self.min_batch_count)
        mass = self.group_masses*represented.to(fake.dtype)
        weights = mass/mass.sum().clamp_min(torch.finfo(fake.dtype).tiny)
        mean_errors = ((d_means-self.group_delta_means).square()*self.delta_dimension_weights).sum(1)
        dd_errors = ((covariance_dd-self.group_delta_covariances).square().mean(2)*self.delta_dimension_weights).sum(1)
        dh_errors = ((covariance_dh-self.group_delta_history_covariances).square().mean(2)*self.delta_dimension_weights).sum(1)
        mean, delta_cov, history_cov = [(weights*errors).sum() for errors in (mean_errors, dd_errors, dh_errors)]
        return dict(loss=mean+.5*delta_cov+.5*history_cov, mean=mean,
                    delta_cov=delta_cov, history_cov=history_cov,
                    represented_groups=represented.sum(), represented_mask=represented,
                    group_weights=weights, batch_counts=counts)

    def forward(self, raw_fake, eligible_positions):
        return self.components(raw_fake, eligible_positions)["loss"]

    def audit(self, raw_fake, positions, row_weights):
        """Pure-JSON independent census audit using weighted population covariance.

        It accepts NumPy arrays or tensors. Weights are supplied explicitly so
        an unweighted class-balanced control pool cannot masquerade as a census
        under the frozen quotas. No targets or buffers are modified.
        """
        raw = np.asarray(_numpy(raw_fake), dtype=np.float64)
        positions, weights = _numpy(positions), np.asarray(_numpy(row_weights), dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != len(self.full_names) or positions.shape != (len(raw),) or not np.issubdtype(positions.dtype, np.integer):
            raise ValueError("Audit raw rows and integer eligible positions must align.")
        if weights.shape != (len(raw),) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("Audit requires finite nonnegative row weights with positive total mass.")
        if not np.isfinite(raw).all() or (raw[:, self.di_index] < 0).any() or (positions < 0).any() or (positions >= self.n_eligible).any():
            raise ValueError("Audit rows must be finite, DI nonnegative and positions eligible.")
        weights = weights/weights.sum()
        previous = _numpy(self.previous_fields)[positions]
        di_delta = (np.log1p(raw[:, self.di_index])-np.log1p(previous[:, 1])
                    if self.log_di else raw[:, self.di_index]-previous[:, 1])
        delta_raw = np.column_stack([
            raw[:, self.pm_index]-previous[:, 0],
            di_delta,
            raw[:, self.no2_index]-previous[:, 2], raw[:, self.ri_index]-previous[:, 3]])
        delta = (delta_raw-_numpy(self.global_delta_mean))/_numpy(self.global_delta_std)
        history = _numpy(self.history_standardized)[positions]
        groups = _numpy(self.history_groups)[positions]
        eligible = _numpy(self.eligible_groups)
        frozen_masses = _numpy(self.group_masses)
        target_means, target_h_means = _numpy(self.group_delta_means), _numpy(self.group_history_means)
        target_dd, target_dh = _numpy(self.group_delta_covariances), _numpy(self.group_delta_history_covariances)
        dimension_weights = _numpy(self.delta_dimension_weights)
        groups_result, represented, errors = [], np.zeros(self.n_groups, bool), np.zeros((self.n_groups, 3))
        for group in range(self.n_groups):
            use = (groups == group) & (weights > 0)
            n, supplied_mass = int(use.sum()), float(weights[use].sum())
            contributes = bool(eligible[group] and n >= self.min_batch_count and supplied_mass > 0)
            represented[group] = contributes
            record = dict(group=int(group), name=self.group_names[group], n_rows=n,
                          supplied_weight_mass=supplied_mass, frozen_quota_mass=float(frozen_masses[group]),
                          eligible_real_group=bool(eligible[group]), represented=contributes)
            if supplied_mass > 0:
                w = weights[use]/supplied_mass
                d_mean, dd_cov = _weighted_moments(delta[use], w)
                h_mean, _ = _weighted_moments(history[use], w)
                dh_cov = ((delta[use]-d_mean)*w[:, None]).T @ (history[use]-h_mean)
                raw_mean = w @ delta_raw[use]
                mean_residual, dd_residual, dh_residual = d_mean-target_means[group], dd_cov-target_dd[group], dh_cov-target_dh[group]
                errors[group] = [np.sum(np.square(mean_residual)*dimension_weights),
                                 np.sum(np.square(dd_residual).mean(1)*dimension_weights),
                                 np.sum(np.square(dh_residual).mean(1)*dimension_weights)]
                record.update(mean_delta_raw=raw_mean.tolist(), mean_delta_standardized=d_mean.tolist(),
                              mean_delta_residual_standardized=mean_residual.tolist(),
                              mean_delta_residual_raw=(mean_residual*_numpy(self.global_delta_std)).tolist(),
                              mean_history_standardized=h_mean.tolist(),
                              mean_history_residual_standardized=(h_mean-target_h_means[group]).tolist(),
                              delta_covariance=dd_cov.tolist(), delta_history_covariance=dh_cov.tolist(),
                              mean=float(errors[group, 0]), delta_cov=float(errors[group, 1]),
                              history_cov=float(errors[group, 2]), effective_sample_size=float(1/np.square(w).sum()))
            else:
                record.update(mean_delta_raw=None, mean_delta_standardized=None,
                              mean_delta_residual_standardized=None, mean_delta_residual_raw=None,
                              mean_history_standardized=None, mean_history_residual_standardized=None,
                              delta_covariance=None, delta_history_covariance=None,
                              mean=None, delta_cov=None, history_cov=None, effective_sample_size=None)
            groups_result.append(record)
        group_weights = frozen_masses*represented
        mass = group_weights.sum()
        if mass > 0:
            group_weights /= mass
        totals = group_weights @ errors
        for group, record in enumerate(groups_result):
            record["aggregation_weight"] = float(group_weights[group])
        return dict(loss=float(totals[0]+.5*totals[1]+.5*totals[2]), mean=float(totals[0]),
                    delta_cov=float(totals[1]), history_cov=float(totals[2]),
                    represented_groups=int(represented.sum()), group_weights=group_weights.tolist(),
                    n_rows=int(len(raw)), n_unique_positions=int(len(np.unique(positions))),
                    complete_eligible_census=bool(len(raw) == self.n_eligible and
                        np.array_equal(np.sort(positions), np.arange(self.n_eligible))),
                    covariance_scope="weighted empirical population, ddof=0",
                    group_results=groups_result)

    def metadata(self):
        """JSON-native sufficient information for an independent reconstruction."""
        def values(name):
            return getattr(self, name).detach().cpu().tolist()
        return dict(version=1, objective="quota_calibrated_conditional_temporal_joint_moments",
                    variant=self.variant, n_groups=self.n_groups,
                    DI_transform="log1p" if self.log_di else "raw",
                    grouping="real_training_transition" if self.transition_groups else "previous_PM",
                    source=dict(self.source_metadata), full_names=list(self.full_names),
                    delta_names=list(self.delta_names), history_names=list(self.history_names),
                    previous_field_names=["PM25", "DI", "NO2", "RI_proxy"],
                    group_names=list(self.group_names),
                    group_boundaries=("groupID = 2*(previous real training PM25 > 75) + (real training endpoint PM25 > 75); both fixed"
                                      if self.transition_groups else
                                      "previous_PM25 <= 35; 35 < previous_PM25 <= 75; previous_PM25 > 75"),
                    group_uses_fake_current_PM=False, group_used_for_inference_routing=False,
                    training_label_role="Known real training endpoint PM label; augmentation already uses AP current-target labels; no validation target access",
                    log_DI_definition=("log(1 + DI/(1 m^2 s^-1)); statistical transform, not a chemical rate law" if self.log_di else None),
                    raw_DI_units="m^2 s^-1",
                    cross_variant_comparison="Do not compare differently transformed/grouped objective values; use one frozen benchmark for all arms",
                    real_weight_definition="q_c / N_c over eligible real endpoints, normalized to total probability one",
                    group_weight_definition="frozen real quota group mass renormalized over represented eligible groups",
                    standardization="global same-quota weighted population mean and standard deviation; std floor 1e-5",
                    min_real_count=self.min_real_count, min_batch_count=self.min_batch_count,
                    real_target_covariance_ddof=0, training_fake_covariance_ddof=1,
                    census_audit_covariance_ddof=0,
                    loss_formula="mean_D_error + 0.5*D_covariance_error + 0.5*D_H_covariance_error",
                    matrix_error_reduction="squared matrix error averaged over second (D or H) axis, then averaged over first D axis using D dimension weights",
                    no_pointwise_endpoint_target=True, no_rng_consumed_by_constructor=True,
                    n_eligible=self.n_eligible, n_classes=self.n_classes,
                    buffer_dtype=str(self.previous_fields.dtype),
                    quotas=values("quotas"), class_real_counts=values("class_real_counts"),
                    delta_dimension_weights=values("delta_dimension_weights"),
                    global_D_mean=values("global_delta_mean"), global_D_std=values("global_delta_std"),
                    global_H_mean=values("global_history_mean"), global_H_std=values("global_history_std"),
                    group_D_means=values("group_delta_means"), group_H_means=values("group_history_means"),
                    group_D_covariances=values("group_delta_covariances"),
                    group_H_covariances=values("group_history_covariances"),
                    group_D_H_covariances=values("group_delta_history_covariances"),
                    group_masses=values("group_masses"), group_real_counts=values("group_real_counts"),
                    eligible_groups=values("eligible_groups"),
                    eligible_position_context=dict(endpoint_ids=values("endpoint_ids"),
                        endpoint_labels=values("endpoint_labels"), quota_probabilities=values("row_quota_probabilities"),
                        history_groups=values("history_groups"), previous_fields=values("previous_fields"),
                        real_training_endpoint_PM25=values("real_endpoint_pm"),
                        real_training_endpoint_PM25_gt75=values("real_endpoint_high"),
                        previous2_PM25=values("previous2_pm"), H_raw=values("history_raw"),
                        H_standardized=values("history_standardized")))
