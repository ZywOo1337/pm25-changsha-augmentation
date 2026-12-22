"""Differentiable constraints in train-standardized physical coordinates."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def exact_quotas(counts: np.ndarray, total: int) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    if total < 0 or np.any(counts <= 0):
        raise ValueError("Quotas require nonnegative total and positive cluster counts.")
    weights = 1.0 / counts
    ideal = total * weights / weights.sum()
    quotas = np.floor(ideal).astype(int)
    order = np.argsort(-(ideal - quotas), kind="stable")
    quotas[order[:total - int(quotas.sum())]] += 1
    return quotas


def balance_index(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    return float(1 - np.mean((counts - counts.mean()) ** 2) / counts.mean() ** 2)


def covariance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - a.mean()) * (b - b.mean())).mean()


def physical_penalties(full: torch.Tensor, train_std: torch.Tensor, y_index: int,
                       di_index: int, ri_index: int, peak_scaled: float,
                       tolerance: float = 0.01, peak_standardize: bool = False) -> dict[str, torch.Tensor]:
    """Scale covariance by training standard deviations, never by fake std.

    Peak is a normalized squared exceedance; no fixed 150 ug/m3 assumption.
    Positive DI covariance and negative RI covariance are penalized with slack.
    """
    y = full[:, y_index]
    cov_di = covariance(y, full[:, di_index]) / (train_std[y_index] * train_std[di_index])
    cov_ri = covariance(y, full[:, ri_index]) / (train_std[y_index] * train_std[ri_index])
    peak = torch.relu(y - peak_scaled).square().mean()
    if peak_standardize:
        peak = peak / train_std[y_index].square().clamp_min(1e-10)
    return {
        "peak": peak,
        "diffusion": torch.relu(cov_di - tolerance),
        "chemistry": torch.relu(-cov_ri - tolerance),
        "cov_di": cov_di,
        "cov_ri": cov_ri,
    }


class PhysicalMap(nn.Module):
    """Generate primitive variables; derive WS/DI/RI exactly in physical units.

    Domain projection is shared by every GAN ablation. It is separate from the
    tested peak/covariance losses, so ablations isolate those loss terms.
    """
    def __init__(self, primitive_names: list[str], minimum: np.ndarray,
                 span: np.ndarray, full_minimum: np.ndarray, full_span: np.ndarray):
        super().__init__()
        self.names = primitive_names
        self.register_buffer("minimum", torch.as_tensor(minimum, dtype=torch.float32))
        self.register_buffer("span", torch.as_tensor(span, dtype=torch.float32))
        self.register_buffer("full_minimum", torch.as_tensor(full_minimum, dtype=torch.float32))
        self.register_buffer("full_span", torch.as_tensor(full_span, dtype=torch.float32))
        nonnegative = {"PM25", "MDA8", "NO2", "BLH", "SSR", "SLP", "TP", "T2m"}
        self.nonnegative = [i for i, n in enumerate(self.names) if n in nonnegative]

    def forward(self, primitive_scaled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = primitive_scaled * self.span + self.minimum
        cols = []
        for i, name in enumerate(self.names):
            col = raw[:, i]
            if i in self.nonnegative:
                col = torch.relu(col)
            if name == "RH":
                col = col.clamp(0, 100)
            if name == "TCC":
                col = col.clamp(0, 1)
            cols.append(col)
        raw = torch.stack(cols, dim=1)
        pos = {n: i for i, n in enumerate(self.names)}
        # Epsilon only at exact zero to avoid an undefined derivative of sqrt.
        ws = torch.sqrt(raw[:, pos["U10"]].square() + raw[:, pos["V10"]].square() + 1e-12)
        di = raw[:, pos["BLH"]] * ws
        ri = raw[:, pos["NO2"]] + raw[:, pos["MDA8"]]
        full_raw = torch.cat([raw, di[:, None], ri[:, None]], dim=1)
        full_scaled = (full_raw - self.full_minimum) / self.full_span
        return full_scaled, full_raw
