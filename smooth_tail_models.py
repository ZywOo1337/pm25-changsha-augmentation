"""Regularized smooth tail regressors with training-real-only preprocessing."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class SmoothRidgeTail:
    def __init__(self, degree, regularization=.1):
        if degree not in (1, 2) or regularization <= 0:
            raise ValueError('Only the fixed positive-regularized degree1/2 candidates are supported')
        self.degree = degree
        self.regularization = regularization

    def fit(self, x, y, sample_weight, real_x):
        x, y, w, real = [np.asarray(value, dtype=float) for value in (x, y, sample_weight, real_x)]
        if x.ndim != 2 or real.ndim != 2 or x.shape[1] != real.shape[1] or len(x) != len(y) or w.shape != y.shape:
            raise ValueError('Invalid paired training arrays')
        if not all(np.isfinite(value).all() for value in (x, y, w, real)) or np.any(w <= 0):
            raise ValueError('Nonfinite training values or nonpositive weights')
        self.n_real_ = len(real)
        np.testing.assert_array_equal(x[:self.n_real_], real)
        self.training_max_ = float(y[:self.n_real_].max())
        self.input_scaler_ = StandardScaler().fit(real)
        real_standard = self.input_scaler_.transform(real)
        self.polynomial_ = PolynomialFeatures(self.degree, include_bias=False).fit(real_standard)
        real_basis = self.polynomial_.transform(real_standard)
        self.basis_scaler_ = StandardScaler().fit(real_basis)
        self.n_output_features_ = real_basis.shape[1]
        design = self.transform(x)
        self.ridge_ = Ridge(alpha=self.regularization * self.n_real_, fit_intercept=True, solver='svd')
        self.ridge_.fit(design, y, sample_weight=w)
        return self

    def transform(self, x):
        return self.basis_scaler_.transform(self.polynomial_.transform(self.input_scaler_.transform(x)))

    def predict_raw(self, x):
        return self.ridge_.predict(self.transform(np.asarray(x, dtype=float)))

    def predict(self, x):
        return np.maximum(0., self.predict_raw(x))
