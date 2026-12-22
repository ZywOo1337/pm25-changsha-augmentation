"""Gaussian-smoothed-prior Balanced MSE adaptation for a scalar HGB head.

Ren et al., CVPR 2022, eq. 3.12: https://arxiv.org/html/2203.16427
This is a fixed full weighted KDE mixture, not minibatch BMC or a quantile loss.
The positive-rise subset is kept, while the Gaussian pseudo-prior has real-line
support. sigma=h=20 are predeclared statistical scales, not atmospheric laws.
"""
import hashlib
import numpy as np
from scipy.special import logsumexp
from sklearn._loss.loss import HalfSquaredError
from asymmetric_tail_models import AsymmetricHalfSquaredError as Buffers


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes()).hexdigest()


class BalancedKDELoss(HalfSquaredError):
    def __init__(self, centers, probabilities, sigma=20., bandwidth=20., sample_weight=None):
        super().__init__(sample_weight=sample_weight)
        self.centers = np.asarray(centers, dtype=np.float64).copy()
        self.probabilities = np.asarray(probabilities, dtype=np.float64).copy()
        if (self.centers.ndim != 1 or not len(self.centers) or
            self.probabilities.shape != self.centers.shape or
            not np.isfinite(self.centers).all() or not np.isfinite(self.probabilities).all() or
            (self.probabilities <= 0).any() or
            not np.isclose(self.probabilities.sum(), 1., rtol=0, atol=1e-12)):
            raise ValueError('Finite centers and normalized positive prior probabilities required')
        if not np.isfinite(sigma) or not np.isfinite(bandwidth) or min(sigma, bandwidth) <= 0:
            raise ValueError('Both fixed scales must be positive and finite')
        self.sigma, self.bandwidth = float(sigma), float(bandwidth)
        self.variance = self.sigma**2+self.bandwidth**2
        self.alpha = self.bandwidth**2/self.variance
        self.beta = self.sigma**2/self.variance
        self.log_probabilities = np.log(self.probabilities)
        self.constant_hessian = False

    @classmethod
    def from_samples(cls, y, weights, sigma=20., bandwidth=20.):
        y, weights = np.asarray(y, dtype=np.float64), np.asarray(weights, dtype=np.float64)
        if (y.ndim != 1 or not len(y) or weights.shape != y.shape or
            not np.isfinite(y).all() or not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError('Aligned finite samples and strictly positive weights required')
        centers, inverse = np.unique(y, return_inverse=True)
        mass = np.bincount(inverse, weights=weights, minlength=len(centers))
        return cls(centers, mass/mass.sum(), sigma, bandwidth)

    def _inputs(self, y_true, raw_prediction, sample_weight):
        truth = np.asarray(y_true, dtype=np.float64)
        prediction = np.asarray(raw_prediction, dtype=np.float64)
        if prediction.ndim == 2 and prediction.shape[1] == 1:
            prediction = prediction[:, 0]
        if truth.ndim != 1 or prediction.shape != truth.shape:
            raise ValueError('Aligned scalar targets/predictions required')
        weight = np.ones(len(truth)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        if (weight.shape != truth.shape or not np.isfinite(truth).all() or
            not np.isfinite(prediction).all() or not np.isfinite(weight).all() or (weight < 0).any()):
            raise ValueError('Finite values and nonnegative aligned weights required')
        return truth, prediction, weight

    def _moments(self, prediction):
        prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
        logits = self.log_probabilities[None, :] - .5*(prediction[:, None]-self.centers[None, :])**2/self.variance
        normalizer = logsumexp(logits, axis=1)
        probability = np.exp(logits-normalizer[:, None])
        mean = np.sum(probability*self.centers[None, :], axis=1)
        variance = np.sum(probability*(self.centers[None, :]-mean[:, None])**2, axis=1)
        return normalizer, mean, variance

    def loss(self, y_true, raw_prediction, sample_weight=None, loss_out=None, n_threads=1):
        y, p, w = self._inputs(y_true, raw_prediction, sample_weight)
        norm, _, _ = self._moments(p)
        # Prediction-independent Gaussian normalizers are omitted.
        return Buffers._output(w*(.5*(p-y)**2+self.sigma**2*norm), loss_out)

    def gradient(self, y_true, raw_prediction, sample_weight=None, gradient_out=None, n_threads=1):
        y, p, w = self._inputs(y_true, raw_prediction, sample_weight)
        _, mean, _ = self._moments(p)
        return Buffers._output(w*(self.alpha*p+self.beta*mean-y), gradient_out)

    def hessian(self, y_true, raw_prediction, sample_weight=None, hessian_out=None, n_threads=1):
        _, p, w = self._inputs(y_true, raw_prediction, sample_weight)
        _, _, variance = self._moments(p)
        return Buffers._output(w*(self.alpha+self.sigma**2*variance/self.variance**2), hessian_out)

    def loss_gradient(self, y_true, raw_prediction, sample_weight=None, loss_out=None, gradient_out=None, n_threads=1):
        y, p, w = self._inputs(y_true, raw_prediction, sample_weight)
        norm, mean, _ = self._moments(p)
        dtype = Buffers._pair_dtype(loss_out, gradient_out)
        return (Buffers._output(w*(.5*(p-y)**2+self.sigma**2*norm), loss_out, dtype),
                Buffers._output(w*(self.alpha*p+self.beta*mean-y), gradient_out, dtype))

    def gradient_hessian(self, y_true, raw_prediction, sample_weight=None, gradient_out=None, hessian_out=None, n_threads=1):
        y, p, w = self._inputs(y_true, raw_prediction, sample_weight)
        _, mean, variance = self._moments(p)
        dtype = Buffers._pair_dtype(gradient_out, hessian_out)
        return (Buffers._output(w*(self.alpha*p+self.beta*mean-y), gradient_out, dtype),
                Buffers._output(w*(self.alpha+self.sigma**2*variance/self.variance**2), hessian_out, dtype))

    def fit_intercept_only(self, y_true, sample_weight=None):
        y = np.asarray(y_true, dtype=np.float64)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        self._inputs(y, np.zeros_like(y), w)
        if not len(y) or w.sum() <= 0:
            raise ValueError('Positive total risk mass required')
        mean_y = float(np.average(y, weights=w))
        lower = (mean_y-self.beta*self.centers.max())/self.alpha
        upper = (mean_y-self.beta*self.centers.min())/self.alpha
        for _ in range(100):
            middle = lower+(upper-lower)/2
            _, prior_mean, _ = self._moments(np.array([middle]))
            gradient = self.alpha*middle+self.beta*prior_mean[0]-mean_y
            if gradient < 0: lower = middle
            else: upper = middle
        return np.float64(lower+(upper-lower)/2)

    def metadata(self):
        return dict(class_name=type(self).__name__, sigma=self.sigma, bandwidth=self.bandwidth,
            gaussian_variance_sum=self.variance, hessian_lower_bound_before_sample_weight=self.alpha,
            centers_sha256=array_sha(self.centers), probabilities_sha256=array_sha(self.probabilities),
            n_prior_centers=len(self.centers), prior='full weighted Gaussian KDE on actual rise training labels',
            prior_has_negative_delta_support=True, risk_scaled_by_sigma_squared=True,
            output_is_location_not_quantile=True, no_hessian_clipping=True,
            risk_weights_applied_once=True, prior_weights_define_same_effective_training_distribution=True)
