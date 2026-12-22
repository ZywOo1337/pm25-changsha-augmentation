"""Mathematical/buffer checks of the new loss; no estimators or data fitting."""
import json
import numpy as np
from balanced_kde_loss_20261016 import BalancedKDELoss


def check():
    labels = np.array([1., 1., 2., 15., 35., 160.])
    weights = np.array([2., 3., .5, 4., 1., .25])
    loss = BalancedKDELoss.from_samples(labels, weights)
    np.testing.assert_array_equal(loss.centers, np.array([1., 2., 15., 35., 160.]))
    np.testing.assert_allclose(loss.probabilities, np.array([5., .5, 4., 1., .25])/10.75, rtol=0, atol=0)
    y = np.array([1., 5., 35., 160., 12.])
    p = np.array([-100., 0., 50., 200., 600.])
    w = np.array([2., .5, 0., 1., 3.])
    g, h = loss.gradient_hessian(y, p, w)
    np.testing.assert_array_equal(g, loss.gradient(y, p, w))
    np.testing.assert_array_equal(h, loss.hessian(y, p, w))
    assert (h >= .5*w).all()
    epsilon = 1e-4
    fdg = (loss.loss(y, p+epsilon, w)-loss.loss(y, p-epsilon, w))/(2*epsilon)
    fdh = (loss.gradient(y, p+epsilon, w)-loss.gradient(y, p-epsilon, w))/(2*epsilon)
    ge, he = float(abs(fdg-g).max()), float(abs(fdh-h).max())
    assert ge < 1e-5 and he < 1e-7, (ge, he)
    gb, hb = np.empty((5, 1), np.float32), np.empty((5, 1), np.float32)
    actual = loss.gradient_hessian(y, p, w, gb, hb)
    np.testing.assert_array_equal(gb[:, 0], g.astype(np.float32))
    np.testing.assert_array_equal(hb[:, 0], h.astype(np.float32))
    assert np.shares_memory(actual[0], gb) and np.shares_memory(actual[1], hb)
    lb = np.empty(5, np.float32); gl = np.empty(5, np.float32)
    loss.loss_gradient(y, p, w, lb, gl)
    np.testing.assert_array_equal(lb, loss.loss(y, p, w).astype(np.float32))
    np.testing.assert_array_equal(gl, g.astype(np.float32))
    intercept = loss.fit_intercept_only(labels, weights)
    residual = float(np.sum(loss.gradient(labels, np.full_like(labels, intercept), weights)))
    assert abs(residual) < 1e-10
    single = BalancedKDELoss(np.array([30.]), np.array([1.]))
    truth = np.array([1., 10., 100.])
    optimum = (truth-single.beta*30)/single.alpha
    np.testing.assert_allclose(single.gradient(truth, optimum), 0, atol=1e-12)
    np.testing.assert_array_equal(single.hessian(truth, optimum), np.full(3, .5))
    # Positive curvature remains on large finite predictions, with no floor.
    assert (loss.hessian(np.array([1., 160.]), np.array([-10000., 10000.])) >= .5).all()
    return dict(verified=True, new_fits=0, gradient_finite_difference_max_error=ge,
        hessian_finite_difference_max_error=he, float32_buffers_exact=True,
        weighted_prior_aggregation_exact=True, strictly_positive_curvature_checked=True,
        unique_intercept_gradient_residual=abs(residual), single_center_finite_optimum_checked=True)


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
