"""Synthetic-only independent KKT/finite-difference checks; no data files."""
from itertools import product
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.optimize import minimize
import chemistry_spatial_baseline_20261019 as tested


def self_check():
    rng = np.random.default_rng(191019)
    n = 120
    z = rng.normal(size=(n, 4))*np.array([4., 7., 300., 11.])+np.array([50., 20., 900., 80.])
    city = np.eye(3)[np.arange(n)%3]
    mean, scale = z.mean(0), z.std(0, ddof=0)
    h = np.column_stack([(z-mean)/scale, city])
    np.testing.assert_array_equal(tested.design(z, city, mean, scale), h)
    checks = []
    finite_errors = []
    for active in product([False, True], repeat=3):
        truth = np.array([.25, -2.5 if active[0] else 2.5,
                          2.5 if active[1] else -2.5,
                          -2.5 if active[2] else 2.5, .1, -.2, .3])
        target = h@truth+.01*rng.normal(size=n)
        eta, ridge = .2, 1e-3

        def independent(theta):
            error = h@theta-target
            signed = np.array([-theta[1], theta[2], -theta[3]])
            positive = np.maximum(signed, 0.)
            objective = float(np.mean(error**2)+ridge*np.sum(theta[:4]**2)+eta*np.sum(positive**2))
            gradient = 2*np.mean(h*error[:, None], axis=0)
            gradient[:4] += 2*ridge*theta[:4]
            gradient[[1, 2, 3]] += 2*eta*positive*np.array([-1., 1., -1.])
            return objective, gradient

        result = tested.solve(h, target, eta=eta, ridge=ridge)
        theta = result['theta']
        objective, gradient = independent(theta)
        np.testing.assert_allclose(result['objective'], objective, atol=2e-14, rtol=2e-13)
        np.testing.assert_allclose(result['gradient'], gradient, atol=2e-14, rtol=2e-12)
        assert np.max(abs(gradient)) < 2e-12
        assert result['actual_active_regime'] == list(active)
        assert result['linear_systems_solved'] == 8
        optimum = minimize(lambda value:independent(value)[0], np.zeros(7),
                           jac=lambda value:independent(value)[1], method='BFGS',
                           options=dict(gtol=1e-10, maxiter=500))
        np.testing.assert_allclose(theta, optimum.x, atol=5e-7, rtol=5e-7)
        np.testing.assert_allclose(objective, independent(optimum.x)[0], atol=5e-12, rtol=5e-12)
        # Explicit finite differences at a nonstationary point exercise signs.
        probe = theta+np.array([.07, .11, -.09, .12, -.03, .02, .01])
        analytic = independent(probe)[1]
        for j in range(7):
            plus, minus = probe.copy(), probe.copy()
            plus[j] += 1e-6
            minus[j] -= 1e-6
            derivative = (independent(plus)[0]-independent(minus)[0])/2e-6
            np.testing.assert_allclose(derivative, analytic[j], atol=3e-8, rtol=3e-6)
            finite_errors.append(abs(derivative-analytic[j]))
        unpenalized = tested.solve(h, target, eta=0., ridge=ridge)
        if not any(active):
            np.testing.assert_array_equal(theta, unpenalized['theta'])
        # Positive ridge on numeric columns plus represented city onehots is SPD.
        quadratic = h.T@h/n+np.diag([ridge]*4+[0.]*3)
        minimum_eigenvalue = float(np.linalg.eigvalsh(quadratic).min())
        assert minimum_eigenvalue > 0
        checks.append(dict(active=list(active), stationary_gradient_Linf=float(np.max(abs(gradient))),
                           scipy_parameter_max_error=float(np.max(abs(theta-optimum.x))),
                           objective=objective, no_sign_Hessian_min_eigenvalue=minimum_eigenvalue))
    # The scaler target is its own supplied training residual, ddof0.
    baseline = z[:, 0]
    absolute = baseline+rng.normal(0., 13., n)
    actual = tested.statistics(z, absolute, baseline)
    np.testing.assert_array_equal(actual['mean'], mean)
    np.testing.assert_array_equal(actual['scale'], scale)
    assert actual['s_res'] == float((absolute-baseline).std(ddof=0))
    model = dict(mean=mean, scale=scale, s_res=actual['s_res'], theta=theta)
    np.testing.assert_array_equal(tested.predict(z, city, model), baseline+(h@theta)*actual['s_res'])
    return dict(passed=True, experiment_data_reads=0, actual_experiment_fits=0,
                synthetic_design_rows=n, active_regimes_checked=8,
                scipy_BFGS_synthetic_crosschecks=8, finite_differences_checked=56,
                finite_difference_max_error=float(max(finite_errors)),
                inactive_penalty_exact_alias_verified=True, scaler_ddof0_checked=True,
                baseline_prediction_rebuilt_exactly=True, checks=checks,
                tested_module_sha256=hashlib.sha256(Path(tested.__file__).read_bytes()).hexdigest(),
                self_check_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(self_check(), ensure_ascii=False, indent=2))
