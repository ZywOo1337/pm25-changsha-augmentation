"""Serializable, X-only residual calibration over a frozen concentration model.

The calibration caller must supply genuinely out-of-fold *real* prefix rows.
This helper never creates, fits, or changes a concentration predictor or risk gate.
"""
from dataclasses import dataclass
import hashlib
import numpy as np

PROCESS_NAMES = ('previous_PM_minus_original_prediction', 'previous_PM_change',
                 'NO2_change', 'log_DI_ratio')
METHODS = ('scalar', 'unconstrained', 'signconstrained')
MINIMUM_HIGH_ROWS = 20
RIDGE_FACTOR = .01
EXTRA_FEATURES = ('NO2lag1', 'DIlag1')


def _vector(value, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError(f'{name} must be a finite one-dimensional array')
    return array


def _risk(value):
    array = _vector(value, 'g')
    if np.any((array < 0.) | (array > 1.)):
        raise ValueError('g must be a probability in [0, 1]')
    return array


def _process(value, n):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (n, 4) or not np.isfinite(array).all():
        raise ValueError('D must have shape (n, 4) and contain finite values')
    return array


def _array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value, dtype='<f8').tobytes()).hexdigest()


def process_features(x, original_prediction, feature_names):
    """Compute four process quantities from observable inputs and frozen p only."""
    names = list(feature_names)
    array = np.asarray(x, dtype=np.float64)
    p = _vector(original_prediction, 'original_prediction')
    if array.ndim != 2 or array.shape != (len(p), len(names)) or not np.isfinite(array).all():
        raise ValueError('x must be a finite (n, len(feature_names)) matrix')
    if len(set(names)) != len(names):
        raise ValueError('feature_names must be unique')
    pos = {name: i for i, name in enumerate(names)}
    required = ('PM25_lag1', 'PM25_lag2', 'NO2', 'NO2lag1', 'DI', 'DIlag1')
    if any(name not in pos for name in required):
        raise ValueError(f'process inputs require {required}')
    previous_pm = array[:, pos['PM25_lag1']]
    di, previous_di = array[:, pos['DI']], array[:, pos['DIlag1']]
    if np.any(di <= -1.) or np.any(previous_di <= -1.):
        raise ValueError('DI and DIlag1 must be greater than -1 for log1p')
    return np.column_stack((previous_pm-p, previous_pm-array[:,pos['PM25_lag2']],
        array[:,pos['NO2']]-array[:,pos['NO2lag1']], np.log1p(di)-np.log1p(previous_di)))


@dataclass
class ResidualCalibrator:
    method: str
    coefficients: np.ndarray
    process_mean: np.ndarray
    process_std: np.ndarray
    cap: float
    enabled: bool
    fit_rows: int
    high_rows: int
    ridge_lambda: float

    def design(self, g, D):
        g = _risk(g)
        D = _process(D, len(g))
        return g[:, None]*np.column_stack((np.ones(len(g)), (D-self.process_mean)/self.process_std))

    def raw_correction(self, g, D):
        design = self.design(g,D)
        if not self.enabled:
            return np.zeros(len(design), dtype=np.float64)
        return design@self.coefficients

    def correction(self, g, D):
        return np.clip(self.raw_correction(g,D), -self.cap, self.cap)

    def predict(self, p, g, D):
        """Apply fixed correction/cap and nonnegative output to frozen p."""
        p = _vector(p,'p')
        correction = self.correction(g,D)
        if len(p)!=len(correction):
            raise ValueError('p and calibration rows must have identical lengths')
        return np.maximum(0.,p+correction)

    def metadata(self):
        return dict(method=self.method, coefficients=self.coefficients.tolist(),
            process_names=list(PROCESS_NAMES), process_mean=self.process_mean.tolist(),
            process_std=self.process_std.tolist(), cap=self.cap, enabled=self.enabled,
            fit_rows=self.fit_rows, high_rows=self.high_rows, ridge_lambda=self.ridge_lambda)


def fit_calibrator(method, p, g, D, y):
    """Fit a small analytical/convex calibration to caller-supplied real OOF rows.

    No final/outer validation observations belong here. The returned audit cannot
    verify temporal provenance: the runner must record and verify it separately.
    """
    method = {'ridge':'unconstrained', 'sign_constrained':'signconstrained'}.get(method,method)
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    p, g, y = _vector(p,'p'), _risk(g), _vector(y,'y')
    if len(p) != len(g) or len(p) != len(y):
        raise ValueError('p, g, and y must have identical lengths')
    D = _process(D,len(p))
    n, high = len(p), y>75.
    n_high = int(high.sum())
    residual = y-p
    w = np.where(high,8.,1.)
    if n:
        w /= w.mean()
        mean = np.average(D,axis=0,weights=w)
        std = np.sqrt(np.average((D-mean)**2,axis=0,weights=w))
        constant = std < 1e-12
        std = np.where(constant,1.,std)
    else:
        mean, std, constant = np.zeros(4), np.ones(4), np.ones(4,dtype=bool)
    cap = float(np.quantile(np.abs(residual[high]),.95)) if n_high>=MINIMUM_HIGH_ROWS else 0.
    regularization = RIDGE_FACTOR*n if method!='scalar' else 0.
    coefficients = np.zeros(5,dtype=np.float64)
    reason = 'fitted'
    enabled = n_high>=MINIMUM_HIGH_ROWS and cap>0. and np.any(g>0.)
    if n_high<MINIMUM_HIGH_ROWS:
        reason = 'fewer_than_20_observed_high_OOF_rows'
    elif cap==0.:
        reason = 'zero_high_residual_cap'
    elif not np.any(g>0.):
        reason = 'zero_risk_for_all_OOF_rows'
    solver = None
    if enabled:
        design = g[:,None]*np.column_stack((np.ones(n),(D-mean)/std))
        if method=='scalar':
            coefficients[0] = max(0.,float(np.sum(w*g*residual)/np.sum(w*g*g)))
            solver = dict(name='closed_form_nonnegative_scalar',success=True)
        else:
            a, b = np.sqrt(w)[:,None]*design, np.sqrt(w)*residual
            penalty = np.zeros((4,5),dtype=np.float64)
            penalty[:,1:] = np.eye(4)*np.sqrt(regularization)
            augmented_a = np.concatenate((a,penalty),axis=0)
            augmented_b = np.concatenate((b,np.zeros(4)),axis=0)
            if method=='unconstrained':
                coefficients = np.linalg.solve(augmented_a.T@augmented_a,augmented_a.T@augmented_b)
                solver = dict(name='weighted_augmented_normal_equations',success=True)
            else:
                from scipy.optimize import lsq_linear
                solution = lsq_linear(augmented_a,augmented_b,
                    bounds=([-np.inf,0.,0.,0.,-np.inf],[np.inf,np.inf,np.inf,np.inf,0.]),
                    tol=1e-10,lsmr_tol=1e-12,max_iter=500)
                if not solution.success:
                    raise RuntimeError(f'bounded calibration solve failed: {solution.message}')
                coefficients = solution.x
                solver = dict(name='scipy.optimize.lsq_linear',success=bool(solution.success),
                    status=int(solution.status),iterations=int(solution.nit),optimality=float(solution.optimality))
        if not np.isfinite(coefficients).all():
            raise ValueError('calibration solve produced nonfinite coefficients')
    calibrator = ResidualCalibrator(method,coefficients,mean,std,cap,enabled,n,n_high,regularization)
    raw = calibrator.raw_correction(g,D)
    clipped = calibrator.correction(g,D)
    audit = dict(**calibrator.metadata(),fit_status=reason,solver=solver,
        relative_high_target_weight=8.,normalized_weight_mean=float(w.mean()) if n else None,
        normalized_weight_sum=float(w.sum()),std_is_weighted_population=True,
        constant_process_columns=np.flatnonzero(constant).tolist(),
        intercept_penalized=False,penalized_columns=list(PROCESS_NAMES) if method!='scalar' else [],
        cap_rule='95th percentile abs(y-p) among real OOF y>75; minimum 20 high rows',
        raw_weighted_SSE=float(np.sum(w*(residual-raw)**2)),
        clipped_weighted_SSE=float(np.sum(w*(residual-clipped)**2)),
        original_weighted_SSE=float(np.sum(w*residual**2)),
        sign_constraint_interpretation='conditional slope signs holding risk and original p fixed; not global model monotonicity',
        target_provenance_verified_by_helper=False,caller_must_supply_real_chronological_OOF_only=True,
        input_sha256={name:_array_hash(value) for name,value in [('p',p),('g',g),('D',D),('y',y),('weights',w)]},
        new_concentration_regressor_fits=0,new_classifier_fits=0,new_GAN_fits=0)
    return calibrator,audit


@dataclass
class CalibratedRegressor:
    """Frozen 26-input original/risk models plus a 28-input process calibration."""
    original: object
    risk_gate: object
    calibrator: ResidualCalibrator
    feature_names: list

    def __post_init__(self):
        self.feature_names = list(self.feature_names)
        if len(self.feature_names)!=28 or self.feature_names[-2:]!=list(EXTRA_FEATURES):
            raise ValueError('feature_names must be old history26 followed by NO2lag1, DIlag1')
        if self.feature_names[:26] != list(self.original.feature_names):
            raise ValueError('first 26 inputs must exactly match original model feature order')
        if self.risk_gate is None:
            raise ValueError('an independent real-only risk gate must be supplied')

    def _all_components(self,x):
        array = np.asarray(x,dtype=np.float64)
        if array.ndim!=2 or array.shape[1]!=28 or not np.isfinite(array).all():
            raise ValueError('prediction requires a finite 28-column X matrix')
        old = tuple(np.asarray(v,dtype=np.float64) for v in self.original.predict_components(array[:,:26]))
        if len(old)!=5:
            raise ValueError('original model must return five components')
        p,base,tail,probability,fraction = old
        if any(v.shape!=(len(array),) or not np.isfinite(v).all() for v in old):
            raise ValueError('original model components must be finite (n,) arrays')
        probabilities = np.asarray(self.risk_gate.predict_proba(array[:,:26]),dtype=np.float64)
        classes = np.asarray(self.risk_gate.classes_)
        if probabilities.shape!=(len(array),len(classes)):
            raise ValueError('risk_gate predict_proba shape does not match its classes')
        positive = np.flatnonzero(classes==1)
        g = probabilities[:,positive[0]] if len(positive)==1 else np.zeros(len(array))
        g = _risk(g)
        D = process_features(array,p,self.feature_names)
        raw = self.calibrator.raw_correction(g,D)
        correction = np.clip(raw,-self.calibrator.cap,self.calibrator.cap)
        corrected = np.maximum(0.,p+correction)
        return dict(prediction=corrected,original_prediction=p,base_prediction=base,
            tail_prediction=tail,original_gate_probability=probability,original_mixing_fraction=fraction,
            calibration_risk_probability=g,process_features=D,raw_correction=raw,
            clipped_correction=correction)

    def predict(self,x):
        return self._all_components(x)['prediction']

    def predict_components(self,x):
        """Legacy five-slot interface: corrected p; unchanged old four components."""
        parts = self._all_components(x)
        return tuple(parts[k] for k in ('prediction','base_prediction','tail_prediction',
            'original_gate_probability','original_mixing_fraction'))

    def calibration_components(self,x):
        """Detailed, explicitly named original/risk/process/correction diagnostics."""
        return self._all_components(x)
