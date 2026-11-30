"""Data-only quadratic vector-field control for the Lorenz reservoir benchmark.

A predeclared quadratic vector field is fitted through a four-substep RK4
integrator to observed transitions. No Lorenz coefficients or RHS are supplied
to the fit. This is a strong low-dimensional dynamics prior, not a general
replacement for a reservoir and not a quantum method. Uses the exact existing
trajectory, normalization, held-out starts, threshold, and forecast horizon.
Three seeded 80% draws of training transitions measure training-sample spread.
"""
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import savgol_coeffs
import reservoir_lorenz as R


def features(x):
    a, b, c = x.T
    return np.column_stack((np.ones(len(x)), a, b, c, a*a, a*b, a*c, b*b, b*c, c*c))


def step(x, weights, substeps=4):
    h = R.DT / substeps
    for _ in range(substeps):
        k1 = features(x) @ weights
        k2 = features(x + h*k1/2) @ weights
        k3 = features(x + h*k2/2) @ weights
        k4 = features(x + h*k3) @ weights
        x = x + h*(k1 + 2*k2 + 2*k3 + k4)/6
    return x


def rollout(x, weights, horizon):
    out = []
    for _ in range(horizon):
        x = np.clip(step(x, weights), -50, 50)
        out.append(x)
    return np.array(out)


def fit(Z, indices):
    # Derivative initialization uses only points entirely inside the training segment.
    coeff = savgol_coeffs(9, 8, deriv=1, delta=R.DT, use='dot')
    derivative = sum(coeff[j] * Z[indices + j - 4] for j in range(9))
    initial = np.linalg.lstsq(features(Z[indices]), derivative, rcond=None)[0]
    def residual(w):
        return (1e4 * (step(Z[indices], w.reshape(10, 3)) - Z[indices + 1])).ravel()
    optimized = least_squares(residual, initial.ravel(), jac='3-point', max_nfev=30,
                              ftol=1e-12, xtol=1e-12, gtol=1e-10)
    if not optimized.success:
        raise RuntimeError(optimized.message)
    return optimized.x.reshape(10, 3), {'evaluations': optimized.nfev, 'train_transition_rmse': float(np.sqrt(np.mean(residual(optimized.x)**2))/1e4)}


def main():
    raw = R.lorenz_series(R.WASHOUT + R.N_TRAIN + R.N_VAL + R.N_TEST + 1)
    train = raw[R.WASHOUT:R.WASHOUT+R.N_TRAIN]
    mean, std = train.mean(0), train.std(0)
    Z = (raw-mean)/std
    v0, t0 = R.WASHOUT+R.N_TRAIN, R.WASHOUT+R.N_TRAIN+R.N_VAL
    starts = t0 + np.arange(R.TEST_STARTS)*((R.N_TEST-R.TEST_HORIZON-1)//(R.TEST_STARTS-1))
    val_starts = v0 + np.arange(R.VAL_STARTS)*((R.N_VAL-R.VAL_HORIZON-1)//(R.VAL_STARTS-1))
    truth = np.stack([Z[s+1:s+1+R.TEST_HORIZON] for s in starts], 1)
    val_truth = np.stack([Z[s+1:s+1+R.VAL_HORIZON] for s in val_starts], 1)
    pool = np.arange(R.WASHOUT+4, v0-4)
    pending = []
    for seed in range(3):
        indices = np.sort(np.random.default_rng(seed).choice(pool, int(.8*len(pool)), replace=False))
        assert indices.min()-4 >= R.WASHOUT and indices.max()+4 < v0
        weights, details = fit(Z[:v0], indices)
        validation = rollout(Z[val_starts], weights, R.VAL_HORIZON)
        details.update(seed=seed, training_transitions=len(indices), parameters=30,
                       validation_valid_time_mean=float(R.valid_time(validation, val_truth).mean()), weights=weights.tolist())
        pending.append((weights, details))
        print('fit', seed, details['train_transition_rmse'], flush=True)
    rows, first = [], None
    for weights, details in pending:
        pred = rollout(Z[starts], weights, R.TEST_HORIZON)
        times = R.valid_time(pred, truth)
        details.update(valid_time_mean=float(times.mean()), valid_time_median=float(np.median(times)), valid_times=times.tolist(),
                       horizon_censored_fraction=float(np.mean(times >= R.TEST_HORIZON*R.DT*R.LYAPUNOV)),
                       test_one_step_rmse=float(np.sqrt(np.mean((step(Z[t0:-1], weights)-Z[t0+1:])**2))))
        rows.append(details)
        if first is None: first = pred
    baseline = json.loads((R.OUT/'reservoir_lorenz.json').read_text())['metrics']
    values = [r['valid_time_mean'] for r in rows]
    result = {'design': __doc__, 'runs': rows,
              'valid_time': {'mean': float(np.mean(values)), 'std': float(np.std(values)), 'median': float(np.median(values))},
              'existing_baselines': baseline['test_valid_time_lyapunov_times'],
              'horizon_lyapunov_times': R.TEST_HORIZON*R.DT*R.LYAPUNOV,
              'limitations': 'Noiseless fully observed three-dimensional system, quadratic dynamics prior, known sampling interval and matched RK4 integrator. Not noise-tested. Three training draws on one trajectory; original reservoirs use five random reservoir seeds and all training transitions. Horizon-censored results are lower bounds.'}
    (R.OUT/'polynomial_lorenz.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'runs'}, indent=2), flush=True)
    # Forecast at the first held-out start; drawn with the two reservoirs by climate/figures.py.
    t = np.arange(1,R.TEST_HORIZON+1)*R.DT*R.LYAPUNOV
    np.savez_compressed(R.OUT/'polynomial_lorenz.npz', lead_time=t, truth_x=truth[:,0,0]*std[0]+mean[0],
                        forecast_x=first[:,0,0]*std[0]+mean[0], valid_times=np.array(rows[0]['valid_times']) if 'valid_times' in rows[0] else np.array([]))

if __name__ == '__main__':
    main()
