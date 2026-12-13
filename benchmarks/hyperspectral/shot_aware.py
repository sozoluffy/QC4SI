"""Training-only finite-shot selection for the projected chain kernel.

Compare an ideal-CV choice with shot-aware CV at a fixed 10,000 shots
per observable. Folds and input features match projected_study; the candidate grid is widened at previously selected edges for both quantum and classical models.
Shot-aware CV averages two independent measurement replicates in every fold.
Both choices are evaluated on the same three new measurement seeds per draw.
No test labels are used to pick parameters or shot budgets.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import itertools
import time
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from standard_split import StandardScene
from best import random_split
from local_context import matrices
from features_study import build_features
from projected_study import embed, gamma_base, noisy_measurements, fit_predict

SCALES = (.003125, .0125, .05, .2, .8, 3.2)
WIDTHS = (.005, .05, .5, 5., 50., 500., 5000.)
CS = (.1, 1., 10., 100., 1000., 10000., 100000.)
SHOTS = 10000
CV_REPLICATES = 2
EVAL_REPLICATES = 3
CANDIDATES = list(itertools.product(SCALES, WIDTHS, CS))


def select(scene, protocol, matrix, train, y, folds, seed):
    models = ('ideal_selection', 'shot_aware', 'raw_rbf', 'polynomial_rbf')
    candidates = {m: list(itertools.product(SCALES if m in models[:2] else (0.,), WIDTHS, CS)) for m in models}
    totals = {m: np.zeros(len(candidates[m])) for m in models}
    for fold, (a, b) in enumerate(folds):
        fm = matrix if protocol == 'blocks' else build_features(scene, 'morphology', train[a], False)
        scaler = StandardScaler().fit(fm[train[a]])
        x, v = scaler.transform(fm[train[a]]), scaler.transform(fm[train[b]])
        for model in ('chain_projection', 'raw_rbf', 'polynomial_rbf'):
            for scale in (SCALES if model == 'chain_projection' else (0.,)):
                phi, val = embed(x, model, scale), embed(v, model, scale)
                modes = ['ideal_selection', 'shot_aware'] if model == 'chain_projection' else [model]
                for mode in modes:
                    for replicate in range(CV_REPLICATES if mode == 'shot_aware' else 1):
                        if mode == 'shot_aware':
                            rng = np.random.default_rng(810000 + seed * 1000 + fold * 10 + replicate)
                            p, q = noisy_measurements(phi, SHOTS, rng), noisy_measurements(val, SHOTS, rng)
                        else:
                            p, q = phi, val
                        dt = euclidean_distances(p, squared=True)
                        dv = euclidean_distances(q, p, squared=True)
                        base = gamma_base(p)
                        for width in WIDTHS:
                            kt, kv = np.exp(-base * width * dt), np.exp(-base * width * dv)
                            for C in CS:
                                i = candidates[mode].index((scale, width, C))
                                prediction = SVC(kernel='precomputed', C=C).fit(kt, y[a]).predict(kv)
                                totals[mode][i] += (prediction == y[b]).sum() / (len(y) * (CV_REPLICATES if mode == 'shot_aware' else 1))
    out = {}
    for mode in models:
        i = int(np.argmax(totals[mode]))
        scale, width, C = candidates[mode][i]
        out[mode] = {'encoding_scale': scale, 'width_multiplier': width, 'C': C,
                     'validation_accuracy': float(100 * totals[mode][i]),
                     'candidate_accuracies': (100 * totals[mode]).tolist()}
    return out


def main():
    started = time.time()
    pending = []
    for protocol in ('blocks', 'random_10', 'standard'):
        scene = StandardScene() if protocol == 'standard' else Scene('indian_pines', **({'min_pixels': 0} if protocol == 'random_10' else {}))
        for seed in range(1 if protocol == 'standard' else 3):
            if protocol == 'standard':
                train, test = scene.train_index, scene.test_index
            elif protocol == 'blocks':
                train, test = scene.sample_training(100, seed), scene.test_index
            else:
                train, test = random_split(scene, .1, seed)
            matrix = matrices(scene, True)['mean3'] if protocol == 'blocks' else build_features(scene, 'morphology', train, False)
            y = scene.labels[train]
            folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(train, y, scene.block_id[train])) if protocol == 'blocks' else list(StratifiedKFold(3, shuffle=True, random_state=seed).split(train, y))
            if protocol == 'blocks':
                assert all(set(scene.block_id[train[a]]).isdisjoint(scene.block_id[train[b]]) for a, b in folds)
            selected = select(scene, protocol, matrix, train, y, folds, seed)
            pending.append((protocol, seed, scene, train, test, matrix, selected))
            print(protocol, seed, 'selection complete', round(time.time() - started), flush=True)
    save_json(RESULTS / 'shot_aware_selection.json', [{'protocol':p, 'seed':s, 'models':selected} for p,s,_,_,_,_,selected in pending])
    result = {'design': __doc__, 'shots': SHOTS, 'cv_replicates': CV_REPLICATES,
              'evaluation_replicates': EVAL_REPLICATES,
              'grid': {'scales': SCALES, 'width_multipliers': WIDTHS, 'C': CS},
              'measurement_model': 'Independent binomial samples per X/Y observable and input, without cross-qubit correlations, hardware noise or readout error. All X observables can in principle be measured jointly in one setting, and all Y in a second: 20,000 circuit preparations per input per measurement replicate, CV samples six scales over three folds and two noise replicates: 720,000 preparations per training pixel across all validation measurements, in addition to each final evaluation replicate. Exact classical projected features generate the binomial means.',
              'limitations': 'Same repeatedly examined Indian Pines scene and label-informed held-out partition; random and standard feature windows overlap. Standard split has one fixed training set, not three independent training draws. Inner block CV has a balanced sample; test class proportions differ. The noise model ignores correlations and device noise. Multiple tuning grid searches and CV measurement replicates incur additional costs. The grid extends the prior noiseless study at previously selected edges; remaining edge choices should be treated as exploratory.',
              'protocols': {}}
    for protocol, seed, scene, train, test, matrix, selected in pending:
        scaler = StandardScaler().fit(matrix[train])
        x, xtest = scaler.transform(matrix[train]), scaler.transform(matrix[test])
        predictions = {}
        for name, params in selected.items():
            model = 'chain_projection' if name in ('ideal_selection', 'shot_aware') else name
            count = EVAL_REPLICATES if model == 'chain_projection' else 1
            predictions[name] = [fit_predict(x, xtest, scene.labels[train], model, params, SHOTS if model == 'chain_projection' else None, 990000 + seed * 10 + k) for k in range(count)]
        record = {'seed': seed, 'train_pixels': len(train), 'test_pixels': len(test), 'dimensions': matrix.shape[1],
                  'parameters': selected,
                  'scores': {name: [score(scene.labels[test], p, scene.num_classes) for p in ps] for name, ps in predictions.items()}}
        result['protocols'].setdefault(protocol, {'runs': []})['runs'].append(record)
        if seed == 0 and protocol in ('blocks', 'standard'):
            np.savez_compressed(RESULTS / f'shot_aware_maps_{protocol}.npz', test=test, ideal_selection=predictions['ideal_selection'][0].astype(np.uint8), shot_aware=predictions['shot_aware'][0].astype(np.uint8))
    for protocol, data in result['protocols'].items():
        data['summary'] = {}
        for name in ('ideal_selection', 'shot_aware', 'raw_rbf', 'polynomial_rbf'):
            oa = np.array([[r['overall_accuracy'] for r in run['scores'][name]] for run in data['runs']])
            aa = np.array([[r['average_accuracy'] for r in run['scores'][name]] for run in data['runs']])
            data['summary'][name] = {'overall_accuracy_mean': float(oa.mean()), 'overall_accuracy_training_draw_std': float(oa.mean(axis=1).std()) if len(oa) > 1 else None, 'overall_accuracy_by_draw_and_shot': oa.tolist(), 'shot_std_by_training_draw': oa.std(axis=1).tolist() if oa.shape[1] > 1 else None, 'average_accuracy_mean': float(aa.mean()), 'average_accuracy_training_draw_std': float(aa.mean(axis=1).std()) if len(aa) > 1 else None}
        a = np.array(data['summary']['shot_aware']['overall_accuracy_by_draw_and_shot'])
        b = np.array(data['summary']['ideal_selection']['overall_accuracy_by_draw_and_shot'])
        data['summary']['paired_gain'] = {'mean': float((a-b).mean()), 'training_draw_std': float((a-b).mean(axis=1).std()) if len(a) > 1 else None, 'by_draw_and_shot': (a-b).tolist()}
        print(protocol, data['summary'], flush=True)
    result['seconds'] = time.time() - started
    save_json(RESULTS / 'indian_pines_shot_aware.json', result)

if __name__ == '__main__':
    main()
