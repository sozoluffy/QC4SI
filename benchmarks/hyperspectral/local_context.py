"""Training-only selection of small spectral neighbourhoods on Indian Pines.

Run: .venv/bin/python benchmarks/hyperspectral/local_context.py
The candidate grid is fixed before evaluation. Blocks never share filter inputs.
Inner scaling is fitted anew in each fold. No quantum hardware is involved.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, Features, RESULTS, save_json, score
from best import random_split
from methods import SvmAllBands

GRID = {'svc__C': [10, 100, 1000], 'svc__gamma': ['scale', .01, .1]}
KINDS = ['spectra', 'mean3', 'mean5', 'differences']


def matrices(scene, blocked):
    cube = scene.cube.reshape(scene.height, scene.width, -1)
    result = {'spectra': scene.cube,
              'differences': np.concatenate([scene.cube, np.diff(scene.cube, axis=1)], axis=1)}
    regions = scene.image(scene.block_id) if blocked else np.zeros((scene.height, scene.width), int)
    for size in (3, 5):
        out = np.zeros_like(cube)
        for region in np.unique(regions):
            mask = regions == region
            weight = uniform_filter(mask.astype(np.float32), size, mode='constant')
            total = uniform_filter(cube * mask[..., None], (size, size, 1), mode='constant')
            out[mask] = total[mask] / np.maximum(weight[mask, None], 1e-9)
        result[f'mean{size}'] = out.reshape(scene.cube.shape)
    return result


def main():
    payload = {'scene': 'Indian Pines', 'candidate_grid': GRID, 'candidates': KINDS,
               'selection': '3-fold training-only CV; stratified groups by block for blocks, stratified pixels for random_10; scaler fitted inside folds',
               'limitations': 'Existing label-informed block partition retained for comparability. Fixed partition, three training draws, not independent scenes. Random protocol has overlapping neighbourhoods. Differences are adjacent retained-band differences, not wavelength-calibrated derivatives.',
               'protocols': {}}
    maps = None
    # Complete all model selection before evaluating any new test predictions.
    pending = []
    for protocol in ('blocks', 'random_10'):
        scene = Scene('indian_pines', **({'min_pixels': 0} if protocol == 'random_10' else {}))
        features = matrices(scene, protocol == 'blocks')
        for seed in range(3):
            train, test = (scene.sample_training(100, seed), scene.test_index) if protocol == 'blocks' else random_split(scene, .1, seed)
            y = scene.labels[train]
            if protocol == 'blocks':
                folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(train, y, scene.block_id[train]))
                assert all(not set(scene.block_id[train[a]]) & set(scene.block_id[train[b]]) for a, b in folds)
            else:
                folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(train, y))
            choices = []
            for kind in KINDS:
                search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), GRID, cv=folds, n_jobs=1).fit(features[kind][train], y)
                choices.append((float(search.best_score_), kind, search.best_estimator_, search.best_params_))
                print(protocol, seed, kind, 'CV', round(search.best_score_, 4), flush=True)
            winner = max(choices, key=lambda item: item[0])
            baseline = SvmAllBands()
            base_features = Features(scene, train)
            baseline.fit(base_features, scene.cube[train], y, seed)
            pending.append((protocol, seed, scene, features, train, test, winner, choices, baseline, base_features))
    save_json(RESULTS / 'indian_pines_local_selection.json', {
        'candidate_grid': GRID, 'candidates': KINDS, 'selected_before_test_evaluation': [
            {'protocol': p, 'seed': seed, 'kind': winner[1], 'params': winner[3], 'cv': winner[0]}
            for p, seed, _, _, _, _, winner, _, _, _ in pending]})
    for protocol, seed, scene, features, train, test, winner, choices, baseline, base_features in pending:
        prediction = winner[2].predict(features[winner[1]])
        control = baseline.predict(base_features, scene.cube[test])
        record = {'seed': seed, 'selected': winner[1], 'params': winner[3],
                  'validation_accuracy': 100 * winner[0], 'candidate_validation': {x[1]: 100*x[0] for x in choices},
                  'train_pixels': len(train), 'test_pixels': len(test),
                  'selected_score': score(scene.labels[test], prediction[test], scene.num_classes),
                  'baseline_score': score(scene.labels[test], control, scene.num_classes)}
        payload['protocols'].setdefault(protocol, {'classes': scene.classes, 'runs': []})['runs'].append(record)
        print(protocol, seed, 'TEST', record['selected_score']['overall_accuracy'], 'baseline', record['baseline_score']['overall_accuracy'], flush=True)
        if protocol == 'blocks' and seed == 0:
            maps = (scene, test, prediction, control)
    for data in payload['protocols'].values():
        for key in ('selected_score', 'baseline_score'):
            values = [r[key]['overall_accuracy'] for r in data['runs']]
            data[key] = {'mean': float(np.mean(values)), 'std': float(np.std(values)), 'values': values}
        delta = np.array(data['selected_score']['values']) - data['baseline_score']['values']
        data['paired_delta'] = {'mean': float(delta.mean()), 'std': float(delta.std()), 'values': delta.tolist()}
    save_json(RESULTS / 'indian_pines_local_context.json', payload)
    # Predictions for training draw 0 on held-out blocks; drawn by figures.py.
    scene, test, pred, control = maps
    np.savez_compressed(RESULTS / 'indian_pines_local_maps.npz', test=test, selected=pred.astype(np.uint8),
                        baseline=control.astype(np.uint8))

if __name__ == '__main__':
    main()
