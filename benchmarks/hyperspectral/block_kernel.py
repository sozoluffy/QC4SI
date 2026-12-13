"""Predeclared additive ZZ fidelity kernel on 32 PCA inputs (four 8-input blocks).

Average four positive-semidefinite fidelity kernels, rather than multiplying
all subsystem fidelities. Each block is simulated exactly with eight qubits;
there is no entanglement between blocks, no noise, no shots, no hardware claim.
An eight-input kernel and clipped/unclipped RBF SVMs on the same 32 PCA inputs
are controls. This tests added inputs, not quantum advantage.
"""
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from best import random_split
from standard_split import StandardScene
from features_study import build_features
from qc4eo import qsim

torch.set_num_threads(3)
SCALES = (.1, .25, .5, 1.)
CS = (1, 10, 100, 1000)


def states(angles, scale):
    return [qsim.zz_feature_map(torch.from_numpy(angles[:, i:i+8].copy()) * scale, 2, True) for i in range(0, angles.shape[1], 8)]


def kernel(a, b, blocks):
    return sum(qsim.fidelity_kernel(x, y).double().numpy() for x, y in zip(a[:blocks], b[:blocks])) / blocks


def main():
    payload = {'design': __doc__, 'scales': SCALES, 'C': CS, 'protocols': {},
               'limitations': 'Training-only stratified pixel CV, matching the original kernel study. Unsupervised engineered features, PCA and ranges fitted once on all training pixels before CV. No test labels used for fitting or tuning. Block partition is label-count-informed and fixed. Random and standard protocols permit overlapping spatial context. Standard split is deterministic; three draws for other protocols.'}
    pending, maps = [], None
    for protocol in ('standard', 'blocks', 'random_10'):
        scene = StandardScene() if protocol == 'standard' else Scene('indian_pines', **({'min_pixels': 0} if protocol == 'random_10' else {}))
        for seed in range(1 if protocol == 'standard' else 3):
            if protocol == 'standard': train, test = scene.train_index, scene.test_index
            elif protocol == 'blocks': train, test = scene.sample_training(100, seed), scene.test_index
            else: train, test = random_split(scene, .1, seed)
            matrix = build_features(scene, 'morphology', train, region_aware=protocol == 'blocks')
            scaler = StandardScaler().fit(matrix[train])
            pca = PCA(32, svd_solver='full').fit(scaler.transform(matrix[train]))
            raw = pca.transform(scaler.transform(matrix))
            low, high = np.percentile(raw[train], (1, 99), axis=0)
            angles = (np.clip((raw-low)/np.maximum(high-low,1e-9), 0, 1)*np.pi).astype(np.float32)
            y = scene.labels[train]
            cv = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(train, y))
            choices = {1: (-1., None, None), 4: (-1., None, None)}
            for scale in SCALES:
                s = states(angles[train], scale)
                for blocks in (1, 4):
                    K = kernel(s, s, blocks)
                    for C in CS:
                        val = cross_val_score(SVC(kernel='precomputed', C=C), K, y, cv=cv).mean()
                        if val > choices[blocks][0]: choices[blocks] = (float(val), scale, C)
            predictions, parameters = {}, {}
            for blocks, name in ((1, 'zz_8'), (4, 'zz_32_additive')):
                val, scale, C = choices[blocks]
                s = states(angles[train], scale)
                K = kernel(s, s, blocks)
                model = SVC(kernel='precomputed', C=C).fit(K, y)
                predictions[name] = np.concatenate([model.predict(kernel(states(a, scale), s, blocks)) for a in np.array_split(angles[test], max(1, len(test)//1024))])
                parameters[name] = {'validation_accuracy': 100*val, 'scale': scale, 'C': C, 'off_diagonal_std': float(K[~np.eye(len(K), dtype=bool)].std())}
            for name, data in (('rbf_32_clipped', angles), ('rbf_32_unclipped', raw)):
                model = GridSearchCV(SVC(), {'C': CS, 'gamma': ['scale', .001, .01, .1, 1.]}, cv=cv, n_jobs=1).fit(data[train], y)
                predictions[name] = model.predict(data[test])
                parameters[name] = {'validation_accuracy': 100*float(model.best_score_), **model.best_params_}
            pending.append((protocol, seed, scene, train, test, predictions, parameters))
            print(protocol, seed, 'fitted and predicted; test labels not scored', parameters, flush=True)
            del matrix, raw, angles
    save_json(RESULTS/'block_kernel_selection.json', {'chosen_before_test_scores': [{'protocol': p, 'seed': s, 'parameters': params} for p,s,_,_,_,_,params in pending]})
    for protocol, seed, scene, train, test, predictions, parameters in pending:
        record = {'seed': seed, 'train_pixels': len(train), 'test_pixels': len(test), 'parameters': parameters,
                  'scores': {k: score(scene.labels[test], v, scene.num_classes) for k,v in predictions.items()}}
        payload['protocols'].setdefault(protocol, {'runs': []})['runs'].append(record)
        if protocol == 'standard': maps = (scene, test, predictions)
    for protocol, data in payload['protocols'].items():
        data['summary'] = {}
        for name in data['runs'][0]['scores']:
            a = [r['scores'][name]['overall_accuracy'] for r in data['runs']]
            data['summary'][name] = {'mean': float(np.mean(a)), 'std': float(np.std(a)), 'values': a}
        print(protocol, data['summary'], flush=True)
    save_json(RESULTS/'block_kernel.json', payload)

if __name__ == '__main__':
    main()
