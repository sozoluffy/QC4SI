"""Predeclared five-member bagging follow-up to the best Pavia CORAL/LDA SVM.

Same 100 labels/class and seeds 0,1,2; random_10 also uses three draws. Member
zero reproduces the original model. Four class-stratified bootstrap members
refit LDA and angle scaling, retaining member zero's training-selected SVM
parameters. Equal averaging of OVR scores is fixed in advance. The engineered
feature matrix and CORAL transform are shared. No test labels select members.
"""
import numpy as np
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from best import random_split
from features_study import build_features, coral, Reduced
from methods import SvmReduced


def main():
    scene = Scene('pavia_u')
    records, maps = {}, None
    for protocol in ('blocks', 'random_10'):
        records[protocol] = []
        for seed in range(3):
            train, test = (scene.sample_training(100, seed), scene.test_index) if protocol == 'blocks' else random_split(scene, .1, seed)
            matrix = build_features(scene, 'morphology', train, region_aware=protocol == 'blocks')
            if protocol == 'blocks':
                matrix = coral(matrix, scene.train_region)
            reducer = Reduced(matrix, train, scene.labels, 'lda')
            original = SvmReduced()
            original.fit(reducer, matrix[train], scene.labels[train], seed)
            values = original.model.decision_function(reducer.angles(matrix[test]))
            baseline = values.argmax(1) + 1
            rng = np.random.default_rng(4000 + seed)
            for member in range(1, 5):
                bootstrap = np.concatenate([rng.choice(train[scene.labels[train] == c], np.sum(scene.labels[train] == c), replace=True) for c in range(1, scene.num_classes + 1)])
                reduced = Reduced(matrix, bootstrap, scene.labels, 'lda')
                model = SVC(C=original.model.C, gamma=original.model.gamma).fit(reduced.angles(matrix[bootstrap]), scene.labels[bootstrap])
                values += model.decision_function(reduced.angles(matrix[test]))
                print(protocol, seed, 'member', member, 'finished; no test score inspected', flush=True)
            prediction = values.argmax(1) + 1
            # Store predictions; reveal scores only after all predeclared runs finish.
            records[protocol].append({'seed': seed, 'parameters': original.extra, 'train_pixels': len(train), 'test': test, 'baseline': baseline, 'ensemble': prediction})
            if protocol == 'blocks' and seed == 0:
                maps = (test.copy(), baseline.copy(), prediction.copy())
            del matrix
    payload = {'scene': 'Pavia University', 'members': 5, 'protocols': {},
               'design': __doc__, 'limitations': 'Baseline reproduces legacy CV with LDA fitted before SVM CV; inner scores are optimistic. Bootstrap ensemble is fixed, not selected by those scores. CORAL uses unlabeled target statistics. Three draws on the existing label-count-informed partition, not independent scenes. Random-pixel neighbourhoods overlap.'}
    for protocol, runs in records.items():
        result = []
        for r in runs:
            test = r.pop('test')
            for key in ('baseline', 'ensemble'):
                r[key] = score(scene.labels[test], r[key], scene.num_classes)
            result.append(r)
        d = {'runs': result}
        for key in ('baseline', 'ensemble'):
            a = [r[key]['overall_accuracy'] for r in result]
            d[key] = {'mean': float(np.mean(a)), 'std': float(np.std(a)), 'values': a}
        a = np.array(d['ensemble']['values']) - d['baseline']['values']
        d['paired_delta'] = {'mean': float(a.mean()), 'std': float(a.std()), 'values': a.tolist()}
        payload['protocols'][protocol] = d
        print(protocol, d, flush=True)
    save_json(RESULTS / 'pavia_ensemble.json', payload)
    test, baseline, prediction = maps  # drawn by figures.py
    np.savez_compressed(RESULTS / 'pavia_ensemble_maps.npz', test=test, baseline=baseline.astype(np.uint8),
                        ensemble=prediction.astype(np.uint8))

if __name__ == '__main__':
    main()
