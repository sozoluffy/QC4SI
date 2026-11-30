"""Projected quantum kernels with full-input classical controls and finite shots.

Huang et al., Power of data in quantum machine learning, Nat Commun 12, 2631
(2021), https://doi.org/10.1038/s41467-021-22539-9. The circuit and its
single-qubit projections are exactly classically computable; this is a test of
inductive bias, not quantum hardware or an implementation of their circuit.

Three Indian Pines protocols: original held-out blocks, 10% stratified random
pixels, and the fixed standard sets. Inputs and draws match full_input_kernel.py.
Feature-map scales, RBF widths, and SVM C are predeclared, chosen only by inner
CV. A per-model validation score weights all validation pixels equally. Scaling
and the random/standard morphological PCA are re-fitted within each fold.
"""
import itertools
import time
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from standard_split import StandardScene
from best import random_split
from local_context import matrices
from features_study import build_features
from qc4eo.projected_kernel import projected_features

SCALES = (.0125, .05, .2, .8, 3.2)
WIDTHS = (.005, .05, .5, 5., 50., 500.)
CS = (.1, 1., 10., 100., 1000., 10000.)
MODELS = ('raw_rbf', 'polynomial_rbf', 'product_projection', 'chain_projection')
SHOTS = (100, 1000, 10000)


def embed(x, model, scale):
    if model == 'raw_rbf':
        return x
    if model == 'polynomial_rbf':
        return np.column_stack((x, .5 * x[:, :-1] * x[:, 1:]))
    return projected_features(x, scale, 0. if model == 'product_projection' else .5)


def gamma_base(phi):
    # As in SVC gamma='scale': uses only the fold's training embedding.
    return 1. / max(phi.shape[1] * float(phi.var()), 1e-12)


def tune(scene, protocol, matrix, train, y, folds):
    candidates = {m: list(itertools.product(SCALES if 'projection' in m else (0.,), WIDTHS, CS)) for m in MODELS}
    totals = {m: np.zeros(len(candidates[m])) for m in MODELS}
    for a, b in folds:
        fold_matrix = matrix if protocol == 'blocks' else build_features(scene, 'morphology', train[a], False)
        scaler = StandardScaler().fit(fold_matrix[train[a]])
        x, v = scaler.transform(fold_matrix[train[a]]), scaler.transform(fold_matrix[train[b]])
        for model in MODELS:
            for scale in (SCALES if 'projection' in model else (0.,)):
                phi, val = embed(x, model, scale), embed(v, model, scale)
                d_train = euclidean_distances(phi, squared=True)
                d_val = euclidean_distances(val, phi, squared=True)
                for width, C in itertools.product(WIDTHS, CS):
                    gamma = gamma_base(phi)*width
                    svc = SVC(kernel='precomputed', C=C).fit(np.exp(-gamma*d_train), y[a])
                    pred = svc.predict(np.exp(-gamma*d_val))
                    idx = candidates[model].index((scale,width,C))
                    totals[model][idx] += float((pred == y[b]).sum()) / len(y)
    out = {}
    for model in MODELS:
        ix = int(np.argmax(totals[model])); scale,width,C = candidates[model][ix]
        out[model] = {'encoding_scale': scale, 'width_multiplier': width, 'C': C,
                      'validation_accuracy': 100*float(totals[model][ix]),
                      'candidate_scores': (100*totals[model]).tolist()}
    return out


def noisy_measurements(phi, shots, rng):
    # Independent sample estimates for each Pauli observable and input.
    return (2 * rng.binomial(shots, np.clip((phi + 1) / 2, 0, 1)) / shots - 1).astype(np.float64)


def fit_predict(x, xtest, y, model, params, shots=None, shot_seed=0):
    phi = embed(x, model, params['encoding_scale'])
    target = embed(xtest, model, params['encoding_scale'])
    if shots is not None:
        rng = np.random.default_rng(shot_seed)
        phi = noisy_measurements(phi, shots, rng)
        target = noisy_measurements(target, shots, rng)
    gamma = gamma_base(phi) * params['width_multiplier']
    svc = SVC(C=params['C'], gamma=gamma).fit(phi, y)
    return svc.predict(target)


def main():
    start=time.time(); pending=[]
    # Choices are saved before any new test labels are used.
    for protocol in ('blocks','random_10','standard'):
        scene=StandardScene() if protocol=='standard' else Scene('indian_pines', **({'min_pixels':0} if protocol=='random_10' else {}))
        for seed in range(1 if protocol=='standard' else 3):
            if protocol=='standard': train,test=scene.train_index,scene.test_index
            elif protocol=='blocks': train,test=scene.sample_training(100,seed),scene.test_index
            else: train,test=random_split(scene,.1,seed)
            matrix=matrices(scene,True)['mean3'] if protocol=='blocks' else build_features(scene,'morphology',train,False)
            y=scene.labels[train]
            if protocol=='blocks':
                folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(train,y,scene.block_id[train]))
                assert all(set(scene.block_id[train[a]]).isdisjoint(scene.block_id[train[b]]) for a,b in folds)
            else: folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,y))
            selected=tune(scene,protocol,matrix,train,y,folds)
            save_json(RESULTS/f'projected_selection_{protocol}_{seed}.json', selected)
            print(protocol,seed,'training-only selection',round(time.time()-start),flush=True)
            scaler=StandardScaler().fit(matrix[train])
            x,xtest=scaler.transform(matrix[train]),scaler.transform(matrix[test])
            predictions={m:fit_predict(x,xtest,y,m,selected[m]) for m in MODELS}
            # Noise stress test uses ideal-selected chain parameters, no retuning using test scores.
            noisy={}
            for shots in SHOTS:
                noisy[str(shots)]=[fit_predict(x,xtest,y,'chain_projection',selected['chain_projection'],shots,10000+100*seed+k) for k in range(3)]
            pending.append((protocol,seed,scene,train,test,matrix.shape[1],selected,predictions,noisy))
            print(protocol,seed,'predictions ready',round(time.time()-start),flush=True)
    result={'paper':'Huang et al., Power of data in quantum machine learning, Nature Communications 12, 2631 (2021), https://doi.org/10.1038/s41467-021-22539-9',
            'design':__doc__, 'grid':{'encoding_scales':SCALES,'width_multipliers':WIDTHS,'C':CS}, 'protocols':{},
            'limitations':'Exploratory: the same Indian Pines scene and test partition have been examined repeatedly. Standard split has one deterministic training set. The spatial partition uses labels in its original selection. Spatial features use pixels within each region; random/standard image windows can overlap train and validation/test pixels. Inner block CV weights a balanced set, outer OA weights held-out class frequencies. The validation grid was widened before any test scoring; some chosen parameters remain at grid boundaries. Spectral feature order is fixed as stored; adjacency for morphology is arbitrary. Shot stress estimates each X/Y expectation independently; it is not a full correlated-device noise model. Quantum models use simulated states and exact classical formulas, not hardware.'}
    for protocol,seed,scene,train,test,dimensions,selected,preds,noisy in pending:
        record={'seed':seed,'dimensions':dimensions,
                'train_pixels':len(train),'test_pixels':len(test),'parameters':selected,
                'scores':{m:score(scene.labels[test],pred,scene.num_classes) for m,pred in preds.items()},
                'shot_scores':{shots:[score(scene.labels[test],pred,scene.num_classes) for pred in runs] for shots,runs in noisy.items()}}
        result['protocols'].setdefault(protocol,{'runs':[]})['runs'].append(record)
        if seed==0 and protocol in ('standard','blocks'):
            np.savez_compressed(RESULTS/f'projected_maps_{protocol}.npz',test=test,**{m:p.astype(np.uint8) for m,p in preds.items()})
    for protocol,d in result['protocols'].items():
        d['summary']={}
        for model in MODELS:
            a=np.array([r['scores'][model]['overall_accuracy'] for r in d['runs']])
            aa=np.array([r['scores'][model]['average_accuracy'] for r in d['runs']])
            d['summary'][model]={'mean':float(a.mean()),'std':float(a.std()),'values':a.tolist(),
                                 'average_accuracy_mean':float(aa.mean()),'average_accuracy_std':float(aa.std())}
        d['shot_summary']={}
        for shots in SHOTS:
            per_draw=np.array([[a['overall_accuracy'] for a in r['shot_scores'][str(shots)]] for r in d['runs']])
            d['shot_summary'][str(shots)]={'mean':float(per_draw.mean()),'std':float(per_draw.std()),'draws':per_draw.tolist()}
        print(protocol,d['summary'],'shots',d['shot_summary'],flush=True)
    result['seconds']=time.time()-start
    save_json(RESULTS/'indian_pines_projected.json',result)

if __name__ == '__main__': main()
