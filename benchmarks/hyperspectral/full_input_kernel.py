"""Full-input exact quantum kernels with fold-fitted scaling and matched controls.

Fixed before evaluation: all 197 engineered features on random/standard sets;
all 200 locally averaged (3x3) bands for held-out Indian Pines, based on the
previous training-only local-context selection. No PCA bottleneck or clipping.
Three training draws under both spatial protocols, plus fixed standard sets.
"""
import itertools
import time
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from standard_split import StandardScene
from best import random_split
from local_context import matrices
from features_study import build_features
from qc4eo.chain_kernel import fidelity_kernel

CS = (1.,10.,100.,1000.)
MULTIPLIERS = (.2,1.,5.)
MODELS = ('product', 'chain', 'rbf', 'rbf_pairs')


def make_kernel(x, y, gamma, model):
    if model in ('product','chain'):
        return fidelity_kernel(x,y,gamma,coupling=0. if model=='product' else .5)
    if model == 'rbf_pairs':
        x = np.column_stack([x,.5*x[:,:-1]*x[:,1:]])
        y = np.column_stack([y,.5*y[:,:-1]*y[:,1:]])
    return rbf_kernel(x,y,gamma=gamma)


def tune(matrix, train, y, folds):
    candidates = list(itertools.product(MULTIPLIERS,CS))
    validation = {model: np.zeros(len(candidates)) for model in MODELS}
    for a,b in folds:
        scaler = StandardScaler().fit(matrix[train[a]])
        xa,xb = scaler.transform(matrix[train[a]]), scaler.transform(matrix[train[b]])
        for model in MODELS:
            for multiplier in MULTIPLIERS:
                gamma = multiplier/matrix.shape[1]
                kaa = make_kernel(xa,xa,gamma,model)
                kba = make_kernel(xb,xa,gamma,model)
                for C in CS:
                    svc = SVC(kernel='precomputed',C=C).fit(kaa,y[a])
                    idx = candidates.index((multiplier,C))
                    validation[model][idx] += (svc.predict(kba)==y[b]).sum()/len(train)
    return {m: {'multiplier':candidates[int(v.argmax())][0], 'C':candidates[int(v.argmax())][1],
                'validation_accuracy':100*float(v.max()), 'candidate_accuracies':(100*v).tolist()}
            for m,v in validation.items()}


def main():
    start = time.time()
    pending = []
    for protocol in ('standard','blocks','random_10'):
        scene = StandardScene() if protocol=='standard' else Scene('indian_pines',**({'min_pixels':0} if protocol=='random_10' else {}))
        for seed in range(1 if protocol=='standard' else 3):
            if protocol=='standard': train,test = scene.train_index,scene.test_index
            elif protocol=='blocks': train,test = scene.sample_training(100,seed),scene.test_index
            else: train,test = random_split(scene,.1,seed)
            matrix = matrices(scene,True)['mean3'] if protocol=='blocks' else build_features(scene,'morphology',train,False)
            y=scene.labels[train]
            if protocol=='blocks':
                folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(train,y,scene.block_id[train]))
            else:
                folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,y))
            params=tune(matrix,train,y,folds)
            save_json(RESULTS/f'full_input_selection_{protocol}_{seed}.json',params)
            print(protocol,seed,'training-only selection complete',round(time.time()-start),flush=True)
            scaler=StandardScaler().fit(matrix[train])
            xtrain,xtest=scaler.transform(matrix[train]),scaler.transform(matrix[test])
            predictions={}
            for model in MODELS:
                gamma=params[model]['multiplier']/matrix.shape[1]
                k=make_kernel(xtrain,xtrain,gamma,model)
                svc=SVC(kernel='precomputed',C=params[model]['C']).fit(k,y)
                predictions[model]=np.concatenate([svc.predict(make_kernel(chunk,xtrain,gamma,model))
                    for chunk in np.array_split(xtest,max(1,len(test)//512))])
                off=k[~np.eye(len(k),dtype=bool)]
                params[model]['off_diagonal_std']=float(off.std())
                print(protocol,seed,model,'prediction complete',round(time.time()-start),flush=True)
            pending.append((protocol,seed,scene,train,test,matrix.shape[1],predictions,params))
            del matrix
    payload={'design':__doc__,'C':CS,'gamma_multipliers':MULTIPLIERS,'protocols':{},
             'circuit':'H on each qubit followed by exp(i sqrt(gamma) [sum x_j Z_j + beta sum x_j*x_(j+1) Z_j Z_(j+1)]). beta=0 product; beta=0.5 chain. Exact two-state transfer contraction; no full state vector or hardware.',
             'limitations':'Same previously examined scenes and partitions, not an independent confirmatory dataset. Standard/random engineered PCA is fitted once on training pixels before inner CV; standardization is fitted inside each fold. Held-out CV groups blocks and local means never cross individual blocks. Standard/random neighbourhoods overlap. Standard run deterministic; other protocols have three draws. Hyperspectral bands are retained indices, not calibrated wavelengths.'}
    for protocol,seed,scene,train,test,dimensions,predictions,params in pending:
        record={'seed':seed,'dimensions':dimensions,'train_pixels':len(train),'test_pixels':len(test),'parameters':params,
                'scores':{m:score(scene.labels[test],pred,scene.num_classes) for m,pred in predictions.items()}}
        payload['protocols'].setdefault(protocol,{'runs':[]})['runs'].append(record)
        if seed==0 and protocol in ('standard','blocks'):  # drawn by figures.py
            np.savez_compressed(RESULTS/f'full_input_maps_{protocol}.npz',test=test,
                                **{m:pred.astype(np.uint8) for m,pred in predictions.items()})
    for protocol,d in payload['protocols'].items():
        d['summary']={}
        for model in MODELS:
            a=[r['scores'][model]['overall_accuracy'] for r in d['runs']]
            d['summary'][model]={'mean':float(np.mean(a)),'std':float(np.std(a)),'values':a}
        print(protocol,d['summary'],flush=True)
    payload['seconds']=time.time()-start
    save_json(RESULTS/'full_input_kernel.json',payload)

if __name__=='__main__': main()
