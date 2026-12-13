"""512-input product-state kernel on frozen ResNet18, approximated by Nystrom.

The kernel itself is exact and classically tractable; the 640-landmark Nystrom
feature representation is approximate. Compare RBF with exactly the same
inputs, landmarks, ridge readout, and validation budget. Three landmark draws,
same original EuroSAT train/test split; Berlin never tunes any parameter.
"""
import json
import time
import numpy as np
from scipy.linalg import eigh
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import common as C
from qc4eo.chain_kernel import fidelity_kernel
import torch

torch.set_num_threads(3)
MULTIPLIERS=(.2,1.,5.)
ALPHAS=(1e-6,1e-5,1e-4,1e-3,.01,.1)


def kernel(x,y,gamma,kind):
    return fidelity_kernel(x,y,gamma) if kind=='product' else rbf_kernel(x,y,gamma=gamma)


def nystrom(x,landmarks,gamma,kind):
    w=kernel(landmarks,landmarks,gamma,kind)
    values,vectors=eigh(w)
    normalization=(vectors/np.sqrt(np.maximum(values,1e-10))) @ vectors.T
    return kernel(x,landmarks,gamma,kind)@normalization,normalization


def ridge_family(x,y):
    mean=x.mean(0);prior=np.eye(10)[y].mean(0)
    z=x-mean;target=np.eye(10)[y]-prior
    values,vectors=eigh(z.T@z)
    projected=vectors.T@(z.T@target)
    models=[]
    for alpha in ALPHAS:
        w=vectors@(projected/(np.maximum(values,0)[:,None]+alpha*len(x)))
        models.append((w,prior-mean@w))
    return models


def landmarks_from(x,y,seed):
    rng=np.random.default_rng(seed)
    ids=np.concatenate([rng.choice(np.flatnonzero(y==c),64,replace=False) for c in range(10)])
    return x[ids]


def main():
    tick=time.time();images,labels,classes=C.load_eurosat();train,test=C.stratified_split(labels)
    features=C.cached_features('eurosat',images)
    raw,cover=C.load_scene();reference=C.reference_patches(cover,purity=.9)
    matched=C.match_statistics(raw,images[train]);patches,grid=C.cut_patches(matched)
    # Regenerate because the old scene/features.npy cache has no recorded provenance.
    berlin_features=C.backbone_features(patches)
    del images,patches,matched
    print('verified matched Berlin backbone features regenerated',round(time.time()-tick),flush=True)
    inner,validation=C.stratified_split(labels[train],test_fraction=.2,seed=901)
    inner,validation=train[inner],train[validation]
    scale=StandardScaler().fit(features[inner])
    xi,xv=scale.transform(features[inner]),scale.transform(features[validation])
    selected={};pending=[]
    for seed in range(3):
        landmarks=landmarks_from(xi,labels[inner],seed)
        for kind in ('product','rbf'):
            best=(-1.,None,None)
            for multiplier in MULTIPLIERS:
                gamma=multiplier/features.shape[1]
                phi,normalization=nystrom(xi,landmarks,gamma,kind)
                valphi=kernel(xv,landmarks,gamma,kind)@normalization
                for alpha,(w,bias) in zip(ALPHAS,ridge_family(phi,labels[inner])):
                    accuracy=float(((valphi@w+bias).argmax(1)==labels[validation]).mean())
                    if accuracy>best[0]:best=(accuracy,multiplier,alpha)
            selected[f'{kind}/{seed}']={'validation_accuracy':100*best[0],'multiplier':best[1],'alpha':best[2]}
            print('selected',kind,seed,selected[f'{kind}/{seed}'],round(time.time()-tick),flush=True)
    (C.RESULTS/'full_input_selection.json').write_text(json.dumps(selected,indent=2)+'\n')
    scale=StandardScaler().fit(features[train])
    xtrain,xtest,xb=map(scale.transform,(features[train],features[test],berlin_features))
    baseline=LogisticRegression(C=1,max_iter=3000).fit(xtrain,labels[train])
    pending.append(('logistic',0,baseline.predict(xtest),baseline.predict(xb),{}))
    for seed in range(3):
        landmarks=landmarks_from(xtrain,labels[train],seed)
        for kind in ('product','rbf'):
            params=selected[f'{kind}/{seed}'];gamma=params['multiplier']/features.shape[1]
            phi,normalization=nystrom(xtrain,landmarks,gamma,kind)
            w,bias=ridge_family(phi,labels[train])[ALPHAS.index(params['alpha'])]
            testpred=(kernel(xtest,landmarks,gamma,kind)@normalization@w+bias).argmax(1)
            berlinpred=(kernel(xb,landmarks,gamma,kind)@normalization@w+bias).argmax(1)
            pending.append((kind,seed,testpred,berlinpred,params))
            print('predicted',kind,seed,round(time.time()-tick),flush=True)
    coarse=np.array([C.EUROSAT_TO_COARSE[c] for c in classes]);known=reference>=0
    result={'design':__doc__,'dimensions':features.shape[1],'landmarks':640,'training_pixels':len(train),'test_pixels':len(test),
            'classes':classes,'protocol':'Original split seed 0; internal 20% training validation seed 901; landmark seeds 0,1,2. Refit scaling and landmarks on full training set after validation.',
            'limitations':'Product-state kernel evaluated analytically; Nystrom approximation; no hardware, entanglement or quantum advantage. Original EuroSAT small kernels used fewer labeled training examples, so gains cannot be attributed to feature count alone. Berlin agreement is against coarse 2021 WorldCover, not contemporary ground truth; small minority-group sample counts. One EuroSAT split, three landmark draws.',
            'reference_counts':{C.COARSE[c]:int((reference==c).sum()) for c in range(5)},'models':{}}
    maps={}
    for kind,seed,tp,bp,params in pending:
        cp=coarse[bp]
        per_group=[100*float((cp[reference==c]==c).mean()) for c in range(5)]
        row={'seed':seed,'parameters':params,'eurosat_accuracy':100*float((tp==labels[test]).mean()),
             'berlin_balanced_agreement':float(np.mean(per_group)),'berlin_agreement':100*float((cp[known]==reference[known]).mean()),'berlin_per_group':per_group}
        result['models'].setdefault(kind,{'runs':[]})['runs'].append(row)
        if seed==0:  # ten-class Berlin predictions, drawn by figures_eo.py
            np.savez_compressed(C.RESULTS/f'berlin_full_input_{kind}.npz',prediction=bp.astype(np.uint8))
    for kind,d in result['models'].items():
        for key in ('eurosat_accuracy','berlin_balanced_agreement'):
            values=[r[key] for r in d['runs']]
            d[key]={'mean':float(np.mean(values)),'std':float(np.std(values)),'values':values}
        print(kind,d,flush=True)
    result['seconds']=time.time()-tick
    (C.RESULTS/'full_input_kernel.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
