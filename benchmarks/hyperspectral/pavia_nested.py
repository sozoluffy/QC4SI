"""Nested spatial validation of Pavia CORAL strength and discriminant SVM.

Three training draws, fixed original block partition, original labels budget.
Inner folds rebuild PCA/spatial features, scaling, LDA and target alignment.
Training/validation/outer-test regions have separate spatial filter masks.
Random_10 is also evaluated with three draws; its tuning sample is capped at
100/class to bound compute, and its final fit uses all 10% training pixels.
"""
import itertools
import time
import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from best import random_split
from features_study import build_features

ALPHAS=(0.,.5,1.)
SHRINKAGES=('auto',.25,.75)
CS=(.1,1.,10.,100.)
GAMMAS=(.01,.1,1.,10.)


def alignment(matrix, source_mask, target_mask):
    """Affine transform estimated only from the indicated unlabeled regions."""
    source,target=matrix[source_mask].astype(float),matrix[target_mask].astype(float)
    def power(cov,p):
        values,vectors=eigh(cov)
        return (vectors*np.maximum(values,1e-6)**p) @ vectors.T
    ridge=1e-3*np.eye(matrix.shape[1])
    transform=power(np.cov(target,rowvar=False)+ridge,-.5) @ power(np.cov(source,rowvar=False)+ridge,.5)
    return transform,source.mean(0)-target.mean(0)@transform


class Reduction:
    def __init__(self,x,y,shrinkage):
        self.scaler=StandardScaler().fit(x)
        self.keep=self.scaler.var_>1e-12
        z=self.scaler.transform(x)[:,self.keep]
        self.lda=LinearDiscriminantAnalysis(solver='eigen',shrinkage=shrinkage,n_components=min(8,len(np.unique(y))-1)).fit(z,y)
        r=self.lda.transform(z)
        self.low,self.high=np.percentile(r,(1,99),axis=0)
    def transform(self,x,clipped):
        z=self.lda.transform(self.scaler.transform(x)[:,self.keep])
        z=(z-self.low)/np.maximum(self.high-self.low,1e-9)
        return (np.clip(z,0,1) if clipped else z)*np.pi


def select(scene,train,protocol,seed):
    rng=np.random.default_rng(seed+5000)
    tune=np.sort(np.concatenate([rng.choice(train[scene.labels[train]==c],min(100,np.sum(scene.labels[train]==c)),replace=False) for c in range(1,scene.num_classes+1)]))
    y=scene.labels[tune]
    if protocol=='blocks': folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(tune,y,scene.block_id[tune]))
    else: folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(tune,y))
    alphas=ALPHAS if protocol=='blocks' else (0.,)
    grid=list(itertools.product(alphas,SHRINKAGES,(True,False),CS,GAMMAS))
    scores=np.zeros(len(grid))
    for fold,(a,b) in enumerate(folds):
        source,target=tune[a],tune[b]
        if protocol=='blocks':
            smask=np.isin(scene.block_id,np.unique(scene.block_id[source]))
            tmask=np.isin(scene.block_id,np.unique(scene.block_id[target]))
            assert not np.any(smask&tmask)
            masks=[scene.image(smask),scene.image(tmask),scene.image(~(smask|tmask))]
        else: smask=tmask=None;masks=None
        matrix=build_features(scene,'morphology',source,protocol=='blocks',region_masks=masks)
        validation={0.:matrix[target]}
        if protocol=='blocks':
            transform,offset=alignment(matrix,smask,tmask)
            aligned=matrix[target]@transform+offset
            for alpha in alphas: validation[alpha]=(1-alpha)*matrix[target]+alpha*aligned
        representations={}
        for shrink in SHRINKAGES:
            reduce=Reduction(matrix[source],y[a],shrink)
            for clip in (True,False):
                xa=reduce.transform(matrix[source],clip)
                for alpha in alphas:
                    representations[(alpha,shrink,clip)]=(xa,reduce.transform(validation[alpha],clip))
        for k,(alpha,shrink,clip,C,gamma) in enumerate(grid):
            xa,xb=representations[(alpha,shrink,clip)]
            model=SVC(C=C,gamma=gamma).fit(xa,y[a])
            scores[k]+=(model.predict(xb)==y[b]).sum()/len(tune)
        print(protocol,seed,'inner fold',fold,'complete',flush=True)
    best=int(scores.argmax())
    alpha,shrink,clip,C,gamma=grid[best]
    return {'alpha':alpha,'shrinkage':shrink,'clipped':clip,'C':C,'gamma':gamma,
            'validation_accuracy':100*float(scores[best]),'tuning_pixels':len(tune),'candidate_accuracies':(100*scores).tolist()}


def main():
    start=time.time();scene=Scene('pavia_u');pending=[];maps=None
    for protocol in ('blocks','random_10'):
        for seed in range(3):
            train,test=(scene.sample_training(100,seed),scene.test_index) if protocol=='blocks' else random_split(scene,.1,seed)
            params=select(scene,train,protocol,seed)
            save_json(RESULTS/f'pavia_nested_selection_{protocol}_{seed}.json',params)
            matrix=build_features(scene,'morphology',train,protocol=='blocks')
            xtest=matrix[test]
            if protocol=='blocks':
                transform,offset=alignment(matrix,scene.train_region,~scene.train_region)
                xtest=(1-params['alpha'])*xtest+params['alpha']*(xtest@transform+offset)
            reduced=Reduction(matrix[train],scene.labels[train],params['shrinkage'])
            model=SVC(C=params['C'],gamma=params['gamma']).fit(reduced.transform(matrix[train],params['clipped']),scene.labels[train])
            prediction=model.predict(reduced.transform(xtest,params['clipped']))
            pending.append((protocol,seed,train,test,prediction,params))
            print(protocol,seed,'selected and predicted; not scored',round(time.time()-start),flush=True)
            del matrix
    payload={'design':__doc__,'grid':{'alpha':ALPHAS,'shrinkage':SHRINKAGES,'clipped':[True,False],'C':CS,'gamma':GAMMAS},'protocols':{},
             'limitations':'Existing previously examined scene and label-count-informed block partition. CORAL uses unlabeled target pixels. Nested validation addresses leakage within tuning but does not provide a fresh external test set. Random tuning capped at 100/class; final fit uses all training labels. Random spatial neighbourhoods overlap.'}
    for protocol,seed,train,test,prediction,params in pending:
        record={'seed':seed,'training_pixels':len(train),'test_pixels':len(test),'parameters':params,'score':score(scene.labels[test],prediction,scene.num_classes)}
        payload['protocols'].setdefault(protocol,{'runs':[]})['runs'].append(record)
        if protocol=='blocks' and seed==0:maps=(test,prediction)
    for protocol,d in payload['protocols'].items():
        a=[r['score']['overall_accuracy'] for r in d['runs']]
        d['summary']={'mean':float(np.mean(a)),'std':float(np.std(a)),'values':a}
        print(protocol,d['summary'],flush=True)
    payload['seconds']=time.time()-start
    save_json(RESULTS/'pavia_nested.json',payload)
    test,pred=maps  # drawn by figures.py
    np.savez_compressed(RESULTS/'pavia_nested_maps.npz',test=test,nested=pred.astype(np.uint8))

if __name__=='__main__':main()
