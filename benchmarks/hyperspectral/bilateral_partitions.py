"""Check generalization of bilateral-vote selection on three fresh block splits.

Each split uses class counts to establish eligible blocks, but does not use any
model scores to construct or choose splits. All models and smoothing settings
are selected within that partition's labeled training blocks. See bilateral_vote.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, DATA, RESULTS, save_json, score
from local_context import matrices
from bilateral_vote import representations, votes

PARTITIONS=(101,102,103)
ORIGINAL_CLASSES=(2,3,4,5,6,10,11,12,14)
SETTINGS=[(0,0.,0.)]+[(r,s,1.) for r in (1,3,5,7,9) for s in (.5,1.,2.,4.,float('inf'))]
GRID={'svc__C':[10,100,1000,10000,100000], 'svc__gamma':['scale',.001,.01,.1,1.]}

def make_scene(seed):
    gt=loadmat(DATA/'indian_pines/Indian_pines_gt.mat')['indian_pines_gt']
    _,block=Scene._choose_blocks(gt,(10,10),.3)
    counts=np.stack([np.bincount(block[gt==c],minlength=100) for c in ORIGINAL_CLASSES])
    rng=np.random.default_rng(seed)
    for attempt in range(1,10001):
        chosen=np.sort(rng.choice(100,30,replace=False))
        n=counts[:,chosen].sum(axis=1)
        if np.all(n>=100) and np.all(counts.sum(axis=1)-n>=100): break
    else: raise RuntimeError('Cannot find eligible partition')
    original=Scene._choose_blocks
    try:
        Scene._choose_blocks=staticmethod(lambda labels,grid,fraction:(chosen,block))
        scene=Scene('indian_pines')
    finally: Scene._choose_blocks=staticmethod(original)
    # Keep the same original class set regardless of other classes becoming eligible.
    remap=np.zeros(gt.max()+1,dtype=int); remap[list(ORIGINAL_CLASSES)]=np.arange(1,10)
    scene.labels=remap[gt].ravel(); scene.num_classes=9
    from common import SCENES
    names=SCENES['indian_pines']['classes']; scene.classes=[names[c-1] for c in ORIGINAL_CLASSES]
    scene.train_pool=np.flatnonzero((scene.labels>0)&scene.train_region)
    scene.test_index=np.flatnonzero((scene.labels>0)&~scene.train_region)
    return scene,attempt

def main():
    pending=[]
    for partition in PARTITIONS:
        scene,attempts=make_scene(partition)
        features=matrices(scene,True)
        for seed in range(3):
            train=scene.sample_training(100,seed); y=scene.labels[train]
            folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(train,y,scene.block_id[train]))
            choices=[]
            for kind in ('spectra','mean3','mean5','differences'):
                search=GridSearchCV(make_pipeline(StandardScaler(),SVC()),GRID,cv=folds,n_jobs=1).fit(features[kind][train],y)
                choices.append((float(search.best_score_),kind,search.best_params_))
            best=max(choices,key=lambda x:x[0]); x=features[best[1]]
            scores=np.zeros((len(SETTINGS),3))
            cached=[]
            for k,(a,b) in enumerate(folds):
                _,pred,guide=representations(scene,x,train[a],best[2])
                valblocks=np.unique(scene.block_id[train[b]])
                region=np.where(np.isin(scene.block_id,valblocks),scene.block_id,-1)
                cached.append((pred,guide,region,b))
                for j,setting in enumerate(SETTINGS):
                    result=votes(scene,pred,guide,region,*setting)
                    scores[j,k]=np.mean(result[train[b]]==y[b])
            means=scores.mean(axis=1); idx=int(np.argmax(means))
            settings=list(SETTINGS)
            if settings[idx][0] == 9:
                # 14 spans an entire 15-pixel block, the largest support possible.
                extended=[(14,s,1.) for s in (.5,1.,2.,4.,float('inf'))]
                extra=np.zeros((len(extended),3))
                for k,(pred,guide,region,b) in enumerate(cached):
                    for j,setting in enumerate(extended):
                        result=votes(scene,pred,guide,region,*setting)
                        extra[j,k]=np.mean(result[train[b]]==y[b])
                means=np.r_[means,extra.mean(axis=1)]; settings.extend(extended); idx=int(np.argmax(means))
            picked=settings[idx]
            print(partition,seed,'feature',best[1],best[2],'smooth',picked, 'cv',100*means[idx], 'base',100*means[0],flush=True)
            pending.append((partition,seed,scene,attempts,x,train,best,picked,means))
    save_json(RESULTS/'indian_pines_bilateral_partitions_selection.json',{'settings':[[r,'inf' if np.isinf(s) else s,m] for r,s,m in SETTINGS],'full_block_extension':[[14,s,1.] for s in (.5,1.,2.,4.,'inf')], 'partitions':list(PARTITIONS),'selection':[{'partition':p,'seed':seed,'feature':best[1],'params':best[2],'filter':[picked[0],'inf' if np.isinf(picked[1]) else picked[1],picked[2]],'validation_scores':(100*means).tolist(),'train_blocks':scene.train_blocks.tolist(),'eligibility_attempts':attempts} for p,seed,scene,attempts,x,train,best,picked,means in pending]})
    payload={'partitions':{},'protocol':'Three distinct 30/70 block partitions (seeds 101, 102, 103), same nine classes, 100 training pixels/class, three draws. First random partition satisfying at least 100 labeled pixels of each class on each side, using class counts from all labels; no model scores in partition choice. Independently tune models on training-only grouped folds.','selection':'Among spectra/3x3/5x5/differences and C/gamma grid, then bilateral radius and range on same spatial training folds; scaler/PCA refit per fold. Save selections before evaluating held-out labels.','limitations':'One scene and overlapping test sets across partitions; label-informed partition eligibility. Smoothing uses target pixels without their labels, confined to each block. Class frequencies and regions vary across splits.','paper':'https://vision.soe.ucsc.edu/node/77'}
    for p,seed,scene,attempts,x,train,best,picked,means in pending:
        _,pred,guide=representations(scene,x,train,best[2])
        regions=np.where(~scene.train_region,scene.block_id,-1)
        filtered=votes(scene,pred,guide,regions,*picked); test=scene.test_index
        record={'seed':seed,'selected_feature':best[1],'svm':best[2],'filter':[picked[0], 'inf' if np.isinf(picked[1]) else picked[1], picked[2]],'baseline':score(scene.labels[test],pred[test],9),'selected':score(scene.labels[test],filtered[test],9)}
        part=payload['partitions'].setdefault(str(p),{'train_blocks':scene.train_blocks.tolist(),'eligibility_attempts':attempts,'runs':[]}); part['runs'].append(record)
        print('TEST',p,seed,record['baseline']['overall_accuracy'],record['selected']['overall_accuracy'],flush=True)
    for v in payload['partitions'].values():
        b=np.array([r['baseline']['overall_accuracy'] for r in v['runs']]); a=np.array([r['selected']['overall_accuracy'] for r in v['runs']]); d=a-b
        v['summary']={'baseline_mean':float(b.mean()),'baseline_std':float(b.std()),'selected_mean':float(a.mean()),'selected_std':float(a.std()),'paired_delta_mean':float(d.mean()),'paired_delta_std':float(d.std())}
    save_json(RESULTS/'indian_pines_bilateral_partitions.json',payload)

if __name__=='__main__': main()
