"""Exploratory Pavia random-pixel complement to pavia_bilateral_transfer.

Train/validation and test neighborhoods overlap under this literature protocol;
this does not measure transfer to unseen ground. Sampling and selection use
only the training pixels. The expanded result is exploratory because the Pavia
scene and one block-protocol result were previously inspected.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import time
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from best import random_split
from common import Scene, RESULTS, save_json, score
from bilateral_vote import votes
from pavia_bilateral_transfer import GRID, fit_predict, nearby, sparse_votes

SETTINGS = [(0,0.)] + [(r,s) for r in (1,3,5,7,9,14) for s in (.5,1.,2.,4.,np.inf)] + [(r,.5) for r in (20,28)]


def main():
    started=time.time(); scene=Scene('pavia_u',min_pixels=0)
    # Random protocol treats the entire scene as a single neighborhood region.
    scene.block_id=np.zeros(len(scene.labels),dtype=int)
    h,w,b=scene.height,scene.width,scene.bands
    smooth=uniform_filter(scene.cube.reshape(h,w,b),size=(3,3,1),mode='nearest').reshape(-1,b)
    features={'spectra':scene.cube,'mean3':smooth}
    pending=[]
    for seed in range(3):
        train,test=random_split(scene,.1,seed)
        rng=np.random.default_rng(seed+5000)
        tune=np.sort(np.concatenate([rng.choice(train[scene.labels[train]==c],min(100,np.sum(scene.labels[train]==c)),replace=False) for c in range(1,scene.num_classes+1)]))
        y=scene.labels[tune]
        folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(tune,y))
        choices=[]
        for name,x in features.items():
            search=GridSearchCV(make_pipeline(StandardScaler(),SVC()),GRID,cv=folds,n_jobs=1).fit(x[tune],y)
            choices.append((search.best_score_,name,search.best_params_))
        best=max(choices,key=lambda x:x[0]); x=features[best[1]]
        scores=np.zeros((len(SETTINGS),len(folds)))
        for k,(a,b) in enumerate(folds):
            centers=tune[b]; targets=nearby(scene,centers,28)
            pred,guide=fit_predict(scene,x,tune[a],targets,best[2])
            for j,(r,s) in enumerate(SETTINGS):
                scores[j,k]=np.mean(sparse_votes(scene,centers,pred,guide,r,s)==y[b])
            print(seed,'fold',k,'seconds',round(time.time()-started),flush=True)
        means=scores.mean(1); idx=int(np.argmax(means))
        pending.append((seed,train,test,best,idx,means))
        print(seed,'selected',best[1],best[2],SETTINGS[idx],flush=True)
    save_json(RESULTS/'pavia_bilateral_random_selection.json',{'grid':GRID,'settings':[[r,'inf' if np.isinf(s) else s] for r,s in SETTINGS], 'runs':[{'seed':seed,'feature':best[1],'svm':best[2],'selection':idx,'cv_scores':(100*means).tolist()} for seed,train,test,best,idx,means in pending]})
    payload={'method':'PCA-guided bilateral voting of hard SVM predictions', 'paper':'https://vision.soe.ucsc.edu/node/77',
      'protocol':'Pavia random stratified 10% training and 90% held-out pixels, three draws. Candidate features, SVM parameters and voting settings selected on stratified folds of at most 100 training pixels per class; final model fitted on all 10% training pixels. Same folds reused twice; selection saved before outer scoring.',
      'limitations':'Exploratory: Pavia scene and one held-out-block seed result were inspected prior to this run. Random train/test neighborhoods overlap, as in the literature protocol. Fold sampling is capped at 100/class while final model uses the full training draw. Every unlabeled scene pixel supplies predictions and guidance; test labels are used only for scoring. The paired SVM is not the best Pavia pipeline. The radius grid was extended once using validation only; the extended radii use the training-selected range scale of 0.5. Two draws selected C at its expanded upper bound.', 'classes':scene.classes,'runs':[]}
    for seed,train,test,best,idx,means in pending:
        x=features[best[1]]; radius,sigma=SETTINGS[idx]
        pred,guide=fit_predict(scene,x,train,np.arange(len(scene.labels)),best[2])
        output=votes(scene,pred,guide,scene.block_id,radius,sigma,1.)
        entry={'seed':seed,'selected_feature':best[1],'svm':best[2],'filter':[radius,'inf' if np.isinf(sigma) else sigma], 'baseline':score(scene.labels[test],pred[test],scene.num_classes),'selected':score(scene.labels[test],output[test],scene.num_classes)}
        payload['runs'].append(entry)
        if seed==0: np.savez_compressed(RESULTS/'pavia_bilateral_random_maps.npz',test=test,baseline=pred,selected=output)
        print('TEST',seed,entry['baseline']['overall_accuracy'],entry['selected']['overall_accuracy'],flush=True)
    for metric in ('overall_accuracy','average_accuracy'):
        baseline=np.array([r['baseline'][metric] for r in payload['runs']]); selected=np.array([r['selected'][metric] for r in payload['runs']]); delta=selected-baseline
        payload.setdefault('summary',{})[metric]={'baseline_mean':float(baseline.mean()),'baseline_std':float(baseline.std()),'selected_mean':float(selected.mean()),'selected_std':float(selected.std()),'paired_delta_mean':float(delta.mean()),'paired_delta_std':float(delta.std())}
    payload['seconds']=time.time()-started
    save_json(RESULTS/'pavia_bilateral_random.json',payload)

if __name__=='__main__': main()
