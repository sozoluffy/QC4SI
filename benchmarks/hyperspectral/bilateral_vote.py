"""Select edge-aware aggregation of SVM predictions on training folds only.

Inspired by bilateral filtering (Tomasi & Manduchi, ICCV 1998), this is a
postprocessing baseline, not a CRF or a quantum model. Each pixel casts its SVM
vote to nearby pixels with weights from spatial distance and spectral similarity.
Validation and held-out blocks are never mixed with other blocks. The baseline
SVM parameters are those selected previously in local_context.py. For random_10
neighbors are allowed to overlap, as in that protocol's existing features.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from best import random_split
from local_context import matrices

# Grid fixed before evaluating outer test labels, includes the unchanged model.
SETTINGS = [(0,0.,0.)] + [(r,s,m) for r in (1,2,3,4,5,7,9) for s in (.5,1.,2.,4.,float('inf')) for m in (1.,)]

def votes(scene, predictions, guidance, regions, radius, sigma, mix):
    if not radius:
        return predictions.copy()
    h,w=scene.height,scene.width
    labels=predictions.reshape(h,w)
    guide=guidance.reshape(h,w,-1)
    region=regions.reshape(h,w)
    accum=np.zeros((h,w,scene.num_classes), dtype=np.float32)
    total=np.zeros((h,w), dtype=np.float32)
    for dr in range(-radius,radius+1):
        for dc in range(-radius,radius+1):
            r1=slice(max(0,dr),min(h,h+dr)); r2=slice(max(0,-dr),min(h,h-dr))
            c1=slice(max(0,dc),min(w,w+dc)); c2=slice(max(0,-dc),min(w,w-dc))
            same=(region[r1,c1]==region[r2,c2]) & (region[r1,c1]>=0)
            d=guide[r1,c1]-guide[r2,c2]
            dist=np.mean(d*d,axis=2)
            weight=same*np.exp(-(dr*dr+dc*dc)/(2*max(radius,1)**2))
            if np.isfinite(sigma): weight*=np.exp(-dist/(2*sigma*sigma))
            total[r1,c1]+=weight
            other=labels[r2,c2]
            for c in range(1,scene.num_classes+1): accum[r1,c1,c-1]+=weight*(other==c)
    accum/=np.maximum(total[...,None],1e-9)
    if mix<1:
        for c in range(1,scene.num_classes+1): accum[...,c-1]=(1-mix)*(labels==c)+mix*accum[...,c-1]
    result=np.argmax(accum,axis=2)+1
    return result.ravel()

def representations(scene,x,train,params):
    model=make_pipeline(StandardScaler(),SVC(C=params['svc__C'],gamma=params['svc__gamma']))
    model.fit(x[train],scene.labels[train])
    pred=model.predict(x)
    # Eight training-fitted PCA directions provide a shared spectral range metric.
    scaler=StandardScaler().fit(x[train])
    z=scaler.transform(x)
    pca=PCA(n_components=8,random_state=0).fit(z[train])
    guide=pca.transform(z) / np.maximum(np.sqrt(pca.explained_variance_),1e-8)
    return model,pred,guide

def main():
    prior=json.loads((RESULTS/'indian_pines_local_context.json').read_text())
    pending=[]
    for protocol in ('blocks','random_10'):
        scene=Scene('indian_pines',**({'min_pixels':0} if protocol=='random_10' else {}))
        allx=matrices(scene,protocol=='blocks')
        for seed in range(3):
            train,test=(scene.sample_training(100,seed),scene.test_index) if protocol=='blocks' else random_split(scene,.1,seed)
            prior_run=prior['protocols'][protocol]['runs'][seed]
            x=allx[prior_run['selected']]; params=prior_run['params']
            y=scene.labels[train]
            folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(train,y,scene.block_id[train])) if protocol=='blocks' else list(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,y))
            scores=np.zeros((len(SETTINGS),len(folds)))
            for k,(a,b) in enumerate(folds):
                model,pred,guide=representations(scene,x,train[a],params)
                if protocol=='blocks':
                    valblocks=np.unique(scene.block_id[train[b]])
                    region=np.where(np.isin(scene.block_id,valblocks),scene.block_id,-1)
                else: region=np.zeros(len(scene.labels),dtype=int)
                for i,setting in enumerate(SETTINGS):
                    out=votes(scene,pred,guide,region,*setting)
                    scores[i,k]=np.mean(out[train[b]]==y[b])
                print(protocol,seed,'fold',k, 'max',round(100*scores[:,k].max(),2),flush=True)
            means=scores.mean(axis=1)
            idx=int(np.argmax(means))
            pending.append((protocol,seed,scene,x,train,test,params,idx,means))
            print(protocol,seed,'selection',SETTINGS[idx],round(100*means[idx],2),'baseline',round(100*means[0],2),flush=True)
    save_json(RESULTS/'indian_pines_bilateral_selection.json',{'settings':[[r,'inf' if np.isinf(s) else s,m] for r,s,m in SETTINGS], 'selections':[{'protocol':p,'seed':seed,'selected':idx,'validation_accuracy':float(100*means[idx]),'all_validation_accuracies':(100*means).tolist()} for p,seed,scene,x,train,test,params,idx,means in pending]})
    payload={'method':'Bilateral smoothing of SVM hard predictions, PCA range metric','paper':'https://vision.soe.ucsc.edu/node/77','selection':'Three training-only folds grouped by spatial block; SVM configuration preselected using same folds in local_context.py. No outer test labels consulted.','limitations':'Single label-informed block partition; filtering consumes unlabeled target pixels in each block. Random protocol allows overlapping neighborhoods. PCA/scaling fitted only on labeled source pixels.','protocols':{}}
    saved=None
    for protocol,seed,scene,x,train,test,params,idx,means in pending:
        model,pred,guide=representations(scene,x,train,params)
        regions=np.where(~scene.train_region,scene.block_id,-1) if protocol=='blocks' else np.zeros(len(scene.labels),int)
        out=votes(scene,pred,guide,regions,*SETTINGS[idx])
        record={'seed':seed,'setting':idx,'validation_accuracy':float(100*means[idx]),'baseline_validation_accuracy':float(100*means[0]),'baseline':score(scene.labels[test],pred[test],scene.num_classes),'selected':score(scene.labels[test],out[test],scene.num_classes)}
        payload['protocols'].setdefault(protocol,{'classes':scene.classes,'runs':[]})['runs'].append(record)
        print(protocol,seed,'test selected',record['selected']['overall_accuracy'],'baseline',record['baseline']['overall_accuracy'],flush=True)
        if protocol=='blocks' and seed==0: saved=(test,pred,out)
    for data in payload['protocols'].values():
        a=np.array([r['selected']['overall_accuracy'] for r in data['runs']]); b=np.array([r['baseline']['overall_accuracy'] for r in data['runs']]); d=a-b
        data['summary']={'selected_mean':float(a.mean()),'selected_std':float(a.std()),'baseline_mean':float(b.mean()),'baseline_std':float(b.std()),'paired_delta_mean':float(d.mean()),'paired_delta_std':float(d.std())}
    save_json(RESULTS/'indian_pines_bilateral_vote.json',payload)
    test,pred,out=saved
    np.savez_compressed(RESULTS/'indian_pines_bilateral_maps.npz',test=test,baseline=pred.astype(np.uint8),selected=out.astype(np.uint8))

if __name__=='__main__': main()
