"""Confidence-controlled transductive self-training on Indian Pines.

One hard-pseudolabel iteration inspired by self-training (Zou et al., ICCV 2019,
https://openaccess.thecvf.com/content_ICCV_2019/html/Zou_Confidence_Regularized_Self-Training_ICCV_2019_paper.html).
This is not CRST: an SVM decision margin ranks candidates, with per-predicted-
class caps and reduced sample weight. It is a confidence proxy, not probability.
The unlabeled pool contains every target-region pixel, including background and
excluded classes, and never uses test labels. Scaling is fitted to source labels.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import json
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from local_context import matrices
from best import random_split
from bilateral_vote import votes, representations, SETTINGS

# Zero is the previously selected edge-aware baseline. Settings specified ahead
# of the outer test; equal downweighting on all pseudo labels, one iteration.
CAPS = (0, 50, 150)
POOL_SIZE = 3000
MARGIN = .1
WEIGHT = .25


def choose_pseudolabels(model, x_pool, pool, cap, margin=MARGIN):
    """Select class-capped, high-margin points; do not accept score/predict ties."""
    if cap == 0 or not len(pool):
        return np.empty(0, int), np.empty(0, int)
    pred = model.predict(x_pool)
    dec = model.decision_function(x_pool)
    if dec.ndim == 1:
        gaps = np.abs(dec)
        agreed = np.ones(len(pool), bool)
    else:
        ordering = np.argsort(dec, axis=1)
        gaps = dec[np.arange(len(pool)), ordering[:, -1]] - dec[np.arange(len(pool)), ordering[:, -2]]
        agreed = model.classes_[ordering[:, -1]] == pred
    selected = []
    for cls in model.classes_:
        idx = np.flatnonzero((pred == cls) & agreed & (gaps >= margin))
        selected.extend(idx[np.argsort(-gaps[idx], kind='stable')[:cap]])
    selected = np.asarray(selected, dtype=int)
    return pool[selected], pred[selected]


def fit_predict(x, labels, source, target, params, cap, seed):
    scaler = StandardScaler().fit(x[source])
    source_x = scaler.transform(x[source])
    model = SVC(C=params['svc__C'], gamma=params['svc__gamma'])
    model.fit(source_x, labels[source])
    rng = np.random.default_rng(seed)
    pool = rng.choice(target, min(POOL_SIZE, len(target)), replace=False)
    pool_x = scaler.transform(x[pool])
    selected, pseudo = choose_pseudolabels(model, pool_x, pool, cap)
    if len(selected):
        xx = np.concatenate((source_x, scaler.transform(x[selected])))
        yy = np.concatenate((labels[source], pseudo))
        weights = np.concatenate((np.ones(len(source)), np.full(len(selected), WEIGHT)))
        model = SVC(C=params['svc__C'], gamma=params['svc__gamma'])
        model.fit(xx, yy, sample_weight=weights)
    # Predict every pixel for voting; only unlabeled target pixels enter fitting.
    pred = model.predict(scaler.transform(x))
    return pred, selected, pseudo


def setting_for(prior, protocol, seed):
    index = prior['protocols'][protocol]['runs'][seed]['setting']
    return SETTINGS[index]


def main():
    prior=json.loads((RESULTS/'indian_pines_local_context.json').read_text())
    vote_prior=json.loads((RESULTS/'indian_pines_bilateral_vote.json').read_text())
    pending=[]
    for protocol in ('blocks','random_10'):
        scene=Scene('indian_pines', **({'min_pixels': 0} if protocol=='random_10' else {}))
        features=matrices(scene, protocol=='blocks')
        for seed in range(3):
            train,test=(scene.sample_training(100,seed),scene.test_index) if protocol=='blocks' else random_split(scene,.1,seed)
            old=prior['protocols'][protocol]['runs'][seed]
            x=features[old['selected']]; params=old['params']; setting=setting_for(vote_prior,protocol,seed)
            y=scene.labels[train]
            folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(train,y,scene.block_id[train])) if protocol=='blocks' else list(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,y))
            cv=np.zeros((len(CAPS),3)); cv_bal=np.zeros_like(cv)
            for fold,(a,b) in enumerate(folds):
                if protocol=='blocks':
                    valblocks=np.unique(scene.block_id[train[b]])
                    region=np.where(np.isin(scene.block_id,valblocks),scene.block_id,-1)
                    target=np.flatnonzero(region>=0)
                    assert not np.intersect1d(train[a],target).size
                else:
                    region=np.zeros(len(scene.labels),dtype=int)
                    target=np.setdiff1d(np.arange(len(scene.labels)),train[a])
                # PCA guide is fitted to source labels and never to target labels.
                _,_,guide=representations(scene,x,train[a],params)
                for j,cap in enumerate(CAPS):
                    pred,_,_=fit_predict(x,scene.labels,train[a],target,params,cap,seed*100+fold)
                    out=votes(scene,pred,guide,region,*setting)
                    result=score(y[b],out[train[b]],scene.num_classes)
                    cv[j,fold]=result['overall_accuracy']; cv_bal[j,fold]=result['average_accuracy']
                print(protocol,seed,'fold',fold,'CV',cv[:,fold].round(2),flush=True)
            idx=int(np.argmax(cv.mean(axis=1)))
            pending.append((protocol,seed,scene,x,train,test,params,setting,idx,cv,cv_bal))
            print(protocol,seed,'selected cap',CAPS[idx],'CV',cv.mean(axis=1).round(2),flush=True)
    save_json(RESULTS/'indian_pines_self_training_selection.json',{
        'caps':CAPS,'pool_size':POOL_SIZE,'margin':MARGIN,'weight':WEIGHT,
        'selections':[{'protocol':p,'seed':seed,'cap':CAPS[i], 'cv_oa_by_cap':c.mean(axis=1).tolist(), 'cv_aa_by_cap':b.mean(axis=1).tolist()} for p,seed,scene,x,train,test,params,setting,i,c,b in pending]})
    payload={'method':'One-round hard pseudo-label SVM with class caps, decision-score margin and downweighting, followed by preselected bilateral voting',
             'inspiration':'https://openaccess.thecvf.com/content_ICCV_2019/html/Zou_Confidence_Regularized_Self-Training_ICCV_2019_paper.html',
             'selection':'Choose cap by training-only three-fold OA, grouped by block for blocks. Feature, SVM, and bilateral settings came from earlier selection using the same folds, so CV is sequential and not nested. Save all decisions before test labels are scored.',
             'limitations':'Transductive; all pixels in target regions are eligible including unknown/background classes. SVM margins are uncalibrated confidence scores. Caps limit pseudo-label concentration but cannot guarantee per-class recall. Fixed label-informed block partition and a single scene. Random split has shared neighborhoods.',
             'protocols':{}}
    saved={}
    for protocol,seed,scene,x,train,test,params,setting,idx,cv,cv_bal in pending:
        if protocol=='blocks':
            region=np.where(~scene.train_region,scene.block_id,-1); target=np.flatnonzero(region>=0)
        else:
            region=np.zeros(len(scene.labels),dtype=int); target=np.setdiff1d(np.arange(len(scene.labels)),train)
        _,_,guide=representations(scene,x,train,params)
        out=[]; pseudo_counts=[]
        for cap in (0,CAPS[idx]):
            pred,chosen,pseudo=fit_predict(x,scene.labels,train,target,params,cap,seed*100+55)
            out.append(votes(scene,pred,guide,region,*setting))
            pseudo_counts.append(np.bincount(pseudo,minlength=scene.num_classes+1)[1:].tolist())
        entry={'seed':seed,'selected_cap':CAPS[idx], 'validation_oa_by_cap':cv.mean(axis=1).tolist(), 'validation_aa_by_cap':cv_bal.mean(axis=1).tolist(), 'pseudo_count_by_predicted_class':pseudo_counts[1], 'baseline':score(scene.labels[test],out[0][test],scene.num_classes), 'selected':score(scene.labels[test],out[1][test],scene.num_classes)}
        payload['protocols'].setdefault(protocol,{'classes':scene.classes,'runs':[]})['runs'].append(entry)
        print('TEST',protocol,seed,'cap',CAPS[idx],'OA',entry['baseline']['overall_accuracy'],entry['selected']['overall_accuracy'], 'AA',entry['baseline']['average_accuracy'],entry['selected']['average_accuracy'],flush=True)
        if seed==0: saved[protocol+'_test']=test; saved[protocol+'_baseline']=out[0].astype(np.uint8); saved[protocol+'_selected']=out[1].astype(np.uint8)
    for data in payload['protocols'].values():
        data['summary']={}
        for metric in ('overall_accuracy','average_accuracy'):
            base=np.array([r['baseline'][metric] for r in data['runs']]); selected=np.array([r['selected'][metric] for r in data['runs']]); delta=selected-base
            data['summary'][metric]={'baseline_mean':float(base.mean()), 'baseline_std':float(base.std()),'selected_mean':float(selected.mean()),'selected_std':float(selected.std()),'paired_delta_mean':float(delta.mean()),'paired_delta_std':float(delta.std())}
    save_json(RESULTS/'indian_pines_self_training.json',payload)
    np.savez_compressed(RESULTS/'indian_pines_self_training_maps.npz',**saved)

if __name__=='__main__': main()
