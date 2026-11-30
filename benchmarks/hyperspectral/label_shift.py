"""Conservative label-shift correction for Pavia, with unknown-pixel sensitivity.

Inspired by black-box shift estimation (Lipton, Wang & Smola, ICML 2018,
https://proceedings.mlr.press/v80/lipton18a.html). This implementation uses
cross-fitted soft classifier outputs and constrained ridge-regularized mixture
estimation; it is not a reproduction of BBSE or an open-set estimator. The
confidence gate is a heuristic motivated by open-set label shift (Garg et al.,
NeurIPS 2022, https://proceedings.neurips.cc/paper_files/paper/2022/hash/8d5f526a31d3731a30eb58d5874cf5b1-Abstract.html).

Uses fixed choices from pavia_nested.py (feature, domain alignment and SVM),
then chooses mixture shrinkage, correction strength and confidence gate on the
same source-only validation folds. Every fold's target proportions use unlabeled
pixels selected by geometry, including background; never a ground-truth mask.
"""
import json
import time
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from best import random_split
from features_study import build_features
from pavia_nested import alignment, Reduction

REGULARIZATION = (.01, .1, 1.)
STRENGTHS = (.5, 1.)
GATES = ('all', 'confident')
CANDIDATES = [('none', 0., 0.)] + [(gate, reg, strength) for gate in GATES for reg in REGULARIZATION for strength in STRENGTHS]
MAX_TARGET = 8000


def estimate_prior(confusion, target_mean, source_prior, ridge):
    """Fit target class mixture by constrained soft confusion matching."""
    n = len(source_prior)
    def loss(q):
        residual = confusion @ q - target_mean
        return float(residual @ residual + ridge * np.sum((q-source_prior)**2))
    result = minimize(loss, source_prior, method='SLSQP', bounds=[(0.,1.) if p > 0 else (0.,0.) for p in source_prior],
                      constraints=[{'type':'eq','fun':lambda q: np.sum(q)-1}],
                      options={'ftol':1e-10, 'maxiter':200})
    if not result.success:
        raise RuntimeError(result.message)
    q = np.maximum(result.x, 0.)
    return q / q.sum()


def adjust(probs, q, source_prior, strength):
    weights = np.maximum(q,1e-8) / np.maximum(source_prior,1e-8)
    shifted = probs * weights[None,:]**strength
    return shifted / np.maximum(shifted.sum(axis=1,keepdims=True), 1e-12)


def classifier(source, y, groups, params, seed):
    """Cross-fitted probabilities; absent classes get zero probability."""
    folds = list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(source,y,groups))
    oof = np.zeros((len(y),9))
    for a,b in folds:
        red=Reduction(source[a],y[a],params['shrinkage'])
        model=SVC(C=params['C'],gamma=params['gamma'],probability=True,random_state=seed+a[0]).fit(red.transform(source[a],params['clipped']),y[a])
        oof[np.ix_(b,model.classes_-1)]=model.predict_proba(red.transform(source[b],params['clipped']))
    prior=np.bincount(y,minlength=10)[1:].astype(float); prior/=prior.sum()
    confusion=np.column_stack([oof[y==c].mean(axis=0) if np.any(y==c) else np.zeros(9) for c in range(1,10)])
    gate=float(np.quantile(oof.max(axis=1),.25))
    red=Reduction(source,y,params['shrinkage'])
    model=SVC(C=params['C'],gamma=params['gamma'],probability=True,random_state=seed).fit(red.transform(source,params['clipped']),y)
    return red,model,None,prior,confusion,gate


def probabilities(fitted, x, clipped):
    red,model,_,_,_,_ = fitted
    z=red.transform(x,clipped)
    soft=np.zeros((len(x),len(fitted[3])))
    soft[:,model.classes_-1]=model.predict_proba(z)
    return model.predict(z), soft


def pool_index(mask, seed):
    indices=np.flatnonzero(mask)
    rng=np.random.default_rng(seed)
    if len(indices)>MAX_TARGET: indices=np.sort(rng.choice(indices,MAX_TARGET,replace=False))
    return indices


def aligned_target(matrix, source_mask, target_mask, indices, alpha):
    if alpha == 0:
        return matrix[indices]
    transform,offset=alignment(matrix,source_mask,target_mask)
    return (1-alpha)*matrix[indices]+alpha*(matrix[indices]@transform+offset)


def candidate_predictions(fitted, target_probs, pool_probs):
    _,_,_,prior,confusion,threshold=fitted
    predictions=[]; diagnostics=[]
    for gate,reg,strength in CANDIDATES:
        keep=np.ones(len(pool_probs),bool) if gate=='all' else pool_probs.max(axis=1)>=threshold
        if gate=='none':
            q=prior; keep=np.ones(len(pool_probs),bool)
        elif keep.sum()<len(prior)*10:
            q=prior; keep=np.ones(len(pool_probs),bool)
        else:
            q=estimate_prior(confusion,pool_probs[keep].mean(axis=0),prior,reg)
        predictions.append(adjust(target_probs,q,prior,strength).argmax(axis=1)+1)
        diagnostics.append({'estimated_prior':q.tolist(),'pool_fraction_used':float(keep.mean()),
                            'confusion_condition':float(np.linalg.cond(confusion)),
                            'mixture_residual':float(np.linalg.norm(confusion@q-pool_probs[keep].mean(axis=0)))})
    return predictions,diagnostics


def main():
    start=time.time();scene=Scene('pavia_u'); pending=[]
    for protocol in ('blocks','random_10'):
        for seed in range(3):
            train,test=(scene.sample_training(100,seed),scene.test_index) if protocol=='blocks' else random_split(scene,.1,seed)
            # Match pavia_nested's inner-validation sample and pretrained selections.
            rng=np.random.default_rng(seed+5000)
            tune=np.sort(np.concatenate([rng.choice(train[scene.labels[train]==c],min(100,np.sum(scene.labels[train]==c)),replace=False) for c in range(1,scene.num_classes+1)]))
            y=scene.labels[tune]
            params=json.loads((RESULTS/f'pavia_nested_selection_{protocol}_{seed}.json').read_text())
            folds=(list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(tune,y,scene.block_id[tune])) if protocol=='blocks'
                   else list(StratifiedKFold(3,shuffle=True,random_state=seed).split(tune,y)))
            accuracy=np.zeros(len(CANDIDATES)); uncal=0.
            for fold,(a,b) in enumerate(folds):
                source,validation=tune[a],tune[b]
                if protocol=='blocks':
                    smask=np.isin(scene.block_id,np.unique(scene.block_id[source])); tmask=np.isin(scene.block_id,np.unique(scene.block_id[validation]))
                    assert not np.any(smask&tmask)
                    masks=[scene.image(smask),scene.image(tmask),scene.image(~(smask|tmask))]
                else:
                    smask=np.zeros(len(scene.labels),bool);smask[source]=True
                    tmask=~smask; masks=None
                matrix=build_features(scene,'morphology',source,protocol=='blocks',region_masks=masks)
                source_x=matrix[source]
                take=pool_index(tmask,seed*10+fold)
                both=np.r_[validation,take]
                target_x=aligned_target(matrix,smask,tmask,both,params['alpha'] if protocol=='blocks' else 0.)
                # On random folds, groups are artificial stratified folds; block folds use actual block IDs.
                groups=scene.block_id[source] if protocol=='blocks' else np.arange(len(source))%3
                fitted=classifier(source_x,y[a],groups,params,seed+fold)
                raw,probs=probabilities(fitted,target_x,params['clipped'])
                pred,_=candidate_predictions(fitted,probs[:len(validation)],probs[len(validation):])
                for i,p in enumerate(pred): accuracy[i]+=(p==y[b]).sum()/len(tune)
                uncal+=(raw[:len(validation)]==y[b]).sum()/len(tune)
                print(protocol,seed,'fold',fold,'complete',round(time.time()-start),flush=True)
                del matrix,target_x
            winner=int(np.argmax(accuracy))
            save_json(RESULTS/f'pavia_label_shift_selection_{protocol}_{seed}.json',{'winner':winner,'candidates':CANDIDATES,'cv_accuracy':(100*accuracy).tolist(),'uncalibrated_svm_cv':100*uncal})
            pending.append((protocol,seed,train,test,params,tune,winner,accuracy))
    # Refit with outer training labels and infer all target proportions from unlabeled pixels.
    # No test labels are consulted until every configuration has been selected.
    result={'paper':'https://proceedings.mlr.press/v80/lipton18a.html','open_set_context':'https://proceedings.neurips.cc/paper_files/paper/2022/hash/8d5f526a31d3731a30eb58d5874cf5b1-Abstract.html',
            'design':__doc__,'candidates':CANDIDATES,'protocols':{},
            'limitations':'Same previously examined Pavia scene and split; not independent confirmation. Morphological PCA is refitted on each outer validation fold but the source-only cross-fitting subfolds reuse the PCA fit. SVC probability calibration uses its internal random folds, not spatial folds, so calibration is not fully nested or spatially grouped. Some grouped folds lack a class and cannot predict it. The base classifier configuration and correction strength are selected on the same folds, so validation is optimistic. Soft BBSE assumes known classes and invariant class conditionals; target pools include unlabeled unknown/background pixels. The confidence gate is heuristic and not an open-set estimator. CORAL uses unlabeled domain statistics. For random protocol windows overlap. Subsample at most 8000 unlabeled target pixels to estimate priors.'}
    for protocol,seed,train,test,params,tune,winner,accuracy in pending:
        matrix=build_features(scene,'morphology',train,protocol=='blocks')
        if protocol=='blocks': smask=scene.train_region;tmask=~scene.train_region
        else:
            smask=np.zeros(len(scene.labels),bool);smask[train]=True;tmask=~smask
        take=pool_index(tmask,5000+seed)
        both=np.r_[test,take]
        target_x=aligned_target(matrix,smask,tmask,both,params['alpha'] if protocol=='blocks' else 0.)
        groups=scene.block_id[train] if protocol=='blocks' else np.arange(len(train))%3
        fitted=classifier(matrix[train],scene.labels[train],groups,params,seed+100)
        raw,probs=probabilities(fitted,target_x,params['clipped'])
        pred,diag=candidate_predictions(fitted,probs[:len(test)],probs[len(test):])
        entry={'seed':seed,'candidate':winner,'parameters':CANDIDATES[winner],'validation_accuracy':100*float(accuracy[winner]),
               'diagnostics':diag[winner], 'uncalibrated':score(scene.labels[test],raw[:len(test)],scene.num_classes),
               'calibrated':score(scene.labels[test],pred[0],scene.num_classes),
               'selected':score(scene.labels[test],pred[winner],scene.num_classes)}
        result['protocols'].setdefault(protocol,{'runs':[]})['runs'].append(entry)
        if protocol=='blocks' and seed==0:
            np.savez_compressed(RESULTS/'pavia_label_shift_maps.npz',test=test,baseline=pred[0].astype(np.uint8),selected=pred[winner].astype(np.uint8))
        print(protocol,seed,'test',entry['calibrated']['overall_accuracy'],entry['selected']['overall_accuracy'],flush=True)
        del matrix,target_x
    for protocol,d in result['protocols'].items():
        for k in ('uncalibrated','calibrated','selected'):
            v=np.array([r[k]['overall_accuracy'] for r in d['runs']]); aa=np.array([r[k]['average_accuracy'] for r in d['runs']])
            d[k]={'mean':float(v.mean()),'std':float(v.std()),'values':v.tolist(),'average_accuracy_mean':float(aa.mean())}
        diff=np.array(d['selected']['values'])-d['calibrated']['values']
        d['paired_delta']={'mean':float(diff.mean()),'std':float(diff.std()),'values':diff.tolist()}
    result['seconds']=time.time()-start
    save_json(RESULTS/'pavia_label_shift.json',result)

if __name__=='__main__': main()
