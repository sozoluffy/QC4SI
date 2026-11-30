"""Predeclared independent-scene transfer of bilateral voting and self-training.

Salinas protocol is frozen and saved before loading data. All model, voting and
pseudo-label choices use training-only folds; selection is saved before test
scores are computed. See emitted JSON for source, design and limitations.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import hashlib
import time
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, SCENES, DATA, RESULTS, save_json, score
from best import random_split
from pavia_bilateral_transfer import block_means, nearby, sparse_votes
from bilateral_vote import votes
from self_training import choose_pseudolabels

GRID={'svc__C':[1,10,100,1000,10000,100000], 'svc__gamma':['scale',.001,.01,.1,1.]}
SETTINGS=[(0,0.)]+[(r,s) for r in (1,3,5,7,9,14) for s in (.5,1.,2.,4.,np.inf)]+[(r,.5) for r in (20,28)]
CAPS=(0,50,150)
POOL_SIZE=3000
MARGIN=.1
WEIGHT=.25
SOURCE='https://doi.org/10.5281/zenodo.15771735'
CHECKSUMS={'Salinas_corrected.mat':'485d8802f4a6b4ebc0767d48dd0da06b','Salinas_gt.mat':'7b8da653a61bb0271b27b37fb926390f'}


def setting_json(v):
    return [v[0], 'inf' if np.isinf(v[1]) else v[1]]


def lock_design():
    plan={'scene':'Salinas, corrected hyperspectral cube', 'source':SOURCE,
      'attribution':'NASA/JPL AVIRIS; Zenodo archive credits NASA as original source.',
      'license':'No license text is displayed in the Zenodo record.', 'md5':CHECKSUMS,
      'protocols':{'blocks':'Fixed 10 by 5 blocks; 30% train regions selected by existing label-count balance algorithm; classes with >=150 pixels on each side retained; up to 100 train pixels/class, three draws.',
      'random_10':'Random stratified 10% train/90% test pixels, all 16 classes, three draws. Neighborhoods overlap between training and test.'},
      'features':['spectra','mean3'], 'svm_grid':GRID, 'voting_settings':[setting_json(s) for s in SETTINGS],
      'pseudo_labeling':{'caps':list(CAPS), 'sampled_target_pool':POOL_SIZE, 'min_margin':MARGIN, 'weight':WEIGHT, 'iterations':1},
      'selection':'Select feature and SVM by training-only 3-fold CV; then voting setting on same folds; then pseudo-label cap on same folds. Spatially grouped folds for blocks, stratified folds for random. Random CV uses up to 100/class while final fit uses all training pixels. Preprocessing refit in each fold. Reuse of folds makes validation scores optimistic.',
      'target':'Blocks: all pixels in each geometric held-out block, including unlabeled background; random: all pixels except labeled source for pseudolabel pool and all pixels for final prediction. Only source labels enter fitting.',
      'limits':'Different site and sensor acquisition than Indian Pines, but one Salinas scene and three draws on one fixed partition. Existing block partition and class eligibility use label counts from the whole scene. No test-driven choice; class counts used by split construction. A decision-margin pseudo-label is uncalibrated and unknown/background pixels may be assigned known classes. SVM C and voting grids are finite.'}
    path=RESULTS/'salinas_transfer_protocol.json'
    if path.exists():
        import json
        if json.loads(path.read_text()) != plan:
            raise RuntimeError('Saved protocol differs; do not change predeclared experiment')
    else: save_json(path,plan)
    for name,expected in CHECKSUMS.items():
        path=DATA/'salinas'/name
        with path.open('rb') as f:
            digest=hashlib.md5(f.read()).hexdigest()
        if digest!=expected: raise ValueError(f'Checksum mismatch: {name}')
    return plan


def dataset(protocol):
    SCENES['salinas']={'title':'Salinas','cube':('salinas/Salinas_corrected.mat','salinas_corrected'),
      'labels':('salinas/Salinas_gt.mat','salinas_gt'),'rgb_bands':(29,19,9),
      'blocks':(10,5),'min_pixels':150,'classes':[f'Class {i}' for i in range(1,17)]}
    s=Scene('salinas',**({'min_pixels':0} if protocol=='random_10' else {}))
    if protocol=='random_10': s.block_id[:]=0
    return s


def setup(x,labels,source,params):
    scaler=StandardScaler().fit(x[source]); xx=scaler.transform(x[source]); y=labels[source]
    model=SVC(C=params['svc__C'],gamma=params['svc__gamma']).fit(xx,y)
    pca=PCA(n_components=8,random_state=0).fit(xx)
    return scaler,model,pca


def guide_for(scaler,pca,x,targets,total):
    guide=np.zeros((total,8),dtype=np.float32)
    for chunk in np.array_split(targets,max(1,(len(targets)+9999)//10000)):
        guide[chunk]=pca.transform(scaler.transform(x[chunk]))/np.maximum(np.sqrt(pca.explained_variance_),1e-8)
    return guide


def pseudo_model(scaler,base,x,labels,source,pool,cap,seed,params):
    if not cap:
        return base,np.zeros(len(base.classes_),int)
    rng=np.random.default_rng(seed)
    pool=rng.choice(pool,min(POOL_SIZE,len(pool)),replace=False)
    ix,py=choose_pseudolabels(base,scaler.transform(x[pool]),pool,cap,margin=MARGIN)
    counts=np.array([np.sum(py==c) for c in base.classes_])
    if len(ix)==0: return base,counts
    xx=np.concatenate((scaler.transform(x[source]),scaler.transform(x[ix])))
    yy=np.concatenate((labels[source],py)); weights=np.r_[np.ones(len(source)),np.full(len(ix),WEIGHT)]
    return SVC(C=params['svc__C'],gamma=params['svc__gamma']).fit(xx,yy,sample_weight=weights),counts


def predict_on(model,scaler,x,targets,total):
    pred=np.zeros(total,dtype=np.uint8)
    for chunk in np.array_split(targets,max(1,(len(targets)+9999)//10000)):
        pred[chunk]=model.predict(scaler.transform(x[chunk]))
    return pred


def main():
    t0=time.time(); plan=lock_design(); pending=[]
    for protocol in ('blocks','random_10'):
        scene=dataset(protocol); h,w,b=scene.height,scene.width,scene.bands
        mean=block_means(scene) if protocol=='blocks' else uniform_filter(scene.cube.reshape(h,w,b),size=(3,3,1),mode='nearest').reshape(-1,b)
        features={'spectra':scene.cube,'mean3':mean}
        for seed in range(3):
            train,test=(scene.sample_training(100,seed),scene.test_index) if protocol=='blocks' else random_split(scene,.1,seed)
            rng=np.random.default_rng(seed+5000)
            tune=np.sort(np.concatenate([rng.choice(train[scene.labels[train]==c],min(100,np.sum(scene.labels[train]==c)),replace=False) for c in range(1,scene.num_classes+1)]))
            y=scene.labels[tune]
            folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(tune,y,scene.block_id[tune])) if protocol=='blocks' else list(StratifiedKFold(3,shuffle=True,random_state=seed).split(tune,y))
            choices=[]
            for name,x in features.items():
                search=GridSearchCV(make_pipeline(StandardScaler(),SVC()),GRID,cv=folds,n_jobs=1).fit(x[tune],y)
                choices.append((float(search.best_score_),name,search.best_params_))
            best=max(choices,key=lambda a:a[0]); x=features[best[1]]
            filter_scores=np.zeros((len(SETTINGS),len(folds))); caches=[]
            for k,(a,b) in enumerate(folds):
                source=tune[a]; centers=tune[b]
                if protocol=='blocks':
                    target=np.flatnonzero(np.isin(scene.block_id,np.unique(scene.block_id[centers])))
                    assert not np.intersect1d(source,target).size
                else: target=np.setdiff1d(np.arange(len(scene.labels)),source)
                near=nearby(scene,centers,28)
                scaler,base,pca=setup(x,scene.labels,source,best[2])
                guide=guide_for(scaler,pca,x,near,len(scene.labels))
                pred=predict_on(base,scaler,x,near,len(scene.labels))
                for j,(radius,sigma) in enumerate(SETTINGS):
                    filter_scores[j,k]=np.mean(sparse_votes(scene,centers,pred,guide,radius,sigma)==y[b])
                caches.append((source,centers,target,near,scaler,base,guide))
            fmean=filter_scores.mean(1); fi=int(np.argmax(fmean)); radius,sigma=SETTINGS[fi]
            pseudo_scores=np.zeros((len(CAPS),len(folds))); pseudo_aa=np.zeros_like(pseudo_scores)
            for k,(source,centers,target,near,scaler,base,guide) in enumerate(caches):
                for j,cap in enumerate(CAPS):
                    model,_=pseudo_model(scaler,base,x,scene.labels,source,target,cap,seed*100+k,best[2])
                    pred=predict_on(model,scaler,x,near,len(scene.labels))
                    out=sparse_votes(scene,centers,pred,guide,radius,sigma)
                    result=score(scene.labels[centers],out,scene.num_classes)
                    pseudo_scores[j,k]=result['overall_accuracy']; pseudo_aa[j,k]=result['average_accuracy']
            ci=int(np.argmax(pseudo_scores.mean(1)))
            pending.append((protocol,seed,scene,x,train,test,best,fi,fmean,ci,pseudo_scores,pseudo_aa))
            print('selected',protocol,seed,best[1],best[2],SETTINGS[fi],'cap',CAPS[ci],'elapsed',round(time.time()-t0),flush=True)
    save_json(RESULTS/'salinas_transfer_selection.json',{'settings':plan['voting_settings'],'selections':[{'protocol':p,'seed':seed,'feature':best[1], 'svm':best[2], 'filter':setting_json(SETTINGS[fi]), 'filter_cv_oa':(100*fm).tolist(), 'cap':CAPS[ci], 'cap_cv_oa':cv.mean(1).tolist(), 'cap_cv_aa':aa.mean(1).tolist(), 'classes':s.classes,'train_blocks':s.train_blocks.tolist()} for p,seed,s,x,tr,te,best,fi,fm,ci,cv,aa in pending]})
    payload={'design':plan,'protocols':{}}; maps={}
    for protocol,seed,scene,x,train,test,best,fi,fmean,ci,cv,aa in pending:
        if protocol=='blocks':
            region=np.where(~scene.train_region,scene.block_id,-1); target=np.flatnonzero(~scene.train_region); prediction_targets=target
        else:
            region=np.zeros(len(scene.labels),int); target=np.setdiff1d(np.arange(len(scene.labels)),train); prediction_targets=np.arange(len(scene.labels))
        scaler,base,pca=setup(x,scene.labels,train,best[2])
        guide=guide_for(scaler,pca,x,prediction_targets,len(scene.labels))
        pred=predict_on(base,scaler,x,prediction_targets,len(scene.labels))
        radius,sigma=SETTINGS[fi]
        out=votes(scene,pred,guide,region,radius,sigma,1.)
        if CAPS[ci]==0:
            selected=out; counts=np.zeros(scene.num_classes,dtype=int)
        else:
            model,counts=pseudo_model(scaler,base,x,scene.labels,train,target,CAPS[ci],seed*100+55,best[2])
            pseudo_pred=predict_on(model,scaler,x,prediction_targets,len(scene.labels))
            selected=votes(scene,pseudo_pred,guide,region,radius,sigma,1.)
        entry={'seed':seed,'feature':best[1],'filter':setting_json(SETTINGS[fi]),'selected_cap':CAPS[ci], 'pseudo_count_by_predicted_class':counts.tolist(),
          'svm':score(scene.labels[test],pred[test],scene.num_classes),'voting':score(scene.labels[test],out[test],scene.num_classes),'self_training':score(scene.labels[test],selected[test],scene.num_classes)}
        # Preserve both parameters and scores under separate names.
        entry['svm_parameters']=best[2]
        data=payload['protocols'].setdefault(protocol,{'classes':scene.classes,'train_blocks':scene.train_blocks.tolist(),'runs':[]});data['runs'].append(entry)
        if seed==0:
            maps[protocol+'_test']=test;maps[protocol+'_svm']=pred;maps[protocol+'_voting']=out;maps[protocol+'_self_training']=selected
        print('TEST',protocol,seed,'OA',*[round(entry[k]['overall_accuracy'],3) for k in ('svm','voting','self_training')],flush=True)
    for data in payload['protocols'].values():
        data['summary']={}
        for metric in ('overall_accuracy','average_accuracy'):
            values={name:np.array([r[name][metric] for r in data['runs']]) for name in ('svm','voting','self_training')}
            data['summary'][metric]={name:{'mean':float(v.mean()),'std':float(v.std())} for name,v in values.items()}
            for control,treated in (('svm','voting'),('voting','self_training')):
                d=values[treated]-values[control]
                data['summary'][metric][treated+'_minus_'+control]={'mean':float(d.mean()),'std':float(d.std())}
    payload['seconds']=time.time()-t0
    save_json(RESULTS/'salinas_transfer.json',payload)
    np.savez_compressed(RESULTS/'salinas_transfer_maps.npz',**maps)

if __name__=='__main__': main()
