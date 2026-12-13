"""Transfer the Indian Pines bilateral-vote idea to Pavia University.

SVM features/parameters and voting parameters are selected with spatially
grouped training-only folds. Candidate and SVM searches reuse folds, making CV
scores optimistic; final held-out scores remain untouched by this selection.
Predictions are available at every unlabeled neighbor, including background.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import time
import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import Scene, RESULTS, save_json, score
from bilateral_vote import votes

GRID = {'svc__C': [1, 10, 100, 1000, 10000, 100000], 'svc__gamma': ['scale', .001, .01, .1, 1.]}
SETTINGS = [(0, 0.)] + [(r, s) for r in (1, 3, 5, 7, 9, 14, 20, 28) for s in (.5, 1., 2., 4., np.inf)] + [(r,.5) for r in (42, 70)]


def block_means(scene):
    """3x3 spatial means without information flowing across block borders."""
    h, w, bands = scene.height, scene.width, scene.bands
    cube = scene.cube.reshape(h, w, bands)
    blocks = scene.block_id.reshape(h, w)
    out = np.empty_like(cube)
    for block in np.unique(blocks):
        rows, cols = np.where(blocks == block)
        rs, cs = slice(rows.min(), rows.max()+1), slice(cols.min(), cols.max()+1)
        assert np.all(blocks[rs, cs] == block)
        out[rs, cs] = uniform_filter(cube[rs, cs], size=(3, 3, 1), mode='nearest')
    return out.reshape(-1, bands)


def nearby(scene, centers, radius):
    """All image indices in a square radius around centers, within their blocks."""
    rows, cols = np.divmod(centers, scene.width)
    chunks = [centers]
    for dr in range(-radius, radius+1):
        for dc in range(-radius, radius+1):
            rr, cc = rows+dr, cols+dc
            valid = (rr >= 0) & (rr < scene.height) & (cc >= 0) & (cc < scene.width)
            ix = rr[valid]*scene.width + cc[valid]
            ix = ix[scene.block_id[ix] == scene.block_id[centers[valid]]]
            chunks.append(ix)
    return np.unique(np.concatenate(chunks))


def sparse_votes(scene, centers, predictions, guidance, radius, sigma):
    """Bilateral hard-vote results at centers only, equivalent to votes()."""
    if radius == 0:
        return predictions[centers].copy()
    rows, cols = np.divmod(centers, scene.width)
    acc = np.zeros((len(centers), scene.num_classes), dtype=np.float32)
    for dr in range(-radius, radius+1):
        for dc in range(-radius, radius+1):
            rr, cc = rows+dr, cols+dc
            valid = (rr >= 0) & (rr < scene.height) & (cc >= 0) & (cc < scene.width)
            positions = np.flatnonzero(valid)
            ix = rr[valid]*scene.width + cc[valid]
            same = scene.block_id[ix] == scene.block_id[centers[valid]]
            positions, ix = positions[same], ix[same]
            d = guidance[centers[positions]] - guidance[ix]
            weight = np.full(len(ix), np.exp(-(dr*dr+dc*dc)/(2*radius*radius)), dtype=np.float32)
            if np.isfinite(sigma):
                weight *= np.exp(-np.mean(d*d, axis=1)/(2*sigma*sigma))
            assert np.all(predictions[ix] > 0)
            np.add.at(acc, (positions, predictions[ix]-1), weight)
    return np.argmax(acc, axis=1)+1


def fit_predict(scene, x, source, targets, params):
    model = make_pipeline(StandardScaler(), SVC(**{'C':params['svc__C'], 'gamma':params['svc__gamma']}))
    model.fit(x[source], scene.labels[source])
    scaler = StandardScaler().fit(x[source])
    pca = PCA(n_components=8, random_state=0).fit(scaler.transform(x[source]))
    predictions = np.zeros(len(scene.labels), dtype=np.uint8)
    guidance = np.zeros((len(scene.labels), 8), dtype=np.float32)
    for chunk in np.array_split(targets, max(1, (len(targets)+9999)//10000)):
        predictions[chunk] = model.predict(x[chunk])
        guidance[chunk] = pca.transform(scaler.transform(x[chunk])) / np.maximum(np.sqrt(pca.explained_variance_), 1e-8)
    return predictions, guidance


def main():
    started = time.time()
    scene = Scene('pavia_u')
    features = {'spectra':scene.cube, 'mean3':block_means(scene)}
    pending = []
    for seed in range(3):
        train = scene.sample_training(100, seed)
        y = scene.labels[train]
        folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(train, y, scene.block_id[train]))
        assert all(not set(scene.block_id[train[a]]) & set(scene.block_id[train[b]]) for a,b in folds)
        choices = []
        for name, x in features.items():
            search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), GRID, cv=folds, n_jobs=1).fit(x[train], y)
            choices.append((search.best_score_, name, search.best_params_))
        best = max(choices, key=lambda x:x[0]); x = features[best[1]]
        scores = np.zeros((len(SETTINGS),len(folds)))
        for k, (a,b) in enumerate(folds):
            centers=train[b]; targets=nearby(scene, centers, max(r for r,s in SETTINGS))
            predictions, guide=fit_predict(scene,x,train[a],targets,best[2])
            for j,(radius,sigma) in enumerate(SETTINGS):
                result=sparse_votes(scene, centers, predictions, guide, radius, sigma)
                scores[j,k]=np.mean(result==y[b])
            print(seed, 'fold', k, 'elapsed', round(time.time()-started), flush=True)
        means=scores.mean(axis=1); idx=int(np.argmax(means))
        pending.append((seed,train,best,idx,means))
        print(seed,'selected',best[1],best[2],SETTINGS[idx], 'CV',means[idx],flush=True)
    save_json(RESULTS/'pavia_bilateral_transfer_selection.json',{
        'grid':GRID,'settings':[[r, 'inf' if np.isinf(s) else s] for r,s in SETTINGS],
        'runs':[{'seed':seed,'feature':best[1],'svm':best[2],'selection':idx,'cv_scores':(100*means).tolist()} for seed,train,best,idx,means in pending]})
    payload={'method':'PCA-guided bilateral voting of hard SVM predictions', 'paper':'https://vision.soe.ucsc.edu/node/77',
        'protocol':'Pavia University held-out blocks; 100 pixels per class, 3 training draws; SVM spectrum/3x3 and C/gamma selected on spatial grouped training folds, followed by voting configuration on same folds; selection saved before outer scoring.',
        'limitations':'A preliminary seed-0 outer score was observed before the radius and SVM grids were widened based on training-fold boundary selections; this expanded analysis is exploratory. Pavia is a different scene from Indian Pines but has been extensively studied in this repository. The block partition was chosen using all label counts. Same folds used twice make validation scores optimistic. Target pixels, including background, supply predictions and unlabeled guidance; voting never crosses blocks. Pavia is independent of Indian Pines but no new acquisition or separate random-pixel protocol was evaluated. Results are paired against their own SVM, not the best domain-adapted Pavia pipeline. One draw selected C at the expanded upper bound; radii 42 and 70 were tested only at the training-selected range scale 0.5.',
        'classes':scene.classes,'runs':[]}
    test=scene.test_index
    for seed,train,best,idx,means in pending:
        x=features[best[1]]; radius,sigma=SETTINGS[idx]
        target_region = ~scene.train_region
        targets = np.flatnonzero(target_region)
        predictions,guide=fit_predict(scene,x,train,targets,best[2])
        regions=np.where(target_region, scene.block_id, -1)
        full_output=votes(scene,predictions,guide,regions,radius,sigma,1.)
        output=full_output[test]
        entry={'seed':seed,'selected_feature':best[1],'svm':best[2],'filter':[radius,'inf' if np.isinf(sigma) else sigma],
            'baseline':score(scene.labels[test],predictions[test],scene.num_classes),'selected':score(scene.labels[test],output,scene.num_classes)}
        payload['runs'].append(entry)
        if seed==0:
            np.savez_compressed(RESULTS/'pavia_bilateral_transfer_maps.npz',test=test,baseline=predictions,selected=full_output)
        print('TEST',seed,entry['baseline']['overall_accuracy'],entry['selected']['overall_accuracy'],flush=True)
    for metric in ('overall_accuracy','average_accuracy'):
        b=np.array([r['baseline'][metric] for r in payload['runs']]); a=np.array([r['selected'][metric] for r in payload['runs']]); d=a-b
        payload.setdefault('summary',{})[metric]={'baseline_mean':float(b.mean()),'baseline_std':float(b.std()),'selected_mean':float(a.mean()),'selected_std':float(a.std()),'paired_delta_mean':float(d.mean()),'paired_delta_std':float(d.std())}
    payload['seconds']=time.time()-started
    save_json(RESULTS/'pavia_bilateral_transfer.json',payload)

if __name__ == '__main__': main()
