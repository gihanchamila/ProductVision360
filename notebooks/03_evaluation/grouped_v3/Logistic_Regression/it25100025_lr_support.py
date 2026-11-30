"""ProduceVision360 grouped-v3 Logistic Regression infrastructure.

Member IT25100025. Companion to the readable Notebook 08. The notebook owns
all ML configuration and the scikit-learn fit calls. This module holds the existing
readiness, IO, checkpoint, telemetry and reporting logic. Use one configured
experiment per Python process; no experiment runs when imported.
"""

from __future__ import annotations
import os
from pathlib import Path
import copy, sys, json, hashlib, shutil, time, threading, warnings, uuid, gc, platform, inspect, logging, re
from datetime import datetime, timezone
from contextlib import contextmanager
from importlib.metadata import version
from typing import Any
import numpy as np
import pandas as pd
import scipy, sklearn, joblib, psutil
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from IPython.display import display
from threadpoolctl import threadpool_limits, threadpool_info
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, precision_recall_fscore_support

def configure(settings: dict, build_code_sha256: str) -> None:
    """Bind one explicit notebook configuration to this experiment's utilities."""
    global BUILD_CODE_SHA256
    expected = ['BASE', 'BASELINE', 'BATCH', 'C', 'CANDIDATES', 'CPU_THREADS', 'D', 'FEATURE_READY', 'FIELDS', 'FOLD_COUNTS', 'G', 'HOG', 'HSV', 'MAX_ITER', 'L', 'LABELS', 'MEMBER_ID', 'MODEL_KEY', 'N_CLASSES', 'N_TRAIN', 'N_VAL', 'P',  'PROTOCOL', 'PROTOCOL_DIR', 'R', 'ROOT', 'RUN_TAG', 'S',  'SEED', 'SOLVER', 'CACHE_PREPROCESSING', 'STAGE_KEY', 'STORE', 'TOL', 'WORKFLOW']
    if set(settings) != set(expected):
        raise ValueError(f"Configuration keys differ: {set(settings) ^ set(expected)}")
    globals().update(settings)
    BUILD_CODE_SHA256 = build_code_sha256


REVIEWED_READY = '167a20b4953c831eca9b62699e8471ac955bd8a34f548309f349f0b23d670438'
REVIEWED_PROTOCOL = 'eefaacf8965761fa28e91fb3fa48fe101af2e3107e1d174b1308bc5bbbf6e2a0'

def require(ok: Any, message: str) -> None:
    if not bool(ok): raise ValueError(message)

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(8*1024*1024): h.update(block)
    return h.hexdigest()

def verified(path: Path, digest: str) -> Path:
    require(path.is_file() and sha(path)==digest, f'Missing or checksum mismatch: {path}')
    return path

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))

def within(root: Path, relative: str) -> Path:
    """Disallow absolute paths, traversal and symlink escapes."""
    p = Path(relative)
    require(not p.is_absolute() and '..' not in p.parts, f'Unsafe relative path: {relative}')
    q = (root/p).resolve()
    require(q.is_relative_to(root.resolve()), f'Path escapes root: {relative}')
    return q

def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',',':'))

def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8'); os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)

def atomic_table(df: pd.DataFrame, path: Path) -> None:
    tmp=path.with_name('.'+path.stem+'.'+uuid.uuid4().hex+path.suffix)
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        if path.suffix=='.parquet': df.to_parquet(tmp,index=False,engine='pyarrow')
        else: df.to_csv(tmp,index=False)
        os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)

def atomic_model(model: Pipeline, path: Path) -> None:
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try: joblib.dump(model,tmp,compress=3); os.replace(tmp,path)
    finally: tmp.unlink(missing_ok=True)

def guard_metadata() -> tuple[dict,dict,dict,Path,Path,Path]:
    ready=read_json(verified(FEATURE_READY,REVIEWED_READY))
    require(ready['status']=='READY' and ready['schema_version']==2 and ready['store_id']==STORE and ready['protocol_id']==PROTOCOL and ready['workflow_id']==WORKFLOW,'Wrong or unfinished feature store')
    require(all(ready[k] is False for k in ('test_images_decoded','models_trained','fitted_preprocessing','physical_specimen_independence_certified')),'Unexpected feature readiness flags')
    report=read_json(verified(within(ROOT,ready['report']),ready['report_sha256']))
    for k in ready.keys() & report.keys(): require(ready[k]==report[k],f'Marker/report mismatch: {k}')
    require([report[k] for k in ('training_originals','validation_originals','total_rows','classes','training_groups','hog_dimensions','hsv_dimensions','combined_dimensions','shard_count','shard_size')]==[N_TRAIN,N_VAL,N_TRAIN+N_VAL,N_CLASSES,74323,HOG,HSV,D,68,2048],'Feature dimensions or population changed')
    require(report['storage_dtype']=='float16','Unexpected storage dtype')
    directory=within(ROOT,ready['feature_directory'])
    index=verified(within(ROOT,ready['feature_index']),ready['feature_index_sha256'])
    require(index==directory/'feature_index.parquet','Index not in declared store')
    verified(directory/'feature_store_configuration.json',ready['feature_store_configuration_sha256'])
    protocol=read_json(verified(PROTOCOL_DIR/'CV_PROTOCOL_READY.json',REVIEWED_PROTOCOL))
    require(ready['protocol_marker_sha256']==REVIEWED_PROTOCOL and protocol['status']=='READY' and protocol['selection_approved'] is True and protocol['protocol_id']==PROTOCOL and protocol['n_folds']==5,'Protocol not approved')
    require(protocol['official_test_images_accessed'] is False and protocol['physical_specimen_independence_certified'] is False,'Unexpected protocol flags')
    for name,digest in protocol['artifacts_sha256'].items(): verified(within(PROTOCOL_DIR,name),digest)
    mapping=verified(within(ROOT,ready['protocol_manifest']),ready['protocol_manifest_sha256'])
    require(mapping==PROTOCOL_DIR/'cv_protocol_manifest.parquet' and ready['protocol_manifest_sha256']==protocol['artifacts_sha256'][mapping.name],'Mapping identity mismatch')
    require(report['source_sha256']==protocol['source_sha256'],'Source lineage mismatch')
    source_paths={
        f'{WORKFLOW}_training_index.parquet': ROOT/'data/metadata'/f'{WORKFLOW}_training_index.parquet',
        f'{WORKFLOW}_validation_index.parquet': ROOT/'data/metadata'/f'{WORKFLOW}_validation_index.parquet',
        f'{WORKFLOW}_manifest.csv': ROOT/'data/metadata'/f'{WORKFLOW}_manifest.csv',
        'TRAINING_INDEX_READY.json': BASE/'training_index/TRAINING_INDEX_READY.json',
        'class_fold_distribution.csv': BASE/'training_index/class_fold_distribution.csv'}
    require(set(source_paths)==set(protocol['source_sha256']),'Unknown canonical source contract')
    for name,p in source_paths.items(): verified(p,protocol['source_sha256'][name])
    cfg=read_json(PROTOCOL_DIR/'cv_protocol_configuration.json')
    require(cfg['primary_metric']=='mean_fold_macro_f1' and cfg['fixed_sampling_budget'] is None and cfg['official_test_locked'] is True,'Unexpected evaluation configuration')
    require(read_json(source_paths['TRAINING_INDEX_READY.json'])['status']=='READY','Training index gate not ready')
    return ready,report,protocol,directory,index,mapping

def now() -> str: return datetime.now(timezone.utc).isoformat()

def event(filename: str, payload: dict) -> None:
    with (RUN/filename).open('a',encoding='utf-8') as f: f.write(canonical_json({'session':SESSION,'utc':now(),**payload})+'\n')

@contextmanager
def monitor(stage: str, **context: Any):
    """Sample process RSS in a background thread; native BLAS CPU time is included."""
    start=time.perf_counter(); cpu=PROCESS.cpu_times(); rss=PROCESS.memory_info().rss
    samples={'peak':rss,'avail':psutil.virtual_memory().available}; stop=threading.Event()
    def sample():
        while not stop.wait(0.25):
            samples['peak']=max(samples['peak'],PROCESS.memory_info().rss)
            samples['avail']=min(samples['avail'],psutil.virtual_memory().available)
    worker=threading.Thread(target=sample,daemon=True); worker.start(); result={}; status='OK'
    try: yield result
    except BaseException as exc:
        status=type(exc).__name__; raise
    finally:
        stop.set(); worker.join(); end=PROCESS.cpu_times(); elapsed=time.perf_counter()-start
        cpu_s=(end.user+end.system)-(cpu.user+cpu.system); end_rss=PROCESS.memory_info().rss
        result.update(stage=stage,status=status,wall_s=elapsed,cpu_s=cpu_s,cpu_core_equivalents=cpu_s/max(elapsed,1e-9),cpu_pct_thread_budget=100*cpu_s/max(elapsed*CPU_THREADS,1e-9),rss_start_mib=rss/2**20,rss_end_mib=end_rss/2**20,rss_peak_sampled_mib=max(samples['peak'],end_rss)/2**20,min_available_ram_mib=samples['avail']/2**20,**context)
        event('compute_events.jsonl',result); LOG.info('%s %s %.2fs peak RSS %.0f MiB',stage,status,elapsed,result['rss_peak_sampled_mib'])

def initialize_run():
    """Run the initialize run stage."""
    global PACKAGES, CONFIG, RUN_ID, RUN, SCRATCH, SESSION, PROCESS, LOG, fh, ready, report, protocol, FEATURE_DIR, INDEX_PATH, MAPPING_PATH
    PACKAGES = {k:version(k) for k in ('numpy','pandas','scipy','scikit-learn','pyarrow','joblib','matplotlib','seaborn','psutil','threadpoolctl','tqdm')}
    CONFIG = {'implementation':'grouped_lr_v2_gridsearch','member_id':MEMBER_ID,
              'model_key':MODEL_KEY,'stage_key':STAGE_KEY,'build_code_sha256':BUILD_CODE_SHA256,
              'tag':RUN_TAG,'store':STORE,'protocol':PROTOCOL,'feature_marker_sha256':REVIEWED_READY,
              'protocol_marker_sha256':REVIEWED_PROTOCOL,'seed':SEED,'batch':BATCH,'solver':SOLVER,
              'tol':TOL,'max_iter':MAX_ITER,'threads':CPU_THREADS,'cache_preprocessing':CACHE_PREPROCESSING,
              'baseline':BASELINE,'candidates':CANDIDATES,'versions':PACKAGES,'python':platform.python_version(),
              'search':'GridSearchCV with PredefinedSplit; all seven candidates, all full folds; refit=False',
              'pca_fit':'all held-in rows, randomized SVD','selection':'mean_fold_macro_f1; tie by candidate id; all folds must finish below max_iter without ConvergenceWarning'}
    require(SOLVER=='lbfgs' and MAX_ITER>0,'Invalid experiment settings')
    require(re.fullmatch(r'[A-Za-z0-9_-]{1,64}',RUN_TAG) is not None,'RUN_TAG must be a simple filesystem-safe identifier')
    # The readable prefix explains the experiment; the digest only prevents collisions.
    RUN_ID = RUN_TAG+'__build-'+hashlib.sha256(canonical_json(CONFIG).encode()).hexdigest()[:12]
    RUN = BASE/STAGE_KEY/STORE/PROTOCOL/RUN_ID
    RUN.mkdir(parents=True,exist_ok=True)
    require(not (RUN/'LOGISTIC_REGRESSION_READY.json').exists(),'Completed run is immutable; choose a new RUN_TAG for a new experiment.')
    if (RUN/'run_configuration.json').exists(): require(read_json(RUN/'run_configuration.json')==CONFIG,'Run identity collision')
    else: atomic_json(RUN/'run_configuration.json',CONFIG)
    SCRATCH = (Path('/content/ProduceVision360_runtime') if Path('/content').is_dir() else ROOT/'.runtime')/STAGE_KEY/RUN_ID
    SCRATCH.mkdir(parents=True,exist_ok=True)
    SESSION = uuid.uuid4().hex
    PROCESS=psutil.Process()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',force=True)
    LOG=logging.getLogger('producevision360.lr')
    fh=logging.FileHandler(RUN/'execution.log',encoding='utf-8'); fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s')); LOG.addHandler(fh)
    with monitor('verify_metadata'):
        ready,report,protocol,FEATURE_DIR,INDEX_PATH,MAPPING_PATH=guard_metadata()
    atomic_json(RUN/'environment.json',{'python':platform.python_version(),'platform':platform.platform(),'versions':PACKAGES,'logical_cpus':psutil.cpu_count(),'thread_limit':CPU_THREADS,'threadpools_before_limit':threadpool_info(),'ram_total_bytes':psutil.virtual_memory().total,'feature_marker':ready,'upstream_limitations':report['limitations']})
    print('Run:',RUN)
    return RUN


def verify_population(index: pd.DataFrame, mapping: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    require(set(FIELDS+['shard','offset']).issubset(index.columns) and index[FIELDS+['shard','offset']].notna().all().all(),'Invalid feature index schema')
    index=index.copy()
    for col in [R,P,C,G,S,'shard']: index[col]=index[col].astype(str)
    for col in [L,'offset']:
        values=pd.to_numeric(index[col],errors='raise'); require(np.isfinite(values).all() and (values==np.floor(values)).all(),f'Nonintegral {col}'); index[col]=values.astype(np.int64)
    require(len(index)==N_TRAIN+N_VAL and index[R].is_unique and index[P].is_unique and not index.duplicated(['shard','offset']).any(),'Duplicate or missing feature rows')
    require(set(index[S])=={'Training','Validation'},'Non-development split')
    for path in index[P]:
        p=Path(path); require(not p.is_absolute() and '..' not in p.parts and chr(92) not in path and p.parts[0] in ('Training','Validation'),'Unexpected image identity')
    source=pd.read_csv(ROOT/'data/metadata'/f'{WORKFLOW}_manifest.csv',usecols=['source_split',P,C,L,G,S])
    source=source.loc[source.source_split.eq('SourceTraining') & source[S].isin(['Training','Validation']),[P,C,L,G,S]]
    require(source[P].is_unique and len(source)==len(index),'Original manifest population mismatch')
    pd.testing.assert_frame_equal(index.set_index(P)[[C,L,G,S]].sort_index().astype(str),source.set_index(P).sort_index().astype(str),check_dtype=False)
    for split,name in [('Training','training'),('Validation','validation')]:
        canonical=pd.read_parquet(ROOT/'data/metadata'/f'{WORKFLOW}_{name}_index.parquet',columns=FIELDS+['fold_id'])
        canonical=canonical.loc[canonical[P].isin(source.loc[source[S].eq(split),P])].copy()
        require(canonical[FIELDS].notna().all().all(),'Canonical original metadata incomplete')
        for col in (R,P,C,G,S): canonical[col]=canonical[col].astype(str)
        canonical[L]=pd.to_numeric(canonical[L],errors='raise').astype(np.int64)
        actual=index.loc[index[S].eq(split),FIELDS]
        pd.testing.assert_frame_equal(actual.set_index(R).sort_index().astype(str),canonical[FIELDS].set_index(R).sort_index().astype(str),check_dtype=False)
        if split=='Training': canon_train=canonical[[G,'fold_id']].drop_duplicates().copy(); canon_train[G]=canon_train[G].astype(str)
    tr=index.loc[index[S].eq('Training')].copy(); va=index.loc[index[S].eq('Validation')].copy()
    require(len(tr)==N_TRAIN and len(va)==N_VAL and tr[G].nunique()==74323 and set(tr[G]).isdisjoint(va[G]),'Population/group overlap')
    label_map=tr[[L,C]].drop_duplicates().sort_values(L).reset_index(drop=True)
    require(label_map[C].is_unique and np.array_equal(label_map[L],LABELS),'Invalid label map')
    pd.testing.assert_frame_equal(label_map,va[[L,C]].drop_duplicates().sort_values(L).reset_index(drop=True))
    cols=[G,L,C,'canonical_fold_id','cv_fold_id']; require(set(cols).issubset(mapping.columns) and mapping[cols].notna().all().all(),'Invalid mapping schema')
    mapping=mapping[cols].copy(); mapping[G]=mapping[G].astype(str)
    require(mapping[G].is_unique and set(mapping[G])==set(tr[G]),'Mapping must cover exactly Training groups')
    for col in (L,'canonical_fold_id','cv_fold_id'):
        x=pd.to_numeric(mapping[col],errors='raise'); require(np.isfinite(x).all() and (x==np.floor(x)).all(),f'Nonintegral mapping {col}'); mapping[col]=x.astype(np.int64)
    require(set(mapping.cv_fold_id)==set(range(5)) and set(mapping.canonical_fold_id)==set(range(5)),'Invalid fold IDs')
    require(canon_train[G].is_unique,'Canonical group split')
    pd.testing.assert_series_equal(canon_train.set_index(G).fold_id.sort_index().astype(int),mapping.set_index(G).canonical_fold_id.sort_index().astype(int),check_names=False)
    tr=tr.merge(mapping,on=G,how='left',validate='many_to_one',suffixes=('','_protocol'))
    require(tr[L].eq(tr[L+'_protocol']).all() and tr[C].eq(tr[C+'_protocol']).all(),'Protocol class mismatch')
    tr=tr.drop(columns=[L+'_protocol',C+'_protocol']).reset_index(drop=True); va=va.reset_index(drop=True)
    require(tr.groupby(G).cv_fold_id.nunique().eq(1).all(),'Cross-fold group overlap')
    require(tr.cv_fold_id.value_counts().sort_index().tolist()==FOLD_COUNTS,'Fold sizes changed')
    for f in range(5):
        a=tr.loc[tr.cv_fold_id.ne(f)]; b=tr.loc[tr.cv_fold_id.eq(f)]
        require(set(a[G]).isdisjoint(b[G]) and set(a[L])==set(b[L])==set(LABELS),'Fold leakage or missing class')
    return tr,va,label_map

def reconcile_indexes():
    """Run the reconcile indexes stage."""
    global train, val, label_map, records, fold_class, fold_summary
    with monitor('reconcile_metadata'):
        train,val,label_map=verify_population(pd.read_parquet(INDEX_PATH),pd.read_parquet(MAPPING_PATH))
        records={x['shard']:x for x in report['shards']}
        require(len(records)==len(report['shards'])==68 and set(records)==set(train.shard)|set(val.shard),'Shard catalog mismatch')
        for frame,split in [(train,'training'),(val,'validation')]:
            expected_names={f'shards/{split}/shard_{i:05d}.npz' for i in range((len(frame)+2047)//2048)}
            require(set(frame.shard)==expected_names,'Unexpected shard path catalog')
            for rel,block in frame.groupby('shard'):
                rec=records[rel]; require(rec['store_id']==STORE and len(block)==rec['rows'] and np.array_equal(np.sort(block.offset),np.arange(len(block))),'Shard address mismatch')
        require(sum(r['rows'] for r in records.values())==N_TRAIN+N_VAL,'Incomplete catalog')
        atomic_table(label_map,RUN/'label_mapping.csv')
        fold_class=train.groupby(['cv_fold_id',L,C]).agg(images=(R,'size'),groups=(G,'nunique')).reset_index()
        atomic_table(fold_class,RUN/'fold_class_distribution.csv')
        fold_summary=train.groupby('cv_fold_id').agg(images=(R,'size'),groups=(G,'nunique'),classes=(L,'nunique')).reset_index()
        approved=pd.read_csv(PROTOCOL_DIR/'cv_protocol_fold_summary.csv').rename(columns={'audit_fold':'cv_fold_id'})
        pd.testing.assert_frame_equal(fold_summary,approved[fold_summary.columns].sort_values('cv_fold_id').reset_index(drop=True),check_dtype=False)
        detail=pd.read_csv(PROTOCOL_DIR/'cv_protocol_class_fold_quality.csv').rename(columns={'audit_fold':'cv_fold_id','held_images':'images','held_groups':'groups'})
        keys=['cv_fold_id',L,C]
        pd.testing.assert_frame_equal(fold_class.sort_values(keys).reset_index(drop=True),detail[fold_class.columns].sort_values(keys).reset_index(drop=True),check_dtype=False)
        atomic_table(fold_summary,RUN/'fold_distribution.csv')
        display(fold_summary)
    return train, val, label_map


def copy_verified(src: Path, dest: Path, digest: str, expected_bytes: int) -> None:
    require(src.is_file() and src.stat().st_size==expected_bytes,f'Missing/wrong size: {src}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    # Even reused local copies must match the currently published source.
    verified(src,digest)
    if dest.is_file() and dest.stat().st_size==expected_bytes and sha(dest)==digest: return
    tmp=dest.with_name('.'+dest.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        shutil.copyfile(src,tmp); verified(tmp,digest); os.replace(tmp,dest)
    finally: tmp.unlink(missing_ok=True)

def verify_and_stage_shards():
    """Run the verify and stage shards stage."""
    with monitor('stage_and_hash_all_shards'):
        # Include local raw Training + Validation files and temporary copy overhead.
        min_disk=sum(x['bytes'] for x in records.values())+(N_TRAIN+N_VAL)*D*4+512*2**20
        require(shutil.disk_usage(SCRATCH).free>=min_disk,'Insufficient scratch disk; use a larger local disk or clear unused previous run scratch.')
        for rel,rec in tqdm(sorted(records.items()),desc='Verify and stage all shards',unit='shard'):
            p=within(FEATURE_DIR,rel)
            side=read_json(p.with_suffix('.json'))
            require(side=={k:v for k,v in rec.items() if k!='shard'},f'Shard sidecar mismatch: {rel}')
            copy_verified(p,within(SCRATCH,rel),rec['sha256'],rec['bytes'])
        verified(FEATURE_READY,REVIEWED_READY)  # Reject a marker removed/changed during staging.
        verified(PROTOCOL_DIR/'CV_PROTOCOL_READY.json',REVIEWED_PROTOCOL)
        verified(INDEX_PATH,ready['feature_index_sha256']); verified(MAPPING_PATH,ready['protocol_manifest_sha256'])
    print('All 68 shard hashes verified before NPZ decoding.')


def read_shard(path: Path, block: pd.DataFrame, dims: tuple[int,int] | None=None) -> tuple[np.ndarray,np.ndarray]:
    """Decode only a previously verified local shard; validate exact metadata and values."""
    if dims is None:
        dims = (HOG, HSV)
    with np.load(path,allow_pickle=False) as z:
        require(set(z.files)=={'hog','hsv','y',R,P,G},'Unexpected NPZ keys')
        for key in (R,P,G): require(z[key].dtype.kind=='U' and np.array_equal(z[key],block[key].astype(str).to_numpy()),f'Shard identity mismatch: {key}')
        require(z['y'].dtype.kind in 'iu' and np.array_equal(z['y'],block[L].to_numpy()),'Shard label mismatch')
        h,v=z['hog'],z['hsv']
    for arr,dim in zip((h,v),dims): require(arr.dtype==np.float16 and arr.shape==(len(block),dim) and np.isfinite(arr).all() and (arr>=0).all(),'Invalid feature values or dimensions')
    require(np.allclose(v.sum(axis=1,dtype=np.float32),1,atol=2e-3,rtol=0),'HSV normalization mismatch')
    return h,v

def materialize(frame: pd.DataFrame, name: str) -> np.memmap:
    require(name in ('training','validation') and frame[S].eq(name.capitalize()).all(),'Unexpected split')
    path=SCRATCH/f'{name}_float32.npy'; tmp=path.with_suffix('.tmp.npy')
    # Rebuild local scratch from the verified NPZ source; never trust a stale memmap.
    path.unlink(missing_ok=True); tmp.unlink(missing_ok=True)
    mm=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float32,shape=(len(frame),D))
    try:
        for rel,block in tqdm(frame.groupby('shard',sort=True),desc=f'Load {name} feature batches',unit='shard'):
            block=block.sort_values('offset'); local=verified(within(SCRATCH,rel),records[rel]['sha256'])
            h,v=read_shard(local,block); positions=block.index.to_numpy()
            mm[positions,:HOG]=h; mm[positions,HOG:]=v
        mm.flush()
    finally: del mm
    os.replace(tmp,path)
    return np.load(path,mmap_mode='r',allow_pickle=False)

def load_training():
    """Run the load training stage."""
    global X, y
    with monitor('materialize_training'):
        X=materialize(train,'training')
    y=train[L].to_numpy(dtype=np.int32)
    print('Training matrix:',X.shape,X.dtype,'| Validation numerical features deferred.')
    return X, y


def batches(indices: np.ndarray, size: int | None=None):
    if size is None:
        size = BATCH
    for start in range(0,len(indices),size): yield indices[start:start+size]

def modality_slice(name: str) -> slice:
    return {'combined':slice(0,D),'hog':slice(0,HOG),'hsv':slice(HOG,D)}[name]

def predict_rows(model, matrix: np.ndarray | None, frame: pd.DataFrame, rows: np.ndarray, dummy: bool=False) -> pd.DataFrame:
    """Predict all requested rows in batches; retain enough values to recompute reported metrics."""
    require(np.array_equal(model.classes_,LABELS),'Probability column ordering changed')
    out=[]
    for ids in batches(rows):
        work=np.zeros((len(ids),1),np.float32) if dummy else np.ascontiguousarray(matrix[ids],dtype=np.float32)
        prob=model.predict_proba(work)
        require(prob.shape==(len(ids),N_CLASSES) and np.isfinite(prob).all() and (prob>=0).all() and np.allclose(prob.sum(axis=1),1,atol=1e-5),'Invalid class probabilities')
        ranks=np.argsort(-prob,axis=1,kind='stable')[:,:5]; actual=frame.iloc[ids][L].to_numpy(dtype=np.int64)
        true_prob=prob[np.arange(len(ids)),actual].astype(np.float64)
        piece=frame.iloc[ids][FIELDS].reset_index(drop=True).copy()
        if 'cv_fold_id' in frame: piece['cv_fold_id']=frame.iloc[ids].cv_fold_id.to_numpy()
        for i in range(5): piece[f'top{i+1}']=LABELS[ranks[:,i]]
        piece['true_probability']=true_prob; piece['negative_log_likelihood']=-np.log(np.clip(true_prob,1e-15,1.0))
        out.append(piece)
    result=pd.concat(out,ignore_index=True)
    require(len(result)==len(rows) and result[R].is_unique,'Prediction row coverage mismatch')
    return result

def score_predictions(pred: pd.DataFrame) -> dict:
    target=pred[L].to_numpy(); predicted=pred.top1.to_numpy(); weights=1/pred.groupby(G)[G].transform('size').to_numpy(dtype=np.float64)
    scores={'rows':len(pred),'groups':pred[G].nunique(),'accuracy':accuracy_score(target,predicted),
            'macro_f1':f1_score(target,predicted,labels=LABELS,average='macro',zero_division=0),
            'weighted_f1':f1_score(target,predicted,labels=LABELS,average='weighted',zero_division=0),
            'macro_precision':precision_score(target,predicted,labels=LABELS,average='macro',zero_division=0),
            'macro_recall':recall_score(target,predicted,labels=LABELS,average='macro',zero_division=0),
            'group_weighted_macro_f1':f1_score(target,predicted,labels=LABELS,average='macro',sample_weight=weights,zero_division=0),
            'log_loss':float(pred.negative_log_likelihood.mean())}
    for k in (3,5): scores[f'top{k}_accuracy']=float(np.any(pred[[f'top{i}' for i in range(1,k+1)]].to_numpy()==target[:,None],axis=1).mean())
    return {k:int(v) if k in ('rows','groups') else float(v) for k,v in scores.items()}

# The floor of 1e-15 is identical for all candidates; top-k ties use ascending label IDs.
# Group weighting is a sensitivity metric (each proxy group has total weight one), not an independent-specimen estimate.

def task_directory(phase: str, spec: dict, fold: int) -> Path:
    return RUN/'checkpoints'/phase/spec['id']/f'fold_{fold}'

def task_signature(phase: str, spec: dict, fold: int, fitting: np.ndarray, held: np.ndarray) -> dict:
    def digest(ids): return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
    return {'run_id':RUN_ID,'phase':phase,'candidate':spec,'fold':fold,'fit_positions_sha256':digest(fitting),'held_positions_sha256':digest(held),'fit_rows':len(fitting),'held_rows':len(held)}

def resume_task(path: Path, signature: dict, expected: pd.DataFrame):
    marker=path/'TASK_COMPLETE.json'
    if not marker.exists(): return None
    data=read_json(marker); require(data['signature']==signature,'Checkpoint signature mismatch')
    needed={'metrics.json','predictions.parquet'}
    if signature['phase']=='full' and data['converged']: needed.add('model.joblib')
    require(set(data['artifacts'])==needed,'Checkpoint artifact set mismatch')
    for name,digest in data['artifacts'].items(): verified(path/name,digest)
    metrics=read_json(path/'metrics.json'); pred=pd.read_parquet(path/'predictions.parquet')
    require(np.array_equal(pred[R].to_numpy(),expected[R].to_numpy()) and pred[L].eq(expected[L].to_numpy()).all() and pred[G].eq(expected[G].to_numpy()).all(),'Checkpoint population mismatch')
    require(metrics['converged']==data['converged'],'Checkpoint convergence mismatch')
    for k,v in score_predictions(pred).items(): require(np.isclose(metrics[k],v,rtol=1e-10,atol=1e-12),'Checkpoint score mismatch')
    return metrics

def publish_task(path: Path, signature: dict, metrics: dict, pred: pd.DataFrame, model=None) -> None:
    path.mkdir(parents=True,exist_ok=True)
    require(not (path/'TASK_COMPLETE.json').exists(),'Refusing to overwrite completed task')
    atomic_json(path/'metrics.json',metrics); atomic_table(pred,path/'predictions.parquet')
    names=['metrics.json','predictions.parquet']
    if model is not None: atomic_model(model,path/'model.joblib'); names.append('model.joblib')
    atomic_json(path/'TASK_COMPLETE.json',{'signature':signature,'converged':metrics['converged'],'artifacts':{n:sha(path/n) for n in names}})

def pooled_predictions(phase: str, candidate: str) -> pd.DataFrame:
    pred=pd.concat([pd.read_parquet(RUN/'checkpoints'/phase/candidate/f'fold_{f}'/'predictions.parquet') for f in range(5)],ignore_index=True)
    require(len(pred)==N_TRAIN and pred[R].is_unique and set(pred[R])==set(train[R]),'Incomplete OOF predictions')
    check=pred[[R,G,L,'cv_fold_id']].merge(train[[R,G,L,'cv_fold_id']],on=R,validate='one_to_one',suffixes=('','_expected'))
    require(all(check[k].eq(check[k+'_expected']).all() for k in (G,L,'cv_fold_id')),'OOF identity or fold mismatch')
    return pred.sort_values(R).reset_index(drop=True)

def summarize_phase(df: pd.DataFrame, phase: str) -> pd.DataFrame:
    """Aggregate the actual library-scored folds and retained OOF predictions."""
    summary=[]
    for candidate,rows in df.groupby('candidate'):
        pred=pooled_predictions(phase,candidate); pooled=score_predictions(pred)
        summary.append({'phase':phase,'candidate':candidate,
                        'converged_all_folds':bool(rows.converged.all()),
                        'converged_folds':int(rows.converged.sum()),
                        'mean_fold_macro_f1':float(rows.macro_f1.mean()),
                        'std_fold_macro_f1':float(rows.macro_f1.std(ddof=0)),
                        'sample_std_fold_macro_f1':float(rows.macro_f1.std(ddof=1)),
                        **{'pooled_'+k:v for k,v in pooled.items()},
                        'mean_iterations':float(rows.iterations.mean())})
        atomic_table(pred,RUN/f'{phase}_{candidate}_oof_predictions.parquet')
    result=pd.DataFrame(summary).sort_values(['mean_fold_macro_f1','candidate'],ascending=[False,True]).reset_index(drop=True)
    if phase=='full':
        result=result.merge(search_timings(),on='candidate',how='left',validate='one_to_one')
    atomic_table(result,RUN/f'{phase}_candidate_summary.csv')
    display(result[['candidate','converged_folds','mean_fold_macro_f1','std_fold_macro_f1','pooled_macro_f1']])
    return result


# Only project-specific integration with the standard sklearn search lives here.
# Sequential n_jobs=1 is required: the scorer writes a checkpoint after each fit.
DUMMY_SPEC={'id':'dummy_prior','modality':None,'pca':None,'C':None,'weight':None}


def fold_rows(fold):
    ids=train.cv_fold_id.to_numpy()
    return np.flatnonzero(ids!=fold), np.flatnonzero(ids==fold)


def candidate_for(estimator):
    """Identify a fitted built-in Pipeline by its actual hyperparameters."""
    features=estimator.named_steps['features']
    sl=features.named_steps['modality'].transformers[0][2]
    pca=features.named_steps['pca']; clf=estimator.named_steps['classifier']
    components=None if isinstance(pca,str) else pca.n_components
    matching=[spec for spec in CANDIDATES if modality_slice(spec['modality'])==sl
              and spec['pca']==components and spec['C']==clf.C and spec['weight']==clf.class_weight]
    require(len(matching)==1,'Fitted pipeline does not match exactly one approved candidate')
    return matching[0]


def diagnostics(estimator, fit_count):
    if isinstance(estimator,DummyClassifier):
        return {'converged':True,'iterations':0,'solver':'prior','C':None,'class_weight':None,
                'tol':None,'regularization':None,'pca_fit_rows':0,'pca_explained_variance_ratio':None,
                'scaler_fit_rows':0,'reduced_dimensions':1}
    features=estimator.named_steps['features']; clf=estimator.named_steps['classifier']
    pca=features.named_steps['pca']; scaler=features.named_steps['scaler']
    count=int(np.max(clf.n_iter_)); used_pca=not isinstance(pca,str)
    require(np.isfinite(clf.coef_).all() and np.isfinite(clf.intercept_).all(),'Nonfinite LR coefficients')
    require(np.all(np.asarray(scaler.n_samples_seen_)==fit_count),'Scaler did not fit the full held-in population')
    if used_pca: require(pca.n_samples_==fit_count,'PCA did not fit the full held-in population')
    return {'converged':bool(count<clf.max_iter),'iterations':count,'max_iter':int(clf.max_iter),
            'solver':clf.solver,'C':float(clf.C),'class_weight':clf.class_weight,'tol':float(clf.tol),
            'regularization':'L2','pca_fit_rows':int(pca.n_samples_) if used_pca else 0,
            'pca_explained_variance_ratio':float(pca.explained_variance_ratio_.sum()) if used_pca else None,
            'scaler_fit_rows':int(fit_count),'reduced_dimensions':int(clf.n_features_in_)}


def checkpoint_for(phase,spec,fold):
    fit,held=fold_rows(fold)
    return task_directory(phase,spec,fold),task_signature(phase,spec,fold,fit,held),held


def pending_searches(phase):
    """On a clean run, one GridSearchCV covers all five folds and all seven candidates.
    On restart, group only unfinished candidate/fold combinations into sklearn jobs.
    No tuning heuristic or fitting logic is implemented here.
    """
    specs=[DUMMY_SPEC] if phase=='dummy' else CANDIDATES
    groups={}
    for spec in specs:
        missing=[]
        for fold in range(5):
            path,sig,held=checkpoint_for(phase,spec,fold)
            if resume_task(path,sig,train.iloc[held]) is None: missing.append(fold)
        if missing: groups.setdefault(tuple(missing),[]).append(spec['id'])
    return [(list(folds),ids) for folds,ids in groups.items()]


def cv_for(folds):
    """Select existing full folds, not a new split and not a sample of their rows."""
    cv=PredefinedSplit(train.cv_fold_id.to_numpy())
    if list(folds)==list(range(5)): return cv
    splits=list(cv.split())
    return [splits[f] for f in folds]


@contextmanager
def search_progress(total, description):
    global PROGRESS, CV_WARNINGS, WARNING_OFFSET
    with tqdm(total=total,desc=description,unit='fit') as bar, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always',ConvergenceWarning)
        PROGRESS=bar; CV_WARNINGS=captured; WARNING_OFFSET=0
        try: yield
        finally: PROGRESS=None; CV_WARNINGS=None


def audit_cv_score(estimator, X_held, y_held):
    """GridSearchCV/cross_validate scoring callback: sklearn metrics + audit output.
    No training or candidate selection occurs here. The pandas index preserves
    row positions through sklearn's public CV API, including on resumed jobs.
    """
    require(isinstance(X_held,pd.DataFrame),'CV input must retain its positional DataFrame index')
    held=X_held.index.to_numpy(dtype=np.int64)
    folds=train.iloc[held].cv_fold_id.unique()
    require(len(folds)==1,'CV scorer received multiple fold identities')
    fold=int(folds[0]); fit,expected=fold_rows(fold)
    require(np.array_equal(held,expected) and np.array_equal(np.asarray(y_held),y[held]),'Incomplete or misaligned held-out fold')
    require(set(train.iloc[fit][G]).isdisjoint(train.iloc[held][G]),'Fold group overlap')
    dummy=isinstance(estimator,DummyClassifier)
    phase='dummy' if dummy else 'full'; spec=DUMMY_SPEC if dummy else candidate_for(estimator)
    path,sig,_=checkpoint_for(phase,spec,fold)
    require(not (path/'TASK_COMPLETE.json').exists(),'Unexpected repeated CV fit; restart the notebook to resume')
    global WARNING_OFFSET
    diag=diagnostics(estimator,len(fit))
    captured=globals().get('CV_WARNINGS')
    recent=[] if captured is None else captured[WARNING_OFFSET:]
    if captured is not None: WARNING_OFFSET=len(captured)
    diag['warnings']=[str(w.message) for w in recent]
    diag['converged']=diag['converged'] and not any(issubclass(w.category,ConvergenceWarning) for w in recent)
    with monitor('audit_cv_predictions',phase=phase,candidate=spec['id'],fold=fold) as timing:
        pred=predict_rows(estimator,X,train,held,dummy=dummy)
        scores=score_predictions(pred)
    metrics={'phase':phase,'candidate':spec['id'],'fold':fold,'fit_rows':len(fit),
             'fit_groups':int(train.iloc[fit][G].nunique()),**diag,**scores,
             'predict_wall_s':timing['wall_s']}
    # Do not persist a reference to the local sklearn preprocessing cache.
    saved=None
    if not dummy and diag['converged']:
        saved=copy.copy(estimator); saved.set_params(memory=None)
    publish_task(path,sig,metrics,pred,saved)
    LOG.info('%s fold=%d %s macro F1=%.5f iterations=%s below cap=%s',phase,fold,spec['id'],scores['macro_f1'],diag['iterations'],diag['converged'])
    if globals().get('PROGRESS') is not None:
        PROGRESS.update(1); PROGRESS.set_postfix(candidate=spec['id'],fold=fold)
    return {'macro_f1':scores['macro_f1'],'accuracy':scores['accuracy'],
            'weighted_f1':scores['weighted_f1'],'neg_log_loss':-scores['log_loss'],
            'top3_accuracy':scores['top3_accuracy'],'top5_accuracy':scores['top5_accuracy'],
            'group_weighted_macro_f1':scores['group_weighted_macro_f1'],
            'converged':float(diag['converged']),'iterations':float(diag['iterations'])}


def record_grid_results(search, folds, ids):
    """Persist actual sklearn cv_results_; cross-check every fold with its audit."""
    result=pd.DataFrame(search.cv_results_)
    require(len(result)==len(ids),'Search candidate count mismatch')
    result.insert(0,'candidate',ids)
    result.insert(1,'fold_ids',','.join(map(str,folds)))
    result.insert(2,'n_folds',len(folds))
    for i,spec_id in enumerate(ids):
        spec=next(s for s in CANDIDATES if s['id']==spec_id)
        for j,fold in enumerate(folds):
            path,sig,held=checkpoint_for('full',spec,fold)
            saved=resume_task(path,sig,train.iloc[held]); require(saved is not None,'Missing fit audit')
            require(np.isclose(result.loc[i,f'split{j}_test_macro_f1'],saved['macro_f1']),'sklearn score differs from audited fold')
            require(bool(result.loc[i,f'split{j}_test_converged'])==saved['converged'],'sklearn convergence flag differs')
    # Object-valued parameter fields are for human-readable reporting, not deserialization.
    for col in result.select_dtypes(include=['object']).columns:
        result[col]=result[col].map(str)
    batch=RUN/'grid_search_batches'/f'{SESSION}_{uuid.uuid4().hex}.csv'
    atomic_table(result,batch)
    atomic_json(batch.with_suffix('.json'),{'sha256':sha(batch),'folds':folds,'candidates':ids})
    return result


def search_timings():
    """GridSearchCV exposes mean/std fit times, not individual fold fit times."""
    paths=sorted((RUN/'grid_search_batches').glob('*.json'))
    entries=[]; seen=set()
    for marker in paths:
        record=read_json(marker); csv=verified(marker.with_suffix('.csv'),record['sha256'])
        batch=pd.read_csv(csv)
        require(batch.candidate.tolist()==record['candidates'],'Timing batch identity mismatch')
        for row in batch.itertuples():
            keys={(row.candidate,f) for f in record['folds']}
            require(seen.isdisjoint(keys),'Duplicate grid timing records'); seen.update(keys)
            entries.append({'candidate':row.candidate,'n':int(row.n_folds),
                            'fit_total':float(row.mean_fit_time*row.n_folds),
                            'score_total':float(row.mean_score_time*row.n_folds)})
    columns=['candidate','timed_folds','mean_pipeline_fit_s','mean_sklearn_score_s','total_pipeline_fit_s']
    if not entries: return pd.DataFrame({'candidate':pd.Series(dtype=str), **{c:pd.Series(dtype=float) for c in columns[1:]}})
    table=pd.DataFrame(entries).groupby('candidate',as_index=False).sum(numeric_only=True)
    table['mean_pipeline_fit_s']=table.fit_total/table.n
    table['mean_sklearn_score_s']=table.score_total/table.n
    table['total_pipeline_fit_s']=table.fit_total
    table=table.rename(columns={'n':'timed_folds'})[columns]
    atomic_table(table,RUN/'grid_search_timing.csv')
    atomic_table(pd.concat([pd.read_csv(p.with_suffix('.csv')) for p in paths],ignore_index=True),RUN/'grid_search_cv_results.csv')
    return table


def collect_phase(phase):
    global dummy_folds,dummy_summary,full_folds,full_summary
    specs=[DUMMY_SPEC] if phase=='dummy' else CANDIDATES
    metrics=[]
    for spec in specs:
        for fold in range(5):
            path,sig,held=checkpoint_for(phase,spec,fold)
            row=resume_task(path,sig,train.iloc[held]); require(row is not None,'Incomplete CV phase')
            metrics.append(row)
    df=pd.DataFrame(metrics).sort_values(['candidate','fold']).reset_index(drop=True)
    require(not df.duplicated(['candidate','fold']).any(),'Duplicate completed folds')
    table=df.copy(); table['warnings']=table.warnings.map(canonical_json)
    atomic_table(table,RUN/f'{phase}_fold_metrics.parquet'); atomic_table(table,RUN/f'{phase}_fold_metrics.csv')
    summary=summarize_phase(df,phase)
    if phase=='dummy': dummy_folds,dummy_summary=df,summary
    else: full_folds,full_summary=df,summary
    return summary


def freeze_selection():
    """Apply the preregistered convergence gate to the GridSearchCV fold scores."""
    global selected_id,selected,selection,selection_path,oof
    eligible=full_summary.loc[full_summary.converged_all_folds]
    require(not eligible.empty,'No candidate finished below max_iter on all five folds. Inspect full_candidate_summary.csv; increase MAX_ITER in a new tagged run. Validation remains unopened.')
    selected_id=str(eligible.iloc[0].candidate); selected=next(s for s in CANDIDATES if s['id']==selected_id)
    selection={'run_id':RUN_ID,'selected':selected,'rule':CONFIG['selection'],
               'mean_fold_macro_f1':float(eligible.iloc[0].mean_fold_macro_f1),
               'std_fold_macro_f1':float(eligible.iloc[0].std_fold_macro_f1),
               'pooled_oof_macro_f1':float(eligible.iloc[0].pooled_macro_f1),'validation_used_for_selection':False}
    selection_path=RUN/'selection.json'
    if selection_path.exists(): require(read_json(selection_path)==selection,'Prior frozen selection differs')
    else: atomic_json(selection_path,selection)
    oof=pooled_predictions('full',selected_id); atomic_table(oof,RUN/'oof_predictions.parquet')
    print('Frozen selection:',json.dumps(selection,indent=2))
    return selected,oof


def restore_final_model():
    global final_path,fit_marker,model,final_diag
    final_path=RUN/'model.joblib'; fit_marker=RUN/'FINAL_FIT_COMPLETE.json'
    if not fit_marker.exists(): return None
    record=read_json(fit_marker)
    require(record['selection_sha256']==sha(selection_path) and record['fit_rows']==N_TRAIN,'Final fit identity mismatch')
    model=joblib.load(verified(final_path,record['model_sha256'])); final_diag=record['diagnostics']
    require(candidate_for(model)==selected and final_diag['converged'] and np.array_equal(model.classes_,LABELS),'Invalid final checkpoint')
    return model


def save_final_model(estimator,timing,captured_warnings):
    global model,final_diag
    require(candidate_for(estimator)==selected,'Wrong final configuration')
    final_diag={**diagnostics(estimator,N_TRAIN),'fit_rows':N_TRAIN,'fit_groups':int(train[G].nunique()),
                'fit_wall_s':timing['wall_s'],'fit_rss_peak_mib':timing['rss_peak_sampled_mib'],
                'warnings':[str(w.message) for w in captured_warnings]}
    final_diag['converged']=final_diag['converged'] and not any(issubclass(w.category,ConvergenceWarning) for w in captured_warnings)
    atomic_json(RUN/'final_fit_diagnostics.json',final_diag)
    require(final_diag['converged'],'Final model did not converge. Validation remains unopened; increase MAX_ITER in a new tagged run.')
    estimator.set_params(memory=None)
    probe=np.ascontiguousarray(X[:32]); before=estimator.predict_proba(probe)
    atomic_model(estimator,final_path); model=joblib.load(final_path)
    np.testing.assert_allclose(before,model.predict_proba(probe),rtol=1e-7,atol=1e-9)
    atomic_json(fit_marker,{'selection_sha256':sha(selection_path),'fit_rows':N_TRAIN,'model_sha256':sha(final_path),'diagnostics':final_diag})
    return model


def run_regression_checks():
    """Small runtime IO checks; the notebook separately demonstrates sklearn CV."""
    from tempfile import TemporaryDirectory
    def reject(fn):
        try: fn()
        except (ValueError,KeyError,OSError): return
        raise AssertionError('Expected rejection')
    with monitor('runtime_regression_checks'), TemporaryDirectory(dir=SCRATCH) as folder:
        p=Path(folder); block=train.iloc[:2]; h=np.zeros((2,3),np.float16); v=np.array([[1,0],[.5,.5]],np.float16)
        shard=p/'synthetic.npz'; np.savez_compressed(shard,hog=h,hsv=v,y=block[L].to_numpy(),**{k:block[k].to_numpy(dtype=str) for k in (R,P,G)})
        digest=sha(shard); verified(shard,digest); read_shard(shard,block,(3,2)); reject(lambda:read_shard(shard,block.iloc[::-1],(3,2)))
        with shard.open('ab') as f: f.write(b'corrupt')
        reject(lambda:verified(shard,digest)); reject(lambda:within(p,'../escape'))
        held=np.arange(min(12,N_TRAIN)); prior=DummyClassifier(strategy='prior').fit(np.zeros((N_CLASSES,1),np.float32),LABELS)
        pred=predict_rows(prior,None,train,held,dummy=True); metrics={**score_predictions(pred),'converged':True}
        signature=task_signature('dummy',DUMMY_SPEC,0,np.arange(12,24),held)
        publish_task(p/'checkpoint',signature,metrics,pred)
        require(resume_task(p/'checkpoint',signature,train.iloc[held])==metrics,'Checkpoint round-trip regression')
        reject(lambda:resume_task(p/'checkpoint',signature,train.iloc[held[::-1]]))
    print('PASS: shard identity/hash/traversal guards and Parquet checkpoint round trip.')


def evaluate_validation():
    """Run the evaluate validation stage."""
    global XV, validation_pred, holdout
    require(fit_marker.is_file() and sha(final_path)==read_json(fit_marker)['model_sha256'],'Final model must be frozen before Validation')
    with threadpool_limits(limits=CPU_THREADS):
        with monitor('materialize_validation'):
            verified(FEATURE_READY,REVIEWED_READY); XV=materialize(val,'validation')
        with monitor('grouped_validation_prediction'):
            validation_pred=predict_rows(model,XV,val,np.arange(N_VAL,dtype=np.int64)); holdout=score_predictions(validation_pred)
        atomic_table(validation_pred,RUN/'validation_predictions.parquet'); atomic_json(RUN/'validation_metrics.json',holdout)
    print('Grouped Validation:',json.dumps(holdout,indent=2))
    return validation_pred, holdout


def class_report(pred: pd.DataFrame, split: str) -> tuple[pd.DataFrame,np.ndarray]:
    precision,recall,f1,support=precision_recall_fscore_support(pred[L],pred.top1,labels=LABELS,zero_division=0)
    out=label_map.copy(); out['precision']=precision; out['recall']=recall; out['f1']=f1; out['images']=support
    out['groups']=out[L].map(pred.groupby(L)[G].nunique()).fillna(0).astype(int); out['population']=split
    out['errors']=(support-np.diag(confusion_matrix(pred[L],pred.top1,labels=LABELS))).astype(int)
    return out,confusion_matrix(pred[L],pred.top1,labels=LABELS)

def modality_report(model: Pipeline):
    clf=model.named_steps['classifier']; features=model.named_steps['features']; pca=features.named_steps['pca']; scaler=features.named_steps['scaler']
    weights=clf.coef_.astype(np.float64)
    if not isinstance(pca,str): weights=weights@pca.components_.astype(np.float64)
    weights-=weights.mean(axis=0,keepdims=True)
    full=np.zeros((N_CLASSES,D),np.float64); raw=np.zeros_like(full); sl=modality_slice(selected['modality'])
    full[:,sl]=weights; raw[:,sl]=weights/scaler.scale_[None,:]
    output=label_map.copy()
    summary=[]
    for name,cols in [('HOG',slice(0,HOG)),('HSV',slice(HOG,D))]:
        w=full[:,cols]; r=raw[:,cols]
        output[name+'_standardized_l2']=np.linalg.norm(w,axis=1); output[name+'_standardized_rms']=np.sqrt(np.mean(w*w,axis=1)); output[name+'_raw_l2']=np.linalg.norm(r,axis=1)
        summary.append({'modality':name,'dimensions':w.shape[1],'included':selected['modality'] in ('combined',name.lower()),'standardized_frobenius_norm':float(np.linalg.norm(w)),'standardized_rms':float(np.sqrt(np.mean(w*w))),'raw_frobenius_norm':float(np.linalg.norm(r))})
    atomic_table(output,RUN/'modality_weights_per_class.csv'); atomic_table(pd.DataFrame(summary),RUN/'modality_weight_summary.csv')
    # Persist raw feature-space coefficients without any image or Test data.
    np.savez_compressed(RUN/'backprojected_coefficients.npz',standardized=full.astype(np.float32),raw=raw.astype(np.float32),labels=LABELS)
    return output,pd.DataFrame(summary)

def analyze_errors_and_weights():
    """Run the analyze errors and weights stage."""
    global oof_class, oof_cm, val_class, val_cm, per_class_weights, weight_summary
    with monitor('error_and_weight_analysis'):
        oof_class,oof_cm=class_report(oof,'OOF'); val_class,val_cm=class_report(validation_pred,'Validation')
        atomic_table(pd.concat([oof_class,val_class]),RUN/'per_class_metrics.csv')
        names=label_map[C].tolist()
        for label,cm in [('oof',oof_cm),('validation',val_cm)]:
            atomic_table(pd.DataFrame(cm,columns=names).assign(actual_class=names)[['actual_class']+names],RUN/f'{label}_confusion_matrix.csv')
            errors=cm.copy(); np.fill_diagonal(errors,0); i,j=np.nonzero(errors)
            pairs=pd.DataFrame({'actual_class':np.asarray(names)[i],'predicted_class':np.asarray(names)[j],'count':errors[i,j],'actual_class_error_fraction':errors[i,j]/cm.sum(axis=1)[i]})
            atomic_table(pairs.sort_values(['count','actual_class','predicted_class'],ascending=[False,True,True]),RUN/f'{label}_confusion_pairs.csv')
        per_class_weights,weight_summary=modality_report(model)
        display(weight_summary); display(val_class.sort_values('f1').head(10))
    return val_class, weight_summary


def benchmark_inference():
    """Run the benchmark inference stage."""
    global benchmark
    with monitor('inference_benchmark'):
        rng=np.random.default_rng(SEED); benchmark=[]
        with threadpool_limits(limits=CPU_THREADS):
            for batch_size in (1,32):
                samples=[np.ascontiguousarray(XV[rng.choice(N_VAL,batch_size,replace=False)]) for _ in range(60)]
                for batch in samples[:10]: model.predict_proba(batch)
                lat=[]
                for batch in samples[10:]:
                    start=time.perf_counter(); model.predict_proba(batch); lat.append((time.perf_counter()-start)*1000)
                benchmark.append({'batch_size':batch_size,'repeats':len(lat),'p50_ms':float(np.median(lat)),'p95_ms':float(np.percentile(lat,95)),'mean_ms':float(np.mean(lat)),'images_per_second':float(1000*batch_size/np.mean(lat)),'threads':CPU_THREADS,'scope':'raw HOG+HSV features to probabilities; excludes image feature extraction','model_bytes':final_path.stat().st_size})
        atomic_table(pd.DataFrame(benchmark),RUN/'inference_benchmark.csv')
    display(pd.DataFrame(benchmark))
    return benchmark


def savefig(fig, name):
    fig.tight_layout(); fig.savefig(PLOTS/name,dpi=200,bbox_inches='tight',facecolor='white'); plt.close(fig)

def create_plots():
    """Run the create plots stage."""
    global PLOTS
    sns.set_theme(style='whitegrid',context='notebook',palette='colorblind')
    PLOTS=RUN/'plots'; PLOTS.mkdir(exist_ok=True)
    with monitor('visualizations'):
        fig,ax=plt.subplots(1,2,figsize=(12,4)); sns.barplot(data=fold_summary,x='cv_fold_id',y='images',ax=ax[0],color='steelblue'); sns.barplot(data=fold_summary,x='cv_fold_id',y='groups',ax=ax[1],color='steelblue'); ax[0].set_title('Images per held-out fold'); ax[1].set_title('Proxy groups per held-out fold'); savefig(fig,'01_fold_balance.png')
        heat=fold_class.pivot(index=C,columns='cv_fold_id',values='images'); heat=heat.div(heat.sum(axis=1),axis=0)
        fig,ax=plt.subplots(figsize=(8,15)); sns.heatmap(heat,center=.2,cmap='vlag',yticklabels=10,ax=ax,cbar_kws={'label':'Fraction of class images'}); ax.set_title('Class-by-fold distribution (target 20%)'); savefig(fig,'02_class_fold_heatmap.png')
        groups=fold_class.pivot(index=C,columns='cv_fold_id',values='groups').sort_index(); limited=groups.loc[groups.min(axis=1).sort_values().head(20).index]
        fig,ax=plt.subplots(figsize=(9,8)); sns.heatmap(limited,annot=True,fmt='d',cmap='crest',ax=ax); ax.set_title('20 classes with lowest held-out group support'); savefig(fig,'03_low_group_support.png')
        # sklearn reports mean fit time across the folds in each completed search batch.
        timed=full_summary.dropna(subset=['mean_pipeline_fit_s'])
        fig,ax=plt.subplots(figsize=(11,5))
        if len(timed): sns.barplot(data=timed,x='candidate',y='mean_pipeline_fit_s',ax=ax,color='steelblue'); ax.tick_params(axis='x',rotation=35)
        else: ax.text(.5,.5,'No completed grid timing records (interrupted batch)',ha='center',transform=ax.transAxes)
        ax.set_title('GridSearchCV: mean pipeline fit time over timed folds'); ax.set_ylabel('Wall seconds'); savefig(fig,'04_full_runtime.png')
        df=full_folds
        fig,ax=plt.subplots(figsize=(11,5)); sns.scatterplot(data=df,x='candidate',y='iterations',hue='fold',style='converged',s=85,ax=ax); ax.tick_params(axis='x',rotation=35); ax.set_title('Full CV: solver iterations (cap check)'); savefig(fig,'05_full_convergence.png')
        fig,ax=plt.subplots(figsize=(11,5)); sns.boxplot(data=df,x='candidate',y='log_loss',ax=ax,color='steelblue'); sns.stripplot(data=df,x='candidate',y='log_loss',hue='converged',dodge=False,ax=ax); ax.tick_params(axis='x',rotation=35); ax.set_title('Full CV: held-out cross-entropy (not optimizer trace)'); savefig(fig,'06_full_log_loss.png')
        compare=pd.concat([dummy_summary,full_summary],ignore_index=True)
        fig,ax=plt.subplots(figsize=(10,5)); sns.barplot(data=compare,x='candidate',y='mean_fold_macro_f1',hue='converged_all_folds',ax=ax); ax.set_ylim(0,1); ax.tick_params(axis='x',rotation=25); ax.set_title('Full-data CV comparison (mean fold macro F1)'); savefig(fig,'07_cv_comparison.png')
        metrics=['accuracy','macro_f1','weighted_f1','macro_precision','macro_recall','group_weighted_macro_f1','top3_accuracy','top5_accuracy']; pooled=score_predictions(oof)
        perf=pd.DataFrame([{'population':label,'metric':m,'value':scores[m]} for label,scores in [('Pooled OOF',pooled),('Grouped Validation',holdout)] for m in metrics]); atomic_table(perf,RUN/'performance_summary.csv')
        fig,ax=plt.subplots(figsize=(11,6)); sns.barplot(data=perf,y='metric',x='value',hue='population',ax=ax); ax.set_xlim(0,1); ax.set_title('Selected model: CV vs grouped Validation'); savefig(fig,'08_performance.png')
        for title,df in [('OOF',oof_class),('Validation',val_class)]:
            ordered=df.sort_values(['f1',C]); selected_classes=pd.concat([ordered.head(12).assign(segment='Lowest'),ordered.tail(12).assign(segment='Highest')]); fig,ax=plt.subplots(figsize=(10,9)); sns.barplot(data=selected_classes,y=C,x='f1',hue='segment',dodge=False,ax=ax); ax.set_xlim(0,1); ax.set_title(f'{title}: highest and lowest class F1'); savefig(fig,f'09_{title.lower()}_class_f1.png')
        for title,cm in [('OOF',oof_cm),('Validation',val_cm)]:
            normalized=np.divide(cm,cm.sum(axis=1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(axis=1,keepdims=True)>0)
            fig,ax=plt.subplots(figsize=(12,10)); sns.heatmap(normalized,cmap='mako',vmin=0,vmax=1,xticklabels=False,yticklabels=False,ax=ax); ax.set(xlabel='Predicted class index',ylabel='Actual class index',title=f'{title}: normalized 262-class confusion matrix'); savefig(fig,f'10_{title.lower()}_confusion.png')
            pairs=pd.read_csv(RUN/f'{title.lower()}_confusion_pairs.csv').head(15); fig,ax=plt.subplots(figsize=(11,7))
            if len(pairs): pairs['pair']=pairs.actual_class.astype(str)+' â†’ '+pairs.predicted_class.astype(str); sns.barplot(data=pairs,y='pair',x='count',ax=ax,color='steelblue')
            else: ax.text(.5,.5,'No misclassifications',ha='center',transform=ax.transAxes)
            ax.set_title(f'{title}: most frequent confusion pairs'); savefig(fig,f'11_{title.lower()}_error_pairs.png')
        fig,ax=plt.subplots(1,2,figsize=(10,4)); sns.barplot(data=weight_summary,x='modality',y='standardized_frobenius_norm',ax=ax[0],color='steelblue'); sns.barplot(data=weight_summary,x='modality',y='standardized_rms',ax=ax[1],color='steelblue'); ax[0].set_title('Total coefficient norm'); ax[1].set_title('Per-coefficient RMS'); fig.suptitle('Centered, PCA-backprojected standardized weights'); savefig(fig,'12_modality_weights.png')
        telemetry=pd.read_json(RUN/'compute_events.jsonl',lines=True); totals=telemetry.groupby('stage',as_index=False).agg(wall_s=('wall_s','sum'),peak_rss_mib=('rss_peak_sampled_mib','max'),mean_cpu_pct=('cpu_pct_thread_budget','mean'))
        fig,ax=plt.subplots(1,2,figsize=(14,7)); sns.barplot(data=totals,y='stage',x='wall_s',ax=ax[0],color='steelblue'); sns.barplot(data=totals,y='stage',x='peak_rss_mib',ax=ax[1],color='steelblue'); ax[0].set_title('Cumulative stage wall time'); ax[1].set_title('Sampled peak process RSS'); savefig(fig,'13_compute_profile.png')
    print('Plots:',len(list(PLOTS.glob('*.png'))),PLOTS)
    return PLOTS


def human_summary_tables():
    """Return small presentation tables built from the published common summary."""
    summary=read_json(RUN/'model_summary.json')
    overview=pd.DataFrame([
        ('Model',summary['model']['display_name']),
        ('Model family',summary['model']['family']),
        ('Input features',summary['model']['input_features']),
        ('Search method',summary['search']['method']),
        ('Search configurations',summary['search']['configurations']),
        ('Total CV fits',summary['search']['total_cv_fits']),
        ('Training originals',summary['dataset']['training_originals']),
        ('Validation originals',summary['dataset']['validation_originals']),
        ('Classes',summary['dataset']['classes']),
    ],columns=['Item','Value'])
    params=pd.DataFrame(
        [(key,value) for key,value in summary['selected_hyperparameters'].items()],
        columns=['Hyperparameter','Selected value'])
    cv=summary['cv_metrics']; validation=summary['validation_metrics']
    metrics=pd.DataFrame([
        ('CV macro F1 mean',cv['macro_f1_mean']),
        ('CV macro F1 std',cv['macro_f1_std']),
        ('Pooled OOF macro F1',cv['pooled_oof_macro_f1']),
        ('Validation accuracy',validation['accuracy']),
        ('Validation macro F1',validation['macro_f1']),
        ('Validation weighted F1',validation['weighted_f1']),
        ('Validation group-weighted macro F1',validation['group_weighted_macro_f1']),
        ('Validation top-3 accuracy',validation['top3_accuracy']),
        ('Validation top-5 accuracy',validation['top5_accuracy']),
        ('Validation log loss',validation['log_loss']),
    ],columns=['Metric','Value'])
    metrics['Value']=metrics['Value'].astype(float).round(6)
    safety=pd.DataFrame([
        ('Validation used for selection',summary['safety']['validation_used_for_selection']),
        ('Official Test accessed',summary['safety']['test_images_accessed']),
        ('Physical specimen independence certified',summary['safety']['physical_specimen_independence_certified']),
        ('Probability output',summary['safety']['probability_note']),
    ],columns=['Safety check','Status'])
    return {'overview':overview,'hyperparameters':params,'metrics':metrics,'safety':safety}


def key_plot_paths():
    """Plots selected for the in-notebook dashboard; all plots remain on disk."""
    names=['07_cv_comparison.png','08_performance.png','09_validation_class_f1.png',
           '11_validation_error_pairs.png']
    return [RUN/'plots'/name for name in names if (RUN/'plots'/name).is_file()]


def publish_results():
    """Run the publish results stage."""
    global executive
    with monitor('final_integrity_check'):
        guard_metadata()
        require(sha(final_path)==read_json(fit_marker)['model_sha256'],'Final model checksum mismatch')
        require(len(oof)==N_TRAIN and len(validation_pred)==N_VAL and set(oof[R]).isdisjoint(validation_pred[R]),'Invalid final prediction populations')
        require(set(oof[G]).isdisjoint(validation_pred[G]),'Final prediction group overlap')
        for phase,df in [('dummy',dummy_folds),('full',full_folds)]:
            for row in df.itertuples():
                path=RUN/'checkpoints'/phase/row.candidate/f'fold_{row.fold}'; record=read_json(path/'TASK_COMPLETE.json')
                for name,digest in record['artifacts'].items(): verified(path/name,digest)
    search_timings()
    telemetry=pd.read_json(RUN/'compute_events.jsonl',lines=True)
    atomic_table(telemetry,RUN/'compute_events.csv')
    compute=telemetry.groupby('stage',as_index=False).agg(tasks=('stage','size'),wall_s=('wall_s','sum'),cpu_s=('cpu_s','sum'),rss_peak_sampled_mib=('rss_peak_sampled_mib','max'),min_available_ram_mib=('min_available_ram_mib','min'))
    compute['cpu_pct_thread_budget']=100*compute.cpu_s/(compute.wall_s*CPU_THREADS)
    atomic_table(compute,RUN/'compute_stage_summary.csv')
    executive={'status':'READY','member_id':MEMBER_ID,'model_key':MODEL_KEY,'stage_key':STAGE_KEY,'run_id':RUN_ID,'workflow_id':WORKFLOW,'store_id':STORE,'protocol_id':PROTOCOL,'selected':selected,'primary_cv_mean_macro_f1':selection['mean_fold_macro_f1'],'cv_std_macro_f1':selection['std_fold_macro_f1'],'pooled_oof':score_predictions(oof),'grouped_validation':holdout,'final_fit':final_diag,'inference':benchmark,'compute':{'sum_monitored_wall_s_all_sessions':float(telemetry.wall_s.sum()),'sampled_process_peak_rss_mib':float(telemetry.rss_peak_sampled_mib.max()),'cpu_threads':CPU_THREADS,'sessions':int(telemetry.session.nunique())},'model_path':str(final_path.relative_to(ROOT)),'results_path':str(RUN.relative_to(ROOT)),'training_originals':N_TRAIN,'validation_originals':N_VAL,'test_images_accessed':False,'validation_used_for_selection':False,'physical_specimen_independence_certified':False,'limitations':report['limitations']+['Randomized PCA fits every held-in original; randomized SVD is approximate.','All seven candidates receive full-data CV. GridSearchCV mean/std timing is batch-level; interrupted fits can have missing timing records.','CV and final fit convergence require n_iter_ < max_iter and no captured ConvergenceWarning.','Tuning CV is not an unbiased final estimate.','Grouped Validation was historically evaluated; residual sequence dependence remains.','RSS is sampled, CPU utilization is process-based; no per-iteration objective trace.','Inference benchmark excludes image decoding and feature extraction.']}
    atomic_json(RUN/'executive_summary.json',executive)
    pooled=executive['pooled_oof']
    model_summary={
        'schema_version':1,
        'model':{'key':MODEL_KEY,'display_name':'Logistic Regression','family':'classical_linear',
                 'member_id':MEMBER_ID,'input_features':'HOG and HSV engineered image features'},
        'dataset':{'training_originals':N_TRAIN,'validation_originals':N_VAL,
                   'classes':N_CLASSES,'grouped_protocol':PROTOCOL},
        'search':{'method':'GridSearchCV','primary_metric':'five-fold macro F1',
                  'configurations':len(CANDIDATES),'folds':5,
                  'total_cv_fits':len(CANDIDATES)*5,'selection_rule':selection['rule']},
        'selected_hyperparameters':selected,
        'cv_metrics':{'macro_f1_mean':selection['mean_fold_macro_f1'],
                      'macro_f1_std':selection['std_fold_macro_f1'],
                      'pooled_oof_macro_f1':pooled['macro_f1'],
                      'pooled_oof_accuracy':pooled['accuracy']},
        'validation_metrics':{key:holdout[key] for key in
            ('accuracy','macro_f1','weighted_f1','group_weighted_macro_f1',
             'top3_accuracy','top5_accuracy','log_loss')},
        'runtime':{'final_fit_seconds':final_diag.get('fit_wall_s'),
                   'monitored_wall_seconds_all_sessions':executive['compute']['sum_monitored_wall_s_all_sessions'],
                   'inference_benchmark':benchmark},
        'artifact':{'model_path':executive['model_path'],'results_path':executive['results_path'],
                    'model_bytes':final_path.stat().st_size},
        'safety':{'validation_used_for_selection':False,'test_images_accessed':False,
                  'physical_specimen_independence_certified':False,
                  'probability_note':'predict_proba output; calibration was not separately fitted'},
        'limitations':executive['limitations'],
    }
    atomic_json(RUN/'model_summary.json',model_summary)
    atomic_json(RUN/'verification_report.json',{
        'schema_version':1,'status':'VERIFIED','run_id':RUN_ID,'verified_at_utc':now(),
        'checks':{'upstream_readiness_markers':True,'feature_shard_hashes':True,
                  'approved_predefined_folds':True,'training_validation_row_disjoint':True,
                  'training_validation_group_disjoint':True,'validation_excluded_from_selection':True,
                  'official_test_locked':True,'final_model_checksum_verified':True,
                  'oof_population_complete':True,'validation_population_complete':True},
        'evidence':{'executive_summary':'executive_summary.json',
                    'model_summary':'model_summary.json','selection':'selection.json',
                    'validation_metrics':'validation_metrics.json',
                    'candidate_summary':'full_candidate_summary.csv',
                    'compute_summary':'compute_stage_summary.csv'},
        'important_qualification':'Proxy groups do not certify physical specimen identity.'})
    LOG.info('Experiment complete: %s | mean CV F1 %.5f | Validation F1 %.5f',selected_id,selection['mean_fold_macro_f1'],holdout['macro_f1'])
    fh.flush(); LOG.removeHandler(fh); fh.close()
    files=sorted(p for p in RUN.rglob('*') if p.is_file() and p.name!='LOGISTIC_REGRESSION_READY.json' and not p.name.startswith('.'))
    artifacts={p.relative_to(RUN).as_posix():sha(p) for p in tqdm(files,desc='Hash final artifacts',unit='file')}
    atomic_json(RUN/'LOGISTIC_REGRESSION_READY.json',{'schema_version':1,'status':'READY','member_id':MEMBER_ID,'model_key':MODEL_KEY,'stage_key':STAGE_KEY,'run_id':RUN_ID,'store_id':STORE,'protocol_id':PROTOCOL,'feature_marker_sha256':REVIEWED_READY,'protocol_marker_sha256':REVIEWED_PROTOCOL,'selected_candidate':selected_id,'training_originals':N_TRAIN,'validation_originals':N_VAL,'test_images_accessed':False,'physical_specimen_independence_certified':False,'artifacts_sha256':artifacts,'generated_at_utc':now()})
    print('\n'+'='*72+'\nLOGISTIC_REGRESSION_READY')
    print('Selected:',selected_id,'| Full-data CV macro F1:',round(selection['mean_fold_macro_f1'],6),'| Pooled OOF:',round(executive['pooled_oof']['macro_f1'],6))
    print('Grouped Validation accuracy:',round(holdout['accuracy'],6),'| Macro F1:',round(holdout['macro_f1'],6),'| Log loss:',round(holdout['log_loss'],6))
    print('Final iterations:',final_diag['iterations'],'| Model bytes:',final_path.stat().st_size,'| Peak sampled RSS MiB:',round(executive['compute']['sampled_process_peak_rss_mib'],1))
    print('Monitored wall seconds (all sessions):',round(executive['compute']['sum_monitored_wall_s_all_sessions'],1),'| CPU threads:',CPU_THREADS)
    print('Results:',RUN,'\nModel:',final_path,'\nOOF:',RUN/'oof_predictions.parquet','\nValidation:',RUN/'validation_predictions.parquet','\nPlots:',PLOTS)
    print('Next: read model_summary.json; use verification_report.json and the detailed artifacts for audit. Keep official Test locked.')
    return executive
