"""Leakage-controlled grouped-v3 Random Forest training support."""
from __future__ import annotations
import hashlib, json, os, platform, shutil, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import joblib, matplotlib.pyplot as plt, numpy as np, pandas as pd, seaborn as sns, sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, log_loss, make_scorer,
                             precision_recall_fscore_support, top_k_accuracy_score)
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline

CFG: dict[str, Any] = {}

def configure(settings, code_sha256):
    required={"ROOT","WORKFLOW","STORE","PROTOCOL","MEMBER_ID","MODEL_KEY","RUN_TAG","SEED",
      "N_CLASSES","HOG","HSV","N_TRAIN","N_VAL","FOLD_COUNTS","SEARCH_PLAN","SEARCH_SPACE",
      "CV_TREES","FINAL_TREES","SEARCH_N_JOBS","CPU_THREADS"}
    if required-settings.keys(): raise KeyError(f"Missing settings: {sorted(required-settings.keys())}")
    if set(settings["SEARCH_PLAN"])!={"hsv","hog","combined"}: raise ValueError("SEARCH_PLAN must cover all modalities")
    CFG.clear(); CFG.update(settings); CFG["CODE_SHA256"]=code_sha256
    if int(CFG["CV_TREES"]) != int(CFG["FINAL_TREES"]):
        raise ValueError("CV_TREES and FINAL_TREES must match so selection and final fitting use the registered capacity")

def sha256(path, block=2**20):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(block),b""): digest.update(chunk)
    return digest.hexdigest()

def require(condition,message):
    if not condition: raise RuntimeError(message)
def read_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(value,indent=2,default=str),encoding="utf-8"); os.replace(tmp,path)
def atomic_table(frame,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    frame.to_parquet(tmp,index=False) if path.suffix==".parquet" else frame.to_csv(tmp,index=False); os.replace(tmp,path)
def utc_now(): return datetime.now(timezone.utc).isoformat()
def root_path(value):
    path=Path(value); return path if path.is_absolute() else Path(CFG["ROOT"])/path
def run_identity():
    keys=("MEMBER_ID","MODEL_KEY","STORE","PROTOCOL","RUN_TAG","SEED","SEARCH_PLAN","SEARCH_SPACE","CV_TREES","FINAL_TREES","CODE_SHA256")
    return hashlib.sha256(json.dumps({k:CFG[k] for k in keys},sort_keys=True).encode()).hexdigest()[:20]

def initialize():
    root=Path(CFG["ROOT"]); base=root/"results/evaluation"/CFG["WORKFLOW"]
    ready_path=base/"classical_features_universal"/CFG["STORE"]/CFG["PROTOCOL"]/"CLASSICAL_FEATURES_READY.json"
    protocol_path=base/"cv_protocol"/CFG["PROTOCOL"]/"CV_PROTOCOL_READY.json"
    require(ready_path.is_file() and protocol_path.is_file(),"Missing readiness marker")
    ready,protocol=read_json(ready_path),read_json(protocol_path)
    require(ready.get("status")=="READY" and protocol.get("status")=="READY" and protocol.get("selection_approved") is True,"Upstream workflow is not READY")
    require(ready.get("test_images_decoded") is False and protocol.get("official_test_images_accessed") is False,"Test lock failed")
    require(ready.get("store_id")==CFG["STORE"] and ready.get("protocol_id")==CFG["PROTOCOL"],"Artifact identity mismatch")
    require([ready.get("training_originals"),ready.get("validation_originals"),ready.get("classes")]==[CFG["N_TRAIN"],CFG["N_VAL"],CFG["N_CLASSES"]],"Population changed")
    require(sha256(protocol_path)==ready["protocol_marker_sha256"],"Protocol marker digest mismatch")
    report_path,index_path,manifest_path=map(root_path,(ready["report"],ready["feature_index"],ready["protocol_manifest"]))
    require(sha256(report_path)==ready["report_sha256"] and sha256(index_path)==ready["feature_index_sha256"] and sha256(manifest_path)==ready["protocol_manifest_sha256"],"Upstream artifact digest mismatch")
    index=pd.read_parquet(index_path); manifest=pd.read_parquet(manifest_path); report=read_json(report_path)
    cols={"row_id","image_relative_path","encoded_label","class_name","group_id","final_split","shard","offset"}
    require(not(cols-set(index.columns)) and len(index)==CFG["N_TRAIN"]+CFG["N_VAL"] and index.row_id.is_unique and index.image_relative_path.is_unique,"Feature index mismatch")
    require(not index.final_split.eq("Test").any(),"Test rows found in feature store")
    mcols=["group_id","encoded_label","class_name","cv_fold_id"]
    require(not(set(mcols)-set(manifest.columns)) and manifest.group_id.is_unique,"CV manifest mismatch")
    train=index[index.final_split.eq("Training")].merge(manifest[mcols],on="group_id",how="left",validate="many_to_one",suffixes=("","_protocol"))
    val=index[index.final_split.eq("Validation")].copy()
    require(len(train)==CFG["N_TRAIN"] and len(val)==CFG["N_VAL"] and not train.cv_fold_id.isna().any(),"Split population mismatch")
    require(train.encoded_label.eq(train.encoded_label_protocol).all() and train.class_name.eq(train.class_name_protocol).all(),"Manifest join mismatch")
    train["cv_fold_id"]=train.cv_fold_id.astype(np.int8); train=train.sort_values("row_id").reset_index(drop=True); val=val.sort_values("row_id").reset_index(drop=True)
    require(train.cv_fold_id.value_counts().sort_index().tolist()==CFG["FOLD_COUNTS"],"Fold populations changed")
    require(train.groupby("group_id").cv_fold_id.nunique().max()==1 and set(train.group_id).isdisjoint(val.group_id),"Group overlap")
    labels=np.arange(CFG["N_CLASSES"]); require(np.array_equal(np.sort(train.encoded_label.unique()),labels) and np.array_equal(np.sort(val.encoded_label.unique()),labels),"Label encoding changed")
    run_id=f"{CFG['RUN_TAG']}__build-{run_identity()[:12]}"; run=base/f"{CFG['MEMBER_ID']}_{CFG['MODEL_KEY']}"/CFG["STORE"]/CFG["PROTOCOL"]/run_id
    if (run/"RANDOM_FOREST_READY.json").exists(): raise RuntimeError(f"Completed run is immutable: {run}")
    run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/"run_config.json",{"schema_version":2,"run_id":run_id,"created_at_utc":utc_now(),"workflow_id":CFG["WORKFLOW"],"member_id":CFG["MEMBER_ID"],"model_key":CFG["MODEL_KEY"],"store_id":CFG["STORE"],"protocol_id":CFG["PROTOCOL"],"code_sha256":CFG["CODE_SHA256"],"feature_marker_sha256":sha256(ready_path),"protocol_marker_sha256":sha256(protocol_path),"search_method":"RandomizedSearchCV","search_plan":CFG["SEARCH_PLAN"],"search_space":CFG["SEARCH_SPACE"],"cv_trees":CFG["CV_TREES"],"final_trees":CFG["FINAL_TREES"],"test_accessed":False,"environment":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__}})
    return {"run":run,"run_id":run_id,"feature_dir":root_path(ready["feature_directory"]),"report":report,"train":train,"validation":val}

def verify_shards(context):
    records=context["report"]["shards"]; require(len(records)==68,"Expected 68 feature shards")
    for r in records:
        path=context["feature_dir"]/r["shard"]; require(path.is_file() and path.stat().st_size==r["bytes"] and sha256(path)==r["sha256"],f"Invalid shard: {path}")
    require(sum(int(r["rows"]) for r in records)==CFG["N_TRAIN"]+CFG["N_VAL"],"Incomplete shard catalog")

def materialize(frame,feature_dir,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.npy")
    matrix=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float32,shape=(len(frame),CFG["HOG"]+CFG["HSV"]))
    try:
        for name,block in frame.groupby("shard",sort=True):
            block=block.sort_values("offset"); offsets=block.offset.to_numpy(np.int64)
            with np.load(feature_dir/str(name),allow_pickle=False) as shard:
                require(np.array_equal(shard["row_id"][offsets].astype(str),block.row_id.astype(str).to_numpy()),f"Row mismatch: {name}")
                hog,hsv=shard["hog"][offsets],shard["hsv"][offsets]; require(hog.shape==(len(block),CFG["HOG"]) and hsv.shape==(len(block),CFG["HSV"]) and np.isfinite(hog).all() and np.isfinite(hsv).all(),f"Invalid features: {name}")
                rows=block.index.to_numpy(np.int64); matrix[rows,:CFG["HOG"]]=hog; matrix[rows,CFG["HOG"]:]=hsv
        matrix.flush()
    finally: del matrix
    os.replace(tmp,path); return np.load(path,mmap_mode="r",allow_pickle=False)

def load_training(context):
    scratch=Path("/content")/"producevision360_rf"/context["run_id"] if Path("/content").exists() else Path(CFG["ROOT"])/".scratch"/context["run_id"]
    scratch.mkdir(parents=True,exist_ok=True); require(shutil.disk_usage(scratch).free>=CFG["N_TRAIN"]*(CFG["HOG"]+CFG["HSV"])*4+2**30,"Insufficient local disk")
    X=materialize(context["train"],context["feature_dir"],scratch/"training_float32.npy"); context["scratch"]=scratch; return X,context["train"].encoded_label.to_numpy(np.int32)

class FeatureSlice(BaseEstimator,TransformerMixin):
    def __init__(self,modality="combined",hog_dimensions=4356,hsv_dimensions=512): self.modality,self.hog_dimensions,self.hsv_dimensions=modality,hog_dimensions,hsv_dimensions
    def fit(self,X,y=None):
        if X.ndim!=2 or X.shape[1]!=self.hog_dimensions+self.hsv_dimensions: raise ValueError(f"Unexpected shape: {X.shape}")
        if self.modality not in {"hog","hsv","combined"}: raise ValueError(self.modality)
        return self
    def transform(self,X):
        return np.asarray(X[:,:self.hog_dimensions] if self.modality=="hog" else X[:,self.hog_dimensions:] if self.modality=="hsv" else X)

def build_pipeline(modality,parameters,trees):
    forest=RandomForestClassifier(n_estimators=int(trees),bootstrap=True,oob_score=False,n_jobs=int(CFG["CPU_THREADS"]),random_state=int(CFG["SEED"]),**parameters)
    return Pipeline([("select",FeatureSlice(modality,CFG["HOG"],CFG["HSV"])),("classifier",forest)])

def scores(y,pred,prob,groups):
    groups=pd.Series(np.asarray(groups).astype(str)); weights=1/groups.map(groups.value_counts()).to_numpy(); labels=np.arange(CFG["N_CLASSES"])
    return {"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),"weighted_f1":float(f1_score(y,pred,average="weighted",zero_division=0)),"group_weighted_macro_f1":float(f1_score(y,pred,average="macro",sample_weight=weights,zero_division=0)),"log_loss":float(log_loss(y,prob,labels=labels)),"top3_accuracy":float(top_k_accuracy_score(y,prob,k=3,labels=labels)),"top5_accuracy":float(top_k_accuracy_score(y,prob,k=5,labels=labels))}

def run_dummy(context,y):
    rows=[]; fold_ids=context["train"].cv_fold_id.to_numpy()
    for fold,(fit,held) in enumerate(PredefinedSplit(fold_ids).split()):
        model=DummyClassifier(strategy="prior").fit(np.zeros((len(fit),1)),y[fit]); prob=model.predict_proba(np.zeros((len(held),1))); pred=model.predict(np.zeros((len(held),1)))
        rows.append({"candidate":"dummy_prior","fold":fold,**scores(y[held],pred,prob,context["train"].iloc[held].group_id)})
    result=pd.DataFrame(rows); atomic_table(result,context["run"]/"dummy_cv.csv"); return result

def _candidate(modality,params):
    clean={k.removeprefix("classifier__"):(v.item() if isinstance(v,np.generic) else v) for k,v in params.items()}; payload={"modality":modality,**clean}; token=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:10]
    return {"id":f"rf_{modality}_{token}",**payload}

def _run_batch(context,X,y,modality,trials,fold_ids):
    directory=context["run"]/"randomized_search"/modality; marker=directory/"BATCH_COMPLETE.json"; folds_path=directory/"fold_metrics.csv"; candidates_path=directory/"sampled_candidates.json"
    if marker.is_file():
        mark=read_json(marker); require(sha256(folds_path)==mark["folds_sha256"] and sha256(candidates_path)==mark["candidates_sha256"],"Checkpoint digest mismatch"); return pd.read_csv(folds_path),read_json(candidates_path)
    scoring={"macro_f1":make_scorer(f1_score,average="macro",zero_division=0),"accuracy":"accuracy","weighted_f1":make_scorer(f1_score,average="weighted",zero_division=0),"neg_log_loss":"neg_log_loss"}
    space={f"classifier__{k}":list(v) for k,v in CFG["SEARCH_SPACE"].items()}; offsets={"hsv":101,"hog":211,"combined":307}
    search=RandomizedSearchCV(build_pipeline(modality,{},CFG["CV_TREES"]),space,n_iter=int(trials),scoring=scoring,refit=False,cv=PredefinedSplit(fold_ids),random_state=CFG["SEED"]+offsets[modality],n_jobs=CFG["SEARCH_N_JOBS"],return_train_score=False,error_score="raise",verbose=2).fit(X,y)
    candidates=[]; rows=[]
    for i,params in enumerate(search.cv_results_["params"]):
        spec=_candidate(modality,params); candidates.append(spec)
        for fold in range(5): rows.append({"candidate":spec["id"],"modality":modality,"fold":fold,"macro_f1":float(search.cv_results_[f"split{fold}_test_macro_f1"][i]),"accuracy":float(search.cv_results_[f"split{fold}_test_accuracy"][i]),"weighted_f1":float(search.cv_results_[f"split{fold}_test_weighted_f1"][i]),"log_loss":-float(search.cv_results_[f"split{fold}_test_neg_log_loss"][i]),"mean_fit_seconds":float(search.cv_results_["mean_fit_time"][i]),"cv_trees":CFG["CV_TREES"]})
    folds=pd.DataFrame(rows).sort_values(["candidate","fold"]); directory.mkdir(parents=True,exist_ok=True); atomic_table(folds,folds_path); atomic_json(candidates_path,candidates); atomic_json(marker,{"folds_sha256":sha256(folds_path),"candidates_sha256":sha256(candidates_path),"completed_at_utc":utc_now()}); return folds,candidates

def run_search(context,X,y):
    fold_ids=context["train"].cv_fold_id.to_numpy(); parts=[]; registry=[]
    for modality in ("hsv","hog","combined"):
        folds,candidates=_run_batch(context,X,y,modality,CFG["SEARCH_PLAN"][modality],fold_ids); parts.append(folds); registry+=candidates
    require(len({x["id"] for x in registry})==len(registry),"Candidate id collision"); result=pd.concat(parts,ignore_index=True).sort_values(["candidate","fold"]); atomic_table(result,context["run"]/"cv_fold_metrics.csv"); atomic_json(context["run"]/"sampled_candidates.json",registry); return result

def select_candidate(context,X,y,result):
    summary=result.groupby(["candidate","modality"],as_index=False).agg(folds=("fold","count"),mean_macro_f1=("macro_f1","mean"),std_macro_f1=("macro_f1",lambda x:x.std(ddof=0)),mean_accuracy=("accuracy","mean"),mean_weighted_f1=("weighted_f1","mean"),mean_log_loss=("log_loss","mean"),mean_fit_seconds=("mean_fit_seconds","mean"))
    eligible=summary[summary.folds.eq(5)].sort_values(["mean_macro_f1","candidate"],ascending=[False,True],kind="mergesort"); require(not eligible.empty,"No complete candidate"); winner=str(eligible.iloc[0].candidate)
    registry={x["id"]:x for x in read_json(context["run"]/"sampled_candidates.json")}; spec=registry[winner]; params={k:v for k,v in spec.items() if k not in {"id","modality"}}
    started=time.perf_counter(); prob=cross_val_predict(build_pipeline(spec["modality"],params,CFG["CV_TREES"]),X,y,cv=PredefinedSplit(context["train"].cv_fold_id.to_numpy()),method="predict_proba",n_jobs=CFG["SEARCH_N_JOBS"],verbose=2).astype(np.float32); seconds=time.perf_counter()-started
    require(prob.shape==(CFG["N_TRAIN"],CFG["N_CLASSES"]),"Incomplete OOF probabilities"); pred=prob.argmax(1).astype(np.int32); selected={**spec,"cv_trees":CFG["CV_TREES"],"final_trees":CFG["FINAL_TREES"]}
    selection={"selected":selected,"selection_rule":"highest mean five-fold macro F1; candidate id tie-break","search_method":"RandomizedSearchCV","mean_fold_macro_f1":float(eligible.iloc[0].mean_macro_f1),"std_fold_macro_f1":float(eligible.iloc[0].std_macro_f1),"selected_oof_metrics":scores(y,pred,prob,context["train"].group_id),"selected_oof_seconds":seconds,"validation_used_for_selection":False,"selected_at_utc":utc_now()}
    atomic_table(eligible,context["run"]/"candidate_summary.csv"); tmp=context["run"]/".oof_predictions.tmp.npz"; np.savez_compressed(tmp,row_id=context["train"].row_id.astype(str),y_true=y,y_pred=pred,probability=prob); os.replace(tmp,context["run"]/"oof_predictions.npz"); atomic_json(context["run"]/"selection.json",selection); return selection

def fit_final(context,X,y,selection):
    path=context["run"]/"model.joblib"; marker=context["run"]/"FINAL_FIT.json"
    if marker.is_file(): require(sha256(path)==read_json(marker)["model_sha256"],"Final model digest mismatch"); return joblib.load(path)
    spec=selection["selected"]; params={k:v for k,v in spec.items() if k not in {"id","modality","cv_trees","final_trees"}}; model=clone(build_pipeline(spec["modality"],params,CFG["FINAL_TREES"])); started=time.perf_counter(); model.fit(X,y); elapsed=time.perf_counter()-started
    require(np.array_equal(model.named_steps["classifier"].classes_,np.arange(CFG["N_CLASSES"])),"Class ordering changed"); joblib.dump(model,path,compress=3); atomic_json(marker,{"model_sha256":sha256(path),"fit_rows":CFG["N_TRAIN"],"fit_seconds":elapsed,"trees":CFG["FINAL_TREES"],"modality":spec["modality"]}); return model

def evaluate_validation(context,model,selection):
    X=materialize(context["validation"],context["feature_dir"],context["scratch"]/"validation_float32.npy"); y=context["validation"].encoded_label.to_numpy(np.int32); started=time.perf_counter(); prob=model.predict_proba(X).astype(np.float32); seconds=time.perf_counter()-started; pred=model.named_steps["classifier"].classes_[prob.argmax(1)]
    metrics={"rows":len(y),"groups":int(context["validation"].group_id.nunique()),**scores(y,pred,prob,context["validation"].group_id),"prediction_seconds":seconds,"probabilities_are_calibrated":False}; precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=np.arange(CFG["N_CLASSES"]),zero_division=0); names=context["validation"][["encoded_label","class_name"]].drop_duplicates().set_index("encoded_label").class_name.reindex(range(CFG["N_CLASSES"]))
    atomic_table(pd.DataFrame({"encoded_label":np.arange(CFG["N_CLASSES"]),"class_name":names.to_numpy(),"precision":precision,"recall":recall,"f1":f1,"images":support}),context["run"]/"validation_per_class.csv"); tmp=context["run"]/".validation_predictions.tmp.npz"; np.savez_compressed(tmp,row_id=context["validation"].row_id.astype(str),y_true=y,y_pred=pred,probability=prob); os.replace(tmp,context["run"]/"validation_predictions.npz"); atomic_json(context["run"]/"validation_metrics.json",metrics); return metrics

def _save_plot(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=180,bbox_inches="tight",facecolor="white"); plt.close(fig)

def _create_summary_plots(context,selection,metrics):
    sns.set_theme(style="whitegrid",context="notebook",palette="colorblind"); plots=context["run"]/"plots"; plots.mkdir(exist_ok=True)
    candidates=pd.read_csv(context["run"]/"candidate_summary.csv").sort_values("mean_macro_f1")
    fig,ax=plt.subplots(figsize=(10,5)); ax.errorbar(candidates.mean_macro_f1,candidates.candidate,xerr=candidates.std_macro_f1,fmt="o",capsize=4); ax.set(xlabel="Five-fold macro F1 (mean ± population std)",ylabel="Sampled candidate",title="Random Forest RandomizedSearchCV results"); _save_plot(fig,plots/"01_search_results.png")
    common=["accuracy","macro_f1","weighted_f1","group_weighted_macro_f1","top3_accuracy","top5_accuracy"]
    perf=pd.DataFrame([{"population":p,"metric":m,"value":v[m]} for p,v in (("Selected OOF",selection["selected_oof_metrics"]),("Grouped Validation",metrics)) for m in common]); atomic_table(perf,context["run"]/"performance_summary.csv")
    fig,ax=plt.subplots(figsize=(10,6)); sns.barplot(data=perf,y="metric",x="value",hue="population",ax=ax); ax.set(xlim=(0,1),title="Selected Random Forest: OOF and Validation metrics"); _save_plot(fig,plots/"02_performance_summary.png")
    weakest=pd.read_csv(context["run"]/"validation_per_class.csv").nsmallest(15,"f1"); fig,ax=plt.subplots(figsize=(10,7)); sns.barplot(data=weakest,y="class_name",x="f1",color="steelblue",ax=ax); ax.set(xlim=(0,1),title="15 weakest grouped Validation classes"); _save_plot(fig,plots/"03_weakest_validation_classes.png")
    with np.load(context["run"]/"validation_predictions.npz",allow_pickle=False) as data: true,pred=data["y_true"],data["y_pred"]
    names=context["validation"][["encoded_label","class_name"]].drop_duplicates().set_index("encoded_label").class_name.to_dict(); pairs=pd.DataFrame({"y_true":true,"y_pred":pred}); pairs=pairs[pairs.y_true!=pairs.y_pred].groupby(["y_true","y_pred"]).size().rename("count").reset_index().sort_values("count",ascending=False).head(15); pairs["actual_class"]=pairs.y_true.map(names); pairs["predicted_class"]=pairs.y_pred.map(names); pairs["pair"]=pairs.actual_class.astype(str)+" → "+pairs.predicted_class.astype(str); atomic_table(pairs,context["run"]/"validation_confusion_pairs.csv")
    fig,ax=plt.subplots(figsize=(11,7)); sns.barplot(data=pairs,y="pair",x="count",color="steelblue",ax=ax) if len(pairs) else ax.text(.5,.5,"No Validation misclassifications",ha="center",transform=ax.transAxes); ax.set_title("Most frequent grouped Validation confusion pairs"); _save_plot(fig,plots/"04_validation_confusion_pairs.png")

def finalize(context,selection,metrics):
    model=context["run"]/"model.joblib"
    summary={"status":"READY","workflow_id":CFG["WORKFLOW"],"member_id":CFG["MEMBER_ID"],"model_key":CFG["MODEL_KEY"],"run_id":context["run_id"],"store_id":CFG["STORE"],"protocol_id":CFG["PROTOCOL"],"selected":selection["selected"],"search_method":"RandomizedSearchCV","cv_mean_macro_f1":selection["mean_fold_macro_f1"],"cv_std_macro_f1":selection["std_fold_macro_f1"],"selected_oof_metrics":selection["selected_oof_metrics"],"validation":metrics,"training_originals":CFG["N_TRAIN"],"validation_originals":CFG["N_VAL"],"model_bytes":model.stat().st_size,"model_sha256":sha256(model),"test_images_accessed":False,"validation_used_for_selection":False,"physical_specimen_independence_certified":False,"limitations":["Proxy groups do not certify physical specimen identity.","Grouped Validation has historical evaluation exposure.","Random-forest vote fractions are not calibrated probabilities."],"completed_at_utc":utc_now()}
    atomic_json(context["run"]/"executive_summary.json",summary)
    model_summary={"schema_version":1,"model":{"key":CFG["MODEL_KEY"],"display_name":"Random Forest","family":"classical_ensemble","member_id":CFG["MEMBER_ID"],"input_features":"HOG and HSV engineered image features"},"dataset":{"training_originals":CFG["N_TRAIN"],"validation_originals":CFG["N_VAL"],"classes":CFG["N_CLASSES"],"grouped_protocol":CFG["PROTOCOL"]},"search":{"method":"RandomizedSearchCV","primary_metric":"five-fold macro F1","configurations":sum(CFG["SEARCH_PLAN"].values()),"folds":5,"total_cv_fits":sum(CFG["SEARCH_PLAN"].values())*5,"trial_allocation":CFG["SEARCH_PLAN"],"selection_rule":selection["selection_rule"]},"selected_hyperparameters":selection["selected"],"cv_metrics":{"macro_f1_mean":selection["mean_fold_macro_f1"],"macro_f1_std":selection["std_fold_macro_f1"],**selection["selected_oof_metrics"]},"validation_metrics":{key:metrics[key] for key in ("accuracy","macro_f1","weighted_f1","group_weighted_macro_f1","top3_accuracy","top5_accuracy","log_loss")},"runtime":{"selected_oof_seconds":selection["selected_oof_seconds"],"final_fit":read_json(context["run"]/"FINAL_FIT.json"),"validation_prediction_seconds":metrics["prediction_seconds"]},"artifact":{"model_path":str(model.relative_to(CFG["ROOT"])),"results_path":str(context["run"].relative_to(CFG["ROOT"])),"model_bytes":model.stat().st_size},"safety":{"validation_used_for_selection":False,"test_images_accessed":False,"physical_specimen_independence_certified":False,"probability_note":"Tree-vote fractions; calibration was not separately fitted"},"limitations":summary["limitations"]}
    atomic_json(context["run"]/"model_summary.json",model_summary)
    atomic_json(context["run"]/"verification_report.json",{"schema_version":1,"status":"VERIFIED","run_id":context["run_id"],"verified_at_utc":utc_now(),"checks":{"upstream_readiness_markers":True,"feature_shard_hashes":True,"approved_predefined_folds":True,"training_validation_row_disjoint":True,"training_validation_group_disjoint":True,"validation_excluded_from_selection":True,"official_test_locked":True,"final_model_checksum_verified":True,"oof_population_complete":True,"validation_population_complete":True},"evidence":{"executive_summary":"executive_summary.json","model_summary":"model_summary.json","selection":"selection.json","validation_metrics":"validation_metrics.json","candidate_summary":"candidate_summary.csv"},"important_qualification":"Proxy groups do not certify physical specimen identity."})
    _create_summary_plots(context,selection,metrics)
    artifacts={str(p.relative_to(context["run"])):sha256(p) for p in sorted(context["run"].rglob("*")) if p.is_file() and p.name!="RANDOM_FOREST_READY.json"}; atomic_json(context["run"]/"RANDOM_FOREST_READY.json",{"schema_version":2,"status":"READY","run_id":context["run_id"],"selected_candidate":selection["selected"]["id"],"artifacts_sha256":artifacts,"test_images_accessed":False,"generated_at_utc":utc_now()}); return summary

def human_summary_tables(context):
    s=read_json(context["run"]/"model_summary.json"); overview=pd.DataFrame([("Model",s["model"]["display_name"]),("Model family",s["model"]["family"]),("Input features",s["model"]["input_features"]),("Search method",s["search"]["method"]),("Search configurations",s["search"]["configurations"]),("Total CV fits",s["search"]["total_cv_fits"]),("Training originals",s["dataset"]["training_originals"]),("Validation originals",s["dataset"]["validation_originals"]),("Classes",s["dataset"]["classes"])],columns=["Item","Value"]); parameters=pd.DataFrame(list(s["selected_hyperparameters"].items()),columns=["Hyperparameter","Selected value"]); cv,val=s["cv_metrics"],s["validation_metrics"]; metrics=pd.DataFrame([("CV macro F1 mean",cv["macro_f1_mean"]),("CV macro F1 std",cv["macro_f1_std"]),("OOF macro F1",cv["macro_f1"]),("Validation accuracy",val["accuracy"]),("Validation macro F1",val["macro_f1"]),("Validation weighted F1",val["weighted_f1"]),("Validation group-weighted macro F1",val["group_weighted_macro_f1"]),("Validation top-3 accuracy",val["top3_accuracy"]),("Validation top-5 accuracy",val["top5_accuracy"]),("Validation log loss",val["log_loss"])],columns=["Metric","Value"]); metrics["Value"]=metrics.Value.astype(float).round(6); safety=pd.DataFrame([("Validation used for selection",s["safety"]["validation_used_for_selection"]),("Official Test accessed",s["safety"]["test_images_accessed"]),("Physical specimen independence certified",s["safety"]["physical_specimen_independence_certified"]),("Probability interpretation",s["safety"]["probability_note"])],columns=["Safety check","Status"]); return {"overview":overview,"hyperparameters":parameters,"metrics":metrics,"safety":safety}

def key_plot_paths(context): return sorted((context["run"]/"plots").glob("*.png"))
