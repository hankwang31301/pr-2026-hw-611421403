"""Tune exclusively with validation, lock selections, then evaluate held-out data."""
import json, platform, os, time, argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import joblib
from data import prepare,fit_pca,transform,FIG,RES,CKPT,PCA_DIM
from models import SEEDS,EPOCHS,C_GRID,GAMMA_GRID,fit_mlp,fit_svm,timed_predict,parameter_count,THREADS

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
def hardware():
    cpu=platform.processor() or platform.machine()
    try:
        cpu=next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
    except (OSError,StopIteration): pass
    return {"cpu":cpu,"logical_cpus":os.cpu_count(),"os":platform.platform(),"python":platform.python_version(),"threads":THREADS,"device":"CPU"}

def learning_plot(records):
    fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    for row in records:
        df=pd.DataFrame(row["history"]); s=row["seed"]
        line,=axs[0].plot(df.epoch,df.train_loss,label=f"Train seed {s}")
        axs[0].plot(df.epoch,df.val_loss,"--",color=line.get_color(),label=f"Val seed {s}")
        line,=axs[1].plot(df.epoch,100*df.val_acc,label=f"Seed {s}")
        axs[1].scatter(row["epoch"],row["val_acc"]*100,color=line.get_color(),marker="*",s=95,zorder=3)
    axs[0].set(xlabel="Epoch",ylabel="Cross-entropy loss",title="Training and validation loss")
    axs[1].set(xlabel="Epoch",ylabel="Validation accuracy (%)",title="Best validation epochs (stars)")
    for ax in axs:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(FIG/"loss_curves.png",dpi=160);plt.close(fig)

def grid_plot(rows,best):
    values=np.array([[next(r["val_acc"] for r in rows if r["C"]==c and r["gamma"]==g) for g in GAMMA_GRID] for c in C_GRID])*100
    fig,ax=plt.subplots(figsize=(7.2,5.4),layout="constrained")
    im=ax.imshow(values,cmap="viridis",aspect="auto")
    for i,c in enumerate(C_GRID):
        for j,g in enumerate(GAMMA_GRID):
            v=values[i,j]
            ax.text(j,i,f"{v:.2f}"+("*" if (c,g)==(best["C"],best["gamma"]) else ""),ha="center",va="center",fontweight="bold" if (c,g)==(best["C"],best["gamma"]) else "normal",color="white" if v<(values.min()+values.max())/2 else "black")
    ax.set(xticks=range(len(GAMMA_GRID)),xticklabels=GAMMA_GRID,yticks=range(len(C_GRID)),yticklabels=C_GRID,xlabel="RBF gamma",ylabel="C",title="Validation accuracy (%) | * best")
    fig.colorbar(im,ax=ax,label="Accuracy (%)")
    fig.savefig(FIG/"svm_grid.png",dpi=160);plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--reproduce",action="store_true",help="Rerun the same predeclared experiment; never retune using held-out results.")
    args=parser.parse_args()
    if (RES/"final_metrics.json").exists() and not args.reproduce:
        raise SystemExit("Final metrics exist. Use --reproduce for a faithful rerun of the fixed settings, not for held-out tuning.")
    x,y,tr,va,te=prepare()
    t=time.perf_counter(); pca=fit_pca(x[tr]); xtr=transform(pca,x[tr]); xv=transform(pca,x[va]); prep=time.perf_counter()-t
    joblib.dump(pca,CKPT/"pca.joblib")
    print(f"PCA {PCA_DIM}, explained variance={pca.explained_variance_ratio_.sum():.4f}, prep={prep:.2f}s",flush=True)
    mlp=[]
    for s in SEEDS:
        model,row=fit_mlp(xtr,y[tr],xv,y[va],s,verbose=True)
        _,row["val_pred_sec"]=timed_predict(model,xv)
        joblib.dump(model,CKPT/f"mlp_{s}.joblib")
        mlp.append(row)
        print(f"MLP {s}: best epoch {row['epoch']}, val {row['val_acc']:.6f}, params {parameter_count(model)}; {row['train_sec']:.2f}s",flush=True)
        dump(RES/"mlp_progress.json",mlp)
    learning_plot(mlp)
    lines=[]; rbfs=[]
    for kernel, configs, rows in [("linear",[(c,"scale") for c in C_GRID],lines),
                                  ("rbf",[(c,g) for c in C_GRID for g in GAMMA_GRID],rbfs)]:
        best=-1
        for c,g in configs:
            model,dt=fit_svm(xtr,y[tr],kernel,c,g)
            p,pt=timed_predict(model,xv)
            row={"kernel":kernel,"C":c,"gamma":g,"val_acc":float(accuracy_score(y[va],p)),
                "train_sec":dt,"val_pred_sec":pt,"n_support":int(model.support_.size)}
            rows.append(row)
            print(f"SVM {kernel} C={c} gamma={g}: val={row['val_acc']:.6f}, train={dt:.2f}s, SV={row['n_support']}",flush=True)
            if row["val_acc"]>best:
                best=row["val_acc"];joblib.dump(model,CKPT/f"svm_{kernel}.joblib")
            pd.DataFrame(lines+rbfs).to_csv(RES/"svm_grid.csv",index=False)
    best_m=max(mlp,key=lambda q:q["val_acc"])
    best_l=max(lines,key=lambda q:q["val_acc"]);best_r=max(rbfs,key=lambda q:q["val_acc"])
    best_s=max([best_l,best_r],key=lambda q:q["val_acc"])
    grid_plot(rbfs,best_r)
    chosen="mlp" if best_m["val_acc"]>=best_s["val_acc"] else best_s["kernel"]
    lock={"mlp_seed":best_m["seed"],"mlp_epoch":best_m["epoch"],"mlp_val":best_m["val_acc"],
        "linear":best_l,"rbf":best_r,"svm_kernel":best_s["kernel"],"kaggle_model":chosen,
        "selection_rule":"Max validation accuracy; first config/epoch on tie; MLP if tied across families."}
    dump(RES/"selection.json",lock)
    print("LOCKED hyperparameters",json.dumps(lock),flush=True)
    # No held-out predictions have been computed before this point.
    t=time.perf_counter(); xt=transform(pca,x[te]); heldout_prep=time.perf_counter()-t
    preds={}; metrics=[]
    for r in mlp:
        model=joblib.load(CKPT/f"mlp_{r['seed']}.joblib")
        p,dt=timed_predict(model,xt); preds[f"mlp_{r['seed']}"]=p
        metrics.append({k:v for k,v in r.items() if k!="history"} | {"model":f"MLP seed {r['seed']}","test_acc":float(accuracy_score(y[te],p)),"test_pred_sec":dt})
    for r in [best_l,best_r]:
        model=joblib.load(CKPT/f"svm_{r['kernel']}.joblib")
        p,dt=timed_predict(model,xt);preds[r["kernel"]]=p
        metrics.append(r | {"model":f"SVM {r['kernel']}","test_acc":float(accuracy_score(y[te],p)),"test_pred_sec":dt})
    np.savez_compressed(RES/"heldout_predictions.npz",indices=te,y=y[te],**preds)
    pd.DataFrame(metrics).to_csv(RES/"accuracy.csv",index=False)
    dump(RES/"final_metrics.json",{"hardware":hardware(),"pca_dim":PCA_DIM,
        "pca_explained_variance":float(pca.explained_variance_ratio_.sum()),
        "shared_prep_train_val_sec":prep,"shared_heldout_prep_sec":heldout_prep,
        "n_train":len(tr),"n_val":len(va),"n_test":len(te),"mlp_epochs":EPOCHS,
        "metrics":metrics,"mlp_history":mlp,"selection":lock,
        "mlp_mean_std":{k:{"mean":float(np.mean([r[k] for r in metrics[:3]])),
            "std":float(np.std([r[k] for r in metrics[:3]],ddof=1))} for k in ("val_acc","test_acc","train_sec","test_pred_sec")}})
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)
if __name__=="__main__":main()
