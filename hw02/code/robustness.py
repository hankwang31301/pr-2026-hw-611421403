"""Preregistered post-selection diagnostics; never retune on the held-out set."""
import json,time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,accuracy_score
from sklearn.model_selection import train_test_split
import joblib
from data import prepare,fit_pca,transform,FIG,RES,CKPT,LABELS,NAMES,SPLIT_SEED
from models import fit_mlp,fit_svm,timed_predict,parameter_count

FRACTIONS=(.10,.25,.50,1.0)
DIRECTIONS={"up":(-1,0),"down":(1,0),"left":(0,-1),"right":(0,1)}

def shift(x,dy,dx):
    """Translate 28x28 frames with zero padding and no wraparound."""
    a=x.reshape(-1,28,28); out=np.zeros_like(a)
    src_y=slice(max(0,-dy),min(28,28-dy))
    dst_y=slice(max(0,dy),min(28,28+dy))
    src_x=slice(max(0,-dx),min(28,28-dx))
    dst_x=slice(max(0,dx),min(28,28+dx))
    out[:,dst_y,dst_x]=a[:,src_y,src_x]
    return out.reshape(-1,784)

def confusion_and_errors(x,y,te,pairs,shift_cases):
    mats=[confusion_matrix(y[te],pred,labels=np.arange(24)) for _,pred in pairs]
    vmax=max(m.max() for m in mats)
    fig,axs=plt.subplots(1,2,figsize=(13,5.8),layout="constrained")
    for ax,(name,_),m in zip(axs,pairs,mats):
        im=ax.imshow(m,cmap="Blues",vmin=0,vmax=vmax)
        ax.set(xticks=range(24),xticklabels=NAMES,yticks=range(24),yticklabels=NAMES,
               xlabel="Predicted gesture",ylabel="True gesture",title=name)
        for i,j in zip(*np.where(m>0)):
            ax.text(j,i,str(m[i,j]),ha="center",va="center",fontsize=5.4,color="white" if m[i,j]>.58*vmax else "black")
    fig.colorbar(im,ax=axs,label="Count (shared scale)",shrink=.83)
    fig.savefig(FIG/"confusion_matrices.png",dpi=200);plt.close(fig)
    def rank_pairs(m):
        rank=sorted(((int(m[i,j]+m[j,i]),i,j) for i in range(24) for j in range(i+1,24)),key=lambda v:(-v[0],v[1],v[2]))
        return [q for q in rank if q[0]>0][:2]
    errors=[]; example_records=[]
    fig,axs=plt.subplots(2,8,figsize=(15,5),layout="constrained")
    for row,((name,pred),m) in enumerate(zip(pairs,mats)):
        ranked=rank_pairs(m)
        # Supplement only when clean mistakes are insufficient: real shifted
        # held-out mistakes, explicitly identified, never misrepresented as clean.
        shifted=[c for c in shift_cases if c["model"]==name and c["pixels"]==3]
        total_shift=sum((confusion_matrix(y[te],c["pred"],labels=np.arange(24)) for c in shifted),np.zeros((24,24),int))
        ranked_shift=rank_pairs(total_shift)
        for view,mat,ranking in [("clean",m,ranked),("shift3_all_directions",total_shift,ranked_shift)]:
            for rank,(n,a,b) in enumerate(ranking,1):
                errors.append({"model":name,"scope":view,"rank":rank,"class_a":NAMES[a],"class_b":NAMES[b],
                    "a_to_b":int(mat[a,b]),"b_to_a":int(mat[b,a]),"total":n})
        bad=np.flatnonzero(pred!=y[te])
        prioritized=[]
        for _,a,b in ranked:
            candidates=[int(i) for i in bad if {int(y[te][i]),int(pred[i])}=={a,b}]
            prioritized.extend(candidates[:4])
        chosen=list(dict.fromkeys(prioritized+bad.tolist()))[:8]
        examples=[(i,pred[i],x[te[i]],"clean") for i in chosen]
        # Aim for coverage of both ranked pairs and multiple directions.
        for _,a,b in ranked_shift:
            added=0
            for case in shifted:
                if len(examples)>=8 or added>=4:break
                matches=np.flatnonzero((case["pred"]!=y[te]) &
                    (((y[te]==a)&(case["pred"]==b))|((y[te]==b)&(case["pred"]==a))))
                for i in matches:
                    if any(e[0]==i for e in examples):continue
                    examples.append((int(i),case["pred"][i],case["images"][i],f"{case['direction']} 3px"))
                    added+=1
                    break
        for case in shifted:
            if len(examples)>=8:break
            for i in np.flatnonzero(case["pred"]!=y[te]):
                if len(examples)>=8:break
                if any(e[0]==i for e in examples):continue
                examples.append((int(i),case["pred"][i],case["images"][i],f"{case['direction']} 3px"))
        for col,ax in enumerate(axs[row]):
            ax.axis("off")
            if col>=len(examples):continue
            i,p,image,scope=examples[col]
            ax.imshow(image.reshape(28,28),cmap="gray",vmin=0,vmax=255)
            ax.set_title(f"{name} | {scope}\nTrue {NAMES[y[te][i]]} / Pred {NAMES[p]}",fontsize=8)
            example_records.append({"model":name,"scope":scope,"original_row_index":int(te[i]),"true":NAMES[y[te][i]],"pred":NAMES[p]})
    fig.suptitle("Actual held-out errors | Shifted examples explicitly marked if clean errors are insufficient",fontsize=13)
    fig.savefig(FIG/"misclassified.png",dpi=170);plt.close(fig)
    pd.DataFrame(errors,columns=["model","scope","rank","class_a","class_b","a_to_b","b_to_a","total"]).to_csv(RES/"error_pairs.csv",index=False)
    pd.DataFrame(example_records,columns=["model","scope","original_row_index","true","pred"]).to_csv(RES/"error_examples.csv",index=False)

def other_clean_errors(x,y,te,lock):
    """Show actual errors of nonrepresentative, previously evaluated candidates."""
    records=[]; panels=[]
    with np.load(RES/"heldout_predictions.npz") as old:
        for key in ("mlp_42","mlp_43","mlp_44","linear","rbf"):
            if key in (f"mlp_{lock['mlp_seed']}",lock["svm_kernel"]):continue
            pred=old[key]
            for i in np.flatnonzero(pred!=y[te]):
                records.append({"candidate":key,"original_row_index":int(te[i]),"true":NAMES[y[te[i]]],"pred":NAMES[pred[i]]})
                if len(panels)<12:panels.append((key,int(i),int(pred[i])))
    pd.DataFrame(records,columns=["candidate","original_row_index","true","pred"]).to_csv(RES/"other_clean_errors.csv",index=False)
    if not panels:return
    fig,axs=plt.subplots(1,len(panels),figsize=(2.5*len(panels),3),squeeze=False,layout="constrained")
    for ax,(key,i,p) in zip(axs[0],panels):
        ax.imshow(x[te[i]].reshape(28,28),cmap="gray",vmin=0,vmax=255)
        ax.set_title(f"{key} | clean\nTrue {NAMES[y[te[i]]]} / Pred {NAMES[p]}")
        ax.axis("off")
    fig.suptitle("Clean errors in non-selected candidates")
    fig.savefig(FIG/"other_clean_errors.png",dpi=160);plt.close(fig)


def size_experiment(x,y,tr,va,te,lock):
    records=[]
    selected=lock[lock["svm_kernel"]]
    for fraction in FRACTIONS:
        ids=tr if fraction==1 else train_test_split(tr,train_size=fraction,stratify=y[tr],random_state=SPLIT_SEED)[0]
        t=time.perf_counter()
        pca=fit_pca(x[ids]); a=transform(pca,x[ids]); b=transform(pca,x[va]); c=transform(pca,x[te])
        prep=time.perf_counter()-t
        mlp,m=fit_mlp(a,y[ids],b,y[va],lock["mlp_seed"],epochs=lock["mlp_epoch"],select=False)
        svm,st=fit_svm(a,y[ids],selected["kernel"],selected["C"],selected["gamma"])
        for name,model,dt in [("MLP",mlp,m["train_sec"]),("SVM",svm,st)]:
            pred,pt=timed_predict(model,c)
            result={"model":name,"fraction":fraction,"n_train":len(ids),"accuracy":float(accuracy_score(y[te],pred)),
                "train_sec":dt,"predict_sec":pt,"shared_pca_sec":prep,
                "n_support":int(model.support_.size) if name=="SVM" else None}
            records.append(result)
            print(result,flush=True)
        pd.DataFrame(records).to_csv(RES/"data_size.csv",index=False)
    df=pd.DataFrame(records)
    fig,ax=plt.subplots(figsize=(7.4,5),layout="constrained")
    for name,g in df.groupby("model",sort=False):
        ax.plot(g.n_train,100*g.accuracy,"o-",label=name)
        for _,r in g.iterrows():ax.annotate(f"{100*r.accuracy:.1f}",(r.n_train,100*r.accuracy),xytext=(0,6 if name=="SVM" else -11),textcoords="offset points",ha="center",fontsize=8)
    ax.set(xlabel="Training images",ylabel="Held-out accuracy (%)",title="Training-set size sensitivity",xticks=[int(df[df.fraction==f].n_train.iloc[0]) for f in FRACTIONS])
    ax.legend();ax.grid(alpha=.25);fig.savefig(FIG/"data_size_curve.png",dpi=160);plt.close(fig)

def shift_experiment(x,y,te,models,pca,pairs):
    rows=[]; cases=[]
    for name,pr in pairs:
        clean=float(accuracy_score(y[te],pr))
        for d in DIRECTIONS:rows.append({"model":name,"direction":d,"pixels":0,"accuracy":clean})
    for d,(dy,dx) in DIRECTIONS.items():
        for px in (1,2,3):
            images=shift(x[te],dy*px,dx*px)
            v=transform(pca,images)
            for name,model in models:
                p,_=timed_predict(model,v)
                rows.append({"model":name,"direction":d,"pixels":px,"accuracy":float(accuracy_score(y[te],p))})
                if px==3:cases.append({"model":name,"direction":d,"pixels":px,"pred":p,"images":images})
    df=pd.DataFrame(rows);df.to_csv(RES/"shift.csv",index=False)
    fig,axs=plt.subplots(2,2,figsize=(9,7),sharex=True,sharey=True,layout="constrained")
    for ax,d in zip(axs.flat,DIRECTIONS):
        for name,g in df[df.direction==d].groupby("model",sort=False):
            ax.plot(g.pixels,100*g.accuracy,"o-",label=name)
        ax.set(title=d.capitalize(),xticks=range(4),xlabel="Shift (pixels)",ylabel="Accuracy (%)")
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle("Zero-padded translations | No retraining")
    fig.savefig(FIG/"shift_robustness.png",dpi=160);plt.close(fig)
    return cases

def main():
    x,y,tr,va,te=prepare()
    lock=json.loads((RES/"selection.json").read_text())
    pca=joblib.load(CKPT/"pca.joblib")
    mlp=joblib.load(CKPT/f"mlp_{lock['mlp_seed']}.joblib")
    svm=joblib.load(CKPT/f"svm_{lock['svm_kernel']}.joblib")
    with np.load(RES/"heldout_predictions.npz") as old:
        assert np.array_equal(old["indices"],te)
        pairs=[("MLP",old[f"mlp_{lock['mlp_seed']}"].copy()),("SVM",old[lock["svm_kernel"]].copy())]
    info={"mlp_parameters":parameter_count(mlp),"svm_support_vectors":int(svm.support_.size),
        "svm_support_ratio":float(svm.support_.size/len(tr)),"svm_kernel":lock["svm_kernel"]}
    (RES/"model_size.json").write_text(json.dumps(info,indent=2))
    # Identical clean predictions are reused from train.py.
    cases=shift_experiment(x,y,te,[("MLP",mlp),("SVM",svm)],pca,pairs)
    confusion_and_errors(x,y,te,pairs,cases)
    other_clean_errors(x,y,te,lock)
    size_experiment(x,y,tr,va,te,lock)
    print("Robustness completed.",flush=True)
if __name__=="__main__":main()
