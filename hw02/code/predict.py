"""Generate submission in exactly the provided template order and schema."""
import json
import numpy as np
import pandas as pd
import joblib
from data import DATA,ROOT,RES,CKPT,LABELS,read_unlabeled,transform
from models import timed_predict

def main():
    lock=json.loads((RES/"selection.json").read_text())
    chosen=lock["kaggle_model"]
    model=joblib.load(CKPT/(f"mlp_{lock['mlp_seed']}.joblib" if chosen=="mlp" else f"svm_{chosen}.joblib"))
    pca=joblib.load(CKPT/"pca.joblib")
    test=read_unlabeled()
    template=pd.read_csv(DATA/"SampleSubmission.csv")
    assert len(template)==len(test) and list(template.columns)==["samp_id","label"]
    assert template.samp_id.is_unique
    pred,dt=timed_predict(model,transform(pca,test))
    template["label"]=LABELS[pred.astype(int)]
    assert set(template.label).issubset(set(LABELS)) and 9 not in template.label.values
    template.to_csv(ROOT/"submission.csv",index=False)
    print(f"Model={chosen}; {len(template)} rows; prediction {dt:.4f}s; submission.csv")
if __name__=="__main__":main()
