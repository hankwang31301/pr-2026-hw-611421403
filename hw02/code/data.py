"""Shared stratified split and preprocessing. Execute from any directory."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA, FIG, RES, CKPT = (ROOT / x for x in ("data", "figures", "results", "checkpoints"))
LABELS = np.array([i for i in range(25) if i != 9], dtype=int)
NAMES = np.array([chr(65+i) for i in LABELS])
SPLIT_SEED, PCA_DIM = 42, 64
for p in (FIG, RES, CKPT):
    p.mkdir(exist_ok=True)

def read_labeled():
    df = pd.read_csv(DATA / "train_data.csv")
    assert df.shape[1] == 785 and df.columns[0] == "label"
    original = df.iloc[:, 0].to_numpy()
    assert np.array_equal(np.unique(original), LABELS)
    pix = df.iloc[:, 1:].to_numpy()
    assert np.all((pix >= 0) & (pix <= 255)) and np.all(pix == pix.astype(np.uint8))
    return np.ascontiguousarray(pix, dtype=np.uint8), np.searchsorted(LABELS, original)

def read_unlabeled():
    df = pd.read_csv(DATA / "test_data.csv")
    assert df.shape[1] == 784
    pix = df.to_numpy()
    assert np.all((pix >= 0) & (pix <= 255)) and np.all(pix == pix.astype(np.uint8))
    return np.ascontiguousarray(pix, dtype=np.uint8)

def split_indices(X, y):
    i = np.arange(len(y))
    tr, remainder = train_test_split(i, test_size=.30, stratify=y, random_state=SPLIT_SEED)
    va, te = train_test_split(remainder, test_size=.50, stratify=y[remainder], random_state=SPLIT_SEED)
    assert len(np.unique(np.concatenate([tr,va,te]))) == len(y)
    # Strict content separation: detect identical images even with different row IDs.
    hashes = np.array([hashlib.sha256(row.tobytes()).hexdigest() for row in X])
    hs = [set(hashes[s]) for s in (tr,va,te)]
    if any(hs[a] & hs[b] for a,b in ((0,1),(0,2),(1,2))):
        raise ValueError("Identical image crosses splits; grouped stratification required.")
    return tr, va, te

def scale(x):
    return x.astype(np.float32) / np.float32(255)

def fit_pca(x):
    with threadpool_limits(limits=2):
        return PCA(n_components=PCA_DIM, svd_solver="randomized", random_state=SPLIT_SEED).fit(scale(x))

def transform(pca, x):
    with threadpool_limits(limits=2):
        return np.ascontiguousarray(pca.transform(scale(x)), dtype=np.float32)

def prepare():
    x,y = read_labeled()
    tr,va,te = split_indices(x,y)
    return x,y,tr,va,te

def main():
    x,y,tr,va,te = prepare()
    counts = pd.DataFrame({"original_label":LABELS,"class":NAMES,
        "train":np.bincount(y[tr],minlength=24),"validation":np.bincount(y[va],minlength=24),
        "heldout_test":np.bincount(y[te],minlength=24)})
    counts.to_csv(RES/"class_counts.csv",index=False)
    np.savez_compressed(RES/"split_indices.npz", train=tr,validation=va,test=te)
    fig,axes=plt.subplots(6,16,figsize=(16,7.6),layout="constrained")
    rng=np.random.default_rng(SPLIT_SEED)
    for c in range(24):
        r, col=divmod(c,4)
        picks=rng.choice(tr[y[tr]==c],4,replace=False)
        for j,i in enumerate(picks):
            ax=axes[r,col*4+j]
            ax.imshow(x[i].reshape(28,28),cmap="gray",vmin=0,vmax=255)
            ax.set_xticks([]);ax.set_yticks([])
            if j==0: ax.set_ylabel(f"{NAMES[c]} ({LABELS[c]})",rotation=0,ha="right",va="center",fontsize=9)
    fig.suptitle("Training samples | Four examples per gesture class",fontsize=15)
    fig.savefig(FIG/"samples.png",dpi=150);plt.close(fig)
    print(counts.to_string(index=False))
    print(f"Split: {len(tr)} / {len(va)} / {len(te)}; no identical images shared.")
if __name__=="__main__":
    main()
