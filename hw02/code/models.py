"""Models and fixed, predeclared tuning settings."""
import copy
import time
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, log_loss
from threadpoolctl import threadpool_limits

SEEDS=(42,43,44)
EPOCHS=50
HIDDEN=(256,128)
C_GRID=(0.1,1.0,10.0,100.0)
GAMMA_GRID=(0.001,0.01,0.05,0.2)
CLASSES=np.arange(24)
THREADS=2

def make_mlp(seed):
    # Multiclass MLPClassifier uses softmax and cross-entropy internally.
    return MLPClassifier(hidden_layer_sizes=HIDDEN,activation="relu",solver="adam",
        alpha=0.0001,batch_size=128,learning_rate_init=0.001,
        max_iter=1,shuffle=True,random_state=np.random.RandomState(seed),
        early_stopping=False)

def parameter_count(model):
    return int(sum(w.size for w in model.coefs_)+sum(b.size for b in model.intercepts_))

def fit_mlp(x,y,xv,yv,seed,epochs=EPOCHS,select=True,verbose=False):
    model=make_mlp(seed); best=None; best_acc=-1.; best_epoch=0; history=[]
    t=time.perf_counter()
    with threadpool_limits(limits=THREADS):
        for epoch in range(1,epochs+1):
            model.partial_fit(x,y,classes=CLASSES)
            vp=model.predict_proba(xv)
            val=accuracy_score(yv,model.classes_[vp.argmax(1)])
            history.append({"epoch":epoch,"train_loss":float(model.loss_),
                "val_loss":float(log_loss(yv,vp,labels=CLASSES)),"val_acc":float(val)})
            if (select and val>best_acc) or (not select and epoch==epochs):
                best=copy.deepcopy(model);best_acc=float(val);best_epoch=epoch
            if verbose and (epoch==1 or epoch%10==0):
                print(f"MLP {seed} epoch {epoch}/{epochs}: val={val:.5f}",flush=True)
    elapsed=time.perf_counter()-t
    return best, {"seed":seed,"epoch":best_epoch,"val_acc":best_acc,"train_sec":elapsed,
        "parameters":parameter_count(best),"history":history}

def make_svm(kernel,C,gamma="scale"):
    return SVC(kernel=kernel,C=C,gamma=gamma,cache_size=1024,decision_function_shape="ovo")

def fit_svm(x,y,kernel,C,gamma="scale"):
    model=make_svm(kernel,C,gamma)
    t=time.perf_counter()
    with threadpool_limits(limits=THREADS):
        model.fit(x,y)
    return model,time.perf_counter()-t

def timed_predict(model,x):
    t=time.perf_counter()
    with threadpool_limits(limits=THREADS):
        pred=model.predict(x)
    return pred,time.perf_counter()-t
