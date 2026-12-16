import sys; sys.path.insert(0,'/home/claude/src')
import core, numpy as np, pandas as pd
from core import *
from sklearn.neural_network import MLPClassifier
pn=pd.read_pickle('/home/claude/work/panel_main.pkl'); y=label(pn)
TEMP=[c for c in pn.columns if '_l' in c and c.split('_l')[-1].isdigit()]
class M2:
    def __init__(self): self.m=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(16,),alpha=1e-1,max_iter=500,early_stopping=True,validation_fraction=0.2,n_iter_no_change=20,random_state=0))
    def fit(self,X,y): self.m.fit(np.asarray(X,float),np.asarray(y).astype(int)); return self
    def predict_proba(self,X): return self.m.predict_proba(np.asarray(X,float))
core.BalancedMLP=lambda seed=0: M2()
R,paired,info=evaluate(pn,y,{},B=300,mlp_sets={'MLP activity':ACT+['L'],'Temporal graph MLP':ACT+['L']+GR+SGC+TEMP})
print(R[['P','R','F1','PRAUC','ROC']].round(3)); print(paired('Temporal graph MLP','MLP activity'))
