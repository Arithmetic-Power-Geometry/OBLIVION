"""Optional CPU re-run of small model pilots.
Requires: pip install -r requirements-models.txt
The executed manuscript CSVs are bundled separately because numerical timings can vary by hardware.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", message="enable_nested_tensor is True")
import random, numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

N_GROUPS=4; D=24; H=4; DFF=48; BATCH=128

def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)
def make_syn(n,L=64,relevant=9,seed=0):
    rng=np.random.default_rng(seed); q=rng.integers(0,N_GROUPS,n); groups=np.empty((n,L),np.int64); vals=rng.choice([-1.,1.],(n,L)).astype(np.float32); rel=np.zeros((n,L),np.float32); y=np.empty(n,np.int64)
    for i in range(n):
        idx=rng.choice(L,min(relevant,L),replace=False); other=[g for g in range(N_GROUPS) if g!=q[i]]; groups[i]=rng.choice(other,L); groups[i,idx]=q[i]; rel[i,idx]=1; y[i]=int(vals[i,idx].sum()>0)
    return groups,vals,q.astype(np.int64),y,rel
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.g=nn.Embedding(4,D); self.v=nn.Linear(1,D); self.q=nn.Embedding(4,D); layer=nn.TransformerEncoderLayer(D,H,DFF,dropout=0,batch_first=True,norm_first=True,activation="gelu"); self.e=nn.TransformerEncoder(layer,1); self.h=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2))
    def forward(self,g,v,q):
        x=torch.cat([self.q(q).unsqueeze(1),self.g(g)+self.v(v.unsqueeze(-1))],1); return self.h(self.e(x)[:,0])
class Gate(nn.Module):
    def __init__(self):
        super().__init__(); self.g=nn.Embedding(4,8); self.q=nn.Embedding(4,8); self.n=nn.Sequential(nn.Linear(16,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,g,q): return self.n(torch.cat([self.g(g),self.q(q).unsqueeze(1).expand(-1,g.shape[1],-1)],-1)).squeeze(-1)
def main(seed=17,L=64):
    set_seed(seed); tr=make_syn(4000,L,9,seed); te=make_syn(1000,L,9,seed+100)
    m=Model(); opt=torch.optim.AdamW(m.parameters(),lr=2e-3); ds=TensorDataset(*(torch.tensor(x) for x in tr[:4]))
    for _ in range(6):
        for g,v,q,y in DataLoader(ds,BATCH,shuffle=True): opt.zero_grad(); loss=nn.functional.cross_entropy(m(g,v,q),y); loss.backward(); opt.step()
    gate=Gate(); go=torch.optim.AdamW(gate.parameters(),lr=4e-3); gd=TensorDataset(torch.tensor(tr[0]),torch.tensor(tr[2]),torch.tensor(tr[4])); bce=nn.BCEWithLogitsLoss(pos_weight=torch.tensor((L-9)/9))
    for _ in range(4):
        for g,q,r in DataLoader(gd,BATCH,shuffle=True): go.zero_grad(); loss=bce(gate(g,q),r); loss.backward(); go.step()
    m.eval(); gate.eval()
    with torch.no_grad():
        pred=m(torch.tensor(te[0]),torch.tensor(te[1]),torch.tensor(te[2])).argmax(1).numpy(); probs=torch.sigmoid(gate(torch.tensor(te[0]),torch.tensor(te[2]))).numpy()
    df=pd.DataFrame([{"seed":seed,"length":L,"full_accuracy":float((pred==te[3]).mean()),"gate_token_accuracy":float(((probs>=.5)==te[4]).mean()),"mean_active":float((probs>=.5).sum(1).mean())}])
    out=Path(__file__).resolve().parents[1]/"results"/"rerun_small_models.csv"; out.parent.mkdir(exist_ok=True); df.to_csv(out,index=False); print(df.to_string(index=False)); print(out)
if __name__=="__main__": main()
