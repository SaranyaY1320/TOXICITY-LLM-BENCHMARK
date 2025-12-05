# src/features_aac.py
import numpy as np, pandas as pd
AA = "ACDEFGHIKLMNPQRSTVWY"
def aac_vector(seq):
    v = np.zeros(len(AA), dtype=np.float32)
    for ch in seq:
        i = AA.find(ch)
        if i!=-1: v[i]+=1.0
    n = len(seq); 
    return v/n if n>0 else v

def build_aac(in_csv, out_parquet):
    df = pd.read_csv(in_csv)
    X = np.vstack([aac_vector(s) for s in df['seq']])
    Xdf = pd.DataFrame(X, columns=[f"aac_{a}" for a in AA])
    Xdf["label"]=df["label"].values; Xdf["id"]=df["id"].values
    Xdf.to_parquet(out_parquet, index=False)
