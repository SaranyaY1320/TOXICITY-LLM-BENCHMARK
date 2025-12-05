# src/features_esm2.py
import torch, pandas as pd, numpy as np
import esm
from tqdm import tqdm

def build_esm2(in_csv, out_parquet, batch_size=64, device="cpu"):
    df = pd.read_csv(in_csv)
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()
    embs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(df), batch_size)):
            batch = df.iloc[i:i+batch_size]
            labels = list(batch['id'])
            seqs   = list(batch['seq'])
            data = list(zip(labels, seqs))
            _, _, toks = batch_converter(data)
            toks = toks.to(device)
            out = model(toks, repr_layers=[6])["representations"][6]  # last layer
            # mean-pool over tokens excluding BOS/EOS (mask by alphabet.padding_idx etc. if needed)
            mask = (toks!=alphabet.padding_idx) & (toks!=alphabet.cls_idx) & (toks!=alphabet.eos_idx)
            pooled = (out*mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            embs.append(pooled.cpu().numpy())
    X = np.vstack(embs)
    Xdf = pd.DataFrame(X); Xdf["label"]=df["label"].values; Xdf["id"]=df["id"].values
    Xdf.to_parquet(out_parquet, index=False)
