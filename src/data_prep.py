import pandas as pd, re, pathlib as P
from Bio import SeqIO  # pip install biopython

RAW = P.Path("data/raw"); INT = P.Path("data/interim"); INT.mkdir(parents=True, exist_ok=True)

def fasta_to_df(path, label, source):
    rows=[]
    for rec in SeqIO.parse(str(path), "fasta"):
        seq = re.sub(r'[^ACDEFGHIKLMNPQRSTVWY]', '', str(rec.seq).upper())
        if 5 <= len(seq) <= 50:
            rows.append({"id": rec.id, "seq": seq, "label": label, "source": source})
    return pd.DataFrame(rows)

main1_pos = fasta_to_df(RAW/"main1_pos.fasta.txt", 1, "TP_main1_pos")
main1_neg = fasta_to_df(RAW/"main1_neg.fasta.txt", 0, "TP_main1_neg")
ind1_pos  = fasta_to_df(RAW/"ind1_pos.fasta.txt", 1, "TP_ind1_pos")
ind1_neg  = fasta_to_df(RAW/"ind1_neg.fasta.txt", 0, "TP_ind1_neg")

main1 = pd.concat([main1_pos, main1_neg], ignore_index=True).drop_duplicates(subset=["seq"])
ind1  = pd.concat([ind1_pos, ind1_neg], ignore_index=True).drop_duplicates(subset=["seq"])

main1.to_csv(INT/"main1_labeled.csv", index=False)
ind1.to_csv(INT/"ind1_labeled.csv", index=False)
print(main1['label'].value_counts(), ind1['label'].value_counts())



from sklearn.model_selection import StratifiedKFold
df = pd.read_csv(INT/"main1_labeled.csv")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds=[]
for k,(tr,va) in enumerate(skf.split(df['seq'], df['label'])):
    folds.append(pd.DataFrame({"idx":va, "fold":k}))
pd.concat(folds).to_csv(INT/"main1_valfolds.csv", index=False)
pd.read_csv(INT/"ind1_labeled.csv").to_csv(INT/"ind1_test.csv", index=False)