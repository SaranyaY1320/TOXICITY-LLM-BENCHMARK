# src/features_kmer.py
import itertools, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
AA = "ACDEFGHIKLMNPQRSTVWY"
def kmers(seq,k=3): return " ".join([seq[i:i+k] for i in range(len(seq)-k+1)])

def build_kmer_tfidf(in_csv, out_feats, out_vectorizer):
    df = pd.read_csv(in_csv)
    corpus = [kmers(s,3) for s in df['seq']]
    tfidf = TfidfVectorizer(analyzer='word', token_pattern=r"[ACDEFGHIKLMNPQRSTVWY]{3}",
                            ngram_range=(1,1), min_df=2)
    X = tfidf.fit_transform(corpus)
    import joblib, scipy.sparse as sp
    joblib.dump(tfidf, out_vectorizer)
    joblib.dump({"X":X, "y":df['label'].values, "id":df['id'].values}, out_feats)
