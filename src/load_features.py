from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def load_features():
    X_tab = pd.read_parquet(
        PROCESSED / "features_tabular.parquet"
    )

    X_tfidf = load_npz(
        PROCESSED / "features_tfidf.npz"
    )

    X_emb = np.load(
        PROCESSED / "features_embeddings.npy",
        mmap_mode="r"
    )

    emb_found = np.load(
        PROCESSED / "features_embeddings_mask.npy"
    )

    appids = np.load(
        PROCESSED / "features_appids.npy"
    )

    return X_tab, X_tfidf, X_emb, emb_found, appids
