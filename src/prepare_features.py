
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import save_npz

from .data import build_dataset, get_raw_dir, make_split
from .embeddings import load_description_embeddings
from .features import (
    _get_train_mask,
    build_tabular_features,
    build_tfidf_features,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def prepare_features(
    max_tfidf_features=10000,
    min_tfidf_df=2,
):
    """
    Полный pipeline генерации признаков.
    """

    raw_dir = get_raw_dir()
    apps, Y, C, log = build_dataset(raw_dir=raw_dir)

    for step, count in log:
        print(f"  {step}: {count}")

    splits = make_split(apps)
    train_mask = _get_train_mask(apps, splits)

    assert len(apps) == len(Y) == len(C) == len(splits)

    X_tab = build_tabular_features(
        apps,
        categories=C,
        train_mask=train_mask,
    )


    X_tfidf, vectorizers = build_tfidf_features(
        apps,
        train_mask=train_mask,
        max_features=max_tfidf_features,
        min_df=min_tfidf_df,
    )

    X_emb, emb_found = load_description_embeddings(
        apps["appid"],
        raw_dir=raw_dir,
    )


    n_rows = len(apps)

    if not (
        len(X_tab) == X_tfidf.shape[0]
        == X_emb.shape[0] == len(emb_found) == n_rows
    ):
        raise ValueError(
            "Количество строк в матрицах признаков не совпадает"
        )


    PROCESSED.mkdir(parents=True, exist_ok=True)

    X_tab.to_parquet(
        PROCESSED / "features_tabular.parquet"
    )

    save_npz(
        PROCESSED / "features_tfidf.npz",
        X_tfidf,
    )

    joblib.dump(
        vectorizers,
        PROCESSED / "tfidf_vectorizers.joblib",
    )

    np.save(
        PROCESSED / "features_embeddings.npy",
        X_emb,
    )

    np.save(
        PROCESSED / "features_embeddings_mask.npy",
        emb_found,
    )

    appids = apps["appid"].to_numpy()

    np.save(
        PROCESSED / "features_appids.npy",
        appids,
    )

    total_features = (
        X_tab.shape[1]
        + X_tfidf.shape[1]
        + X_emb.shape[1]
    )

    print("\nГотово!")
    print("Папка:", PROCESSED)
    print("Количество игр:", n_rows)
    print("Табличные:", X_tab.shape[1])
    print("TF-IDF:", X_tfidf.shape[1])
    print("Эмбеддинги:", X_emb.shape[1])
    print("Всего признаков:", total_features)

    return X_tab, X_tfidf, X_emb, emb_found, appids


if __name__ == "__main__":
    prepare_features()
