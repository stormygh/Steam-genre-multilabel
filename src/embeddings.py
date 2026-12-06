
from pathlib import Path

import numpy as np
import pandas as pd

from .data import find_file, get_raw_dir


EMB_FILE = "applications_embeddings.npy"
MAP_FILE = "applications_embedding_map.csv"
EMBEDDING_DIM = 1024


def _locate(raw_dir, name):
    try:
        return find_file(raw_dir, name)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{name} не найден в {raw_dir}"
        )


def load_description_embeddings(appids, raw_dir=None):
    raw_dir = Path(raw_dir) if raw_dir else get_raw_dir()

    map_path = _locate(raw_dir, MAP_FILE)
    emb_path = _locate(raw_dir, EMB_FILE)

    emap = pd.read_csv(map_path)

    required_columns = {"appid", "vector_index"}

    if not required_columns.issubset(emap.columns):
        raise ValueError(
            f"В карте эмбеддингов должны быть колонки: "
            f"{required_columns}"
        )

    if emap["appid"].duplicated().any():
        raise ValueError("В карте есть повторяющиеся appid")

    expected_size = (
        len(emap)
        * EMBEDDING_DIM
        * np.dtype(np.float32).itemsize
    )

    actual_size = emb_path.stat().st_size

    if actual_size != expected_size:
        raise ValueError(
            f"Неверный размер файла эмбеддингов: "
            f"{actual_size}, ожидалось {expected_size}"
        )

    emb = np.memmap(
        emb_path,
        dtype=np.float32,
        mode="r",
        shape=(len(emap), EMBEDDING_DIM),
    )

    vector_indices = (
        emap.set_index("appid")["vector_index"]
    )

    appids = pd.Series(appids).reset_index(drop=True)

    indices = appids.map(vector_indices)

    found = indices.notna().to_numpy()

    valid_indices = indices[found].astype(int).to_numpy()

    if (
        (valid_indices < 0).any()
        or (valid_indices >= len(emap)).any()
    ):
        raise ValueError(
            "В карте есть некорректные vector_index"
        )

    X = np.zeros(
        (len(appids), EMBEDDING_DIM),
        dtype=np.float32,
    )

    X[found] = emb[valid_indices]

    return X, found
