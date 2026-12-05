import numpy as np
import pandas as pd

from .data import find_file, get_raw_dir

EMB_FILE = "applications_embeddings.npy"
MAP_FILE = "applications_embedding_map.csv"


def _locate(raw_dir, name):
    try:
        return find_file(raw_dir, name)
    except (FileNotFoundError, IndexError):
        raise FileNotFoundError(
            f"{name} не найден в {raw_dir}. Скопируйте {EMB_FILE} и {MAP_FILE} "
            "в data/raw/ (не запускайте скачивание всего датасета, это 11,6 ГБ)."
        )


def _position_column(embedding_map, app_col):
    """Колонка с номером строки в .npy, если она есть в карте; иначе None."""
    for c in embedding_map.columns:
        name = c.lower()
        if c != app_col and any(k in name for k in ("idx", "index", "row", "pos")):
            return c
    return None


def load_description_embeddings(appids, raw_dir=None):
    raw_dir = raw_dir or get_raw_dir()

    emap = pd.read_csv(_locate(raw_dir, MAP_FILE))

    emb = np.memmap(
        _locate(raw_dir, EMB_FILE),
        dtype=np.float32,
        mode="r",
        shape=(len(emap), 1024)
    )

    app_col = "appid" if "appid" in emap.columns else emap.columns[0]

    vector_indices = (
        emap.set_index(app_col)["vector_index"]
    )

    indices = pd.Series(appids).map(vector_indices)

    found = indices.notna().to_numpy()

    X = np.zeros(
        (len(appids), 1024),
        dtype=np.float32
    )

    X[found] = emb[indices[found].astype(int).to_numpy()]

    return X, found
