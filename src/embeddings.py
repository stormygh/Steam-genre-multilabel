import numpy as np
import pandas as pd

from src.data import find_file, get_raw_dir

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
    emb = np.load(_locate(raw_dir, EMB_FILE), mmap_mode="r")
    emap = pd.read_csv(_locate(raw_dir, MAP_FILE))

    app_col = "appid" if "appid" in emap.columns else emap.columns[0]
    pos_col = _position_column(emap, app_col)
    positions = emap[pos_col].to_numpy() if pos_col else np.arange(len(emap))

    if pos_col is None and len(emap) != emb.shape[0]:
        raise ValueError(
            f"В карте {len(emap)} строк, а в массиве {emb.shape[0]}: порядок строк неоднозначен. "
            "Посмотрите колонки emap и укажите колонку с номером строки."
        )

    pos = pd.Series(positions, index=emap[app_col].to_numpy())
    pos = pos[~pos.index.duplicated()]
    rows = pos.reindex(pd.Index(appids))
    found = rows.notna().to_numpy()

    X = np.full((len(rows), emb.shape[1]), np.nan, dtype=np.float32)
    X[found] = emb[rows[found].astype(int).to_numpy()]
    return X, found
