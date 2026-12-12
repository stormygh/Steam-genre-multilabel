from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

DATASET = "crainbramp/steam-dataset-2025-multi-modal-gaming-analytics"

APP_ID = "appid"
APP_TYPE = "type"
RELEASE_DATE = "release_date"

MIN_GENRE_COUNT = 500
MIN_CATEGORY_COUNT = 100
TRAIN_END = pd.Timestamp("2024-01-01")
VAL_END = pd.Timestamp("2025-01-01")
MIN_DATE = pd.Timestamp("1990-01-01")
SNAPSHOT_END = pd.Timestamp("2025-09-30")
EXCLUDE_GENRES = ("Free To Play", "Early Access")
SEED = 42


def get_raw_dir() -> Path:
    local = ROOT / "data" / "raw"
    if local.exists() and any(local.rglob("applications.csv")):
        return local
    import kagglehub

    return Path(kagglehub.dataset_download(DATASET))


def find_file(raw_dir: Path, name: str) -> Path:
    matches = sorted(Path(raw_dir).rglob(name), key=lambda p: len(p.parts))
    if not matches:
        raise FileNotFoundError(f"{name} не найден в {raw_dir}")
    return matches[0]


def load_apps(raw_dir: Path):
    df = pd.read_csv(find_file(raw_dir, "applications.csv"), low_memory=False)
    log = [("всего приложений", len(df))]

    df = df.drop_duplicates(APP_ID)
    log.append(("после удаления дублей по appid", len(df)))

    df = df[df[APP_TYPE] == "game"].copy()
    log.append(("type == game", len(df)))

    df[RELEASE_DATE] = pd.to_datetime(df[RELEASE_DATE], errors="coerce")
    df = df.dropna(subset=[RELEASE_DATE])
    df = df[df[RELEASE_DATE] <= pd.Timestamp("2262-04-11")] 
    log.append(("с корректной датой выхода", len(df)))
    return df.reset_index(drop=True), log


def _id_and_name_cols(dictionary: pd.DataFrame):
    cols = list(dictionary.columns)
    id_col = next(c for c in cols if c.lower().endswith("id"))
    name_col = next(c for c in cols if c != id_col)
    return id_col, name_col


def load_multilabel(raw_dir, link_file, dict_file, appids, min_count, exclude=()):
    link = pd.read_csv(find_file(raw_dir, link_file))
    dictionary = pd.read_csv(find_file(raw_dir, dict_file))
    id_col, name_col = _id_and_name_cols(dictionary)

    link_cols = list(link.columns)
    app_col = APP_ID if APP_ID in link_cols else link_cols[0]
    fk_col = next(c for c in link_cols if c != app_col)
    link = link.rename(columns={app_col: APP_ID})

    link = link.merge(dictionary, left_on=fk_col, right_on=id_col)
    link = link[link[APP_ID].isin(appids)]
    link = link[~link[name_col].isin(exclude)]
    counts = link[name_col].value_counts()
    keep = counts[counts >= min_count].index
    link = link[link[name_col].isin(keep)]

    matrix = pd.crosstab(link[APP_ID], link[name_col]).clip(upper=1)
    matrix.columns = matrix.columns.astype(str)
    matrix.columns.name = None
    return matrix


def build_dataset(raw_dir=None, min_genre_count=MIN_GENRE_COUNT,
                  min_category_count=MIN_CATEGORY_COUNT, exclude=EXCLUDE_GENRES):
    raw_dir = Path(raw_dir) if raw_dir else get_raw_dir()
    apps, log = load_apps(raw_dir)
    appids = set(apps[APP_ID])

    Y = load_multilabel(raw_dir, "application_genres.csv", "genres.csv",
                        appids, min_genre_count, exclude=exclude)
    C = load_multilabel(raw_dir, "application_categories.csv", "categories.csv",
                        appids, min_category_count)

    apps = apps[apps[APP_ID].isin(Y.index)].reset_index(drop=True)
    log.append((f"есть хотя бы один жанр (>= {min_genre_count} примеров, без {len(exclude)} исключённых)", len(apps)))

    Y = Y.loc[apps[APP_ID]]
    C = C.reindex(apps[APP_ID]).fillna(0).astype(int)
    return apps, Y, C, log


def make_split(apps: pd.DataFrame) -> pd.DataFrame:
    d = apps[RELEASE_DATE]
    bad = (d < MIN_DATE) | (d > SNAPSHOT_END)
    split = np.where(bad, "bad_date",
            np.where(d < TRAIN_END, "train",
            np.where(d < VAL_END, "val", "test")))
    return pd.DataFrame({APP_ID: apps[APP_ID].values, "split": split})


def load_all(min_genre_count=MIN_GENRE_COUNT):
    apps, Y, C, _ = build_dataset(min_genre_count=min_genre_count)
    return apps, Y, C, make_split(apps)


def main():
    apps, Y, C, log = build_dataset()
    for step, n in log:
        print(f"{step}: {n}")
    print(f"жанров: {Y.shape[1]}, среднее число жанров на игру: {Y.sum(axis=1).mean():.2f}")
    print(f"категорий: {C.shape[1]}")

    splits = make_split(apps)
    print(splits["split"].value_counts())

    split_by_id = splits.set_index(APP_ID)["split"]
    per_split = Y.groupby(split_by_id.reindex(Y.index).values).sum().T
    print(per_split.sort_values("train"))

    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    Y.to_parquet(PROCESSED / "genres.parquet")
    C.to_parquet(PROCESSED / "categories.parquet")
    splits.to_parquet(REPORTS / "splits.parquet", index=False)
    print("Сохранено: data/processed/genres.parquet, categories.parquet, reports/splits.parquet")


if __name__ == "__main__":
    main()

