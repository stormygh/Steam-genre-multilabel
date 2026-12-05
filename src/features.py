from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


ID_COLS = {"appid"}
DATE_HINTS = ("date", "time", "release", "year")
TEXT_HINTS = ("name", "description", "about", "title", "developer", "publisher")


def _safe_name(value):
    return str(value).replace(" ", "_").replace("/", "_")[:60]


def _get_train_mask(apps, splits):
    if isinstance(splits, pd.DataFrame):
        split_by_id = splits.set_index("appid")["split"]
        return apps["appid"].map(split_by_id).eq("train").to_numpy()

    if isinstance(splits, dict) and "train" in splits:
        train_ids = set(splits["train"])
        return apps["appid"].isin(train_ids).to_numpy()

    raise ValueError("Не удалось получить train mask из splits")


def build_tabular_features(apps, categories=None, train_mask=None):
    """
    Создаёт расширенные табличные признаки.

    Не использует Y и не изменяет apps.
    Все словари категорий и частот оцениваются только на train.
    """

    apps = apps.reset_index(drop=True).copy()
    X = pd.DataFrame(index=apps.index)

    if train_mask is None:
        train_mask = np.ones(len(apps), dtype=bool)

    train_mask = np.asarray(train_mask, dtype=bool)

    if len(train_mask) != len(apps):
        raise ValueError("train_mask и apps должны иметь одинаковую длину")

    # 1. Числовые признаки

    numeric_cols = apps.select_dtypes(
        include=["number", "bool"]
    ).columns

    numeric_base = []

    for col in numeric_cols:
        if col.lower() in ID_COLS:
            continue

        values = pd.to_numeric(apps[col], errors="coerce").astype("float64")
        name = _safe_name(col)

        X[name] = values
        X[f"{name}__missing"] = values.isna().astype("int8")

        numeric_base.append((name, values))

        # Логарифмическое преобразование для неотрицательных значений
        if values.loc[train_mask].dropna().ge(0).all():
            X[f"{name}__log1p"] = np.log1p(
                values.clip(lower=0)
            )

        X[f"{name}__signed_log"] = (
            np.sign(values) * np.log1p(np.abs(values))
        )

        # Квадратичная зависимость
        X[f"{name}__square"] = values ** 2

    if numeric_base:
        numeric_df = pd.DataFrame({
            name: values for name, values in numeric_base
        })

        X["numeric__missing_count"] = numeric_df.isna().sum(axis=1)
        X["numeric__zero_count"] = numeric_df.eq(0).sum(axis=1)
        X["numeric__positive_count"] = numeric_df.gt(0).sum(axis=1)
        X["numeric__negative_count"] = numeric_df.lt(0).sum(axis=1)

    # 2. Взаимодействия числовых признаков
    # Ограничиваем число колонок, чтобы не раздувать датасет
    interaction_cols = []

    for name, values in numeric_base:
        if values.loc[train_mask].nunique(dropna=True) > 1:
            interaction_cols.append((name, values))

    interaction_cols = interaction_cols[:20]

    for (name_a, a), (name_b, b) in combinations(interaction_cols, 2):
        prefix = f"interaction__{name_a}__{name_b}"

        X[f"{prefix}__product"] = a * b
        X[f"{prefix}__difference"] = a - b

        X[f"{prefix}__ratio"] = (
            a / b.replace(0, np.nan)
        )

    # 3. Даты

    for col in apps.columns:
        if not any(hint in col.lower() for hint in DATE_HINTS):
            continue

        date = pd.to_datetime(
        apps[col],
        errors="coerce",
        utc=True).dt.tz_localize(None)

        # Не считаем обычные числовые колонки датами
        if date.notna().mean() < 0.5:
            continue

        name = _safe_name(col)

        X[f"{name}__year"] = date.dt.year
        X[f"{name}__month"] = date.dt.month
        X[f"{name}__quarter"] = date.dt.quarter
        X[f"{name}__day"] = date.dt.day
        X[f"{name}__dayofweek"] = date.dt.dayofweek
        X[f"{name}__dayofyear"] = date.dt.dayofyear
        X[f"{name}__week"] = date.dt.isocalendar().week.astype("float32")

        X[f"{name}__month_sin"] = np.sin(
            2 * np.pi * date.dt.month / 12
        )
        X[f"{name}__month_cos"] = np.cos(
            2 * np.pi * date.dt.month / 12
        )

        X[f"{name}__weekday_sin"] = np.sin(
            2 * np.pi * date.dt.dayofweek / 7
        )
        X[f"{name}__weekday_cos"] = np.cos(
            2 * np.pi * date.dt.dayofweek / 7
        )

        # Возраст относительно фиксированной даты среза датасета
        snapshot = pd.Timestamp("2025-09-30")
        X[f"{name}__age_days"] = (
            snapshot - date
        ).dt.days

    # 4. Текстовые признаки

    text_cols = apps.select_dtypes(
        include=["object", "string"]
    ).columns

    for col in text_cols:
        if col.lower() in ID_COLS:
            continue

        text = apps[col].fillna("").astype(str)
        name = _safe_name(col)

        words = text.str.findall(r"\b\w+\b")
        word_count = words.str.len()

        X[f"{name}__char_count"] = text.str.len()
        X[f"{name}__word_count"] = word_count
        X[f"{name}__avg_word_length"] = (
            text.str.len() / word_count.replace(0, np.nan)
        )

        X[f"{name}__digit_count"] = text.str.count(r"\d")
        X[f"{name}__uppercase_count"] = text.str.count(r"[A-ZА-ЯЁ]")
        X[f"{name}__lowercase_count"] = text.str.count(r"[a-zа-яё]")
        X[f"{name}__punctuation_count"] = text.str.count(r"[^\w\s]")
        X[f"{name}__comma_count"] = text.str.count(",")
        X[f"{name}__semicolon_count"] = text.str.count(";")
        X[f"{name}__url_count"] = text.str.count(r"https?://")
        X[f"{name}__unique_word_count"] = words.apply(
            lambda tokens: len(set(w.lower() for w in tokens))
        )

        X[f"{name}__unique_word_ratio"] = (
            X[f"{name}__unique_word_count"]
            / word_count.replace(0, np.nan)
        )

        X[f"{name}__is_empty"] = (text.str.len() == 0).astype("int8")
        X[f"{name}__has_digit"] = text.str.contains(
            r"\d", regex=True
        ).astype("int8")
        X[f"{name}__has_url"] = text.str.contains(
            r"https?://", regex=True
        ).astype("int8")

        # Количество элементов в строках-списках
        for separator, label in [
            (",", "comma"),
            (";", "semicolon"),
            ("|", "pipe"),
        ]:
            X[f"{name}__{label}_items"] = (
                text.str.count(repr(separator)) + 1
            ).where(text.str.len() > 0, 0)


    # 5. Категориальные признаки


    categorical_cols = apps.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for col in categorical_cols:
        if col.lower() in ID_COLS:
            continue

        values = apps[col].fillna("__MISSING__").astype(str)
        name = _safe_name(col)

        train_values = values.loc[train_mask]
        counts = train_values.value_counts()
        frequencies = train_values.value_counts(normalize=True)

        # Частота значения в train
        X[f"{name}__frequency"] = (
            values.map(frequencies).fillna(0)
        )

        # Количество примеров данной категории в train
        X[f"{name}__count"] = (
            values.map(counts).fillna(0)
        )

        # Количество уникальных значений в колонке
        X[f"{name}__cardinality"] = train_values.nunique()

        # One-hot только для небольшого числа категорий
        frequent_values = counts[counts >= 5].index

        if 2 <= len(frequent_values) <= 50:
            for category in frequent_values:
                category_name = _safe_name(category)

                X[f"{name}__is_{category_name}"] = (
                    values == category
                ).astype("int8")

    # 6. Steam categories

    if categories is not None:
        C = categories.copy()

        if "appid" in apps.columns:
            C = C.reindex(apps["appid"].values)

        C = C.fillna(0).astype("int8")
        C.index = apps.index

        C.columns = [
            f"steam_category__{_safe_name(col)}"
            for col in C.columns
        ]

        X = pd.concat([X, C], axis=1)

        X["steam_category__count"] = C.sum(axis=1)
        X["steam_category__has_any"] = (
            C.sum(axis=1) > 0
        ).astype("int8")

    X = X.replace([np.inf, -np.inf], np.nan)

    # Убираем полностью пустые и константные признаки
    nunique = X.nunique(dropna=False)
    X = X.loc[:, nunique > 1]

    # Числовой формат, пропуски сохраняем как NaN
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.astype("float32")

    return X


def build_tfidf_features(
    apps,
    train_mask,
    columns=None,
    max_features=10000,
    min_df=2,
):


    if columns is None:
        columns = [
            col for col in apps.select_dtypes(
                include=["object", "string"]
            ).columns
            if col.lower() not in ID_COLS
        ]

    train_mask = np.asarray(train_mask, dtype=bool)

    matrices = []
    vectorizers = {}

    for col in columns:
        text = apps[col].fillna("").astype(str)

        if text.loc[train_mask].str.strip().nunique() < 2:
            continue

        vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode",
            dtype=np.float32,
        )

        try:
            vectorizer.fit(text.loc[train_mask])
            matrix = vectorizer.transform(text)

            if matrix.shape[1] == 0:
                continue

            matrices.append(matrix)
            vectorizers[col] = vectorizer

            print(f"{col}: {matrix.shape[1]} TF-IDF признаков")

        except ValueError:
            print(f"{col}: пропущено — недостаточно текста")

    if not matrices:
        raise ValueError("Не удалось построить TF-IDF признаки")

    X_tfidf = hstack(matrices, format="csr", dtype=np.float32)

    return X_tfidf, vectorizers
