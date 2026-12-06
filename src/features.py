
from itertools import combinations
import re

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer


ID_COLS = {"appid"}

DATE_HINTS = ("date", "time", "release", "year")

MAX_CATEGORICAL_VALUES = 5000
MAX_ONEHOT_VALUES = 50
MIN_CATEGORY_COUNT = 5


def _safe_name(value):
    return (
        str(value)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        [:60]
    )


def _get_train_mask(apps, splits):
    """
    Создаёт булеву маску train в порядке строк apps.
    """

    if isinstance(splits, pd.DataFrame):
        split_by_id = splits.set_index("appid")["split"]

        return (
            apps["appid"]
            .map(split_by_id)
            .eq("train")
            .to_numpy()
        )

    if isinstance(splits, dict) and "train" in splits:
        train_ids = set(splits["train"])

        return apps["appid"].isin(train_ids).to_numpy()

    raise ValueError(
        "Не удалось получить train mask из splits"
    )


def build_tabular_features(
    apps,
    categories=None,
    train_mask=None,
):
    """
    Создаёт расширенные табличные признаки.

    Не использует целевую переменную Y.
    Статистики категорий вычисляются только на train.
    """

    apps = apps.reset_index(drop=True).copy()

    X = pd.DataFrame(index=apps.index)

    if train_mask is None:
        train_mask = np.ones(len(apps), dtype=bool)

    train_mask = np.asarray(train_mask, dtype=bool)

    if len(train_mask) != len(apps):
        raise ValueError(
            "train_mask и apps должны иметь одинаковую длину"
        )

    if not train_mask.any():
        raise ValueError("В train_mask нет train-строк")

    # 1. ЧИСЛОВЫЕ ПРИЗНАКИ

    numeric_cols = apps.select_dtypes(
        include=["number", "bool"]
    ).columns

    numeric_base = []

    for col in numeric_cols:

        if col.lower() in ID_COLS:
            continue

        values = pd.to_numeric(
            apps[col],
            errors="coerce"
        ).astype("float64")

        name = _safe_name(col)

        # Исходное значение
        X[name] = values

        # Пропуски
        X[f"{name}__missing"] = (
            values.isna().astype("int8")
        )

        numeric_base.append((name, values))

        train_values = values.loc[train_mask].dropna()

        # Логарифм
        if len(train_values) > 0 and train_values.ge(0).all():

            X[f"{name}__log1p"] = np.log1p(
                values.clip(lower=0)
            )

        # Signed log
        X[f"{name}__signed_log"] = (
            np.sign(values) * np.log1p(np.abs(values))
        )

        # Квадрат
        X[f"{name}__square"] = values ** 2

    # Общие статистики по числовым признакам
    if numeric_base:

        numeric_df = pd.DataFrame({
            name: values
            for name, values in numeric_base
        })

        X["numeric__missing_count"] = (
            numeric_df.isna().sum(axis=1)
        )

        X["numeric__zero_count"] = (
            numeric_df.eq(0).sum(axis=1)
        )

        X["numeric__positive_count"] = (
            numeric_df.gt(0).sum(axis=1)
        )

        X["numeric__negative_count"] = (
            numeric_df.lt(0).sum(axis=1)
        )

    # 2. ВЗАИМОДЕЙСТВИЯ ЧИСЛОВЫХ ПРИЗНАКОВ

    interaction_cols = []

    for name, values in numeric_base:

        if values.loc[train_mask].nunique(dropna=True) > 1:
            interaction_cols.append((name, values))

    # Ограничиваем число колонок
    interaction_cols = interaction_cols[:20]

    for (name_a, a), (name_b, b) in combinations(
        interaction_cols,
        2
    ):

        prefix = f"interaction__{name_a}__{name_b}"

        # Произведение
        X[f"{prefix}__product"] = a * b

        # Разность
        X[f"{prefix}__difference"] = a - b

        # Отношение
        X[f"{prefix}__ratio"] = (
            a / b.replace(0, np.nan)
        )

    # 3. ДАТЫ

    for col in apps.columns:

        if not any(
            hint in col.lower()
            for hint in DATE_HINTS
        ):
            continue

        # Не преобразуем числовые годы в даты
        if pd.api.types.is_numeric_dtype(apps[col]):
            continue

        date = pd.to_datetime(
            apps[col],
            errors="coerce",
            utc=True
        ).dt.tz_localize(None)

        # Отбрасываем колонки, которые почти не похожи на даты
        if date.notna().mean() < 0.5:
            continue

        name = _safe_name(col)

        # Компоненты даты
        X[f"{name}__year"] = date.dt.year
        X[f"{name}__month"] = date.dt.month
        X[f"{name}__quarter"] = date.dt.quarter
        X[f"{name}__day"] = date.dt.day
        X[f"{name}__dayofweek"] = date.dt.dayofweek
        X[f"{name}__dayofyear"] = date.dt.dayofyear

        X[f"{name}__week"] = (
            date.dt.isocalendar().week.astype("float32")
        )

        # Циклическое кодирование месяца
        X[f"{name}__month_sin"] = np.sin(
            2 * np.pi * date.dt.month / 12
        )

        X[f"{name}__month_cos"] = np.cos(
            2 * np.pi * date.dt.month / 12
        )

        # Циклическое кодирование дня недели
        X[f"{name}__weekday_sin"] = np.sin(
            2 * np.pi * date.dt.dayofweek / 7
        )

        X[f"{name}__weekday_cos"] = np.cos(
            2 * np.pi * date.dt.dayofweek / 7
        )

        # Возраст даты относительно среза датасета
        snapshot = pd.Timestamp("2025-09-30")

        X[f"{name}__age_days"] = (
            snapshot - date
        ).dt.days

    # 4. ТЕКСТОВЫЕ ПРИЗНАКИ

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

        # Длина текста
        X[f"{name}__char_count"] = text.str.len()

        # Количество слов
        X[f"{name}__word_count"] = word_count

        # Средняя длина слова
        word_lengths = words.apply(
            lambda tokens: sum(len(word) for word in tokens)
        )

        X[f"{name}__avg_word_length"] = (
            word_lengths / word_count.replace(0, np.nan)
        )

        # Количество цифр
        X[f"{name}__digit_count"] = text.str.count(r"\d")

        # Заглавные буквы
        X[f"{name}__uppercase_count"] = (
            text.str.count(r"[A-ZА-ЯЁ]")
        )

        # Строчные буквы
        X[f"{name}__lowercase_count"] = (
            text.str.count(r"[a-zа-яё]")
        )

        # Пунктуация
        X[f"{name}__punctuation_count"] = (
            text.str.count(r"[^\w\s]")
        )

        # Запятые и точки с запятой
        X[f"{name}__comma_count"] = text.str.count(",")

        X[f"{name}__semicolon_count"] = (
            text.str.count(";")
        )

        # Ссылки
        X[f"{name}__url_count"] = (
            text.str.count(r"https?://")
        )

        # Уникальные слова
        X[f"{name}__unique_word_count"] = words.apply(
            lambda tokens: len(
                set(word.lower() for word in tokens)
            )
        )

        X[f"{name}__unique_word_ratio"] = (
            X[f"{name}__unique_word_count"]
            / word_count.replace(0, np.nan)
        )

        # Бинарные признаки
        X[f"{name}__is_empty"] = (
            text.str.len() == 0
        ).astype("int8")

        X[f"{name}__has_digit"] = (
            text.str.contains(r"\d", regex=True)
        ).astype("int8")

        X[f"{name}__has_url"] = (
            text.str.contains(
                r"https?://",
                regex=True
            )
        ).astype("int8")

        # Количество элементов в списках
        for separator, label in [
            (",", "comma"),
            (";", "semicolon"),
            ("|", "pipe"),
        ]:

            X[f"{name}__{label}_items"] = (
                text.str.count(re.escape(separator)) + 1
            ).where(text.str.len() > 0, 0)

    # 5. КАТЕГОРИАЛЬНЫЕ ПРИЗНАКИ

    categorical_cols = apps.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    for col in categorical_cols:

        if col.lower() in ID_COLS:
            continue

        values = (
                apps[col]
                .astype("string")
                .fillna("__MISSING__")
                .astype(str)
            )

        name = _safe_name(col)

        train_values = values.loc[train_mask]

        # Не создаём огромные словари для описаний и других
        # высококардинальных текстовых колонок
        cardinality = train_values.nunique()

        if cardinality > MAX_CATEGORICAL_VALUES:
            continue

        counts = train_values.value_counts()

        frequencies = train_values.value_counts(
            normalize=True
        )

        # Частота категории в train
        X[f"{name}__frequency"] = (
            values.map(frequencies).fillna(0)
        )

        # Количество объектов категории в train
        X[f"{name}__count"] = (
            values.map(counts).fillna(0)
        )

        # One-hot для частых категорий
        frequent_values = counts[
            counts >= MIN_CATEGORY_COUNT
        ].index

        if 2 <= len(frequent_values) <= MAX_ONEHOT_VALUES:

            for category in frequent_values:

                category_name = _safe_name(category)

                X[f"{name}__is_{category_name}"] = (
                    values == category
                ).astype("int8")

    # 6. STEAM CATEGORIES

    if categories is not None:

        if isinstance(categories, pd.DataFrame):

            C = categories.copy()

            if "appid" in apps.columns:
                C = C.reindex(apps["appid"].values)

        else:

            C = pd.DataFrame(categories)

        if len(C) != len(apps):
            raise ValueError(
                "Количество строк categories должно совпадать с apps"
            )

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

    # 7. ФИНАЛЬНАЯ ОБРАБОТКА

    # Убираем бесконечности
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Убираем пустые и константные признаки.
    # Проверяем только train, чтобы не использовать test.
    nunique = X.loc[train_mask].nunique(dropna=False)

    X = X.loc[:, nunique > 1]

    # Приводим все признаки к числовому формату
    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.astype("float32")

    return X


def build_tfidf_features(
    apps,
    train_mask,
    columns=None,
    max_features=10000,
    min_df=2,
):
    """
    Строит TF-IDF отдельно для текстовых колонок.

    Векторизаторы обучаются только на train.
    Преобразование выполняется для всех строк.
    """

    train_mask = np.asarray(train_mask, dtype=bool)

    if len(train_mask) != len(apps):
        raise ValueError(
            "train_mask и apps должны иметь одинаковую длину"
        )

    if not train_mask.any():
        raise ValueError("В train_mask нет train-строк")

    if columns is None:

        columns = [
            col
            for col in apps.select_dtypes(
                include=["object", "string"]
            ).columns
            if col.lower() not in ID_COLS
        ]

    matrices = []

    vectorizers = {}

    for col in columns:

        text = apps[col].fillna("").astype(str)

        # Проверяем, есть ли смысл обучать векторизатор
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

            # Обучаем только на train
            vectorizer.fit(text.loc[train_mask])

            # Преобразуем все строки
            matrix = vectorizer.transform(text)

            if matrix.shape[1] == 0:
                continue

            matrices.append(matrix)

            vectorizers[col] = vectorizer

            print(
                f"{col}: {matrix.shape[1]} TF-IDF признаков"
            )

        except ValueError:

            print(
                f"{col}: пропущено — недостаточно текста"
            )

    if not matrices:
        raise ValueError(
            "Не удалось построить TF-IDF признаки"
        )

    X_tfidf = hstack(
        matrices,
        format="csr",
        dtype=np.float32
    )

    return X_tfidf, vectorizers
