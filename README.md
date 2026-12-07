# Steam Genres: мульти-лейбл классификация

Проект по машинному обучению, бакалавриат ЦУ, осень 2026.

## Команда
| Участник | GitHub | Вклад |
|---|---|---|
| Дейнекин Артём | @stormygh | создание и ведение репозитория, постановка задач, data.py, metric.py, embeddings.py, features.py, prepare_features.py, load_features.py |
| Коновалов Иван | @ivankono52 | схема валидации, baseline, подбор моделей/параметров |
| Гончар Николай | @Torqwest | EDA, подбор моделей/параметров |
| Хмарук Виктор | @vitiatia | аномалии |

## Задача
Предсказать набор жанров игры Steam (мульти-лейбл) по данным со страницы игры.
Метрики: micro/macro F1, Hamming loss.

## Данные
Steam Dataset 2025: Multi-Modal Gaming Analytics (Fountain, 2025), CC BY 4.0.
Kaggle: crainbramp/steam-dataset-2025-multi-modal-gaming-analytics

Скачивание:
    pip install kaggle
    kaggle datasets download -d crainbramp/steam-dataset-2025-multi-modal-gaming-analytics -p data/ --unzip

## Структура
- notebooks/  — ноутбуки по этапам
- src/        — общий код
- reports/    — отчёты и графики
- data/       — данные (локально)

## Как запустить
    pip install -r requirements.txt

## Результаты
(появятся по мере этапов)
