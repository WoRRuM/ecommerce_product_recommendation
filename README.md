# Рекомендации товаров в электронной коммерции

Production-ready проект рекомендательной системы для интернет-магазина.

## Что это за проект

Задача — предсказать, какие товары стоит предложить пользователю, чтобы увеличить вероятность будущего `addtocart`. Покупки (`transaction`) не выбрасываются: в обучении и валидации они используются как более сильный позитивный сигнал интереса пользователя.

Это отдельный проект, а не часть проекта про банковские продукты. Причины:

- другой датасет и другая бизнес-область;
- другая целевая переменная: товарные рекомендации вместо банковского next-product prediction;
- другой API-контракт: история событий пользователя и список itemid;
- добавлен Airflow DAG для регулярного дообучения, которого не было в банковском задании.

При желании оба проекта можно держать в одном monorepo:

```text
ml-portfolio/
├── bank_products_recommendation_project/
└── ecommerce_product_recommendation_project/
```

## Структура проекта

```text
.
├── artifacts/
│   ├── ecommerce_recommender.joblib
│   ├── feature_importance.csv
│   ├── metrics.json
│   └── sample_request.json
├── dags/
│   └── retrain_ecommerce_recommender.py
├── data/
│   └── README.md
├── notebooks/
│   └── ecommerce_product_recommendation_project.ipynb
├── reports/
│   └── figures/
├── scripts/
│   ├── run_api.sh
│   ├── run_training.sh
│   ├── start_mlflow.sh
│   └── train_model.py
├── src/
│   └── ecommerce_recommender/
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── metrics.py
│       ├── model.py
│       ├── schemas.py
│       └── service.py
├── Dockerfile
├── docker-compose.yml
├── monitoring.md
├── requirements.txt
└── requirements-airflow.txt
```

## Данные

Сырые данные не включены в архив проекта из-за размера.

Для повторного запуска обучения положите датасет сюда:

```text
data/archive.zip
```

Архив должен содержать:

- `category_tree.csv`
- `events.csv`
- `item_properties_part1.csv`
- `item_properties_part2.csv`

`events.csv` и `category_tree.csv` извлекаются автоматически. `item_properties_part*.csv` читаются потоково чанками, чтобы не занимать лишнюю память.

## EDA: основные факты

На полном датасете:

- событий: **2,756,101**
- пользователей: **1,407,580**
- товаров: **235,061**
- период: **2015-05-03 03:00:04.384000 — 2015-09-18 02:59:47.788000**
- просмотров: **2,664,312**
- добавлений в корзину: **69,332**
- покупок: **22,457**

Вывод из EDA: данные очень разреженные, просмотры доминируют, а позитивных событий мало. Поэтому задача решается как implicit-feedback recommendation с временной валидацией, а не как обычная классификация.

## Постановка ML-задачи

Целевая логика:

- позитивные события: `addtocart`, `transaction`;
- основной таргет: товар попадёт в позитивные события следующего периода;
- основной продуктовый сценарий: выдать пользователю Top-K товаров.

Offline split:

- train features: события до `2015-08-01`;
- train labels: позитивные события в августе 2015;
- validation features: события до `2015-09-01`;
- validation labels: позитивные события в сентябре 2015.

Почему split по времени: случайное разбиение создаёт утечку будущего поведения пользователя и завышает качество рекомендаций.

## Метрики

Основные ranking-метрики:

- `MAP@10`: насколько хорошо модель ранжирует релевантные товары выше;
- `Recall@10`: какую долю релевантных товаров удалось найти;
- `HitRate@10`: доля пользователей, у которых в Top-10 есть хотя бы один релевантный товар.

В отчёте есть две группы метрик:

- `*_all` — все пользователи валидационного периода;
- `*_known` — пользователи, у которых была история до момента рекомендации.

Это важно, потому что в сентябрьской валидации только **592** из **4,474** пользователей с позитивными событиями имели историю до `2015-09-01`. Остальные — cold-start, для них персонализация невозможна без внешних признаков.

## Подход к моделированию

Использован двухэтапный recommender:

1. Candidate generation:
   - глобально популярные товары;
   - последние товары из истории пользователя;
   - популярные товары из категорий, которыми интересовался пользователь.

2. Ranking:
   - LightGBM binary ranker по паре `visitorid-itemid`;
   - признаки товара, пользователя, пары пользователь–товар, категории и источника кандидата;
   - небольшой blended-score с эвристикой recent/category, чтобы сделать модель устойчивее на sparse-данных.

Такой подход специально выбран под слабую ВМ:

- не нужно скорить все 235 тыс. товаров на каждого пользователя;
- один общий ranker вместо множества item-specific моделей;
- `n_jobs=2`;
- компактный grid search;
- чтение item properties чанками.

## Результаты

Финальная модель: **final_blended_lgbm_slow_regularized**

На всех пользователях:

- `MAP@10_all`: **0.020529**
- `Recall@10_all`: **0.034684**
- `HitRate@10_all`: **0.046044**

На пользователях с историей:

- `MAP@10_known`: **0.111423**
- `Recall@10_known`: **0.161225**
- `HitRate@10_known`: **0.214527**

Сравнение моделей сохранено в `artifacts/metrics.json`, важности признаков — в `artifacts/feature_importance.csv`.

## Как запустить обучение

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# положите data/archive.zip
export PYTHONPATH=src
python scripts/train_model.py --data-dir data --artifacts-dir artifacts --reports-dir reports
```

С MLflow:

```bash
bash scripts/start_mlflow.sh
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
PYTHONPATH=src python scripts/train_model.py --data-dir data --artifacts-dir artifacts --reports-dir reports --enable-mlflow
```

## Как запустить API локально

```bash
pip install -r requirements.txt
export PYTHONPATH=src
export MODEL_PATH=artifacts/ecommerce_recommender.joblib

uvicorn ecommerce_recommender.service:app --host 0.0.0.0 --port 8000
```

Проверка:

```bash
curl http://127.0.0.1:8000/health
```

Пример запроса:

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "visitorid": 123,
    "history": [
      {"itemid": 355908, "event": "view", "timestamp": 1433221332117},
      {"itemid": 248676, "event": "view", "timestamp": 1433224214164}
    ],
    "top_k": 5,
    "filter_purchased": true
  }'
```

## Docker

```bash
docker compose up --build
```

API будет доступен на:

```text
http://127.0.0.1:8000
```

Метрики Prometheus:

```text
http://127.0.0.1:8000/metrics
```

## Airflow retraining

DAG лежит в:

```text
dags/retrain_ecommerce_recommender.py
```

Он выполняет:

1. проверку наличия `data/archive.zip`;
2. запуск `scripts/train_model.py`;
3. smoke test сохранённого model artifact.

Периодичность по умолчанию — раз в неделю.

## Мониторинг

Описание мониторинга находится в `monitoring.md`.

Из API отправляются:

- `recommender_requests_total`;
- `recommender_request_latency_seconds`;
- `recommender_returned_items`;
- `recommender_cold_start_requests_total`;
- `recommender_model_loaded`.

Дополнительно в production нужно мониторить бизнес-метрики: add-to-cart rate, conversion rate, GMV, CTR рекомендаций и долю cold-start запросов.

## Воспроизводимость

Зафиксированы:

- `RANDOM_STATE = 42`;
- версии библиотек в `requirements.txt`;
- параметры модели в `scripts/train_model.py`;
- метрики и артефакты в `artifacts/`.

## Что можно улучшить дальше

1. Добавить session-based co-visitation candidates.
2. Использовать более богатые свойства товаров из `item_properties`, но только после отбора стабильных и интерпретируемых признаков.
3. Ввести A/B-тест онлайн-метрик: add-to-cart rate, GMV, revenue per visitor.
4. Разделить cold-start пользователей и known users на разные стратегии.
5. Добавить feature store для пользовательских профилей, чтобы API не зависел только от истории в запросе.
