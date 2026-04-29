# Мониторинг рекомендательного сервиса

## Цели мониторинга

Мониторинг нужен для трёх уровней контроля:

1. техническая доступность API;
2. стабильность ML-предсказаний;
3. влияние рекомендаций на бизнес-метрики.

## Метрики, которые отправляются из кода

FastAPI-сервис публикует Prometheus-метрики на endpoint:

```text
GET /metrics
```

### `recommender_requests_total`

Тип: `Counter`.

Считает количество запросов к API по endpoint и статусу.

Labels:

- `endpoint`
- `status`

Применение:

- контролировать общий трафик;
- видеть ошибки;
- строить alert на рост доли error-запросов.

### `recommender_request_latency_seconds`

Тип: `Histogram`.

Измеряет latency рекомендаций.

Применение:

- p50/p95/p99 latency;
- alert, если p95 становится выше SLA;
- контроль влияния размера истории пользователя на скорость ответа.

### `recommender_returned_items`

Тип: `Histogram`.

Показывает, сколько рекомендаций возвращается пользователю.

Применение:

- обнаружить деградацию, когда API возвращает меньше товаров, чем ожидается;
- контролировать пустые ответы.

### `recommender_cold_start_requests_total`

Тип: `Counter`.

Считает запросы без истории пользователя.

Применение:

- понимать долю cold-start;
- объяснять падение персонализированных метрик;
- принимать решение о развитии fallback-стратегий.

### `recommender_model_loaded`

Тип: `Gauge`.

`1`, если model artifact загружен, `0`, если нет.

Применение:

- readiness monitoring;
- alert на незагруженную модель.

## Рекомендуемые технические алерты

1. `recommender_model_loaded == 0` дольше 1 минуты.
2. Доля 5xx-ответов выше 1% за 5 минут.
3. p95 latency выше 500 мс за 10 минут.
4. Среднее число возвращённых товаров меньше ожидаемого `top_k`.
5. Резкий рост cold-start доли.

## ML-мониторинг

В production нужно сохранять сэмпл запросов и ответов:

- visitorid;
- длина истории;
- top_k;
- список рекомендованных itemid;
- scores;
- модельная версия;
- timestamp ответа.

На этих данных считаются:

- распределение scores;
- доля fallback-рекомендаций;
- доля товаров из recent/category/global источников;
- изменение популярности рекомендованных товаров;
- coverage по itemid и categoryid;
- diversity рекомендаций;
- повторяемость рекомендаций.

## Data drift

Нужно контролировать:

- распределение типов событий: view/addtocart/transaction;
- число уникальных пользователей;
- число уникальных товаров;
- долю новых товаров;
- долю товаров без categoryid;
- популярность категорий;
- среднюю длину истории пользователя;
- долю пользователей без истории.

## Business monitoring

Для оценки пользы рекомендаций нужны онлайн-метрики:

- CTR рекомендаций;
- add-to-cart rate;
- transaction conversion rate;
- GMV;
- revenue per visitor;
- среднее число добавлений в корзину на пользователя;
- доля рекомендаций, приведших к покупке;
- cannibalization: не стали ли рекомендации заменять товары, которые пользователь и так купил бы.

## A/B-тест

Рекомендуемый дизайн:

- Control: текущая стратегия или popularity fallback.
- Treatment: blended LightGBM recommender.
- Unit of randomization: visitorid.
- Primary metric: add-to-cart rate или GMV per visitor.
- Guardrail metrics: latency, conversion to purchase, complaint rate, empty response rate.

## Retraining monitoring

Для Airflow DAG нужно контролировать:

- успешность DAG run;
- длительность обучения;
- размер training candidate dataset;
- `MAP@10_known`, `Recall@10_known`, `MAP@10_all`;
- размер model artifact;
- дату последнего обновления модели.

Если новая модель хуже текущей по `MAP@10_known` более чем на заданный порог, её не следует выкатывать автоматически.
