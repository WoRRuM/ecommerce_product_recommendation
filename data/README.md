# Данные

Сырые данные не включены в архив проекта, потому что `archive.zip` занимает сотни мегабайт.

Для повторного запуска обучения положите файл датасета в эту папку:

```text
data/archive.zip
```

Архив должен содержать:

- `category_tree.csv`
- `events.csv`
- `item_properties_part1.csv`
- `item_properties_part2.csv`

Скрипт `scripts/train_model.py` сам извлечёт `events.csv` и `category_tree.csv`, а таблицы `item_properties_part*.csv` будет читать потоково, чтобы не перегружать память слабой ВМ.
