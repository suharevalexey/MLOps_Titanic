# Titanic MLOps

Предсказываем выживание пассажира по сведениям о билете и семье. В [ноутбуке](notebooks/Titanic_MLOps.ipynb) шесть последовательных разделов. Обучение, экспорт и сервис используют общие функции из `src/titanic`.

**Основа проекта** — [Titanic Data Science Solutions](https://www.kaggle.com/code/startupsci/titanic-data-science-solutions) Манава Сегала (Manav Sehgal, Apache 2.0). Сохранили идеи группового анализа, признаков семьи и обращения. Заново реализовали подготовку данных, сравнение моделей и эксплуатацию. [Описание конкурса и данные](https://www.kaggle.com/competitions/titanic/data) · [Домашние задания курса](https://github.com/suharevalexey/MLOps).

## 01 · Окружение и данные

Понадобятся Git, uv и Python 3.13. Команды выполняются из корня проекта. Всё обучение по умолчанию идёт на CPU.

```powershell
uv sync --locked --group dev
uv run python -m titanic.data --download
uv run python -m titanic.data
uv run --with jupyterlab --with ipykernel jupyter lab notebooks/Titanic_MLOps.ipynb
```

Пропустите команду с `--download`, если положили свои `train.csv` и `test.csv` из Kaggle в `data/raw/`. Автоматическая загрузка использует публичные копии [train](https://github.com/justmarkham/DAT8/blob/master/data/titanic.csv) и [test](https://github.com/agconti/kaggle-titanic/blob/master/data/test.csv). Нужен доступ в интернет. Проверяются заголовки, типы значений, уникальность идентификаторов и отсутствие пересечений. CSV не входят в Git. Исходные данные из Kaggle используйте с соблюдением правил соревнования.

В Jupyter выберите Python 3.13 из окружения проекта и выполните ячейки по порядку. Для проверки без Jupyter используйте команды следующих разделов по мере их добавления.

## 02 · Признаки и тесты

`Encoder.fit` сохраняет медианы и моду только по обучающей части. `transform` выдаёт 15 чисел в фиксированном порядке. Возраст масштабируется и дополняется индикатором пропуска. Размер семьи, одиночная поездка, обращение и порт рассчитываются одинаково в блокноте и сервисе.

```powershell
uv run pytest -q tests/test_features.py
uv run ruff check .
uv run ruff format --check .
uv run ty check src tests
```
