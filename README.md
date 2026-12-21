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

## 03 · Сравнение моделей

```powershell
uv run python -m titanic.train
uv run pytest -q
```

В `params.yaml` заданы разбиение и параметры обучения. Из 891 размеченного примера откладываем 179. Остальные 712 участвуют в пятикратной кросс-валидации. Из обучаемых моделей выбираем лучшую по средней accuracy, при равенстве по F1. После независимой проверки повторно обучаем её на 891 строке.

| Модель | Средняя accuracy по пяти фолдам | Accuracy на 179 пассажирах |
|---|---:|---:|
| Правило по полу | 78,94% | 77,65% |
| Линейная модель | 82,02% | — |
| Нейросеть, 16 скрытых нейронов | 82,45% | 83,80% |

При seed 42 получили 150 верных ответов из 179, F1 равен 0,768. Восемь погибших ошибочно отнесены к выжившим, 21 выживший — к погибшим. Разница между обучаемыми моделями мала и зависит от разбиения. Родственники могут оказаться по разные стороны границы фолда. Итоги сохраняются в `artifacts/metrics.json` и `artifacts/training/cv.csv`. Эти оценки локальные. Внешняя тестовая выборка не размечена.

## 04 · Версии и эксперименты

```powershell
uv run dvc dag
uv run dvc repro
uv run dvc metrics show
uv run python -m titanic.experiment
uv run mlflow ui --backend-store-uri sqlite:///tracking/mlflow.db --host 127.0.0.1 --port 5000
```

Метка данных лежит в `data/raw.dvc`. Если официальный CSV отличается, проверьте происхождение файлов, затем обновите версию командой `uv run dvc add data/raw`. Общий DVC remote не настроен. Для чистого клона сначала загрузите исходные данные. Когда исходники есть, а кэш пуст, можно пересобрать всё с `uv run dvc repro --force`. Время профилирования и контрольные суммы артефактов могут отличаться на другой машине.

[MLflow](http://127.0.0.1:5000) показывает параметры, хеш train, Git-ревизию, средние и пофолдовые метрики. Команда UI держит терминал занятым. На Windows при запрете записи в системный кэш DVC задайте в PowerShell `$env:DVC_SITE_CACHE_DIR = "$PWD/.dvc/tmp/site-cache"`.

Для другого опыта запустите в отдельной ветке `uv run dvc exp run -S training.hidden=32 train`, затем `uv run dvc exp show`. Сравнивайте качество по CV. Профиль CPU доступен в `artifacts/profile/trace.json`. Сравнивайте замеры на одной машине.

Для контрольного эксперимента выполните `uv run python -m titanic.sweep`. В MLflow появятся три запуска для 8, 16 и 32 скрытых нейронов. Средние accuracy по пяти одинаковым фолдам составили 82,87%, 82,45% и 82,44% соответственно. Разность меньше половины процентного пункта. Эту дополнительную проверку проводили отдельно от основного опыта с заранее заданной шириной 16. Таблица сохранится в `artifacts/capacity.csv`.

## 05 · Релиз и сервис

```powershell
uv run dvc repro
uv run python -m titanic.export --register
uv run python scripts/check_release.py
uv run uvicorn titanic.api:create_app --factory --host 127.0.0.1 --port 8000
```

После экспорта в `artifacts/release` лежат ONNX и метаданные. Псевдоним `candidate` обновляется только командой регистрации или ячейкой блокнота. Классы ONNX и PyTorch проверяются на всех 418 строках. Итоговый `submission.csv` разрешено отправить на Kaggle вручную после проверки. Запрос из второго окна PowerShell можно проверить в [Swagger UI](http://127.0.0.1:8000/docs) или командами ниже.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
$body = @{Pclass=3; Name="Demo, Mr. A"; Sex="male"; Age=34.5; SibSp=0; Parch=0; Fare=7.8292; Embarked="Q"} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body
```

При заданной переменной `API_KEY` передайте заголовок `X-API-Key`. Для контейнерного запуска сначала остановите локальный Uvicorn и проверьте, что входные CSV лежат в `data/raw/`.

```powershell
docker compose up --build
```

Обучение запишет ONNX, метаданные и CSV в общий том. API стартует после завершения обучения. Образ сервиса работает без PyTorch. Вариант с GPU запускается через `docker compose -f compose.yaml -f compose.gpu.yaml up --build` при наличии подходящих драйверов, NVIDIA Container Toolkit и сборки Torch с CUDA.
