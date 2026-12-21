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

## 06 · Доставка и проверка сервиса

### GitHub Actions

| Событие | Что происходит | Какие свидетельства остаются |
|---|---|---|
| Push в `step/**`, `develop`, PR | Python 3.13, Linux и Windows, Ruff, ty, pytest, Helm, Compose, проверка Dockerfile и импорт DAG | Два файла coverage.xml в артефактах Actions. Порог для пакета titanic — 75% |
| Push в `main` | Дополнительно обучение, сверка всех прогнозов, сборка образа и установка в отдельный kind | Артефакт ONNX, журнал Helm, проверки HPA и сохранности модели |
| Push тега вида `v1.2.3` | После тех же проверок передаётся проверенный образ в GitHub Container Registry | Два тега образа, по версии и по SHA коммита |

В [workflow](.github/workflows/ci.yml) право записи пакетов выделено только заданию публикации. Обычный push в main не публикует образ. Для релиза проекту нужен доступ на запись пакетов в GHCR. Перед выпуском проверьте допустимость публикации модели. Кластер kind существует только во время запуска Actions. Внешняя рабочая среда не меняется.

### Проверка без Docker

```powershell
uv run ruff check .
uv run ruff format --check .
uv run ty check src tests airflow scripts
uv run pytest -q --cov=titanic --cov-report=term-missing --cov-report=xml --cov-fail-under=75
helm lint helm/titanic --strict
uv run python scripts/check_release.py
```

Для всех тестов нужен Helm 3. Без Helm четыре проверки чарта будут пропущены. Последняя команда ожидает результаты экспорта. Она проверяет колонки, порядок ID, бинарность прогнозов, расхождение логитов и ответы API по всем 418 строкам. Отдельно проверяется, что доля верных ответов на отложенных данных не ниже простого правила. Проверяйте этот критерий после выбора модели по CV.

### Kubernetes и Helm

Чарт [helm/titanic](helm/titanic) создаёт Deployment, Service, ConfigMap, Secret, PVC, HPA и тестовый Pod. Конфигурация по умолчанию рассчитана на одноузловой kind с динамическим созданием томов.

| Объект | Поведение |
|---|---|
| HPA | От 2 до 5 реплик при целевой загрузке CPU 70% от запроса 100m. Пока HPA включён, Deployment не фиксирует число реплик |
| ConfigMap | Задаёт каталог модели для контейнера API |
| Secret | На первой установке генерируется ключ. При обновлении используется существующее значение через lookup. Можно передать имя своего Secret в existingSecret |
| PVC | Том 1 GiB в режиме ReadWriteOnce. Контейнер инициализации один раз устанавливает пару ONNX и metadata.json для каждого имени и тега образа. API монтирует том только для чтения |
| ResourceQuota | Включается параметром quota=true для отдельного пространства имён |
| Пробы и тест | Readiness и liveness обращаются к /health. Helm test проверяет запрос к /predict с ключом из Secret |

Сначала выполните экспорт. Сборке нужен каталог `artifacts/release/`. Используйте новый неизменяемый тег для каждой версии образа. При запуске из PowerShell выполните из корня проекта следующие команды в тестовом окружении.

```powershell
docker build -f Dockerfile.serve --build-arg RELEASE_DIR=artifacts/release -t titanic-api:v1 .
kind create cluster --name titanic
kind load docker-image titanic-api:v1 --name titanic
python scripts/verify_kind.py titanic v1 --scale-test
kubectl --context kind-titanic -n titanic get deployment,service,hpa,pvc,resourcequota
```

Скрипт проверяет имя кластера через kind, устанавливает Metrics Server, выполняет Helm upgrade с ожиданием готовности, запускает Helm test, проверяет активность HPA и перезапускает реплики. Затем он сравнивает имя тома и время записи модели, повторяет запросы. Опция `--scale-test` на 60 секунд запускает локальный пакетный инференс внутри одного Pod и ожидает роста числа реплик относительно минимума. Для наблюдения откройте второй терминал и выполните `kubectl --context kind-titanic -n titanic get hpa -w`.

Скрипт предназначен для одноразового учебного кластера. В этом кластере Metrics Server запускается с послаблением проверки сертификата локального kubelet. Для постоянной среды используйте штатный Metrics Server с доверенными сертификатами. Для многоузловой конфигурации выберите поддерживаемое хранилище с ReadWriteMany или отключите PVC через `--set persistence.enabled=false`. При `--set existingClaim=NAME` в корне готового тома уже должны быть оба файла. Внешние ресурсы чарт не создаёт и не перезаписывает.

Для ручной проверки используйте `helm test titanic --kube-context kind-titanic -n titanic --logs`. История и возврат к предыдущей версии после обновления доступны через `helm history titanic --kube-context kind-titanic -n titanic` и `helm rollback titanic 0 --kube-context kind-titanic -n titanic --wait`. Не публикуйте вывод рендеринга Secret.

### Два процесса Airflow

```powershell
docker compose -f compose.yaml -f compose.airflow.yaml up --build
```

В [Airflow](http://127.0.0.1:8080) откройте журналы standalone для входа. Оба DAG изначально приостановлены. Их можно запустить вручную или включить расписание. Оба допускают две повторные попытки с интервалом две минуты.

- `titanic_input_audit` считывает заголовок и число строк, через XCom передаёт агрегаты, проверяет 418 уникальных идентификаторов, пишет доли пропусков возраста и тарифа.
- `titanic_parity` сверяет десять прогнозов запущенного API с пакетным CSV из общего тома. Это проверка согласованности. Для измерения точности нужны метки.

## Ответственность команды

| Участник | Что объясняет при защите | ДЗ |
|---|---|---|
| 1 | Источник, схема CSV, окружение uv, Git, разделение выборок | 1–3 |
| 2 | Признаки, защита от утечки, pytest, Hypothesis и параметризация | 3–4 |
| 3 | PyTorch, CV, F1, ошибки и финальное обучение | 4–6 |
| 4 | DVC, три запуска MLflow и профиль CPU | 3, 5–7 |
| 5 | ONNX, Model Registry, API, проверка 418 строк и контейнеры | 7–10 |
| 6 | CI/CD, HPA, Secret, PVC, Helm, Airflow и критерии релиза | 11–15 |
