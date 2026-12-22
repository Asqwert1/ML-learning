\# Система анализа вероятности повторной госпитализации пациентов



\## Установка и подготовка окружения

1\. Установите Python 3.10+ и создайте виртуальное окружение:

&#x20;  `python -m venv .venv`

2\. Активируйте окружение и установите зависимости:

&#x20;  `pip install -r requirements.txt`

3\. Поместите 5 исходных CSV-файлов датасета в `data/raw/`.



\## Основные команды запуска

\- Подготовка данных и разбиение на порции: `python src/split_batches.py`

\- Статистические тесты и графики EDA: `python src/eda.py`

\- Обучение базовой модели v1: `python src/train.py`

\- Оценка, порог и проверки качества: `python src/evaluate.py`

\- Пакетная обработка новой порции: `python src/process\_batch.py data/incoming/batch\_01.csv`

\- Запуск панели показателей: `streamlit run app/dashboard.py`

\- Запуск REST API: `uvicorn app.api:app --port 8000`

\- Переобучение и откат модели: `python src/retrain.py` / `python src/retrain.py --rollback`

\- Автоматические тесты: `pytest tests/test\_system.py`

