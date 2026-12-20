# Аудит данных

audit_full_slovo проверяет метки и пропуски. compare_glosses сравнивает пары движений, view_slovo_pair показывает скелеты. Отчёты сохраняются в data/slovo-full-study. Для запуска из web используй `python -m analysis.compare_glosses` после аудита.

## Анализ валидации

Из web запусти `python -m analysis.validation_report --run cnn01`. Нужны best.pt, best_val.json, события TensorBoard и prepared. Отчёт в data/slovo-full-study/runs/cnn01/analysis содержит report.md, графики, predictions.json и confusion.npz с массивами labels и counts. Строка — цель, столбец — ответ. Матрица frequent.png показывает только выбранные классы. Метрики по исполнителям в таблицах исключают no_event. Для TCN и ST-GCN замени имя запуска.
