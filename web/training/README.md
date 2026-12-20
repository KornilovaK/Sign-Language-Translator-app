# Обучение и оценка

Из корня комплекта запусти `python -m training.train_slovo --model stgcn --run stgcn01 --device cuda`. Для TCN выбери --model tcn и другое имя. benchmark_slovo измеряет скорость. evaluate_slovo загружает best.pt, флаг --check-val выбирает валидацию. slovo_runtime читает массивы и считает метрики.
