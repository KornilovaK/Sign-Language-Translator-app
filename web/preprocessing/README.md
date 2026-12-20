# Подготовка выборок

slovo_data читает манифест и блоки признаков, full_slovo_features строит признаки и аугментации, optimize_groups распределяет исполнителей. В переносимом комплекте только модули для чтения уже подготовленных данных. В репозитории для пересборки открывай notebooks/prepare_slovo.ipynb. Скрипты prepare_full_slovo и finalize_slovo_manifest относятся к первичному сбору и могут перезаписать манифест.

## Балансировка по аккаунтам

В web по умолчанию остаётся v1. Для повторения v2 нужны исходные 68 блоков, manifest.json и annotations.csv из авторского набора Kaggle kapitanov/slovo, сохранённый как data/slovo-full-study/author_annotations.csv. Сначала запусти `python -m preprocessing.balanced_split` без переменной SLOVO_SPLIT. Скрипт сверяет каждую запись, ищет допустимое назначение ID через scipy.optimize.milp и улучшает его локальными перестановками. Лимит 225 клипов в val/test — выбранный компромисс. Сохранённые JSON фиксируют разбиение, повторный поиск с другой версией решателя может дать иное назначение. Не меняй их без пересборки массивов.

Команды для Linux из web. Первую выполняй только при пересборке.

```bash
SLOVO_SPLIT=v2 python -c "from preprocessing.slovo_data import read,split,prepare; prepare(*split(read()))"
SLOVO_SPLIT=v2 python -m training.train_slovo --run cnn_v2 --model cnn
SLOVO_SPLIT=v2 python -m training.evaluate_slovo --run cnn_v2 --check-val
SLOVO_SPLIT=v2 python -m transfer.pack_slovo ../../Slovo-RTX5070-v2
```

В экспортированной папке уже установлена выбранная версия. Для сравнения обучай все архитектуры с нуля на одной версии. Новая проверочная выборка содержит часть прежних обучающих записей. Статистика и аугментация пересчитываются заново. ID обозначает аккаунт пользователя. Личность по видео не проверялась.
