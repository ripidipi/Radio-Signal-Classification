# Radio Signal Classification 

Небольшой учебный проект: нейронная сеть для классификации радиомодуляций на основе набора RadioML. Проект включает загрузку из HDF5-датасета, класс `Dataset` для PyTorch с аугментациями IQ-сигнала, модель `SOTAClassifier`, кастомные функции потерь, скрипты обучения, оценки и визуализации.

> Язык: Python 3.8+ (рекомендуется 3.10)

---

## Структура репозитория

* `loader.py` — загрузка данных / функции `get_dataloaders` и класс `RadioMLH5Dataset`.
* `model.py` — реализация `SOTAClassifier`.
* `losses.py` — `LabelSmoothingCrossEntropy`, `FocalLoss`, `SuperLoss`, `HybridLoss`.
* `save.py` — утилиты сохранения/загрузки чекпоинтов (`save_checkpoint`, `load_checkpoint`).
* `train.py` — основной скрипт обучения.
* `eval_demo.py` — скрипты для демо и вычисления метрик (run\_demo / run\_metrics).
* `utils.py` — визуализации, печать заголовков, сохранение графиков.
* `requirements.txt` — зависимости.

---

## Быстрый старт

1. Клонируйте репозиторий:

```bash
git clone <this-repo.git>
cd <this-repo>
```

2. Установите зависимости:

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
.\.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

---

## Подготовка данных

Ожидается HDF5-файл в формате RadioML (`GOLD_XYZ_OSC... .hdf5`). По умолчанию путь в коде —
`data/raw/radioml2018/versions/2/GOLD_XYZ_OSC.0001_1024.hdf5`.

* Если файла нет, в проекте есть вызов `kagglehub.dataset_download("pinxau1000/radioml2018")` в `download()` — он скачивает датасет (при наличии `kagglehub` и настроенных учётных данных).
* Можно положить HDF5 вручную в указанный путь или изменить путь в аргументах/константах.

Структура HDF5, на которую ориентирован код:

* `X` — массив формы `(N, 1024, 2)` или `(N, 2, 1024)`.
* `Y` — one-hot метки `(N, num_classes)`.
* `Z` — SNR значения `(N,)` или `(N,1)`.

---

## DataLoader и аугментации

В `loader.py` реализован `RadioMLH5Dataset`:

* Разделение `train/val` выполняется `StratifiedShuffleSplit` (контролируется `val_fraction`, `random_seed`).
* `__getitem__` возвращает кортеж из: `iq_raw, iq_aug, const, snr_tensor, label_tensor` где

  * `iq_raw` — оригинальный IQ,
  * `iq_aug` — аугментированный IQ, применяемый к обучению,
  * `const` — двумерная гистограмма через `compute_constellation`,
  * `snr_tensor` — SNR в виде `[batch,1]`,
  * `label_tensor` — целевое значение.

Аугментации реализованы в `augment_iq(x, snr)`:

* случайный фазовый сдвиг, частотный дрейф, циклический сдвиг, масштабирование,
* добавление шумовой компоненты, maskout,
* уровень шума зависит от SNR,
* возвращается массив формы `(2, L)`.

`compute_constellation` строит 2D-гистограмму I/Q (`bins=64` по умолчанию) и возвращает `1x64x64`.

---

## Модель

`SOTAClassifier` — двухветвевой 1D-Res-like бэкбон с `EnhancedResBlock` + отдельные MLP для признаков созвездия и SNR. Итоговые фичи конкатенируются и проходят через классификатор.

Ключевые размеры/настройки:

* Входы `iq1` и `iq2` с shape `(B, 2, 1024)`.
* `const` подается как вектор `64*64`.
* `snr` — `(B,1)`.
* Выход — логиты размера `num_classes`.

---

## Потери

`losses.py` содержит:

* `LabelSmoothingCrossEntropy` (label smoothing),
* `FocalLoss` (focusing),
* `SuperLoss` (адаптивные температуры на классах),
* `HybridLoss` — взвешенное сочетание `FocalLoss` и `LabelSmoothing`.

По умолчанию в тренере используется `HybridLoss(alpha=0.25, gamma=2.0, smoothing=0.1)`.

---

## Обучение

Запуск:

```bash
python train.py --epochs 100 --batch 512 --lr 1e-3 --mixup 0.4
```

Основные моменты:

* Используется `AdamW`, OneCycleLR планировщик (`OneCycleLR`) — total\_steps = epochs \* len(train\_loader).
* Поддержка mixup (функция `mixup_data`).
* Поддержка AMP (параметр `--no_amp` выключает AMP).
* Сохранение лучшей модели в `checkpoints/best.pth`.
* Ранний стоп по `patience=10` эпох при отсутствии улучшения.

Рекомендуемые гиперпараметры для начала:

* `batch` 256–512,
* `lr` в районе 1e-3,
* `mixup` 0.2–0.5,
* `epochs` 50–200.

---

## Оценка и демо

Примеры команд:

```bash
# Запуск демо (визуализация случайных выборок и предсказаний)
python eval_demo.py --checkpoint checkpoints/best.pth --demo --samples 10

# Запуск метрик (сохранение confusion matrix и metrics.json)
python eval_demo.py --checkpoint checkpoints/best.pth --metrics
```
