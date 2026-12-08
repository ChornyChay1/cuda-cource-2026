# Сравнение батчей 16 и 32

Входной файл `data/train.txt` содержит 47 точек. Для каждого размера батча
выполнено пять прогонов по 300 эпох. Время обучения измерено за 299 эпох
после первой эпохи прогрева. Полное время включает запуск процесса,
инициализацию CUDA и запись чекпоинта.

| Батч | Обновлений за 299 эпох | Медиана полного времени, мс | Медиана времени обучения, мс | Медиана времени на шаг, мкс |
|---:|---:|---:|---:|---:|
| 16 | 897 | 559,913 | 67,407 | 75,148 |
| 32 | 598 | 548,221 | 46,730 | 78,143 |

Батч 32 сократил время обучения на 30,7%, а полное время запуска на 2,1%.
Один шаг стал примерно на 4% дольше. За эпоху батч 32 требовал двух
обновлений, а батч 16 — трёх. Для оценки выигрыша от объединения SGD
понадобится замер сборки до этой правки с тем же батчем 32.

## Вывод замера

```text
input=data/train.txt epochs=300 warmup_epochs=1
run=1 batch=16 timed_steps=897 full_ms=581.037 training_ms=67.407
run=1 batch=32 timed_steps=598 full_ms=541.593 training_ms=46.902
run=2 batch=16 timed_steps=897 full_ms=559.464 training_ms=67.817
run=2 batch=32 timed_steps=598 full_ms=542.787 training_ms=46.730
run=3 batch=16 timed_steps=897 full_ms=559.913 training_ms=67.055
run=3 batch=32 timed_steps=598 full_ms=548.458 training_ms=48.414
run=4 batch=16 timed_steps=897 full_ms=556.256 training_ms=67.053
run=4 batch=32 timed_steps=598 full_ms=581.548 training_ms=46.187
run=5 batch=16 timed_steps=897 full_ms=576.315 training_ms=70.219
run=5 batch=32 timed_steps=598 full_ms=548.221 training_ms=45.944

 batch   median full (ms)   median training (ms)   median step (us)
    16            559.913                 67.407             75.148
    32            548.221                 46.730             78.143
```
