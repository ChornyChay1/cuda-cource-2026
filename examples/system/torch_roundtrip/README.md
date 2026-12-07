# PyTorch: цена повторной передачи тензора

В трёх режимах одна и та же операция `x = x * 0.99 + 0.01` повторяется над всем тензором `float32`. Исходные данные и результат находятся на CPU. Режимы отличаются только местом вычисления и передачами:

- `cpu` — всё вычисление на CPU без CUDA;
- `roundtrip` — на каждой итерации весь тензор передаётся на GPU, вычисляется и возвращается на CPU;
- `resident` — тензор передаётся на GPU один раз, все итерации выполняются там, затем результат возвращается на CPU.

Это небольшой пример eager PyTorch, не модель и не оптимальный способ реализовать такую формулу. Умножение и сложение представлены отдельными операциями: не предполагай, что им соответствует ровно одно ядро CUDA. Число копий на временной шкале смотри в выбранном диапазоне измерения, а не во всей трассе: в ней есть ещё прогрев и инициализация.

## Окружение

Примеру нужны Python, PyTorch и, для команды с pytest, pytest. Проверено на Quadro RTX 6000: Python 3.12.14, PyTorch 2.11.0 (CUDA 13.0 в сборке), драйвер 590.48.01; все 12 тестов, включая реальные CUDA-режимы, прошли без пропусков. CPU-режим по-прежнему работает без GPU. Не устанавливай пакеты в общее окружение кластера. Например, из корня репозитория создай отдельное виртуальное окружение вне него:

```bash
python3 -m venv /tmp/torch-roundtrip-venv
source /tmp/torch-roundtrip-venv/bin/activate
python -m pip install --upgrade pip
```

Далее выбери сборку под свою платформу. Для CPU, например:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install pytest
```

Для NVIDIA GPU возьми команду установки CUDA-сборки под свою ОС и совместимую конфигурацию из [официального селектора PyTorch](https://pytorch.org/get-started/locally/), затем установи `pytest` в то же виртуальное окружение. Не заменяй системные пакеты и не предполагай, что CPU-сборка поддерживает CUDA. `requirements.txt` перечисляет зависимости, но не выбирает CPU- или CUDA-сборку. Файлы PyTorch могут быть большими; установка не запускается автоматически.

Проверь выбранную версию и доступность GPU:

```bash
python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA в сборке:", torch.version.cuda); print("CUDA доступна:", torch.cuda.is_available())'
```

`--help` работает даже без PyTorch и NVIDIA. Явные режимы CUDA при недоступном CUDA завершаются с ненулевым кодом и сообщением об ошибке.

## Запуск и проверка

Все команды ниже выполняются из корня репозитория в подготовленном окружении:

```bash
python examples/system/torch_roundtrip/example.py --help
python -m pytest examples/system/torch_roundtrip/test_example.py -q
python examples/system/torch_roundtrip/example.py --mode cpu --size 1048576 --iterations 20
python examples/system/torch_roundtrip/example.py --mode roundtrip --size 1048576 --iterations 20
python examples/system/torch_roundtrip/example.py --mode resident --size 1048576 --iterations 20
```

На машине без GPU тест реальных CUDA-режимов пропускается: это **не** проверка GPU. Для проверки GPU выполни тот же набор команд в CUDA-окружении и убедись, что CUDA-тест не пропущен. Тест без PyTorch использует заглушки для проверки интерфейса и порядка передач; он не заменяет запуск с PyTorch.

Обычный запуск прогревает выбранный режим и отдельно измеряет полное время от начала вычислений до возвращения результата на CPU с синхронизацией CUDA на границах. Время включает нужные копии и накладные расходы Python/PyTorch, но не включает прогрев, подготовку входа и полную сверку. Затем все элементы результата сравниваются с CPU-эталоном с `rtol=1e-5`, `atol=1e-6`; ошибка сверки даёт ненулевой код. Это время всего вызова, а не сумма длительностей ядер. Не сравнивай его с временем запуска под профилировщиком и не ожидай универсального соотношения времени CPU и GPU.

## Nsight Systems на GPU

Сначала выполни обычные запуски выше без профилировщика. Для отдельных трасс включи NVTX-флаг: он отмечает только измеряемый вызов диапазоном `measured_roundtrip` или `measured_resident`, включая завершающую синхронизацию. Без `--nvtx` дополнительной разметки нет. Флаг добавляет собственные накладные расходы, а измерение под `nsys` искажено трассировкой и не заменяет обычный замер.

```bash
nsys profile --trace=cuda,nvtx -o roundtrip python examples/system/torch_roundtrip/example.py --mode roundtrip --size 1048576 --iterations 20 --nvtx
nsys profile --trace=cuda,nvtx -o resident python examples/system/torch_roundtrip/example.py --mode resident --size 1048576 --iterations 20 --nvtx
nsys stats --report cuda_gpu_trace roundtrip.nsys-rep
nsys stats --report cuda_gpu_trace resident.nsys-rep
```

Открой обе трассы, найди соответствующий диапазон NVTX и сопоставь вызовы CPU/CUDA API с копиями H2D, ядрами и копиями D2H. У `roundtrip` ищи повторяющиеся пары передач, у `resident` — передачу входа и возврат результата по одному разу. Проверяй эту гипотезу по реальной трассе, не подставляя заранее придуманные времена. Отдельно различай длительность каждого ядра и полное время вызова: между ними есть копии, вызовы API и другие накладные расходы.
