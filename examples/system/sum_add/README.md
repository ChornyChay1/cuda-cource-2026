# `sumAdd`: сложение массивов на CUDA

Выделяем через `cudaMalloc` три буфера. Копируем два входных массива на GPU,
один раз запускаем `sumAdd`, ждём завершения ядра через
`cudaDeviceSynchronize()` и копируем результат обратно. CPU сверяет все
1 000 003 элемента. Последний блок неполный: проверка `i < count` не даёт
лишним потокам обратиться за границы массивов.

Из каталога с `example.cu`:

```bash
nvcc -std=c++17 -O2 -lineinfo -arch=sm_75 example.cu -o sum_add
./sum_add
```

`sm_75` подходит для Quadro RTX 6000. Для другой карты может понадобиться
другой флаг `-arch`.

```text
PASS: checked 1000003 elements, c[0] = 0, c[1000002] = 3000006
```

Чтобы увидеть выделение памяти, копии и запуск ядра в Nsight Systems:

```bash
TMPDIR="$PWD" nsys profile --trace=cuda --sample=none --cpuctxsw=none -o sum_add ./sum_add
```

Открываем `sum_add.nsys-rep`. На дорожке CUDA API можно найти
`cudaDeviceSynchronize`, а на дорожке GPU — две копии с CPU на GPU,
одно ядро `sumAdd` и копию результата обратно на CPU.
