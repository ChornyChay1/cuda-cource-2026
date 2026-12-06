# CUDA: четыре узких места и оптимизированное умножение матриц

Нужны NVIDIA GPU, CUDA Toolkit с `nvcc` и GNU Make. Для примера `matmul` также нужны
заголовки и библиотека cuBLAS из CUDA Toolkit. Из корня репозитория:

```bash
make -C examples -j ARCH=sm_75
make -C examples check ARCH=sm_75
```

Замените `sm_75` на архитектуру своей GPU. Бинарники лежат в `examples/build/<ARCH>/`.
Время - медиана пяти серий по десять запусков, делённая на число запусков в серии;
перед замером пять прогревочных запусков. Используются CUDA events. Выделение памяти,
копирование и проверка результата не входят в замер. `PASS` означает совпадение
проверяемых элементов с эталоном, а не достижение порога производительности.

## ALU: когда варп ждёт

После сборки запустите:

```bash
./examples/build/sm_75/alu_saturation
```

Каждый поток повторяет одну операцию: `x = x * scale + increment`. В CUDA
`__fmaf_rn` выполняет это как одну FMA с одним округлением.

1. Сравните **`dependent` и `ilp8` по миллисекундам**. Работы поровну. В `dependent`
   одна переменная `x`: следующая FMA не может начаться, пока нет предыдущего результата.
   В `ilp8` восемь независимых переменных: пока одна ждёт результата, можно обновить другую.
   `ilp4` - промежуточный вариант, чтобы увидеть, даёт ли ещё больший эффект переход к восьми.
2. Сравните **`ilp8` и `many` по GFLOP/s**, а не по миллисекундам. `many` запускает
   то же ядро, но блоков и работы в восемь раз больше. Конвейер почти всегда занят, и
   часть варпов с готовыми инструкциями ждёт своей очереди (`Math Pipe Throttle`).
   Это насыщение ALU, не переполнение числа и не остановка всего GPU.

Чтобы увидеть очередь, а не только время, снимите один счётчик у `ilp8` и `many`:

```bash
for variant in ilp8 many; do
  "${NCU:-ncu}" --launch-count 1 \
    --metrics smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct \
    ./examples/build/sm_75/alu_saturation --profile "$variant"
done
```

Число показывает, какую долю циклов активные варпы ждали свободный математический
конвейер. На RTX 2080 SUPER получилось около 0% для `ilp8` и 38% для `many`.

## Warp divergence: одни считают, другие ждут

```bash
./examples/build/sm_75/warp_divergence
```

Один `if`: тяжёлая ветвь делает **4096 FMA** (`x = x * scale + 1` в цикле), лёгкая -
**одно сложение** (`x += 2`). В обоих запусках ровно половина потоков выполняет тяжёлую ветвь.

- **`uniform`:** половина варпов целиком идёт в тяжёлую ветвь, половина - целиком в лёгкую.
  На каждой инструкции тяжёлого цикла работают все 32 потока тяжёлого варпа.
- **`divergent`:** в каждом варпе 16 потоков идут в тяжёлую ветвь, 16 - в лёгкую.
  На тяжёлых инструкциях активны только 16 потоков; лёгкая половина простаивает.
  Длинный цикл теперь нужен каждому варпу, хотя суммарное число FMA то же.

Сравните время `uniform` и `divergent`: при одинаковой работе потоков `divergent`
выдаёт больше тяжёлых инструкций на уровне варпов.

## Остальные примеры

1. **`global_memory.cu`.** Вход и выход по 64 MiB. В `coalesced` варп читает подряд 32 слова,
   в `strided` загружает их с шагом 32 слова (перестановка внутри плитки 32*32).
   Оба варианта читают каждый элемент ровно один раз и записывают результат coalesced.
   Полезные GB/s учитывают только размер входа и выхода. Число секторов на запрос в L1TEX
   характеризует коалесценцию, а не число чтений DRAM: другие варпы могут повторно
   использовать те же секторы из кэша.
2. **`register_spill.cu`.** Одно ядро с 48 живыми скалярными аккумуляторами (все обращения
   к `acc[]` разворачиваются при компиляции). `register_spill` собирается без лимита,
   `register_spill_r32` - с `--maxrregcount=32`. `ptxas` сообщает spill loads/stores,
   а счётчики L1TEX показывают, что обращения к local memory действительно исполнялись.
   Local memory - адресное пространство потока, а не регистры и не shared memory;
   обращения к ней могут попадать в кэш. Ограничение регистров также может влиять
   на occupancy и машинный код.

## Проверка аппаратными счётчиками

На RTX 2080 SUPER эти метрики доступны в Nsight Compute 2025.4. На другой архитектуре
проверьте имена через `ncu --query-metrics`. При необходимости задайте `NCU` как путь к
исполняемому файлу из полной установки Nsight Compute.

```bash
ncu=${NCU:-ncu}
bin=examples/build/sm_75
profile() {
  local metrics=$1 kernel=$2
  shift 2
  "$ncu" --launch-count 1 -k "regex:$kernel" --metrics "$metrics" "$bin/$1" "${@:2}"
}

alu=sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,sm__sass_thread_inst_executed_op_ffma_pred_on.sum
for v in dependent ilp4 ilp8 many; do profile "$alu" Fp32Fma alu_saturation --profile "$v"; done

warp=smsp__sass_branch_targets_threads_divergent.sum,smsp__average_thread_inst_executed_per_inst_executed.ratio,sm__sass_thread_inst_executed_op_ffma_pred_on.sum
for v in uniform divergent; do profile "$warp" WarpRoute warp_divergence --profile "$v"; done

mem=l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
for v in coalesced strided; do profile "$mem" GlobalLoad global_memory --profile "$v"; done

spill=l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,sm__warps_active.avg.pct_of_peak_sustained_active
for exe in register_spill register_spill_r32; do profile "$spill" KeepLive "$exe" --profile; done
```

Режим `--profile` запускает одно целевое ядро и проверяет результат; время ядра
из профилировщика не смешивается с обычным замером. Реальный условный `BRA` и local
`LDL`/`STL` можно увидеть в выводе `cuobjdump --dump-sass <бинарник>`.

## Результаты на RTX 2080 SUPER (`sm_75`, NVCC 12.4)

| Пример                                      | Время ядра без профилировщика                                     | Подтверждение                                                                                                                                       |
| ------------------------------------------- | ----------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| ALU, `dependent` -> `ilp4` -> `ilp8` -> `many` | 0,337 -> 0,178 -> 0,174 -> 1,324 мс (у `many` в 8 раз больше работы) | 4 777 -> 9 064 -> 9 272 -> 9 731 GFLOP/s; загрузка FMA от sustained peak: 47,53 -> 90,61 -> 89,83 -> 98,67%.                                              |
| Warp, `uniform` -> `divergent`               | 0,098 -> 0,190 мс                                                  | 0 -> 8 192 расходящихся переходов и в среднем 32 -> 16,06 активного потока на инструкцию. Оба запуска выполнили по 536 870 912 FMA на уровне потоков. |
| Global, `coalesced` -> `strided`             | 0,310 -> 0,396 мс                                                  | 4 -> 32 сектора на запрос при одинаковых 524 288 запросах; 432,9 -> 339,3 полезных GB/s.                                                              |
| Spill, обычная -> `r32`                      | 0,047 -> 1,785 мс                                                  | 56 -> 32 регистра на поток; 0 -> 20 086 784 сектора local loads и столько же local stores на запуск.                                                  |

- **ALU:** `Wait` снизился с 72,46% (`dependent`) до 48,23% (`ilp8`) при той же геометрии.
  У `many` загрузка FMA достигла 98,67%, а `Math Pipe Throttle` вырос с 0 до 38,41%:
  варпы действительно ждали доступный конвейер. Это проценты циклов активных варпов, а не
  доля времени, когда весь GPU стоял.
- **Global:** загрузка L1TEX выросла с 18,16% до 90,82% от sustained peak, а пропускная
  способность DRAM, наоборот, снизилась с 90,53% до 53,51% от её пика. Объём чтений DRAM
  изменился мало (67,96 -> 69,87 MB): `strided` упирается в обработку global-запросов,
  а не в восьмикратный рост трафика DRAM.
- **Spill:** `ptxas` показал 0/0 байт spill stores/loads без лимита и 312/312 байт с лимитом
  (статический отчёт компилятора, не объём трафика за запуск). Измеренная occupancy при этом
  выросла с 44,87% до 60,52%; это не отменило потерь от обращений к local memory.

Это измерения одного устройства, не пороги для других GPU или версий компилятора.

## Умножение матриц: как выглядит быстрый случай

[`matmul.cu`](matmul.cu) вычисляет `C = A * B` для плотных квадратных матриц FP32
в построчном порядке, без Tensor Cores. Это учебное ядро для размеров, кратных 128;
программа запускает только фиксированные размеры и не обрабатывает неполные плитки.

```bash
make -C examples -j ARCH=sm_75
./examples/build/sm_75/matmul --check  # 128*128 и 256*256, полная сверка с CPU
./examples/build/sm_75/matmul          # 4096*4096, полная сверка и сравнение скорости с cuBLAS
```

Блок вычисляет плитку `C` размером 128*128, загружая очередные части `A` и `B` из
global memory выровненными векторами `float4`. Потоки повторно используют эти данные
из shared memory; каждый держит 64 независимых результата в регистрах и записывает
их только после завершения суммы по `K`. Транспонирование и перестановка строк `A`
в shared позволяют читать её векторами и не конфликтовать при загрузке плитки.

Обычный запуск сравнивает время собственного ядра с `cublasSgemm` в режиме
`CUBLAS_PEDANTIC_MATH`. Входы - разные псевдослучайные малые целые, поэтому суммы
представимы в FP32 точно и результаты можно сравнивать без допуска. В производительности
`2N^3 / время` одна FMA считается за два FLOP.

### Как снять метрики GEMM

`--profile` запускает ровно одно собственное ядро для размера 4096 и проверяет четыре
угла результата на CPU. Время берите из обычного запуска, не из профилировщика.

```bash
metrics=$(paste -sd, <<'METRICS'
sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed
sm__warps_active.avg.pct_of_peak_sustained_active
smsp__warp_issue_stalled_barrier_per_warp_active.pct
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
smsp__sass_branch_targets_threads_divergent.sum
smsp__average_thread_inst_executed_per_inst_executed.ratio
l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio
l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_st.ratio
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum
l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum
dram__bytes_read.sum
dram__bytes_write.sum
dram__throughput.avg.pct_of_peak_sustained_elapsed
METRICS
)
"${NCU:-ncu}" --launch-count 1 -k Matmul --metrics "$metrics" \
  ./examples/build/sm_75/matmul --profile
```

### Результат GEMM на RTX 2080 SUPER

Матрицы 4096*4096, NVCC 12.4, Nsight Compute 2025.4. Собственное ядро: **14,177 мс,
9,69 TFLOP/s**. cuBLAS FP32: **12,671 мс, 10,85 TFLOP/s**. Это около **89% скорости cuBLAS**.

| Где смотреть | Что получилось |
| --- | --- |
| FP32 FMA | **84,70%** от устойчивого пика конвейера. |
| Warp divergence | **0** расходящихся переходов; **32** активных потока на инструкцию в среднем. |
| Global memory | **15,97 / 16** сектора на запрос загрузки / записи. Для варпа, который читает или пишет `float4` на поток, идеал - **16 секторов по 32 байта**. |
| Shared memory | **0** конфликтов банков на чтение и запись. |
| Register spill | **128** регистров на поток, **0** spill loads/stores по `ptxas` и **0** секторов local memory на чтение и запись. |
| DRAM | **20,08%** от устойчивого пика; 1,53 GB прочитано и 67,40 MB записано. |
| Occupancy и ожидание | **48,90%** активных варпов от максимума; **5,72%** циклов ожидания барьера, **7,06%** ожидания данных (`Long Scoreboard`). |

Здесь не нужно стремиться к 100% DRAM или occupancy. Несколько независимых аккумуляторов
на поток держат FMA занятым, даже когда на SM помещается только два блока. Coalesced-доступы
не означают минимальный объём DRAM: разные блоки повторно читают плитки. До уровня cuBLAS
остаётся запас в подаче данных к конвейеру и в уменьшении накладных расходов между плитками.
