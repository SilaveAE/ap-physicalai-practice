# Практика 2: PandaPickCube — исследование параметров обучения

## Описание
Практическая работа по курсу Physical AI (Яндекс Практикум). Исследование влияния параметров обучения PPO на задачу PandaPickCube (MuJoCo Playground).

## Стек
- playground==0.2.0
- rsl-rl-lib==6.1.0
- mujoco==3.7.0, mujoco-mjx==3.7.0
- jax==0.12.2
- Бэкенд: MJX (impl="jax")
- GPU: Tesla T4 (Colab)

## Запуск
1. Откройте `train.ipynb` в Google Colab
2. Runtime → Change runtime type → GPU
3. Выполните ячейки по порядку
4. Для каждого запуска меняйте параметры в секции 4 (NUM_ENVS, EXP_NAME, веса наград, INIT_NOISE_STD)
5. После обучения выполните ячейку оценки (график + SR + запись в results.csv)

## Структура
- `train.ipynb` — ноутбук с обучением и оценкой
- `report.md` — гипотезы, таблица результатов, выводы
- `results.csv` — сводная таблица всех запусков
- `results/` — артефакты каждого запуска (config.json, env_config.json, reward_curve.png, model_1000.pt)

## Итоговая таблица

| # | Запуск | Изменение | reward_norm | SR | dist, мм | eval_return | Время, мин |
|---|---|---|---|---|---|---|---|
| 1 | baseline | — | 0.766 | 1.0 | 5.4 | 1478.7 | 61.4 |
| 2 | envs_2048 | NUM_ENVS 4096→2048 | 0.768 | 1.0 | 6.9 | 1464.9 | **35.0** |
| 3 | box_target×2 | box_target 8→16 | 0.703 | 1.0 | 5.6 | 2161.5* | 61.4+RESUME |
| 4 | qpos×5 | robot_target_qpos 0.3→1.5 | 0.737 | 1.0 | **5.0** | 1543.8* | 62.1 |
| 5 | std_0.5 | INIT_NOISE_STD 1.0→0.5 | 0.765 | 1.0 | 5.6 | 1481.2 | 62.2 |

\* у запусков 3 и 4 eval_return в абсолютной шкале несопоставим с baseline (разные Σscale) — смотри только на reward_norm и dist.

## Автор
Еряшев Алексей Дмитриевич, МАИ, группа М8О-412Б-23
