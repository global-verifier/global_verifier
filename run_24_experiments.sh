#!/bin/bash

# 运行 24 个实验: 4 success_rates x 6 alphas

for sr in 0.9 0.8 0.7 0.6; do
    for alpha in 5 10 25 50 75 100; do
        echo "Starting: SR=$sr, Alpha=$alpha"
        nohup python run_frozenlake_cli.py \
            --use-memory true \
            --model-name gpt-4o \
            --memory-env vanilla \
            --use-global-verifier true \
            --alpha $alpha \
            --success-rate $sr \
            > nohup_sr${sr}_alpha${alpha}.out 2>&1 &
        echo "  PID=$!"
        sleep 1  # 稍微错开启动时间
    done
done

echo "All 24 experiments started!"
