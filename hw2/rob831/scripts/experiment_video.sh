#!/bin/bash

uv run python rob831/scripts/run_hw2.py --env_name HalfCheetah-v4 --ep_len 150 \
--discount 0.95 -n 1000 -l 3 -s 32 -b 25000 -lr 0.02 -rtg --nn_baseline \
--exp_name video_collect -ngpu --video_log_freq 100 --gae_lambda 0.99

echo "All runs completed.