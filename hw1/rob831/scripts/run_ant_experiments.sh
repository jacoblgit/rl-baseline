#!/bin/bash

# note to grader: written by google gemini
# This script runs the Ant-v2 behavioral cloning experiment 5 times,
# sweeping through a predefined list of learning rates.
# It filters the output to capture only the average and standard
# deviation of the evaluation return, and appends the results
# to a single log file.

# Define the single log file where all results will be saved.
LOG_FILE="ant_lr_sweep_results.log"

# Define the learning rates you want to test.
LEARNING_RATES=(0.01 0.005 0.001 0.0005 0.0001)

echo "Starting Ant-v2 learning rate sweep..."
echo "Results will be saved to $LOG_FILE"
echo "===================================="

# Clear the log file before starting the experiments to ensure a clean run.
> "$LOG_FILE"

# Loop through each learning rate in the array.
for lr in "${LEARNING_RATES[@]}"
do
  echo "RUNNING: learning_rate = $lr"

  # Create a header for this run in the log file.
  echo "--- Results for learning_rate: $lr ---" >> "$LOG_FILE"

  # Execute the python script with the current learning rate.
  # The output is piped to 'grep' to filter for the desired lines.
  # The filtered output is then appended (>>) to the single log file.
  uv run rob831/scripts/run_hw1.py \
    --expert_policy_file rob831/policies/experts/Ant.pkl \
    --env_name Ant-v2 --exp_name "bc_ant_lr_$lr" \
    --n_iter 1 \
    --expert_data rob831/expert_data/expert_data_Ant-v2.pkl \
    --n_layers 5 \
    --learning_rate "$lr" \
    --video_log_freq -1 \
    --no_gpu \
    --ep_len 1000 \
    --eval_batch_size 5000 | grep -E "Eval_AverageReturn|Eval_StdReturn" >> "$LOG_FILE"

  # Add a blank line to the log file for better readability between runs.
  echo "" >> "$LOG_FILE"
done

echo "===================================="
echo "All experiments finished."
echo "Final results are in $LOG_FILE"