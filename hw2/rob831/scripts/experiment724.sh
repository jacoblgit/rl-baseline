#!/bin/bash
# written by Google Gemini

# Define arrays for b and r values
b_values=(15000 35000 55000)
r_values=(0.005 0.01 0.02)

# Loop through each combination of b and r
for b in "${b_values[@]}"; do
  for r in "${r_values[@]}"; do
    echo "Running with b=$b and r=$r"
    uv run rob831/scripts/run_hw2.py \
      --env_name HalfCheetah-v4 \
      --ep_len 150 \
      --discount 0.95 \
      -n 100 \
      -l 2 \
      -s 32 \
      -b "$b" \
      -lr "$r" \
      -rtg \
      --nn_baseline \
      --exp_name "q4_search_b${b}_lr${r}_rtg_nnbaseline" \
      -ngpu
    echo "Finished run for b=$b and r=$r"
    echo "----------------------------------------"
  done
done

echo "All runs completed."