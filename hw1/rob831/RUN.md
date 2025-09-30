Run the following scripts/commands to get results for the given problem:
note: I used python project manager uv. all `uv run` commands can be replaced with a `python3` command, given the properly setup venv.


# Behavior Cloning
## Part 2
python3 rob831/scripts/evaluate_expert.py

## Part 3
uv run rob831/scripts/run_hw1.py \
--expert_policy_file rob831/policies/experts/Ant.pkl \
--env_name Ant-v2 --exp_name bc_ant --n_iter 1 \
--expert_data rob831/expert_data/expert_data_Ant-v2.pkl \
--learning_rate 4e-3 --n_layers 5 --video_log_freq -1 \
--no_gpu \
--ep_len 1000 \
--eval_batch_size 5000

uv run rob831/scripts/run_hw1.py \
--expert_policy_file rob831/policies/experts/Humanoid.pkl \
--env_name Humanoid-v2 --exp_name bc_humanoid --n_iter 1 \
--expert_data rob831/expert_data/expert_data_Humanoid-v2.pkl \
--learning_rate 4e-3 --n_layers 5 --video_log_freq -1 \
--no_gpu \
--ep_len 1000 \
--eval_batch_size 5000

## Part 4
./rob831/scripts/run_ant_experiments.sh

# DAgger
uv run rob831/scripts/run_hw1.py \
--expert_policy_file rob831/policies/experts/Ant.pkl \
--env_name Ant-v2 --exp_name dagger_ant --n_iter 8 \
--do_dagger --expert_data rob831/expert_data/expert_data_Ant-v2.pkl \
--n_layers 5 --video_log_freq -1 \
--no_gpu \
--ep_len 1000 \
--eval_batch_size 5000

uv run rob831/scripts/run_hw1.py \
--expert_policy_file rob831/policies/experts/Humanoid.pkl \
--env_name Humanoid-v2 --exp_name bc_humanoid --n_iter 8 \
--do_dagger --expert_data rob831/expert_data/expert_data_Humanoid-v2.pkl \
--n_layers 5 --video_log_freq -1 \
--no_gpu \
--ep_len 1000 \
--eval_batch_size 5000