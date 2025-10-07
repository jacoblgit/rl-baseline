# Instructions for running my Code

# Env Setup
I used python project manager uv. 
`uv python pin 3.10`
`uv init`
`uv venv`
`uv add -r requirements.txt`

# Running Python Scripts
all `uv run` commands can be replaced with a `python3` command, given the properly setup venv.
visualize: uv run python -m tensorboard.main --logdir data

## Experiment 1
uv run rob831/scripts/run_hw2.py --env_name CartPole-v0 -n 150 -b 1500 -dsa --exp_name q1_sb_no_rtg_dsa -ngpu
uv run rob831/scripts/run_hw2.py --env_name CartPole-v0 -n 150 -b 1500 -rtg -dsa --exp_name q1_sb_rtg_dsa -ngpu
uv run rob831/scripts/run_hw2.py --env_name CartPole-v0 -n 150 -b 1500 -rtg --exp_name q1_sb_rtg_na -ngpu
uv run rob831/scripts/run_hw2.py --env_name CartPole-v0 -n 150 -b 6000 -dsa --exp_name q1_lb_no_rtg_dsa -ngpu
uv run rob831/scripts/run_hw2.py --env_name CartPole-v0 -n 150 -b 6000 -rtg -dsa --exp_name q1_lb_rtg_dsa -ngpu
uv run rob831/scripts/run_hw2.py --env_name CartPole-v0 -n 150 -b 6000 -rtg --exp_name q1_lb_rtg_na -ngpu

## Experiment 2
uv run rob831/scripts/run_hw2.py --env_name InvertedPendulum-v4 --ep_len 1000 --discount 0.92 -n 100 -l 2 -s 64 -b 300 -lr 2e-2 -rtg --exp_name q2_b300_r2e-2 -ngpu

## Experiment 3
uv run rob831/scripts/run_hw2.py --env_name LunarLanderContinuous-v2 --ep_len 1000 --discount 0.99 -n 100 -l 2 -s 64 -b 10000 -lr 0.005 --reward_to_go --nn_baseline --exp_name q3_b10000_r0.005 -ngpu

## Experiment 4
./experiment721.sh
./experiment724.sh
./experiment727.sh

## Experiment 5
./experiment812.sh