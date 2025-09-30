import pickle
import numpy as np

####################
### EXPERT BASELINE
####################

# for each environment, take two trajectories of expert data
# and report mean and standard deviation of return

expert_data_files = [
    "expert_data_Ant-v2.pkl",
    "expert_data_Humanoid-v2.pkl",
    "expert_data_Walker2d-v2.pkl",
    "expert_data_Hopper-v2.pkl",
    "expert_data_HalfCheetah-v2.pkl",
]

for expert_data_file in expert_data_files:
    path = "rob831/expert_data/" + expert_data_file
    with open(path, 'rb') as f:
        loaded_paths = pickle.load(f)
        print(type(loaded_paths))
        rewards = [sum(path["reward"]) for path in
                   np.random.choice(loaded_paths, size=2, replace=False)]
        print(expert_data_file)
        print(f"mean  : {np.mean(rewards):.2f}")
        print(f"stddev: {np.std(rewards):.2f}")
