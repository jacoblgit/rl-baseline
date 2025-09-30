# note to grader: written by google gemini
import matplotlib.pyplot as plt
import numpy as np

# --- Data for Ant-v2 Experiment ---
ant_data = {
    'iterations': np.arange(8),
    'eval_average_returns': [2377.53, 4539.51, 4494.22, 4552.29, 4758.77, 4641.15, 4626.23, 4749.18],
    'eval_std_returns': [1861.22, 160.47, 21.36, 108.15, 100.50, 73.83, 130.73, 73.82],
    'expert_performance': 4713.65
}

# --- Data for Humanoid-v2 Experiment ---
humanoid_data = {
    'iterations': np.arange(8),
    'eval_average_returns': [246.86, 299.64, 255.47, 282.68, 268.06, 291.96, 320.16, 305.14],
    'eval_std_returns': [17.38, 40.23, 43.95, 53.18, 12.85, 24.32, 33.35, 25.44],
    'expert_performance': 10344.52
}

# --- Plotting ---

# Set a professional plot style
plt.style.use('seaborn-v0_8-whitegrid')

# Create a figure with two subplots, side-by-side
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8), sharey=False)

# --- Plot 1: Ant-v2 ---
ax1.errorbar(
    ant_data['iterations'],
    ant_data['eval_average_returns'],
    yerr=ant_data['eval_std_returns'],
    fmt='-o', capsize=5, label='DAgger Agent', color='royalblue', linewidth=2, markersize=8
)
ax1.axhline(
    y=ant_data['expert_performance'],
    color='red', linestyle='--', linewidth=2, label=f'Expert ({ant_data["expert_performance"]:.0f})'
)

# Formatting for Ant plot
ax1.set_title('DAgger Performance on Ant-v2', fontsize=16, fontweight='bold')
ax1.set_xlabel('DAgger Iterations', fontsize=14)
ax1.set_ylabel('Mean Evaluation Return', fontsize=14)
ax1.set_xticks(ant_data['iterations'])
ax1.tick_params(axis='both', which='major', labelsize=12)
ax1.legend(fontsize=12)


# --- Plot 2: Humanoid-v2 ---
ax2.errorbar(
    humanoid_data['iterations'],
    humanoid_data['eval_average_returns'],
    yerr=humanoid_data['eval_std_returns'],
    fmt='-s', capsize=5, label='DAgger Agent', color='darkorange', linewidth=2, markersize=8
)
ax2.axhline(
    y=humanoid_data['expert_performance'],
    color='red', linestyle='--', linewidth=2, label=f'Expert ({humanoid_data["expert_performance"]:.0f})'
)

# Formatting for Humanoid plot
ax2.set_title('DAgger Performance on Humanoid-v2', fontsize=16, fontweight='bold')
ax2.set_xlabel('DAgger Iterations', fontsize=14)
ax2.set_ylabel('Mean Evaluation Return', fontsize=14)
ax2.set_xticks(humanoid_data['iterations'])
ax2.tick_params(axis='both', which='major', labelsize=12)
ax2.legend(fontsize=12)



# --- Final Adjustments ---
# Add an overall title for the entire figure
fig.suptitle('DAgger Learning Curves: Ant vs. Humanoid', fontsize=20, fontweight='bold')

# Ensure the layout is tight and clean, adjusting for the super title
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# To save the plot to a file, uncomment the line below
plt.savefig('figure_2_dagger_comparison.png', dpi=300)
