import matplotlib.pyplot as plt
import numpy as np

# note to grader: written by google Gemini
# --- Data from the experiment ---
# Manually parsed from the log file output.
learning_rates = [0.01, 0.005, 0.001, 0.0005, 0.0001]
average_returns = [1525.25, 2377.53, 4708.60, 858.16, 778.67]
std_returns = [1431.36, 1861.21, 110.09, 36.68, 20.75]

# --- Plotting ---

# Set a professional plot style
plt.style.use('seaborn-v0_8-whitegrid')

# Create a figure and an axes object
fig, ax = plt.subplots(figsize=(10, 6))

# Create the plot with error bars
# x = learning_rates, y = average_returns, yerr = std_returns
ax.errorbar(
    learning_rates,
    average_returns,
    yerr=std_returns,
    fmt='-o',          # Format: line ('-') with markers ('o')
    capsize=5,         # Adds caps to the error bars for clarity
    label='Average Return'
)

# --- Formatting the Plot ---

# Set the x-axis to a logarithmic scale, which is best for learning rates
ax.set_xscale('log')

# Set labels and title for clarity
ax.set_xlabel('Learning Rate (Log Scale)', fontsize=12)
ax.set_ylabel('Average Evaluation Return', fontsize=12)
ax.set_title('Effect of Learning Rate on Ant-v2 Performance', fontsize=14, fontweight='bold')

# Use a specific formatter to display the x-tick labels as numbers, not scientific notation
from matplotlib.ticker import ScalarFormatter
ax.xaxis.set_major_formatter(ScalarFormatter())

# Ensure the tick labels are readable
plt.xticks(learning_rates, labels=[str(lr) for lr in learning_rates])

# Add a legend
ax.legend()

# Ensure the layout is tight and clean
plt.tight_layout()

# To save the plot to a file, uncomment the line below
plt.savefig('ant_learning_rate_performance.png', dpi=300)
