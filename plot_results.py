import numpy as np
import matplotlib.pyplot as plt

data = np.load("results.npz")

simulations = data['simulations']
K = data['K']
real_value = data['real_value']
call_price = data['call_price']
simulated_trajectories = data['simulated_trajectories']
real_trajectory = data['real_trajectory']

days = np.arange(len(real_trajectory))

fig, (ax1) = plt.subplots(1, 1, figsize=(16, 7))

# simulated trajectories
for i in range(simulated_trajectories.shape[0]):
    ax1.plot(days, simulated_trajectories[i, :], color='grey', alpha=0.02)

# real trajectory
ax1.plot(days, real_trajectory, color='red', linewidth=2.5, label='Real Trajectory (Year 2)')

# strike
ax1.axhline(y=K, color='black', linestyle='--', linewidth=2, label=f'Strike (K): {K:.2f} USD')

ax1.set_title('Multi-Asset Heston Evolution (Daily)', fontsize=14, pad=10)
ax1.set_xlabel('Time (Days)', fontsize=12)
ax1.set_ylabel('Value (USD)', fontsize=12)
ax1.legend(loc='upper left', fontsize=11)
ax1.grid(True, linestyle=':', alpha=0.3)

plt.show()
