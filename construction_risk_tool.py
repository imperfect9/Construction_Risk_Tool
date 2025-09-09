import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# Monte Carlo Simulation
num_simulations = 10000

# Task distributions (e.g., 3 construction tasks: cost estimates)
task_distributions = [
    {'type': 'normal', 'mean': 10000, 'sd': 2000},  # Task 1: Material cost
    {'type': 'triangular', 'a': 5000, 'b': 10000, 'c': 15000},  # Task 2: Labor cost
    {'type': 'uniform', 'min': 8000, 'max': 12000}  # Task 3: Equipment cost
]

# Correlation matrix
correlation_matrix = np.array([
    [1, 0.5, 0.3],
    [0.5, 1, 0.4],
    [0.3, 0.4, 1]
])

# Generate correlated samples
chol = np.linalg.cholesky(correlation_matrix)
z = np.random.normal(0, 1, (num_simulations, 3))
correlated_samples = np.dot(z, chol.T)

# Apply distributions
samples = np.zeros((num_simulations, 3))
for i, dist in enumerate(task_distributions):
    if dist['type'] == 'normal':
        samples[:, i] = np.random.normal(dist['mean'], dist['sd'], num_simulations)
    elif dist['type'] == 'triangular':
        samples[:, i] = np.random.triangular(dist['a'], dist['b'], dist['c'], num_simulations)
    elif dist['type': 'uniform':
        samples[:, i] = np.random.uniform(dist['min'], dist['max'], num_simulations)

# Correlate
correlated_samples *= np.std(samples, axis=0)  # Scale to variances
correlated_samples += np.mean(samples, axis=0)

# Total cost
total_cost = np.sum(correlated_samples, axis=1)

# Visualize risk profile
plt.hist(total_cost, bins=50)
plt.title('Construction Cost Risk Profile')
plt.xlabel('Total Cost ($)')
plt.ylabel('Frequency')
plt.show()

# AHP Example (simplified pairwise matrix for 3 criteria: cost, time, quality)
ahp_matrix = np.array([
    [1, 2, 3],
    [1/2, 1, 2],
    [1/3, 1/2, 1]
])

# Normalize and weights
weights = np.mean(ahp_matrix / ahp_matrix.sum(axis=0), axis=1)
print("AHP Weights:", weights)

# Payoff Matrix for Minimax/Maximin (e.g., 3 scenarios, 3 decisions)
payoff_matrix = np.array([
    [100, 80, 120],  # Decision 1
    [90, 100, 110],  # Decision 2
    [110, 90, 100]   # Decision 3
])

# Minimax (minimize max loss)
minimax = np.min(np.max(payoff_matrix, axis=1))
print("Minimax Value:", minimax)

# Maximin (maximize min gain)
maximin = np.max(np.min(payoff_matrix, axis=1))
print("Maximin Value:", maximin)

# Save results
np.savetxt('payoff_matrix.csv', payoff_matrix, delimiter=',')
print("Payoff Matrix saved to 'payoff_matrix.csv'")