# MALIS Project 2 - Team 1

Requirements: Python 3, numpy, matplotlib, jupyter.

    pip install numpy matplotlib jupyter

Keep `trip.py`, `agents.py` and `experiment.ipynb` in the same folder, open
`experiment.ipynb`, then Kernel > Restart & Run All (about 4 minutes).

Or from a terminal:

    jupyter nbconvert --to notebook --execute experiment.ipynb

`agents.py` contains:
- `BestPlan`: backward induction (Part II)
- `QLearningAgent`: Q-learning, epsilon-greedy with random tie-breaking, optimistic initial values, optional decreasing epsilon (Part III)
- `SarsaAgent`: SARSA (Part IV)
