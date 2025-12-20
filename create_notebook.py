#!/usr/bin/env python3
"""Script to create the GridWorld Value Iteration Jupyter notebook."""
import json

# Notebook structure
notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.14"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

def add_markdown_cell(content):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": content.split('\n')
    })

def add_code_cell(content):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": content.split('\n')
    })

# Cell 1: Title and Description
add_markdown_cell("""# GridWorld Value Iteration

## Problem Description
A 4x4 GridWorld where an agent starts at the top-left corner (state 0) and tries to reach the bottom-right corner (state 15). The agent can move up, down, left, or right with equal probability.

- **Rewards**: -1 for each move, 0 for terminal state (bottom-right)
- **Discount factor (γ)**: 1 (no discounting)
- **Convergence threshold**: 1e-4
- **No obstacles**

## Bellman Equation
V(s) = Σ_a π(a|s) Σ_s' P(s'|s,a) [R(s,a,s') + γV(s')]""")

# Cell 2: Imports and Initialization
add_code_cell("""import numpy as np

# Set print options for cleaner output
np.set_printoptions(precision=8, suppress=True)

# ============================================================
# INITIALIZATION
# ============================================================

# Grid size (NxN)
N = 4

# Initialize value function V(s) = 0 for all states
V = np.zeros((N, N))

# Discount factor (gamma) - no discounting
gamma = 1.0

# Convergence threshold
theta = 1e-4

# Terminal state (bottom-right corner)
terminal_state = (N-1, N-1)

# Reward for each move (-1 for all moves, 0 for terminal)
reward = -1

# Possible actions: up, down, left, right
# Each action is represented as (row_change, col_change)
actions = [
    (-1, 0),  # up
    (1, 0),   # down
    (0, -1),  # left
    (0, 1)    # right
]

# Equal probability for each action (random policy)
action_prob = 1.0 / len(actions)

print(f"Grid size: {N}x{N}")
print(f"Terminal state: {terminal_state}")
print(f"Discount factor (gamma): {gamma}")
print(f"Convergence threshold: {theta}")
print(f"Number of actions: {len(actions)}")
print(f"Action probability: {action_prob}")""")

# Cell 3: Helper Function
add_code_cell("""# ============================================================
# HELPER FUNCTION: Get Next State
# ============================================================

def get_next_state(state, action, grid_size):
    \"\"\"
    Get the next state given current state and action.
    Handles grid boundaries - if action would take agent outside grid,
    agent stays in the same position.
    \"\"\"
    row, col = state
    row_change, col_change = action
    
    new_row = row + row_change
    new_col = col + col_change
    
    # Check boundaries - if out of bounds, stay in same place
    if new_row < 0 or new_row >= grid_size or new_col < 0 or new_col >= grid_size:
        return state
    
    return (new_row, new_col)""")

# Cell 4: Value Iteration Algorithm
add_code_cell("""# ============================================================
# VALUE ITERATION ALGORITHM
# ============================================================

iteration = 0

while True:
    # Track maximum change in values
    max_delta = 0
    
    # Create a copy of current value function
    V_new = V.copy()
    
    # For each state (excluding terminal state)
    for row in range(N):
        for col in range(N):
            state = (row, col)
            
            # Skip terminal state
            if state == terminal_state:
                continue
            
            # Compute new value using Bellman equation
            new_value = 0
            
            for action in actions:
                # Get next state s'
                next_state = get_next_state(state, action, N)
                next_row, next_col = next_state
                
                # Expected value update:
                # V(s) = sum over actions [ π(a|s) * (R + γ * V(s')) ]
                # Since transition is deterministic (P(s'|s,a) = 1),
                # we just add: action_prob * (reward + gamma * V(s'))
                new_value += action_prob * (reward + gamma * V[next_row, next_col])
            
            # Update V_new(s)
            V_new[row, col] = new_value
            
            # Track max change
            max_delta = max(max_delta, abs(V_new[row, col] - V[row, col]))
    
    # Update value function
    V = V_new
    iteration += 1
    
    # Print progress every 100 iterations
    if iteration % 100 == 0:
        print(f"Iteration {iteration}: max_delta = {max_delta:.8f}")
    
    # Check convergence
    if max_delta < theta:
        print(f"\\nConverged after {iteration} iterations!")
        print(f"Final max_delta: {max_delta:.8f}")
        break""")

# Cell 5: Final Output
add_code_cell("""# ============================================================
# FINAL VALUE FUNCTION
# ============================================================

print("=" * 60)
print("FINAL VALUE FUNCTION V(s):")
print("=" * 60)
print(V)""")

# Cell 6: Grid Visualization
add_code_cell("""# ============================================================
# GRID VISUALIZATION
# ============================================================

print("\\nGridWorld Layout:")
print("=" * 60)
print("\\nState Numbers (0-15):")
for row in range(N):
    row_str = "|"
    for col in range(N):
        state_num = row * N + col
        row_str += f" {state_num:2d} |"
    print(row_str)
    print("-" * (len(row_str)))

print("\\nState Values:")
for row in range(N):
    row_str = "|"
    for col in range(N):
        row_str += f" {V[row, col]:7.2f} |"
    print(row_str)
    print("-" * (len(row_str)))

print("\\nLegend:")
print("  - State 0 (top-left): Starting position")
print("  - State 15 (bottom-right): Terminal state (Goal)")
print("  - Values show expected cumulative reward from each state")""")

# Cell 7: Summary
add_markdown_cell("""## Summary

The value iteration algorithm converges to show the expected cumulative reward from each state when following a random policy. 

**Key Observations:**
- The terminal state (bottom-right, state 15) has value 0
- States closer to the terminal have higher (less negative) values
- The starting state (top-left, state 0) has the most negative value since it's farthest from the goal
- The symmetry in the grid is reflected in the value function""")

# Write notebook to file
with open('gridworld_value_iteration.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Notebook created successfully!")


