# ERA HW16: Reinforcement Learning Assignments

This homework contains two reinforcement learning exercises:
1. **GridWorld Value Iteration** - Classic tabular RL with policy evaluation
2. **CityMap DQN Navigation** - Deep Q-Network for autonomous car navigation

---

## 📁 Files

| File | Description |
|------|-------------|
| `gridworld_value_iteration.ipynb` | Jupyter notebook implementing Value Iteration on a 4x4 GridWorld |
| `citymap_assignment.py` | PyQt6 application with DQN-based self-driving car simulation |
| `city_map.JPG` | Map image for the car navigation task |

---

## 1. GridWorld Value Iteration

### Problem Description

A 4×4 GridWorld where an agent starts at the top-left corner (state 0) and tries to reach the bottom-right corner (state 15).

```
|  0 |  1 |  2 |  3 |      START → Goal
|  4 |  5 |  6 |  7 |
|  8 |  9 | 10 | 11 |
| 12 | 13 | 14 | 15 |      ↓ GOAL
```

### Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| Grid Size | 4×4 | 16 states total |
| Actions | 4 | Up, Down, Left, Right |
| Policy | Random | Equal probability (0.25) for each action |
| Reward | -1 | For each move (0 at terminal) |
| Gamma (γ) | 1.0 | No discounting |
| Convergence | 1e-4 | Threshold for stopping |

### Bellman Equation

```
V(s) = Σₐ π(a|s) Σₛ' P(s'|s,a) [R(s,a,s') + γV(s')]
```

### Results

The algorithm converges after **471 iterations** with final values:

```
|  -59.42 |  -57.42 |  -54.28 |  -51.71 |
|  -57.42 |  -54.57 |  -49.71 |  -45.14 |
|  -54.28 |  -49.71 |  -40.85 |  -30.00 |
|  -51.71 |  -45.14 |  -30.00 |    0.00 |
```

**Key Observations:**
- Terminal state (15) has value 0
- States closer to goal have higher (less negative) values
- Starting state (0) has the most negative value (-59.42)
- Grid symmetry is reflected in the value function

### Running the Notebook

```bash
jupyter notebook gridworld_value_iteration.ipynb
```

---

## 2. CityMap DQN Navigation

### Overview

A self-driving car simulation using Deep Q-Network (DQN) reinforcement learning. The car learns to navigate from a starting position to one or more target locations while avoiding obstacles (dark areas on the map).

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Neural Network (DQN)                     │
│  Input (9) → 128 → 256 → 256 → 128 → Output (5)            │
│                                                             │
│  Input:  7 sensors + angle_to_target + distance_to_target  │
│  Output: Q-values for [Left, Straight, Right, SharpL, SharpR] │
└─────────────────────────────────────────────────────────────┘
```

### Parameters (My Values)

#### Physics Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `CAR_WIDTH` | 14 | Car width in pixels |
| `CAR_HEIGHT` | 8 | Car height in pixels |
| `SENSOR_DIST` | 10 | Distance sensors look ahead (pixels) |
| `SENSOR_ANGLE` | 12 | Angle spread of sensors (degrees) |
| `SPEED` | 2 | Forward speed (pixels/step) |
| `TURN_SPEED` | 0.3 | Regular turn angle (degrees/step) |
| `SHARP_TURN` | 30 | Sharp turn angle for tight corners (degrees) |

#### RL Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `BATCH_SIZE` | 128 | Experiences sampled per training step |
| `GAMMA` | 0.95 | Discount factor for future rewards |
| `LR` | 0.001 | Learning rate for Adam optimizer |
| `TAU` | 0.005 | Soft target update coefficient |
| `EPSILON` | 1.0 → 0.001 | Exploration rate (starts at 100%, decays over time) |
| `MAX_CONSECUTIVE_CRASHES` | 1 | Reset threshold |

### Reward Structure

| Event | Reward | Description |
|-------|--------|-------------|
| Reach Target | +100 | Successfully arrived at target |
| Crash (dark pixel) | -100 | Hit obstacle or boundary |
| Moving away from target | -10 | Distance increased |
| On-road bonus | +0 to +20 | Based on center sensor reading |
| Step penalty | -0.1 | Small cost per step |

### State Representation

The car's state is a 9-dimensional vector:

```
[sensor_0, sensor_1, ..., sensor_6, angle_to_target, distance_to_target]
     ↑           7 sensors (0.0 = obstacle, 1.0 = road)              ↑
                                          normalized angle (-1 to 1) ─┘
                                          normalized distance (0 to 1)
```

### Key RL Concepts Demonstrated

#### 1. Boundary Signal vs Reward
- **Strong signal** (bright pixel ≈ 1.0): Car is on road
- **Weak signal** (dark pixel < 0.4): Car crashes → -100 penalty overrides positive momentum

#### 2. Epsilon (Temperature) Effect
| Epsilon | Behavior |
|---------|----------|
| High (→1.0) | Random exploration, tries new strategies |
| Low (→0.0) | Exploits learned policy, risk of local optima |

#### 3. Gamma (Discount Factor) Effect
| Gamma | Effect |
|-------|--------|
| High (0.99) | Long-term planning, values distant rewards |
| Low (0.5) | Short-sighted, focuses on immediate rewards |

### Running the Application

```bash
# Install dependencies
pip install PyQt6 torch numpy

# Run the application
python citymap_assignment.py
```

### Usage Instructions

1. **Load Map**: Click "LOAD MAP" or use default `city_map.JPG`
2. **Set Car Position**: Click on the map to place the car (starting position)
3. **Set Target(s)**: Left-click to add targets (multiple allowed)
4. **Finish Setup**: Right-click when done adding targets
5. **Start Training**: Press SPACE or click "START"
6. **Observe**: Watch the car learn to navigate!

### Features

- **Multi-target support**: Car learns to visit targets in sequence
- **Prioritized replay**: Successful episodes are stored separately
- **Real-time visualization**: Sensor indicators, reward chart, logs
- **Soft target updates**: Stable learning with Polyak averaging

---

## Theory Reference

### Value Iteration (GridWorld)
- **Tabular method**: Exact value computation for small state spaces
- **Synchronous updates**: All states updated each iteration
- **Guaranteed convergence**: With proper discount factor

### DQN (CityMap)
- **Function approximation**: Neural network approximates Q-values
- **Experience replay**: Breaks correlation in sequential data
- **Target network**: Stabilizes learning with delayed updates
- **ε-greedy policy**: Balances exploration vs exploitation

---

## Dependencies

```
numpy
torch
PyQt6
```

Install all:
```bash
pip install numpy torch PyQt6
```
