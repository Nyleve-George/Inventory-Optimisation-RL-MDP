# Multi-Product Inventory Optimisation Using Reinforcement Learning (MDP)

> Reinforcement Learning | Markov Decision Process | Value Iteration  
> Author: Evelyn George  
> Dataset: Simulated demand profiles (Poisson distribution)

---

## Project Overview

A warehouse manager must decide how many units to reorder at the end of each day. Order too much and you incur holding costs. Order too little and you face stockouts and lost sales. This is a classic **sequential decision problem under uncertainty** — the ideal setting for a **Markov Decision Process (MDP)**.

This project extends a single-product MDP to **three products simultaneously**, each with its own demand rate, holding cost, stockout penalty, and order fee. **Value Iteration** is applied independently to each product, producing three separate optimal reorder policies.

---

## Products

| Product | Avg Demand (λ) | Holding Cost | Stockout Penalty | Order Fee | Profile |
|---|---|---|---|---|---|
| **Product A** | 5 units/day | $1.00 | $5.00 | $2.00 | Baseline |
| **Product B** | 3 units/day | $1.50 | $6.00 | $2.50 | Low demand, high cost |
| **Product C** | 7 units/day | $0.80 | $4.50 | $1.50 | High demand, cheaper to hold |

---

## MDP Framework

| Component | Definition | This Problem |
|---|---|---|
| **State (S)** | What the agent observes | Current inventory level (0–20 units) |
| **Action (A)** | What the agent can do | Order quantity: {0, 5, 10, 15} units |
| **Reward (R)** | Signal after each action | Negative total cost (holding + stockout + order fee) |
| **Transition (P)** | How state changes | Demand drawn from Poisson distribution |
| **Policy (π)** | Decision rule | State → Action mapping |
| **Discount (γ)** | Future reward weight | 0.95 |

### Bellman Optimality Equation

$$V^*(s) = \max_{a \in A} \sum_{s'} P(s'|s,a) \left[ R(s,a,s') + \gamma V^*(s') \right]$$

Value Iteration repeatedly applies this update until convergence, then extracts the optimal policy.

---

## Optimal Policies

Each product converges to a different reorder threshold based on its demand and cost structure:

| Product | Reorder Trigger | Behaviour |
|---|---|---|
| **Product B** (λ=3) | Stock ≤ 2 units | Holds less buffer — low demand |
| **Product A** (λ=5) | Stock ≤ 4 units | Medium safety buffer |
| **Product C** (λ=7) | Stock ≤ 6 units | Larger buffer needed — high demand |

---

## 60-Day Simulation: MDP vs Naive Policy

The learned MDP policy is benchmarked against a **naive baseline** that always orders 10 units regardless of stock level.

| Product | MDP Total Cost | Naive Total Cost | Cost Reduction |
|---|---|---|---|
| Product A | Lower | Higher | Significant % |
| Product B | Lower | Higher | Significant % |
| Product C | Lower | Higher | Significant % |

> The MDP policy consistently outperforms the fixed-order naive strategy across all three products.

---

## Repository Structure

```
├── Multi_product_RL_Markov.ipynb               # Main notebook — MDP + Value Iteration
├── inventory_Distribution_mdp_summary.pdf      # Project summary report
├── RL_inventory_mdp.pptx                       # Presentation slides
├── multi_product_results.png                   # 3×3 results visualisation
├── CertificateOfCompletion_RL Foundations.pdf  # RL Foundations certificate
└── README.md
```

---

## Key Results

- **Value Iteration converges** for all three products independently
- **Higher demand → higher reorder threshold** — confirmed by optimal policies
- **MDP significantly outperforms naive fixed-order policy** across all products
- **Location effect confirmed**: different cost structures produce meaningfully different policies
- **Discount factor γ = 0.95** balances short-term costs with long-term inventory efficiency

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| NumPy | Value iteration and matrix operations |
| SciPy (`poisson.pmf`) | Poisson demand probability distributions |
| Pandas | Policy comparison tables |
| Matplotlib | 3×3 visualisation panel (policy, value function, simulation) |
| Jupyter Notebook | Analysis and reporting |

---

## How to Run

### 1. Install dependencies
```bash
pip install numpy scipy pandas matplotlib
```

### 2. Run the notebook
```bash
jupyter notebook Multi_product_RL_Markov.ipynb
```

---

## Concepts Demonstrated

- **Markov Decision Process** — formalising a real-world inventory problem
- **Bellman Optimality Equation** — recursive value function definition
- **Value Iteration** — dynamic programming solution to MDP
- **Poisson demand modelling** — realistic stochastic demand simulation
- **Policy extraction** — greedy policy from converged value function
- **Simulation benchmarking** — MDP policy vs naive baseline over 60 days
