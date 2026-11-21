"""Synthetic contextual-bandit example: missing action coverage in logged electricity decisions.
A contextual bandit (one-step horizon) is a special case of offline RL.
No learner interacts with the simulated environment during training.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

STATES = ("off_peak", "peak")
ACTIONS = ("keep", "shift")
# Synthetic rewards: not real utility or grid measurements.
REWARDS = {(0, 0): 0.35, (0, 1): -0.10,
           (1, 0): -0.20, (1, 1): 0.90}

def logged_data(n=800, add_historical_peak_shift=0, seed=41):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        state = int(rng.random() < 0.60)  # 60% peak hours
        action = 0 if state == 1 else int(rng.random() < 0.15)
        reward = REWARDS[state, action] + rng.normal(0, 0.05)
        rows.append((state, action, float(reward)))
    # The supplementary rows could come from a DIFFERENT historical logging policy.
    # They are not collected by the training algorithm.
    for _ in range(add_historical_peak_shift):
        rows.append((1, 1, float(REWARDS[1, 1] + rng.normal(0, 0.05))))
    return rows

def train_policies(data):
    counts = Counter((s, a) for s, a, r in data)
    rewards = defaultdict(list)
    for s, a, r in data:
        rewards[(s, a)].append(r)
    bc = {s: max(range(2), key=lambda a: counts[(s, a)]) for s in range(2)}
    supported = {
        s: max((a for a in range(2) if counts[(s, a)] > 0),
               key=lambda a: np.mean(rewards[(s, a)]))
        for s in range(2)
    }
    return counts, bc, supported

def expected_reward(policy):
    return 0.40 * REWARDS[0, policy[0]] + 0.60 * REWARDS[1, policy[1]]

def run(output=None):
    baseline = logged_data()
    expanded = logged_data(add_historical_peak_shift=12)
    count0, bc0, supp0 = train_policies(baseline)
    count1, bc1, supp1 = train_policies(expanded)
    print("Scenario: energy-load scheduling (synthetic contextual bandit)")
    print("Original counts:", {f"{STATES[s]} / {ACTIONS[a]}": count0[(s,a)] for s in range(2) for a in range(2)})
    print("Original majority-action BC:", {STATES[s]: ACTIONS[bc0[s]] for s in range(2)})
    print("Original support-aware policy:", {STATES[s]: ACTIONS[supp0[s]] for s in range(2)})
    print("Historical-data-expanded policy:", {STATES[s]: ACTIONS[supp1[s]] for s in range(2)})
    print("Expected reward before extra coverage:", round(expected_reward(supp0), 3))
    print("Expected reward after extra coverage: ", round(expected_reward(supp1), 3))
    if output:
        fig, ax = plt.subplots(figsize=(7.4, 3.6))
        xs=np.arange(2); w=0.33
        ax.bar(xs-w/2, [count0[(s,0)] for s in range(2)], w, label="Keep")
        ax.bar(xs+w/2, [count0[(s,1)] for s in range(2)], w, label="Shift")
        ax.set_xticks(xs, ['Off-peak', 'Peak'])
        ax.set_ylabel('Number of logged decisions')
        ax.set_title('Missing support: no logged peak-hour shifting')
        ax.legend(); fig.tight_layout()
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=165); plt.close(fig)
    assert count0[(1,1)] == 0
    assert supp0[1] == 0 and supp1[1] == 1
    return {"original": expected_reward(supp0), "extra_coverage": expected_reward(supp1)}

if __name__ == '__main__':
    p=argparse.ArgumentParser(); 
    p.add_argument('--output', default=None)
    args=p.parse_args(); 
    run(args.output)
