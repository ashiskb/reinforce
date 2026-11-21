"""Offline RL: behavior cloning vs naive offline Q-learning vs support-aware policy.

A small, intentionally constructed MDP. The unseen action at the junction is
assigned an optimistic starting Q-value to illustrate why unsupported values
can contaminate bootstrapped offline RL. No online exploration during training.
"""
from collections import Counter
import numpy as np

START, JUNCTION, TERMINAL = 0, 1, 2
GO, EXIT = 0, 1
SAFE, RISKY = 0, 1
ACTION_NAMES = {(START, GO): 'go to junction', (START, EXIT): 'exit early',
                (JUNCTION, SAFE): 'safe path', (JUNCTION, RISKY): 'unseen risky path'}
GAMMA = 0.95


def step(state, action):
    if state == START:
        return (JUNCTION, 0.0, False) if action == GO else (TERMINAL, 0.4, True)
    if state == JUNCTION:
        return (TERMINAL, 1.0, True) if action == SAFE else (TERMINAL, -2.0, True)
    raise ValueError('Cannot act from terminal state')


def collect_logged_data(n_episodes=800, seed=123):
    rng = np.random.default_rng(seed)
    dataset = []
    for _ in range(n_episodes):
        s = START
        while s != TERMINAL:
            a = int(rng.random() < 0.70) if s == START else SAFE
            ns, r, done = step(s, a)
            dataset.append((s, a, r, ns, done))
            s = ns
    return dataset


def fit_offline_q(dataset, seed=7, iterations=30000, alpha=0.1):
    rng = np.random.default_rng(seed)
    q = np.zeros((2, 2), dtype=float)
    q[JUNCTION, RISKY] = 3.0  # illustrative OOD overestimate, NOT learned evidence
    for _ in range(iterations):
        s, a, r, ns, done = dataset[int(rng.integers(len(dataset)))]
        target = r if done else r + GAMMA * max(q[ns])
        q[s, a] += alpha * (target - q[s, a])
    return q


def evaluate(policy):
    s, discount, total = START, 1.0, 0.0
    while s != TERMINAL:
        a = policy[s]
        ns, reward, done = step(s, a)
        total += discount * reward
        discount *= GAMMA
        s = ns
    return total


def run(verbose=True):
    data = collect_logged_data()
    counts = Counter((s, a) for s, a, *_ in data)
    q = fit_offline_q(data)
    behavior_policy = {s: max((a for a in range(2)), key=lambda a: counts[(s, a)])
                       for s in (START, JUNCTION)}
    naive_policy = {s: int(np.argmax(q[s])) for s in (START, JUNCTION)}
    supported_policy = {
        s: max((a for a in range(2) if counts[(s, a)] > 0), key=lambda a: q[s, a])
        for s in (START, JUNCTION)
    }
    policies = {'Behavior cloning (majority action)': behavior_policy,
                'Naive offline Q (unconstrained)': naive_policy,
                'Support-constrained offline Q': supported_policy}
    if verbose:
        print('Logged action counts:', dict(counts))
        print('Offline Q-table (start/junction x action0/action1):\n', np.round(q, 3))
        for name, policy in policies.items():
            decisions = [ACTION_NAMES[(s, policy[s])] for s in (START, JUNCTION)]
            print(f'{name:37s} | start={decisions[0]:15s} '
                  f'junction={decisions[1]:20s} | discounted return={evaluate(policy):+.2f}')
        print('Note: Risky action is not present in the dataset; its large initial Q is an')
        print('illustrative extrapolation/initialization error, not a standard tabular default.')
    return {name: evaluate(policy) for name, policy in policies.items()}


if __name__ == '__main__':
    run()
