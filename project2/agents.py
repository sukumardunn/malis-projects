"""Agents for Fishing Trip (MALIS, Project 2).

This file is a skeleton. Write all your agents in it.

Do NOT modify the class LearningAgent nor the function sail(): they define how
every learning agent interacts with the simulator, and they are used to run
your agents during grading.

Planning (Part II)
------------------
A planner reads the model of the bay (bay.states(), bay.model(), see trip.py)
and computes the best action for every state. It does not sail.

    planner = BestPlan()
    planner.solve(bay)
    value, cells = bay.evaluate(planner.act)
    bay.show(cells)

Learning (Parts III and IV)
---------------------------
A learning agent only sails. For every day, sail(agent, bay) calls:

    action = agent.choose(state)                      at the first hour
    agent.update(state, action, reward, next_state, next_action, done)
                                                      after every hour

next_action is the action the agent has already chosen for the next hour, with
choose(next_state). It is None at the end of the day.

When done is True, the day is over: next_state is the end of the day (hour 12,
or the wreck in the stormy bay). It has no future, so it has no value: do not
look it up in your tables (they only have hours 0 to 11). An agent only learns
through update(). It must not use bay.model() or bay.average_catch.

Example
-------
    from trip import FishingTrip
    from agents import RandomAgent, sail

    bay = FishingTrip(team=TEAM)
    agent = RandomAgent(seed=0)
    totals = sail(agent, bay, days=100)               # catch of each day
"""
import numpy as np

from trip import HOURS, N_ACTIONS, SIZE

# ---------------------------------------------------------------------------
# Provided: do not modify
# ---------------------------------------------------------------------------


class LearningAgent:
    """Base class for the agents of Parts III and IV.

    Parameters
    ----------
    gamma : float
        Discount factor (1.0: no discount).
    seed : int or None
        Seed of the agent's own random generator, self.rng. Use self.rng for
        any random decision, so that results can be reproduced.

    self.day counts the days already sailed (sail() increases it). Use it, for
    instance, to make the exploration change over the days.
    """

    def __init__(self, gamma=1.0, seed=None):
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.day = 0

    def choose(self, state):
        """Return the action for state (hour, x, y), an int between 0 and 4."""
        raise NotImplementedError

    def update(self, state, action, reward, next_state, next_action, done):
        """Called after every hour with what happened."""

    def greedy(self, state):
        """Best action for state according to what the agent learned, without
        exploration. Used to draw the learned route with bay.evaluate(agent.greedy)."""
        raise NotImplementedError


def sail(agent, bay, days):
    """Sail days days of bay with agent, which keeps learning from one day to the next.

    Returns a numpy array with the catch of each day (kg).
    """
    totals = np.zeros(days)
    for d in range(days):
        state = bay.reset()
        action = int(agent.choose(state))
        done = False
        while not done:
            next_state, reward, done = bay.step(action)
            next_action = None if done else int(agent.choose(next_state))
            agent.update(state, action, reward, next_state, next_action, done)
            state, action = next_state, next_action
        totals[d] = bay.total
        agent.day += 1
    return totals


# ---------------------------------------------------------------------------
# Provided example agent (baseline)
# ---------------------------------------------------------------------------


class RandomAgent(LearningAgent):
    """Chooses an action uniformly at random every hour. Learns nothing."""

    def choose(self, state):
        return int(self.rng.integers(N_ACTIONS))

    def greedy(self, state):
        return 4


# ---------------------------------------------------------------------------
# Your planner (Part II)
# ---------------------------------------------------------------------------


class BestPlan:
    """Task 5: the best plan, computed backwards from the last hour of the day.

    solve(bay) fills self.value and self.policy, two numpy arrays of shape
    (HOURS, SIZE, SIZE): for every state (hour, x, y), the best expected catch
    from that state to the end of the day, and the action that achieves it.

    bay.model(state, action) returns (next_state, reward, done). When done is
    True, the day is over after this action: nothing more can be caught, and
    next_state (hour 12) is not in the arrays.

    Method (backward induction, Bellman optimality equation, no discount):
        V(11, x, y) = max_a r(11, x, y, a)                 (towing cost included)
        V(t,  x, y) = max_a [ r(t, x, y, a) + V(t+1, x', y') ]   for t = 10 ... 0
    Time only moves forward, so V(t+1, .) is final before V(t, .) is computed:
    one pass from the last hour to the first is enough.
    """

    def __init__(self):
        self.value = np.zeros((HOURS, SIZE, SIZE))
        self.policy = np.zeros((HOURS, SIZE, SIZE), dtype=int)

    def solve(self, bay):
        # states() excludes rocks; group them by hour to sweep backwards
        states = bay.states()
        for t in reversed(range(HOURS)):
            for (h, x, y) in states:
                if h != t:
                    continue
                best_q, best_a = -np.inf, 0
                for a in range(N_ACTIONS):
                    (nt, nx, ny), r, done = bay.model((t, x, y), a)
                    q = r if done else r + self.value[nt, nx, ny]
                    if q > best_q + 1e-9:          # strict: first best action on ties
                        best_q, best_a = q, a
                self.value[t, x, y] = best_q
                self.policy[t, x, y] = best_a
        return self

    def act(self, state):
        """Best action for state (hour, x, y)."""
        t, x, y = state
        return int(self.policy[t, x, y])


# ---------------------------------------------------------------------------
# Your learning agents (Parts III and IV)
# ---------------------------------------------------------------------------


class QLearningAgent(LearningAgent):
    """Task 8: Q-learning.

    Note: np.argmax returns the first of several equal values. When actions
    are tied (for instance, a table full of zeros), it always picks action 0.
    Here ties are broken at random (with self.rng), so that no direction is
    favoured by default.

    Note: without discount (gamma = 1), Q(state, action) estimates the catch
    from that state until night, not the catch of a single hour.

    Memory
    ------
    self.Q : array (HOURS, SIZE, SIZE, N_ACTIONS). Q[t, x, y, a] is the estimated
        catch from hour t at cell (x, y) until night if the boat takes action a
        now and then acts as well as it can.

    Choice (epsilon-greedy)
    -----------------------
    With probability epsilon, a random action (exploration); otherwise the
    action with the largest Q (exploitation, random among ties).

    Parameters
    ----------
    alpha : float
        Step size: how far Q moves toward the new target after each hour.
    epsilon : float
        Exploration rate (probability of a random action).
    epsilon_decay : float or None
        If set, epsilon on day d is epsilon / (1 + d / epsilon_decay)
        (e.g. 1000 for Task 12). None: constant epsilon.
    q_init : float
        Initial value of every Q entry. A large value (optimistic) makes every
        untried action look good, which pushes the agent to try it.
    gamma : float
        Discount factor (1.0: no discount).
    seed : int or None
        Seed of self.rng.
    """

    def __init__(self, alpha=0.1, epsilon=0.1, epsilon_decay=None, q_init=0.0,
                 gamma=1.0, seed=None):
        super().__init__(gamma=gamma, seed=seed)
        self.alpha = alpha
        self.epsilon0 = epsilon
        self.epsilon_decay = epsilon_decay
        self.q_init = q_init
        self.Q = np.full((HOURS, SIZE, SIZE, N_ACTIONS), float(q_init))

    @property
    def epsilon(self):
        """Exploration rate of the current day."""
        if self.epsilon_decay is None:
            return self.epsilon0
        return self.epsilon0 / (1.0 + self.day / self.epsilon_decay)

    def _argmax(self, q):
        """Index of the largest value, chosen at random among ties."""
        best = np.flatnonzero(q >= q.max() - 1e-12)
        return int(self.rng.choice(best))

    def choose(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        t, x, y = state
        return self._argmax(self.Q[t, x, y])

    def _target(self, reward, next_state, next_action, done):
        """Q-learning target: reward + gamma * max_a' Q(next_state, a')."""
        if done:
            return reward                       # end of the day: no future value
        nt, nx, ny = next_state
        return reward + self.gamma * self.Q[nt, nx, ny].max()

    def update(self, state, action, reward, next_state, next_action, done):
        t, x, y = state
        target = self._target(reward, next_state, next_action, done)
        self.Q[t, x, y, action] += self.alpha * (target - self.Q[t, x, y, action])

    def greedy(self, state):
        t, x, y = state
        q = self.Q[t, x, y]
        return int(np.argmax(q))                # deterministic, for evaluate()


# Tasks 11 and 12 (optional): SARSA.


class SarsaAgent(QLearningAgent):
    """Tasks 11 and 12: SARSA (on-policy TD control).

    Same memory, parameters and epsilon-greedy choice as QLearningAgent. Only
    the target changes: SARSA uses the action the agent has actually chosen
    for the next hour (next_action, exploration included) instead of the best
    one:
        target = reward + gamma * Q(next_state, next_action)
    It therefore learns the value of the policy it really follows, random
    moves included, and avoids routes where one exploratory move is costly
    (e.g. sailing next to rocks).
    """

    def _target(self, reward, next_state, next_action, done):
        if done:
            return reward
        nt, nx, ny = next_state
        return reward + self.gamma * self.Q[nt, nx, ny, next_action]
