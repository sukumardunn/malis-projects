"""Agents for Fishing Season (MALIS, Project 1).

This file is a skeleton. Write all your agents in it.

Do NOT modify the classes Agent and ContextualAgent, nor the function play():
they define how every agent interacts with the simulator, and they are used
to run your agents during grading.

How an agent works
------------------
For each season, play(agent, bay) calls:

    agent.reset()                     once, before the first day
    spot = agent.choose()             every day: return a spot, 0 to 4
    agent.update(spot, catch)         every day: the catch you observed

An agent only learns through update(). It must not look at the bay itself.

Contextual agents (Part IV, optional) follow the same pattern, but receive the
morning conditions x (numpy array [wind_kmh, waves_m, tide_m]):

    spot = agent.choose(x)
    agent.update(x, spot, catch)

Example
-------
    from fishing import FishingBay
    from agents import RandomAgent, play

    bay = FishingBay(season=1, seed=0)
    total = play(RandomAgent(seed=0), bay)
"""
import numpy as np

from fishing import ContextualBay, FishingBay

# ---------------------------------------------------------------------------
# Provided: do not modify
# ---------------------------------------------------------------------------


class Agent:
    """Base class for the agents of Parts II and III.

    Parameters
    ----------
    n_spots : int
        Number of fishing spots (5 in the game).
    seed : int or None
        Seed of the agent's own random generator, self.rng. Use self.rng for
        any random decision, so that results can be reproduced.
    """

    def __init__(self, n_spots=5, seed=None):
        self.n_spots = n_spots
        self.rng = np.random.default_rng(seed)

    def reset(self):
        """Called once at the start of every season. Clear what the agent learned."""

    def choose(self):
        """Return the spot to fish today, an int between 0 and n_spots - 1."""
        raise NotImplementedError

    def update(self, spot, catch):
        """Called after each day with the spot chosen and the catch observed (kg)."""


class ContextualAgent:
    """Base class for the agents of Part IV (contextual bay).

    Same as Agent, except that choose() and update() also receive x, the
    conditions of the day: numpy array [wind_kmh, waves_m, tide_m].
    """

    def __init__(self, n_spots=5, seed=None):
        self.n_spots = n_spots
        self.rng = np.random.default_rng(seed)

    def reset(self):
        """Called once at the start of every season. Clear what the agent learned."""

    def choose(self, x):
        """Return the spot to fish today given the conditions x."""
        raise NotImplementedError

    def update(self, x, spot, catch):
        """Called after each day with the conditions, the spot chosen and the catch observed."""


def play(agent, bay):
    """Play one full season of bay with agent. Returns the total catch (kg).

    Works with FishingBay and Agent, or with ContextualBay and ContextualAgent.
    The bay is reset first, so the same bay can be played by several agents.
    """
    contextual = isinstance(bay, ContextualBay)
    if contextual and not isinstance(agent, ContextualAgent):
        raise TypeError("a ContextualBay must be played by a ContextualAgent")
    if not contextual and not isinstance(agent, Agent):
        raise TypeError("a FishingBay must be played by an Agent")
    bay.reset()
    agent.reset()
    while not bay.done:
        if contextual:
            x = bay.observe_array()
            spot = int(agent.choose(x))
            catch = bay.fish(spot)
            agent.update(x, spot, catch)
        else:
            spot = int(agent.choose())
            catch = bay.fish(spot)
            agent.update(spot, catch)
    return bay.total


# ---------------------------------------------------------------------------
# Provided example agents (baselines)
# ---------------------------------------------------------------------------


class RandomAgent(Agent):
    """Chooses a spot uniformly at random every day. Learns nothing."""

    def choose(self):
        return int(self.rng.integers(self.n_spots))


# ---------------------------------------------------------------------------
# Your agents
# ---------------------------------------------------------------------------


class HumanRuleAgent(Agent):
    """
    Rule:
      1. Explore each spot for 2 days per spot in long seasons,
         1 day per spot in the short season
      2. Compute the running average catch of each spot
      3. Pick the spot with the highest avg. and exploit it
      4. If the catch is < 6 kg, shift to the next-best spot by avg.
    """

    def __init__(self, n_spots=5, seed=None, season=1):
        super().__init__(n_spots=n_spots, seed=seed)
        self.season = season
        self.day = 0
        self.sums = {s: 0.0 for s in range(n_spots)}
        self.counts = {s: 0 for s in range(n_spots)}
        self.last_catch = None
        self.current_spot = None
        self.explore_target = 2 if season in (1, 3) else 1

    def reset(self):
        self.day = 0
        self.sums = {s: 0.0 for s in range(self.n_spots)}
        self.counts = {s: 0 for s in range(self.n_spots)}
        self.last_catch = None
        self.current_spot = None
        self.explore_target = 2 if self.season in (1, 3) else 1

    def _best_spots(self):
        means = {s: self.sums[s] / self.counts[s] for s in range(self.n_spots) if self.counts[s] > 0}
        if not means:
            return list(range(self.n_spots))
        ordered = sorted(means.items(), key=lambda kv: kv[1], reverse=True)
        return [spot for spot, _ in ordered]

    def choose(self):
        # Explore each spot a little before committing to a strategy.
        for spot in range(self.n_spots):
            if self.counts[spot] < self.explore_target:
                self.current_spot = spot
                return spot

        # Once exploration is done, use the best average as the primary choice.
        ranked = self._best_spots()
        if self.current_spot is None or self.current_spot not in ranked:
            self.current_spot = ranked[0]

        # If the current choice underperformed, move to the next-best spot.
        if self.last_catch is not None and self.last_catch < 8.0:
            current_rank = ranked.index(self.current_spot)
            if current_rank + 1 < len(ranked):
                self.current_spot = ranked[current_rank + 1]

        return self.current_spot

    def update(self, spot, catch):
        self.day += 1
        self.last_catch = catch
        self.sums[spot] += catch
        self.counts[spot] += 1
        self.current_spot = spot


class EpsilonGreedyAgent(Agent):
    """Classic epsilon-greedy bandit: explore randomly with probability epsilon,
    otherwise choose the empirically best spot.
    """

    def __init__(self, n_spots=5, seed=None, epsilon=0.1):
        super().__init__(n_spots=n_spots, seed=seed)
        self.epsilon = epsilon
        self.counts = {s: 0 for s in range(n_spots)}
        self.sums = {s: 0.0 for s in range(n_spots)}

    def reset(self):
        self.counts = {s: 0 for s in range(self.n_spots)}
        self.sums = {s: 0.0 for s in range(self.n_spots)}

    def choose(self):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_spots))
        means = {s: self.sums[s] / self.counts[s] if self.counts[s] > 0 else -np.inf for s in range(self.n_spots)}
        return max(range(self.n_spots), key=lambda s: means[s])

    def update(self, spot, catch):
        self.counts[spot] += 1
        self.sums[spot] += catch


class UCB1Agent(Agent):
    """Upper Confidence Bound 1 algorithm. It balances exploration and exploitation
    using the optimistic bonus sqrt(2 log t / n_j).
    """

    def __init__(self, n_spots=5, seed=None, c=2.0):
        super().__init__(n_spots=n_spots, seed=seed)
        self.c = c
        self.counts = {s: 0 for s in range(n_spots)}
        self.sums = {s: 0.0 for s in range(n_spots)}
        self.t = 0

    def reset(self):
        self.counts = {s: 0 for s in range(self.n_spots)}
        self.sums = {s: 0.0 for s in range(self.n_spots)}
        self.t = 0

    def choose(self):
        self.t += 1
        if self.t <= self.n_spots:
            return self.t - 1
        scores = []
        for spot in range(self.n_spots):
            mean = self.sums[spot] / self.counts[spot]
            bonus = self.c * np.sqrt(np.log(self.t) / self.counts[spot])
            scores.append((mean + bonus, spot))
        return max(scores, key=lambda x: x[0])[1]

    def update(self, spot, catch):
        self.counts[spot] += 1
        self.sums[spot] += catch


