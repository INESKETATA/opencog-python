"""
agent.py — ROCCA-Style Rational Agent
======================================
Rational OpenCog Controlled Agent (ROCCA) — uses PLN + ECAN + pattern mining
to act rationally in an uncertain environment.

Agent loop:
  1. Perceive  → encode world state as AtomSpace atoms
  2. Mine      → discover patterns (Context ∧ Action → Goal)
  3. Plan      → PLN temporal reasoning over schemata
  4. Select    → Thompson Sampling over candidate plans
  5. Act       → execute chosen action
  6. Learn     → update schema truth values from outcome

Reference: Geisweiller & Yusuf, 'Rational OpenCog Controlled Agent' (SingularityNET)
"""

from __future__ import annotations
import random
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from core.atomspace import AtomSpace, Atom, Node, Link, AtomType, TruthValue, AttentionValue
from core.pln   import PLN
from core.ecan  import ECAN


# ─────────────────────────────────────────────
#  Environment: Simple Grid World
# ─────────────────────────────────────────────

@dataclass
class GridWorld:
    """
    A simple 5×5 grid world for the agent to navigate.

    Cells:
      'E' = empty   'G' = goal (reward)
      'D' = danger  'R' = resource
    """
    size: int = 5
    agent_pos: Tuple[int, int] = (0, 0)
    grid: List[List[str]] = field(default_factory=list)
    score: int = 0
    steps: int = 0
    MAX_STEPS: int = 30

    def __post_init__(self):
        if not self.grid:
            self.grid = [["E"] * self.size for _ in range(self.size)]
            # Place static objects
            self.grid[4][4] = "G"   # goal
            self.grid[2][2] = "D"   # danger
            self.grid[1][3] = "R"   # resource
            self.grid[3][1] = "R"   # resource
            self.grid[4][2] = "G"   # second goal

    def get_cell(self, r: int, c: int) -> str:
        if 0 <= r < self.size and 0 <= c < self.size:
            return self.grid[r][c]
        return "W"   # Wall

    def cell_at_agent(self) -> str:
        return self.get_cell(*self.agent_pos)

    def adjacent_cells(self) -> Dict[str, str]:
        r, c = self.agent_pos
        return {
            "north": self.get_cell(r - 1, c),
            "south": self.get_cell(r + 1, c),
            "east":  self.get_cell(r, c + 1),
            "west":  self.get_cell(r, c - 1),
        }

    def apply_action(self, action: str) -> Tuple[int, bool]:
        """
        Returns (reward, done).
        """
        self.steps += 1
        r, c = self.agent_pos
        moves = {"north": (-1, 0), "south": (1, 0),
                 "east": (0, 1),   "west":  (0, -1)}

        if action in moves:
            dr, dc = moves[action]
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.size and 0 <= nc < self.size:
                self.agent_pos = (nr, nc)

        cell = self.cell_at_agent()
        reward = 0
        done = False

        if cell == "G":
            reward = 10
            self.score += reward
            done = True
        elif cell == "D":
            reward = -5
            self.score += reward
        elif cell == "R":
            reward = 3
            self.score += reward
            self.grid[self.agent_pos[0]][self.agent_pos[1]] = "E"

        if self.steps >= self.MAX_STEPS:
            done = True

        return reward, done

    def render(self) -> str:
        lines = []
        for r in range(self.size):
            row = ""
            for c in range(self.size):
                if (r, c) == self.agent_pos:
                    row += "A "
                else:
                    row += self.grid[r][c] + " "
            lines.append(row)
        return "\n".join(lines)


# ─────────────────────────────────────────────
#  Cognitive Schema
# ─────────────────────────────────────────────

@dataclass
class CogSchema:
    """
    Cognitive Schema:  Context ∧ Action →ᵀ Goal (TV)
    If context C holds and action A is taken, goal G is achieved
    with probability TV.strength after TV.confidence weight of evidence.
    """
    context: str          # e.g. "near_resource"
    action:  str          # e.g. "east"
    goal:    str          # e.g. "got_resource"
    tv:      TruthValue = field(default_factory=lambda: TruthValue(0.5, 0.1))
    uses:    int = 0      # how many times this schema was tried
    hits:    int = 0      # how many times it led to goal

    def update(self, success: bool):
        """Update truth value based on observed outcome (beta update)."""
        self.uses += 1
        if success:
            self.hits += 1
        # Bayesian update: strength = hits/uses, confidence grows with evidence
        self.tv.strength   = self.hits / self.uses
        self.tv.confidence = min(0.99, self.uses / (self.uses + 10))

    def __repr__(self):
        return (f"Schema({self.context!r} ∧ {self.action!r} → {self.goal!r} "
                f"{self.tv}  uses={self.uses})")


# ─────────────────────────────────────────────
#  ROCCA Agent
# ─────────────────────────────────────────────

class ROCCAAgent:
    """
    Rational OpenCog Controlled Agent.

    Maintains an AtomSpace knowledge base and uses PLN + ECAN to
    select actions via Thompson Sampling over cognitive schemata.
    """

    ACTIONS = ["north", "south", "east", "west"]

    def __init__(self):
        self.atomspace = AtomSpace("agent")
        self.pln       = PLN(self.atomspace)
        self.ecan      = ECAN(self.atomspace)
        self.schemata: Dict[str, CogSchema] = {}
        self.episode_log: List[Dict] = []
        self._init_knowledge()

    def _init_knowledge(self):
        """Seed AtomSpace with prior knowledge and initial Hebbian connections."""
        as_ = self.atomspace

        # Concepts
        self.goal_concept     = as_.concept("goal",     strength=1.0, confidence=0.9)
        self.danger_concept   = as_.concept("danger",   strength=1.0, confidence=0.9)
        self.resource_concept = as_.concept("resource", strength=1.0, confidence=0.9)
        self.empty_concept    = as_.concept("empty",    strength=1.0, confidence=0.5)

        # Actions
        for action in self.ACTIONS:
            as_.concept(action, strength=0.5, confidence=0.3)

        # Priors: goal cells are good; danger cells are bad
        good = as_.concept("positive_outcome", strength=0.9, confidence=0.7)
        bad  = as_.concept("negative_outcome", strength=0.9, confidence=0.7)
        as_.implication(self.goal_concept,     good, strength=0.95, confidence=0.8)
        as_.implication(self.danger_concept,   bad,  strength=0.90, confidence=0.8)
        as_.implication(self.resource_concept, good, strength=0.80, confidence=0.7)

        # Hebbian priors (resource ↔ goal are both "good")
        as_.hebbian(self.goal_concept, self.resource_concept, strength=0.4)

    # ── Perception ───────────────────────────

    def perceive(self, world: GridWorld) -> Dict[str, str]:
        """
        Encode world state as AtomSpace atoms.
        Stimulate relevant concept nodes via ECAN.
        """
        state = {}
        cell = world.cell_at_agent()
        adj  = world.adjacent_cells()

        state["current_cell"] = cell

        # Context: prefer goal/resource/danger on current cell,
        # then check adjacent cells for lookahead context
        cell_map = {"G": "near_goal", "D": "near_danger",
                    "R": "near_resource", "E": "open_space"}
        context = cell_map.get(cell, "open_space")

        # If standing on empty, check if any adjacent cell is special
        if context == "open_space":
            for adj_cell in adj.values():
                if adj_cell in ("G", "R", "D"):
                    context = cell_map[adj_cell]
                    break

        state["context"] = context

        # Stimulate relevant concept nodes (only occasionally to save time)
        stim_map = {
            "near_goal":     self.goal_concept,
            "near_danger":   self.danger_concept,
            "near_resource": self.resource_concept,
        }
        if context in stim_map:
            self.ecan.stimulate(stim_map[context], amount=30.0)

        state["position"] = world.agent_pos
        state["score"]    = world.score

        ctx_node = self.atomspace.concept(context, strength=0.9, confidence=0.7)
        self.ecan.stimulate(ctx_node, amount=20.0)
        state["ctx_atom"] = ctx_node

        # Run ECAN every 5 steps to avoid slowdown
        if world.steps % 5 == 0:
            self.ecan.step()

        return state

    # ── Pattern Mining ───────────────────────

    def mine_patterns(self, state: Dict) -> List[CogSchema]:
        """
        Discover / retrieve relevant cognitive schemata for current context.
        In a full implementation this would run hypergraph pattern mining;
        here we use the schema table with context matching.
        """
        context = state.get("context", "open_space")
        relevant = [s for s in self.schemata.values()
                    if s.context == context and s.tv.confidence > 0.05]
        # Seed unexplored schemata for this context
        for action in self.ACTIONS:
            key = f"{context}:{action}"
            if key not in self.schemata:
                self.schemata[key] = CogSchema(
                    context=context,
                    action=action,
                    goal="positive_outcome",
                    tv=TruthValue(0.5, 0.05),
                )
                relevant.append(self.schemata[key])
        return relevant

    # ── Action Selection (Thompson Sampling) ─

    def select_action(self, schemata: List[CogSchema],
                      epsilon: float = 0.15) -> str:
        """
        Thompson Sampling over candidate schemata with ε-greedy exploration.
        Approximates the Solomonoff distribution — balances exploration / exploitation.

        For each schema, sample from Beta(hits+1, uses-hits+1) and pick max.
        ε fraction of the time we pick a random action (exploration).
        """
        # ε-greedy exploration
        if random.random() < epsilon:
            return random.choice(self.ACTIONS)

        if not schemata:
            return random.choice(self.ACTIONS)

        seen_actions = {}
        for schema in schemata:
            alpha = schema.hits + 1
            beta  = (schema.uses - schema.hits) + 1
            sample = self._beta_sample(alpha, beta)
            if schema.action not in seen_actions or sample > seen_actions[schema.action]:
                seen_actions[schema.action] = sample

        # Ensure all actions are represented (uniform prior for unseen)
        for action in self.ACTIONS:
            if action not in seen_actions:
                seen_actions[action] = self._beta_sample(1, 1)

        best_action = max(seen_actions, key=seen_actions.get)
        return best_action

    @staticmethod
    def _beta_sample(alpha: float, beta: float) -> float:
        """Sample from Beta(alpha, beta) distribution."""
        try:
            x = random.gammavariate(alpha, 1)
            y = random.gammavariate(beta, 1)
            return x / (x + y) if (x + y) > 0 else 0.5
        except Exception:
            return random.random()

    # ── Learning ─────────────────────────────

    def learn(self, state: Dict, action: str, reward: int, next_state: Dict):
        """
        Update schema truth values based on observed outcome.
        Reinforces successful (Context, Action) → Goal patterns.
        """
        context = state.get("context", "open_space")
        key     = f"{context}:{action}"
        success = reward > 0

        if key in self.schemata:
            self.schemata[key].update(success)
        else:
            s = CogSchema(context=context, action=action, goal="positive_outcome")
            s.update(success)
            self.schemata[key] = s

        # PLN: run forward chaining to derive new rules from learned patterns
        if success and self.atomspace.get_node(AtomType.CONCEPT, context):
            ctx  = self.atomspace.get_node(AtomType.CONCEPT, context)
            act  = self.atomspace.get_node(AtomType.CONCEPT, action)
            good = self.atomspace.get_node(AtomType.CONCEPT, "positive_outcome")
            if ctx and act and good:
                self.pln.deduction(ctx, act, good)

    # ── Full Episode ─────────────────────────

    def run_episode(self, world: GridWorld, verbose: bool = True) -> int:
        """Run one full episode until goal or max steps. Returns total score."""
        if verbose:
            print(f"\n{'═'*55}")
            print(f"  ROCCA Agent — Episode Start")
            print(f"{'═'*55}")

        done = False
        while not done:
            state    = self.perceive(world)
            schemata = self.mine_patterns(state)
            action   = self.select_action(schemata)
            reward, done = world.apply_action(action)
            next_state   = self.perceive(world)
            self.learn(state, action, reward, next_state)

            self.episode_log.append({
                "step":    world.steps,
                "pos":     state["position"],
                "context": state["context"],
                "action":  action,
                "reward":  reward,
            })

            if verbose:
                r_str = f"+{reward}" if reward >= 0 else str(reward)
                print(f"  Step {world.steps:2d} | pos={state['position']} "
                      f"| ctx={state['context']:<15} "
                      f"| action={action:<6} | reward={r_str}")

        if verbose:
            print(f"\n  Episode finished in {world.steps} steps | Score: {world.score}")
            print(f"\n{'─'*55}")
            print(f"  Top 5 Learned Schemata:")
            top = sorted(self.schemata.values(),
                         key=lambda s: s.tv.strength * s.tv.confidence,
                         reverse=True)[:5]
            for s in top:
                print(f"    {s}")
            self.ecan.attention_report()

        return world.score

    def schema_report(self):
        print(f"\n  All Learned Schemata ({len(self.schemata)}):")
        for s in sorted(self.schemata.values(),
                        key=lambda x: -x.tv.confidence):
            print(f"    {s}")
