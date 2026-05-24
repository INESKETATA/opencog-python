"""
tests/test_opencog.py — Unit Tests
====================================
Tests for AtomSpace, PLN, ECAN, and Agent components.
Run:  python -m pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.atomspace import AtomSpace, TruthValue, AttentionValue, AtomType, Node, Link
from core.pln       import PLN
from core.ecan      import ECAN
from core.agent     import ROCCAAgent, GridWorld


# ─────────────────────────────────────────────
#  TruthValue Tests
# ─────────────────────────────────────────────

def test_truth_value_clamp():
    tv = TruthValue(1.5, -0.3)
    assert tv.strength == 1.0
    assert tv.confidence == 0.0

def test_truth_value_merge():
    tv1 = TruthValue(0.8, 0.9)
    tv2 = TruthValue(0.4, 0.9)
    merged = tv1.merge(tv2)
    assert 0.4 < merged.strength < 0.8
    assert merged.confidence > 0.0

def test_truth_value_repr():
    tv = TruthValue(0.75, 0.85)
    assert "0.75" in repr(tv) and "0.85" in repr(tv)


# ─────────────────────────────────────────────
#  AtomSpace Tests
# ─────────────────────────────────────────────

def test_atomspace_add_concept():
    as_ = AtomSpace()
    cat = as_.concept("cat")
    assert cat.name == "cat"
    assert cat.atom_type == AtomType.CONCEPT

def test_atomspace_dedup():
    as_ = AtomSpace()
    a1 = as_.concept("dog", strength=0.8, confidence=0.9)
    a2 = as_.concept("dog", strength=0.6, confidence=0.9)
    # Should return same atom (merged)
    retrieved = as_.get_node(AtomType.CONCEPT, "dog")
    assert retrieved is not None
    assert len(as_.get_by_type(AtomType.CONCEPT)) == 1

def test_atomspace_inheritance():
    as_ = AtomSpace()
    cat    = as_.concept("cat")
    mammal = as_.concept("mammal")
    link   = as_.inheritance(cat, mammal, strength=0.99, confidence=0.99)
    assert link.atom_type == AtomType.INHERITANCE
    assert link.outgoing[0].handle == cat.handle
    assert link.outgoing[1].handle == mammal.handle

def test_atomspace_implication():
    as_ = AtomSpace()
    a = as_.concept("A")
    b = as_.concept("B")
    imp = as_.implication(a, b, strength=0.8, confidence=0.7)
    assert imp.atom_type == AtomType.IMPLICATION

def test_atomspace_summary():
    as_ = AtomSpace("test")
    as_.concept("x")
    as_.concept("y")
    s = as_.summary()
    assert "test" in s


# ─────────────────────────────────────────────
#  PLN Tests
# ─────────────────────────────────────────────

def test_pln_deduction():
    as_    = AtomSpace()
    cat    = as_.concept("cat",    strength=0.9, confidence=0.9)
    mammal = as_.concept("mammal", strength=0.9, confidence=0.9)
    animal = as_.concept("animal", strength=1.0, confidence=1.0)
    as_.implication(cat,    mammal, strength=0.99, confidence=0.99)
    as_.implication(mammal, animal, strength=0.99, confidence=0.99)
    pln    = PLN(as_)
    result = pln.deduction(cat, mammal, animal)
    assert result is not None
    assert result.rule == "Deduction"
    assert result.tv.strength > 0.5
    assert result.tv.confidence > 0.0

def test_pln_deduction_no_premises():
    as_ = AtomSpace()
    a   = as_.concept("A")
    b   = as_.concept("B")
    c   = as_.concept("C")
    pln = PLN(as_)
    result = pln.deduction(a, b, c)   # no implications exist
    assert result is None

def test_pln_induction():
    as_ = AtomSpace()
    a   = as_.concept("robin", strength=0.7, confidence=0.8)
    b   = as_.concept("bird",  strength=0.8, confidence=0.9)
    c   = as_.concept("flies", strength=0.9, confidence=0.9)
    as_.implication(a, c, strength=0.9, confidence=0.8)
    as_.implication(b, c, strength=0.95, confidence=0.9)
    pln = PLN(as_)
    result = pln.induction(a, b, c)
    assert result is not None
    assert result.rule == "Induction"

def test_pln_forward_chain():
    as_ = AtomSpace()
    a   = as_.concept("A", strength=0.8, confidence=0.8)
    b   = as_.concept("B", strength=0.8, confidence=0.8)
    c   = as_.concept("C", strength=0.8, confidence=0.8)
    d   = as_.concept("D", strength=0.8, confidence=0.8)
    as_.implication(a, b, strength=0.9, confidence=0.9)
    as_.implication(b, c, strength=0.9, confidence=0.9)
    as_.implication(c, d, strength=0.9, confidence=0.9)
    pln     = PLN(as_)
    results = pln.forward_chain(steps=3)
    assert len(results) >= 1


# ─────────────────────────────────────────────
#  ECAN Tests
# ─────────────────────────────────────────────

def test_ecan_stimulate():
    as_  = AtomSpace()
    node = as_.concept("test_node")
    ecan = ECAN(as_)
    ecan.stimulate(node, amount=50.0)
    assert node.av.sti == 50.0

def test_ecan_decay():
    as_  = AtomSpace()
    node = as_.concept("decaying_node")
    ecan = ECAN(as_)
    ecan.stimulate(node, amount=50.0)
    ecan.step()
    assert node.av.sti < 50.0

def test_ecan_spreading():
    as_ = AtomSpace()
    a   = as_.concept("source")
    b   = as_.concept("target")
    as_.hebbian(a, b, strength=0.9)
    ecan = ECAN(as_)
    ecan.stimulate(a, amount=80.0)
    ecan.step()
    # b should have received some STI via spreading
    assert b.av.sti > 0.0

def test_ecan_hebbian_formation():
    as_ = AtomSpace()
    a   = as_.concept("A")
    b   = as_.concept("B")
    ecan = ECAN(as_)
    ecan.stimulate(a, amount=80.0)
    ecan.stimulate(b, amount=80.0)
    ecan.step()
    hebbian = as_.get_by_type(AtomType.HEBBIAN)
    # A Hebbian link should have formed
    assert len(hebbian) >= 1

def test_ecan_attentional_focus():
    as_ = AtomSpace()
    a   = as_.concept("active")
    b   = as_.concept("inactive")
    ecan = ECAN(as_)
    ecan.stimulate(a, amount=50.0)
    ecan.step()
    focus = ecan.attentional_focus()
    names = [x.name for x in focus if x.name]
    assert "active" in names

def test_ecan_history():
    as_ = AtomSpace()
    as_.concept("node")
    ecan = ECAN(as_)
    ecan.run(ticks=5)
    assert len(ecan.history) == 5


# ─────────────────────────────────────────────
#  Agent Tests
# ─────────────────────────────────────────────

def test_grid_world_init():
    world = GridWorld()
    assert world.agent_pos == (0, 0)
    assert world.score == 0

def test_grid_world_move():
    world = GridWorld()
    reward, done = world.apply_action("south")
    assert world.agent_pos == (1, 0)

def test_grid_world_wall():
    world = GridWorld()
    # Moving north from (0,0) should stay at (0,0)
    world.apply_action("north")
    assert world.agent_pos == (0, 0)

def test_agent_perceive():
    agent = ROCCAAgent()
    world = GridWorld()
    state = agent.perceive(world)
    assert "context" in state
    assert "position" in state

def test_agent_select_action():
    agent    = ROCCAAgent()
    world    = GridWorld()
    state    = agent.perceive(world)
    schemata = agent.mine_patterns(state)
    action   = agent.select_action(schemata)
    assert action in ROCCAAgent.ACTIONS

def test_agent_learns():
    agent = ROCCAAgent()
    world = GridWorld()
    state = agent.perceive(world)
    agent.learn(state, "east", 10, state)
    # Should have created a schema
    assert len(agent.schemata) >= 1

def test_agent_episode():
    agent = ROCCAAgent()
    world = GridWorld()
    score = agent.run_episode(world, verbose=False)
    assert isinstance(score, int)
    assert world.steps > 0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
