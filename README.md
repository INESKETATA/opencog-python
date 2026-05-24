# OpenCog AGI Framework — Python Implementation

> A functional Python implementation of core OpenCog cognitive architecture components:  
> **AtomSpace · PLN · ECAN · ROCCA Agent**

Based on research by Ben Goertzel et al. — *OpenCog Hyperon: A Framework for AGI at the Human Level and Beyond* (2023)

---

## 🧠 What is OpenCog?

OpenCog is an open-source framework for **Artificial General Intelligence (AGI)**.  
Unlike narrow AI (LLMs, classifiers), OpenCog targets machines that can **think, learn, and reason** across diverse domains through **Cognitive Synergy** — the tight coupling of multiple AI subsystems.

---

## 📦 Components Implemented

### 1. AtomSpace (`core/atomspace.py`)
The central hypergraph knowledge store. Stores all knowledge as typed, weighted **Atoms** and **Links**.

```python
from core.atomspace import AtomSpace, TruthValue

as_ = AtomSpace()
cat    = as_.concept("cat",    strength=0.9, confidence=0.95)
mammal = as_.concept("mammal", strength=0.9, confidence=0.95)
as_.inheritance(cat, mammal, strength=0.99, confidence=0.99)
```

Key features:
- `ConceptNode`, `PredicateNode`, `VariableNode` — typed nodes
- `InheritanceLink`, `ImplicationLink`, `HebbianLink` — relation types
- `TruthValue(strength, confidence)` — probabilistic assertions
- `AttentionValue(STI, LTI)` — cognitive resource allocation

---

### 2. PLN — Probabilistic Logic Networks (`core/pln.py`)
Uncertain inference engine. Chains truth values through logical rules.

```python
from core.pln import PLN

pln = PLN(atomspace)

# Deduction: cat→mammal ∧ mammal→animal  ⊢  cat→animal
result = pln.deduction(cat, mammal, animal)
print(result)  # TruthValue: <0.87, 0.72>

# Forward chaining: derive all reachable implications
new_inferences = pln.forward_chain(steps=3)
```

Inference rules implemented:
| Rule | Formula | Example |
|------|---------|---------|
| **Deduction** | A→B, B→C ⊢ A→C | cat→mammal, mammal→animal ⊢ cat→animal |
| **Induction** | A→C, B→C ⊢ A→B? | robin→flies, bird→flies ⊢ robin→bird? |
| **Abduction** | A→C, A→B ⊢ B→C? | smoke→fire, smoke→alarm ⊢ alarm→fire? |
| **Analogy** | A~B, B→C ⊢ A→C? | cat~tiger, tiger→danger ⊢ cat→danger? |

---

### 3. ECAN — Economic Attention Networks (`core/ecan.py`)
Governs cognitive resource allocation. Implements the **shifting & drifting attention** experiment from *Belachew et al. (2018)*.

```python
from core.ecan import ECAN

ecan = ECAN(atomspace)

# Stimulate concepts (perception / reading)
ecan.stimulate(insect_concept, amount=25.0)
ecan.run(ticks=4)   # spreads attention, forms Hebbian links

# Check what the agent is "thinking about"
focus = ecan.attentional_focus()
top   = ecan.top_atoms(5)
ecan.attention_report()
```

Key mechanisms:
- **STI spreading** via HebbianLinks (associative recall)  
- **STI decay** — cognitive forgetting (Goertzel 2011)  
- **Hebbian link formation** — co-activation strengthens associations  
- **Attentional focus** — atoms above STI threshold = working memory  

---

### 4. ROCCA Agent (`core/agent.py`)
Rational OpenCog Controlled Agent — uses PLN + ECAN + **Thompson Sampling** over cognitive schemata to act in a grid world.

```python
from core.agent import ROCCAAgent, GridWorld

agent = ROCCAAgent()
world = GridWorld()
score = agent.run_episode(world, verbose=True)
```

Cognitive loop:
```
Perceive → Mine Patterns → Plan (PLN) → Select (Thompson Sampling) → Act → Learn
```

Cognitive schemata format: `Context ∧ Action →ᵀ Goal`

---

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/opencog-python.git
cd opencog-python

# No external dependencies — pure Python 3.8+
python main.py              # run all demos
python main.py --demo pln   # PLN reasoning only
python main.py --demo ecan  # attention dynamics only
python main.py --demo agent # ROCCA agent only
```

### Run Tests
```bash
pip install pytest
python -m pytest tests/ -v
```

---

## 📂 Project Structure

```
opencog-python/
├── main.py                  # Entry point — all demos
├── core/
│   ├── atomspace.py         # AtomSpace hypergraph
│   ├── pln.py               # Probabilistic Logic Networks
│   ├── ecan.py              # Economic Attention Networks
│   └── agent.py             # ROCCA-style rational agent
├── tests/
│   └── test_opencog.py      # 25+ unit tests
└── README.md
```

---

## 🧪 Example Output

```
╔══════════════════════════════════════════════════════════╗
║         OpenCog AGI Framework — Python Implementation    ║
║   AtomSpace · PLN · ECAN · ROCCA Agent                  ║
╚══════════════════════════════════════════════════════════╝

  DEMO 1 — Probabilistic Logic Networks (PLN)
  ────────────────────────────────────────────
  (cat → mammal) ∧ (mammal → animal)  ⊢  (cat → animal)
  Result: [Deduction]
    Premises  : (ImplicationLink (ConceptNode "cat") ...) + ...
    Conclusion: (ImplicationLink (ConceptNode "cat") (ConceptNode "animal") <0.87, 0.72>)

  DEMO 2 — ECAN: Shifting & Drifting Attention
  ──────────────────────────────────────────────
  Key result — 'insecticide' STI = 18.4
  ✓ ECAN activated 'insecticide' via associative spreading!
    (insect-priming + poison-reading → insecticide)
    Replicates Belachew et al. (2018) emergent associative recall.
```

---

## 📚 References

- Goertzel et al. (2023) — *OpenCog Hyperon: A Framework for AGI at the Human Level and Beyond*
- Belachew, Goertzel, Ikle', Hanson (2018) — *Shifting and Drifting Attention in OpenCog*
- Geisweiller & Yusuf — *Rational OpenCog Controlled Agent (ROCCA)*
- Goertzel (2011) — *Lifelong Forgetting: A Critical Ingredient of Lifelong Learning* (AAAI)
- Goertzel & Duong (2009) — *OpenCog NS: Deeply-Interactive Hybrid Neural-Symbolic Architecture*

---

## 🔗 Links

- Official OpenCog: https://opencog.org  
- OpenCog Hyperon: https://github.com/trueagi-io/hyperon-experimental  
- SingularityNET: https://singularitynet.io  

---

## 📄 License

MIT License — free for academic and research use.
