"""
main.py — OpenCog AGI Framework Demo
======================================
Demonstrates the full OpenCog cognitive architecture:
  • AtomSpace hypergraph knowledge representation
  • PLN probabilistic reasoning (Deduction, Induction, Abduction, Analogy)
  • ECAN attention dynamics (shifting & drifting attention)
  • ROCCA-style rational agent in a grid world

Run:
  python main.py
  python main.py --demo pln
  python main.py --demo ecan
  python main.py --demo agent
  python main.py --demo all
"""

import sys
import argparse
from core.atomspace import AtomSpace, TruthValue, AttentionValue, AtomType
from core.pln       import PLN
from core.ecan      import ECAN
from core.agent     import ROCCAAgent, GridWorld

BANNER = """
╔══════════════════════════════════════════════════════════╗
║         OpenCog AGI Framework — Python Implementation    ║
║   AtomSpace · PLN · ECAN · ROCCA Agent                  ║
║   Based on Goertzel et al. (2008–2023)                   ║
╚══════════════════════════════════════════════════════════╝
"""


# ─────────────────────────────────────────────
#  Demo 1: AtomSpace + PLN
# ─────────────────────────────────────────────

def demo_pln():
    print("\n" + "═"*60)
    print("  DEMO 1 — Probabilistic Logic Networks (PLN)")
    print("  Reasoning under uncertainty across a knowledge base")
    print("═"*60)

    as_ = AtomSpace("biology")

    # ── Build knowledge graph ──
    cat     = as_.concept("cat",      strength=0.9, confidence=0.95)
    mammal  = as_.concept("mammal",   strength=0.9, confidence=0.95)
    animal  = as_.concept("animal",   strength=1.0, confidence=1.00)
    tiger   = as_.concept("tiger",    strength=0.9, confidence=0.90)
    danger  = as_.concept("dangerous",strength=0.8, confidence=0.80)
    pet     = as_.concept("pet",      strength=0.7, confidence=0.70)
    fluffy  = as_.concept("fluffy",   strength=0.6, confidence=0.60)

    # Facts (InheritanceLinks)
    as_.inheritance(cat,    mammal, strength=0.99, confidence=0.99)
    as_.inheritance(mammal, animal, strength=0.99, confidence=0.99)
    as_.inheritance(tiger,  mammal, strength=0.99, confidence=0.99)
    as_.inheritance(cat,    pet,    strength=0.80, confidence=0.85)

    # Implication mirrors of inheritance (needed for PLN deduction)
    as_.implication(cat,    mammal, strength=0.99, confidence=0.99)
    as_.implication(mammal, animal, strength=0.99, confidence=0.99)
    as_.implication(tiger,  mammal, strength=0.99, confidence=0.99)

    # Additional rules (ImplicationLinks)
    as_.implication(tiger,  danger, strength=0.95, confidence=0.90)
    as_.implication(cat,    fluffy, strength=0.70, confidence=0.75)

    print("\n  Initial AtomSpace:")
    print(f"  {as_.summary()}\n")
    as_.print_atoms(AtomType.INHERITANCE)
    as_.print_atoms(AtomType.IMPLICATION)

    pln = PLN(as_)

    # ── Deduction: cat→mammal, mammal→animal  ⊢  cat→animal ──
    print("\n  ─── Deduction ───────────────────────────────────────")
    print("  (cat → mammal) ∧ (mammal → animal)  ⊢  (cat → animal)")
    r1 = pln.deduction(cat, mammal, animal)
    print(f"  Result: {r1}")

    # ── Deduction: tiger→mammal, mammal→animal ⊢ tiger→animal ──
    r2 = pln.deduction(tiger, mammal, animal)
    print(f"\n  (tiger→mammal) ∧ (mammal→animal)  ⊢  (tiger→animal)")
    print(f"  Result: {r2}")

    # ── Analogy: cat~tiger (via mammal), tiger→dangerous ⊢ cat→dangerous? ──
    print("\n  ─── Analogy ─────────────────────────────────────────")
    print("  cat and tiger share mammal ancestor → is cat dangerous?")
    r3 = pln.analogy(cat, tiger, danger)
    if r3:
        print(f"  Result: {r3}")
    else:
        # Need a similarity link first
        as_.inheritance(cat, tiger, strength=0.35, confidence=0.5)
        r3 = pln.analogy(cat, tiger, danger)
        print(f"  Result: {r3}")

    # ── Induction: cat→fluffy, cat→pet ⊢  fluffy→pet? ──
    print("\n  ─── Induction ───────────────────────────────────────")
    print("  (cat→fluffy) ∧ (cat→pet)  ⊢  are fluffy things pets?")
    r4 = pln.induction(cat, pet, fluffy)
    if r4:
        print(f"  Result: {r4}")

    # ── Forward Chaining ──────────────────────
    print("\n  ─── Forward Chaining (3 steps) ──────────────────────")
    new_inf = pln.forward_chain(steps=3)
    print(f"  Derived {len(new_inf)} new implications automatically")
    for r in new_inf[:3]:
        print(f"    {r.rule}: {r.conclusion}")

    print(f"\n  Final AtomSpace: {as_.summary()}")


# ─────────────────────────────────────────────
#  Demo 2: ECAN — Shifting & Drifting Attention
# ─────────────────────────────────────────────

def demo_ecan():
    print("\n" + "═"*60)
    print("  DEMO 2 — ECAN: Shifting & Drifting Attention")
    print("  Replicating Belachew et al. (2018) reading experiment")
    print("═"*60)

    as_ = AtomSpace("reading")

    # Insect-domain concepts
    insect      = as_.concept("insect")
    bee         = as_.concept("bee")
    ant         = as_.concept("ant")
    mosquito    = as_.concept("mosquito")
    sting       = as_.concept("sting")
    honey       = as_.concept("honey")
    flight      = as_.concept("flight")

    # Poison-domain concepts
    poison      = as_.concept("poison")
    toxic       = as_.concept("toxic")
    chemical    = as_.concept("chemical")
    insecticide = as_.concept("insecticide")   # ← should activate after both
    venom       = as_.concept("venom")

    # Build associative structure (Hebbian priors)
    as_.hebbian(insect, bee,         strength=0.8)
    as_.hebbian(insect, ant,         strength=0.7)
    as_.hebbian(insect, mosquito,    strength=0.7)
    as_.hebbian(insect, sting,       strength=0.5)
    as_.hebbian(bee,    honey,       strength=0.8)
    as_.hebbian(bee,    sting,       strength=0.6)
    as_.hebbian(mosquito, sting,     strength=0.7)
    as_.hebbian(poison, toxic,       strength=0.9)
    as_.hebbian(poison, chemical,    strength=0.7)
    as_.hebbian(poison, insecticide, strength=0.6)   # key link
    as_.hebbian(sting,  venom,       strength=0.6)
    as_.hebbian(insect, insecticide, strength=0.5)   # key link
    as_.hebbian(toxic,  insecticide, strength=0.7)   # key link

    ecan = ECAN(as_)

    print("\n  Phase 1: Reading about insects (stimulate insect domain)...")
    for concept in [insect, bee, ant, mosquito, sting, honey, flight]:
        ecan.stimulate(concept, amount=25.0)
    ecan.run(ticks=4)
    print("\n  Top concepts after insect reading:")
    for a in ecan.top_atoms(6):
        print(f"    {a.name:<20} STI={a.av.sti:.1f}")

    print("\n  Phase 2: Reading about poisons (stimulate poison domain)...")
    for concept in [poison, toxic, chemical, venom]:
        ecan.stimulate(concept, amount=25.0)
    # Slightly reduce insect stimulation (topic has shifted)
    ecan.run(ticks=4)

    print("\n  Top concepts after poison reading:")
    for a in ecan.top_atoms(8):
        print(f"    {a.name:<20} STI={a.av.sti:.1f}")

    sti_insecticide = insecticide.av.sti
    print(f"\n  Key result — 'insecticide' STI = {sti_insecticide:.1f}")
    if sti_insecticide > 5.0:
        print("  ✓ ECAN activated 'insecticide' via associative spreading!")
        print("    (insect-priming + poison-reading → insecticide)")
        print("    This replicates the 'drifting attention' result of")
        print("    Belachew et al. (2018) — emergent associative recall.")
    else:
        print("  (insecticide activation was low — try more ticks)")

    ecan.attention_report()

    # Plot history for key concepts
    ecan.plot_history(["insect", "poison", "insecticide", "bee", "toxic"])


# ─────────────────────────────────────────────
#  Demo 3: ROCCA Agent
# ─────────────────────────────────────────────

def demo_agent():
    print("\n" + "═"*60)
    print("  DEMO 3 — ROCCA-Style Rational Agent")
    print("  PLN + ECAN + Thompson Sampling in a Grid World")
    print("═"*60)

    print("""
  Grid World Legend:
    A = Agent    G = Goal (+10)    D = Danger (-5)
    R = Resource (+3)    E = Empty
  """)

    # Run 3 episodes; agent learns across episodes
    agent = ROCCAAgent()
    total_score = 0

    for ep in range(1, 3):
        print(f"\n  ──── Episode {ep} ────────────────────────────────────")
        world = GridWorld()
        print(f"  Initial grid:\n")
        for line in world.render().split("\n"):
            print(f"    {line}")
        print()

        score = agent.run_episode(world, verbose=True)
        total_score += score

        print(f"\n  Grid after episode:")
        for line in world.render().split("\n"):
            print(f"    {line}")

    print(f"\n{'═'*60}")
    print(f"  TRAINING COMPLETE — 3 episodes")
    print(f"  Total score: {total_score}")
    print(f"{'═'*60}")
    agent.schema_report()


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────

def main():
    print(BANNER)

    parser = argparse.ArgumentParser(
        description="OpenCog AGI Framework — Python Demo"
    )
    parser.add_argument(
        "--demo",
        choices=["pln", "ecan", "agent", "all"],
        default="all",
        help="Which demo to run (default: all)",
    )
    args = parser.parse_args()

    demos = {
        "pln":   demo_pln,
        "ecan":  demo_ecan,
        "agent": demo_agent,
    }

    if args.demo == "all":
        for fn in demos.values():
            fn()
    else:
        demos[args.demo]()

    print("\n\n  Done! For more on OpenCog, see:")
    print("  https://opencog.org | https://github.com/opencog/opencog")
    print("  Goertzel et al., 'OpenCog Hyperon' (2023)\n")


if __name__ == "__main__":
    main()
