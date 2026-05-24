"""
pln.py — Probabilistic Logic Networks (PLN)
============================================
OpenCog's core reasoning engine. Performs uncertain inference by chaining
truth values through logical rules: Deduction, Induction, Abduction, Analogy.

Reference: Goertzel et al., "Probabilistic Logic Networks" (2008)
"""

from __future__ import annotations
from typing import List, Optional, Tuple
from core.atomspace import AtomSpace, Atom, Link, Node, AtomType, TruthValue


# ─────────────────────────────────────────────
#  PLN Formulas
# ─────────────────────────────────────────────

def _deduction_strength(sAB: float, sBC: float, sA: float, sB: float, sC: float) -> float:
    """
    PLN Deduction Formula:
      A→B, B→C  ⊢  A→C
    strength(A→C) = s(B→C) * s(A→B) + s(¬B→C) * s(A→¬B)
    """
    if sB >= 1.0:
        sB = 0.9999
    sNotB_C  = (sC - sB * sBC) / (1 - sB)
    sA_NotB  = 1.0 - sAB
    result   = sBC * sAB + sNotB_C * sA_NotB
    return max(0.0, min(1.0, result))


def _induction_strength(sAC: float, sBC: float, sA: float, sB: float, sC: float) -> float:
    """
    PLN Induction Formula:
      A→C, B→C  ⊢  A→B   (learning generalisations)
    """
    if sC <= 0:
        return 0.0
    result = sAC * sA / sC
    return max(0.0, min(1.0, result))


def _abduction_strength(sAC: float, sAB: float, sA: float, sB: float, sC: float) -> float:
    """
    PLN Abduction Formula:
      A→C, A→B  ⊢  B→C   (hypothesising explanations)
    """
    if sAB <= 0 or sB <= 0:
        return 0.0
    result = sAC * sA / (sAB * sB) * sAB
    return max(0.0, min(1.0, result))


def _analogy_strength(sAB: float, sBC: float) -> float:
    """
    PLN Analogy Formula:
      A~B, B→C  ⊢  A→C   (applying known patterns to similar situations)
    """
    return max(0.0, min(1.0, sAB * sBC))


def _merge_confidence(c1: float, c2: float) -> float:
    """Combine confidences from two premises (harmonic-style merge)."""
    return (c1 * c2) / (c1 + c2 - c1 * c2 + 1e-9)


# ─────────────────────────────────────────────
#  Inference Result
# ─────────────────────────────────────────────

class InferenceResult:
    def __init__(self, conclusion: Atom, rule: str,
                 premises: List[Atom], tv: TruthValue):
        self.conclusion = conclusion
        self.rule       = rule
        self.premises   = premises
        self.tv         = tv

    def __repr__(self):
        prem = " + ".join(str(p) for p in self.premises)
        return (f"[{self.rule}]\n"
                f"  Premises  : {prem}\n"
                f"  Conclusion: {self.conclusion}\n"
                f"  TruthValue: {self.tv}")


# ─────────────────────────────────────────────
#  PLN Engine
# ─────────────────────────────────────────────

class PLN:
    """
    Probabilistic Logic Networks inference engine.

    Operates on an AtomSpace and derives new knowledge by applying
    inference rules to existing Atoms and Links.
    """

    def __init__(self, atomspace: AtomSpace):
        self.atomspace = atomspace
        self.inferences: List[InferenceResult] = []

    # ── Rule: Deduction ───────────────────────

    def deduction(self, A: Atom, B: Atom, C: Atom) -> Optional[InferenceResult]:
        """
        Deduction: A→B, B→C  ⊢  A→C
        Example: (cat→mammal), (mammal→animal)  ⊢  (cat→animal)
        """
        link_AB = self._find_implication(A, B)
        link_BC = self._find_implication(B, C)

        if not (link_AB and link_BC):
            return None

        sA   = A.tv.strength
        sB   = B.tv.strength
        sC   = C.tv.strength
        sAB  = link_AB.tv.strength
        sBC  = link_BC.tv.strength
        cAB  = link_AB.tv.confidence
        cBC  = link_BC.tv.confidence

        new_strength    = _deduction_strength(sAB, sBC, sA, sB, sC)
        new_confidence  = _merge_confidence(cAB, cBC)
        new_tv          = TruthValue(new_strength, new_confidence)

        conclusion = self.atomspace.implication(A, C,
                                                strength=new_strength,
                                                confidence=new_confidence)
        result = InferenceResult(
            conclusion=conclusion,
            rule="Deduction",
            premises=[link_AB, link_BC],
            tv=new_tv,
        )
        self.inferences.append(result)
        return result

    # ── Rule: Induction ───────────────────────

    def induction(self, A: Atom, B: Atom, C: Atom) -> Optional[InferenceResult]:
        """
        Induction: A→C, B→C  ⊢  A→B
        Example: (robin→flies), (bird→flies)  ⊢  (robin→bird)?
        """
        link_AC = self._find_implication(A, C)
        link_BC = self._find_implication(B, C)

        if not (link_AC and link_BC):
            return None

        sA  = A.tv.strength
        sB  = B.tv.strength
        sC  = C.tv.strength
        sAC = link_AC.tv.strength
        sBC = link_BC.tv.strength

        new_strength   = _induction_strength(sAC, sBC, sA, sB, sC)
        new_confidence = _merge_confidence(link_AC.tv.confidence, link_BC.tv.confidence) * 0.8

        conclusion = self.atomspace.implication(A, B,
                                                strength=new_strength,
                                                confidence=new_confidence)
        result = InferenceResult(
            conclusion=conclusion,
            rule="Induction",
            premises=[link_AC, link_BC],
            tv=TruthValue(new_strength, new_confidence),
        )
        self.inferences.append(result)
        return result

    # ── Rule: Abduction ───────────────────────

    def abduction(self, A: Atom, B: Atom, C: Atom) -> Optional[InferenceResult]:
        """
        Abduction: A→C, A→B  ⊢  B→C   (hypothetical explanations)
        Example: (smoke→fire), (smoke→alarm)  ⊢  (alarm→fire)?
        """
        link_AC = self._find_implication(A, C)
        link_AB = self._find_implication(A, B)

        if not (link_AC and link_AB):
            return None

        sA  = A.tv.strength
        sB  = B.tv.strength
        sC  = C.tv.strength
        sAC = link_AC.tv.strength
        sAB = link_AB.tv.strength

        new_strength   = _abduction_strength(sAC, sAB, sA, sB, sC)
        new_confidence = _merge_confidence(link_AC.tv.confidence, link_AB.tv.confidence) * 0.6

        conclusion = self.atomspace.implication(B, C,
                                                strength=new_strength,
                                                confidence=new_confidence)
        result = InferenceResult(
            conclusion=conclusion,
            rule="Abduction",
            premises=[link_AC, link_AB],
            tv=TruthValue(new_strength, new_confidence),
        )
        self.inferences.append(result)
        return result

    # ── Rule: Analogy ─────────────────────────

    def analogy(self, A: Atom, B: Atom, C: Atom) -> Optional[InferenceResult]:
        """
        Analogy: A~B (similarity), B→C  ⊢  A→C
        Example: (cat~tiger), (tiger→dangerous)  ⊢  (cat→dangerous)?
        """
        link_AB = self._find_inheritance(A, B) or self._find_implication(A, B)
        link_BC = self._find_implication(B, C)

        if not (link_AB and link_BC):
            return None

        sAB = link_AB.tv.strength
        sBC = link_BC.tv.strength

        new_strength   = _analogy_strength(sAB, sBC)
        new_confidence = _merge_confidence(link_AB.tv.confidence, link_BC.tv.confidence) * 0.7

        conclusion = self.atomspace.implication(A, C,
                                                strength=new_strength,
                                                confidence=new_confidence)
        result = InferenceResult(
            conclusion=conclusion,
            rule="Analogy",
            premises=[link_AB, link_BC],
            tv=TruthValue(new_strength, new_confidence),
        )
        self.inferences.append(result)
        return result

    # ── Forward Chaining ──────────────────────

    def forward_chain(self, steps: int = 3) -> List[InferenceResult]:
        """
        Apply all applicable rules exhaustively for `steps` iterations.
        Returns all new inferences discovered.
        """
        new_results: List[InferenceResult] = []
        implications = self.atomspace.get_by_type(AtomType.IMPLICATION)
        concepts     = self.atomspace.get_by_type(AtomType.CONCEPT)

        for _ in range(steps):
            found = False
            for link in list(implications):
                if len(link.outgoing) < 2:
                    continue
                A, C = link.outgoing[0], link.outgoing[1]

                for link2 in list(implications):
                    if len(link2.outgoing) < 2:
                        continue
                    A2, C2 = link2.outgoing[0], link2.outgoing[1]

                    # Deduction: A→C, C→X  ⊢  A→X
                    if C.handle == A2.handle:
                        r = self.deduction(A, C, C2)
                        if r and r not in new_results:
                            new_results.append(r)
                            found = True

            implications = self.atomspace.get_by_type(AtomType.IMPLICATION)
            if not found:
                break

        return new_results

    # ── Backward Chaining (Query) ─────────────

    def query(self, goal: Atom, depth: int = 3) -> List[InferenceResult]:
        """
        Backward chaining: find all inference paths that support `goal`.
        """
        results = []
        self._backward(goal, depth, results, visited=set())
        return results

    def _backward(self, goal: Atom, depth: int,
                  results: List, visited: set):
        if depth == 0 or goal.handle in visited:
            return
        visited.add(goal.handle)

        for link in self.atomspace.get_by_type(AtomType.IMPLICATION):
            if len(link.outgoing) >= 2 and link.outgoing[1].handle == goal.handle:
                premise = link.outgoing[0]
                r = self.deduction(premise, goal, goal)
                if r:
                    results.append(r)
                self._backward(premise, depth - 1, results, visited)

    # ── Helpers ──────────────────────────────

    def _find_implication(self, src: Atom, dst: Atom) -> Optional[Link]:
        for link in self.atomspace.get_by_type(AtomType.IMPLICATION):
            if (len(link.outgoing) >= 2
                    and link.outgoing[0].handle == src.handle
                    and link.outgoing[1].handle == dst.handle):
                return link
        return None

    def _find_inheritance(self, child: Atom, parent: Atom) -> Optional[Link]:
        for link in self.atomspace.get_by_type(AtomType.INHERITANCE):
            if (len(link.outgoing) >= 2
                    and link.outgoing[0].handle == child.handle
                    and link.outgoing[1].handle == parent.handle):
                return link
        return None

    def print_inferences(self):
        if not self.inferences:
            print("  (no inferences yet)")
            return
        for i, r in enumerate(self.inferences, 1):
            print(f"\n  [{i}] {r}")
