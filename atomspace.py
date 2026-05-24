"""
atomspace.py — OpenCog AtomSpace Implementation
================================================
A typed, weighted hypergraph where all knowledge is stored as Atoms and Links.
Each Atom carries a TruthValue (strength, confidence) and AttentionValue (STI, LTI).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any
import uuid
import math


# ─────────────────────────────────────────────
#  Truth Values
# ─────────────────────────────────────────────

@dataclass
class TruthValue:
    """
    Simple Truth Value (STV): probability strength + confidence weight.
    strength ∈ [0,1]  — how likely the statement is true
    confidence ∈ [0,1] — weight of evidence supporting it
    """
    strength: float = 1.0
    confidence: float = 1.0

    def __post_init__(self):
        self.strength   = max(0.0, min(1.0, self.strength))
        self.confidence = max(0.0, min(1.0, self.confidence))

    def __repr__(self):
        return f"<{self.strength:.2f}, {self.confidence:.2f}>"

    def merge(self, other: "TruthValue") -> "TruthValue":
        """Merge two truth values by weighted average (revision rule)."""
        w1 = self.confidence
        w2 = other.confidence
        total = w1 + w2 if (w1 + w2) > 0 else 1
        new_strength    = (self.strength * w1 + other.strength * w2) / total
        new_confidence  = min(1.0, total / 2)
        return TruthValue(new_strength, new_confidence)


# ─────────────────────────────────────────────
#  Attention Values
# ─────────────────────────────────────────────

@dataclass
class AttentionValue:
    """
    Attention Value: controls cognitive resource allocation (ECAN).
    STI — Short-Term Importance: current processing focus
    LTI — Long-Term Importance: historical relevance (forgetting floor)
    """
    sti: float = 0.0   # short-term importance
    lti: float = 0.0   # long-term importance

    def __repr__(self):
        return f"[STI={self.sti:.1f}, LTI={self.lti:.1f}]"


# ─────────────────────────────────────────────
#  Atom Types
# ─────────────────────────────────────────────

class AtomType:
    # Nodes
    CONCEPT      = "ConceptNode"
    PREDICATE    = "PredicateNode"
    NUMBER       = "NumberNode"
    VARIABLE     = "VariableNode"
    # Links
    INHERITANCE  = "InheritanceLink"
    EVALUATION   = "EvaluationLink"
    IMPLICATION  = "ImplicationLink"
    AND          = "AndLink"
    OR           = "OrLink"
    NOT          = "NotLink"
    LIST         = "ListLink"
    HEBBIAN      = "HebbianLink"
    EXECUTION    = "ExecutionLink"
    ATTIME       = "AtTimeLink"


# ─────────────────────────────────────────────
#  Atom Base Class
# ─────────────────────────────────────────────

class Atom:
    """Base class for all AtomSpace entities (nodes and links)."""

    def __init__(
        self,
        atom_type: str,
        name: Optional[str] = None,
        tv: Optional[TruthValue] = None,
        av: Optional[AttentionValue] = None,
    ):
        self.atom_type = atom_type
        self.name      = name
        self.tv        = tv  or TruthValue()
        self.av        = av  or AttentionValue()
        self.handle    = str(uuid.uuid4())[:8]

    def __repr__(self):
        n = f'"{self.name}"' if self.name else ""
        return f"({self.atom_type} {n} {self.tv})"

    def __hash__(self):
        return hash(self.handle)

    def __eq__(self, other):
        return isinstance(other, Atom) and self.handle == other.handle


class Node(Atom):
    """A named node in the AtomSpace hypergraph."""

    def __init__(self, atom_type: str, name: str, tv=None, av=None):
        super().__init__(atom_type, name=name, tv=tv, av=av)

    def __repr__(self):
        return f'({self.atom_type} "{self.name}" {self.tv})'


class Link(Atom):
    """A link connecting one or more atoms."""

    def __init__(self, atom_type: str, outgoing: List[Atom], tv=None, av=None):
        super().__init__(atom_type, tv=tv, av=av)
        self.outgoing = outgoing   # ordered list of atoms this link points to

    def __repr__(self):
        children = " ".join(str(a) for a in self.outgoing)
        return f"({self.atom_type} {children} {self.tv})"


# ─────────────────────────────────────────────
#  AtomSpace
# ─────────────────────────────────────────────

class AtomSpace:
    """
    Central knowledge store — a typed, weighted hypergraph.

    Stores all Nodes and Links; supports:
      • add / get / remove atoms
      • query by type, name, or outgoing set
      • attention-based filtering (attentional focus)
    """

    def __init__(self, name: str = "main"):
        self.name: str = name
        self._atoms: Dict[str, Atom] = {}          # handle → Atom
        self._by_type: Dict[str, List[str]] = {}   # type  → [handle]
        self._by_name: Dict[str, str] = {}         # name  → handle  (nodes only)

    # ── Storage ──────────────────────────────

    def add(self, atom: Atom) -> Atom:
        """Add an atom; merge truth value if it already exists."""
        # For named nodes, check by name first to ensure true dedup
        if isinstance(atom, Node) and atom.name:
            existing_handle = self._by_name.get(atom.name)
            if existing_handle and existing_handle in self._atoms:
                existing = self._atoms[existing_handle]
                if existing.atom_type == atom.atom_type:
                    existing.tv = existing.tv.merge(atom.tv)
                    return existing
        key = self._key(atom)
        if key in self._atoms:
            existing = self._atoms[key]
            existing.tv = existing.tv.merge(atom.tv)
            return existing
        self._atoms[atom.handle] = atom
        self._by_type.setdefault(atom.atom_type, []).append(atom.handle)
        if atom.name:
            self._by_name[atom.name] = atom.handle
        return atom

    def _key(self, atom: Atom) -> str:
        if isinstance(atom, Node):
            return f"{atom.atom_type}:{atom.name}"
        if isinstance(atom, Link):
            children = ",".join(a.handle for a in atom.outgoing)
            return f"{atom.atom_type}:[{children}]"
        return atom.handle

    def get_node(self, atom_type: str, name: str) -> Optional[Node]:
        handle = self._by_name.get(name)
        if handle:
            a = self._atoms.get(handle)
            if a and a.atom_type == atom_type:
                return a
        return None

    def get_by_type(self, atom_type: str) -> List[Atom]:
        return [self._atoms[h] for h in self._by_type.get(atom_type, [])]

    def get_all(self) -> List[Atom]:
        return list(self._atoms.values())

    def remove(self, atom: Atom):
        if atom.handle in self._atoms:
            del self._atoms[atom.handle]
            if atom.name and self._by_name.get(atom.name) == atom.handle:
                del self._by_name[atom.name]
            handles = self._by_type.get(atom.atom_type, [])
            if atom.handle in handles:
                handles.remove(atom.handle)

    # ── Convenience constructors ──────────────

    def concept(self, name: str, strength=1.0, confidence=1.0) -> Node:
        return self.add(Node(AtomType.CONCEPT, name,
                             tv=TruthValue(strength, confidence)))

    def predicate(self, name: str) -> Node:
        return self.add(Node(AtomType.PREDICATE, name))

    def inheritance(self, child: Atom, parent: Atom,
                    strength=0.9, confidence=0.8) -> Link:
        return self.add(Link(AtomType.INHERITANCE, [child, parent],
                             tv=TruthValue(strength, confidence)))

    def evaluation(self, predicate: Atom, *args: Atom,
                   strength=1.0, confidence=1.0) -> Link:
        arg_list = self.add(Link(AtomType.LIST, list(args)))
        return self.add(Link(AtomType.EVALUATION, [predicate, arg_list],
                             tv=TruthValue(strength, confidence)))

    def implication(self, antecedent: Atom, consequent: Atom,
                    strength=0.8, confidence=0.7) -> Link:
        return self.add(Link(AtomType.IMPLICATION, [antecedent, consequent],
                             tv=TruthValue(strength, confidence)))

    def hebbian(self, a: Atom, b: Atom, strength=0.5) -> Link:
        return self.add(Link(AtomType.HEBBIAN, [a, b],
                             tv=TruthValue(strength, 0.5)))

    # ── Attentional Focus ─────────────────────

    def attentional_focus(self, threshold: float = 10.0) -> List[Atom]:
        """Return atoms whose STI is above threshold — the 'working memory'."""
        return [a for a in self._atoms.values() if a.av.sti >= threshold]

    # ── Display ──────────────────────────────

    def summary(self) -> str:
        total = len(self._atoms)
        nodes = sum(1 for a in self._atoms.values() if isinstance(a, Node))
        links = total - nodes
        return (f"AtomSpace '{self.name}': {total} atoms "
                f"({nodes} nodes, {links} links)")

    def print_atoms(self, atom_type: Optional[str] = None):
        atoms = self.get_by_type(atom_type) if atom_type else self.get_all()
        for a in sorted(atoms, key=lambda x: -x.av.sti):
            print(f"  {a}  {a.av}")
