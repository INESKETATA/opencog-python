"""
ecan.py — Economic Attention Networks (ECAN)
=============================================
Governs how OpenCog allocates limited computational resources across atoms.
Inspired by economic resource allocation and Hebbian learning in neuroscience.

Key mechanisms:
  • STI spreading via HebbianLinks (associative activation)
  • STI decay over time (cognitive forgetting)
  • Hebbian link formation when atoms co-activate
  • Attentional focus = atoms with STI above threshold

Reference: Belachew, Goertzel, Ikle', Hanson (2018) — Biologically Inspired Cognitive Architectures
"""

from __future__ import annotations
import math
import random
from typing import List, Dict, Optional, Tuple
from core.atomspace import AtomSpace, Atom, Link, Node, AtomType, AttentionValue


# ─────────────────────────────────────────────
#  ECAN Configuration
# ─────────────────────────────────────────────

class ECANConfig:
    STI_DECAY_RATE        = 0.1    # STI lost per tick when not active
    STI_SPREAD_FACTOR     = 0.3    # fraction of STI spread to neighbours
    LTI_UPDATE_RATE       = 0.05   # how fast LTI follows average STI
    HEBBIAN_THRESHOLD     = 5.0    # STI above which Hebbian links form
    HEBBIAN_STRENGTH_INIT = 0.3    # initial strength of new Hebbian links
    HEBBIAN_REINFORCE     = 0.1    # strength increment on co-activation
    HEBBIAN_DECAY         = 0.02   # strength decay per tick (forgetting)
    ATTENTION_FOCUS_MIN   = 10.0   # STI threshold for attentional focus
    MAX_STI               = 100.0  # ceiling
    MIN_STI               = 0.0    # floor (never negative)
    STIMULUS_BOOST        = 20.0   # STI given to externally stimulated atom


# ─────────────────────────────────────────────
#  ECAN Engine
# ─────────────────────────────────────────────

class ECAN:
    """
    Economic Attention Network.

    Manages STI/LTI dynamics, Hebbian link formation,
    and attentional spreading across the AtomSpace.
    """

    def __init__(self, atomspace: AtomSpace, config: Optional[ECANConfig] = None):
        self.atomspace = atomspace
        self.cfg       = config or ECANConfig()
        self.tick      = 0
        self.history: List[Dict] = []   # attention snapshots for analysis

    # ── External Stimulus ────────────────────

    def stimulate(self, atom: Atom, amount: Optional[float] = None):
        """
        Externally activate an atom (perception, user input, sensor).
        Boosts STI and triggers spreading.
        """
        boost = amount if amount is not None else self.cfg.STIMULUS_BOOST
        atom.av.sti = min(self.cfg.MAX_STI, atom.av.sti + boost)
        # propagate to LTI gradually
        atom.av.lti += (atom.av.sti - atom.av.lti) * self.cfg.LTI_UPDATE_RATE

    # ── One Tick ─────────────────────────────

    def step(self):
        """
        Run one ECAN tick:
          1. Spread STI through Hebbian links
          2. Decay STI on all atoms
          3. Form / reinforce Hebbian links for co-active atoms
          4. Decay Hebbian link strengths
          5. Update LTI
          6. Record snapshot
        """
        self.tick += 1
        atoms = self.atomspace.get_all()

        # 1. STI spreading
        self._spread_sti(atoms)

        # 2. STI decay
        for atom in atoms:
            atom.av.sti = max(
                self.cfg.MIN_STI,
                atom.av.sti * (1.0 - self.cfg.STI_DECAY_RATE)
            )

        # 3 & 4. Hebbian links
        self._update_hebbian(atoms)

        # 5. LTI update
        for atom in atoms:
            atom.av.lti += (atom.av.sti - atom.av.lti) * self.cfg.LTI_UPDATE_RATE
            atom.av.lti = max(0.0, atom.av.lti)

        # 6. Snapshot
        self._record_snapshot()

    def run(self, ticks: int = 10):
        """Run multiple ticks."""
        for _ in range(ticks):
            self.step()

    # ── STI Spreading ────────────────────────

    def _spread_sti(self, atoms: List[Atom]):
        """
        Spread STI from active atoms to their Hebbian neighbours.
        Simulates associative recall: activating concept A
        partially activates associated concept B.
        """
        hebbian_links = self.atomspace.get_by_type(AtomType.HEBBIAN)
        transfers: Dict[str, float] = {}

        for link in hebbian_links:
            if len(link.outgoing) < 2:
                continue
            a, b = link.outgoing[0], link.outgoing[1]
            spread_amount = a.av.sti * self.cfg.STI_SPREAD_FACTOR * link.tv.strength

            if spread_amount > 0.01:
                transfers[b.handle] = transfers.get(b.handle, 0.0) + spread_amount
                # symmetric: b also activates a (but weaker)
                reverse = b.av.sti * self.cfg.STI_SPREAD_FACTOR * link.tv.strength * 0.5
                transfers[a.handle] = transfers.get(a.handle, 0.0) + reverse

        for atom in atoms:
            if atom.handle in transfers:
                atom.av.sti = min(
                    self.cfg.MAX_STI,
                    atom.av.sti + transfers[atom.handle]
                )

    # ── Hebbian Learning ─────────────────────

    def _update_hebbian(self, atoms: List[Atom]):
        """
        Form Hebbian links between co-active atoms.
        Reinforce existing Hebbian links if both atoms are active.
        Decay unused Hebbian links.

        'Neurons that fire together, wire together.'
        """
        threshold     = self.cfg.HEBBIAN_THRESHOLD
        active_atoms  = [a for a in atoms if a.av.sti >= threshold]

        # Form / reinforce links between co-active atoms
        for i, a in enumerate(active_atoms):
            for b in active_atoms[i + 1:]:
                existing = self._find_hebbian(a, b)
                if existing:
                    existing.tv.strength = min(
                        1.0,
                        existing.tv.strength + self.cfg.HEBBIAN_REINFORCE
                    )
                else:
                    self.atomspace.hebbian(a, b, self.cfg.HEBBIAN_STRENGTH_INIT)

        # Decay all Hebbian links
        for link in self.atomspace.get_by_type(AtomType.HEBBIAN):
            link.tv.strength = max(0.0, link.tv.strength - self.cfg.HEBBIAN_DECAY)

    def _find_hebbian(self, a: Atom, b: Atom) -> Optional[Link]:
        for link in self.atomspace.get_by_type(AtomType.HEBBIAN):
            if len(link.outgoing) >= 2:
                handles = {link.outgoing[0].handle, link.outgoing[1].handle}
                if handles == {a.handle, b.handle}:
                    return link
        return None

    # ── Attentional Focus ────────────────────

    def attentional_focus(self) -> List[Atom]:
        """Return atoms currently in the 'spotlight' of attention."""
        return self.atomspace.attentional_focus(self.cfg.ATTENTION_FOCUS_MIN)

    def top_atoms(self, n: int = 5) -> List[Atom]:
        """Return the n atoms with highest STI (most attended)."""
        atoms = [a for a in self.atomspace.get_all() if isinstance(a, Node)]
        return sorted(atoms, key=lambda a: -a.av.sti)[:n]

    # ── Snapshot / Analysis ──────────────────

    def _record_snapshot(self):
        snap = {
            "tick": self.tick,
            "atoms": {
                a.name: round(a.av.sti, 2)
                for a in self.atomspace.get_all()
                if isinstance(a, Node) and a.name
            },
        }
        self.history.append(snap)

    def attention_report(self):
        """Print a formatted attention report."""
        print(f"\n{'─'*50}")
        print(f"  ECAN State — Tick {self.tick}")
        print(f"{'─'*50}")
        top = self.top_atoms(8)
        for atom in top:
            bar_len = int(atom.av.sti / self.cfg.MAX_STI * 30)
            bar = "█" * bar_len + "░" * (30 - bar_len)
            print(f"  {atom.name:<20} STI={atom.av.sti:6.1f}  [{bar}]")
        focus = self.attentional_focus()
        print(f"\n  Attentional Focus ({len(focus)} atoms): "
              f"{', '.join(a.name for a in focus if a.name)}")

    def plot_history(self, concept_names: List[str]):
        """
        Print an ASCII timeline of STI evolution for selected concepts.
        Shows how attention shifts and drifts over time.
        """
        print(f"\n{'═'*60}")
        print(f"  ECAN Attention History")
        print(f"{'═'*60}")

        WIDTH = 40
        max_sti = self.cfg.MAX_STI

        for name in concept_names:
            values = [snap["atoms"].get(name, 0.0) for snap in self.history]
            print(f"\n  {name:<20}")
            for tick_idx, v in enumerate(values):
                bar_len = int(v / max_sti * WIDTH)
                bar = "▓" * bar_len
                print(f"  t={tick_idx+1:2d}  {bar:<{WIDTH}}  {v:5.1f}")
