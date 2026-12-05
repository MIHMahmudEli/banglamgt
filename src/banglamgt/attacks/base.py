"""Attack interface. Attacks transform text; validity filtering happens
separately in attacks/filter.py so retention statistics stay observable."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class AttackResult:
    text: str
    ok: bool  # passed the attack's own sanity checks
    meta: dict = field(default_factory=dict)


class Attack(ABC):
    name: str

    @abstractmethod
    def attack(self, text: str, rng: np.random.Generator) -> AttackResult: ...
