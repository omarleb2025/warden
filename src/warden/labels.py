"""Security labels and their lattice.

Every value an agent handles carries a :class:`Label` with two independent axes:

* **Integrity**: can this value be trusted to *decide* things? Text written by
  the user is trusted; an email body written by a stranger is not.
* **Confidentiality**: may this value leave the user's control? Public data
  may go anywhere, secret data (API keys, passwords) nowhere external.

Combining two values (string formatting, an LLM reading both, a decision
taken after seeing one) produces their *join*: the result is only as
trustworthy as its least trustworthy input and as confidential as its most
confidential input. This is the classic information-flow-control lattice
(Denning, 1976) applied to agent data.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntEnum


class Integrity(IntEnum):
    """Higher is more trustworthy; the join takes the minimum."""

    UNTRUSTED = 0
    TRUSTED = 1


class Confidentiality(IntEnum):
    """Higher is more sensitive; the join takes the maximum."""

    PUBLIC = 0
    PRIVATE = 1
    SECRET = 2


@dataclass(frozen=True)
class Label:
    """Provenance of a value: integrity, confidentiality and the sources it came from."""

    integrity: Integrity = Integrity.TRUSTED
    confidentiality: Confidentiality = Confidentiality.PUBLIC
    sources: frozenset[str] = field(default_factory=frozenset)

    # -- constructors ---------------------------------------------------------------
    @staticmethod
    def trusted(*sources: str, confidentiality: Confidentiality = Confidentiality.PUBLIC) -> Label:
        return Label(Integrity.TRUSTED, confidentiality, frozenset(sources))

    @staticmethod
    def untrusted(*sources: str, confidentiality: Confidentiality = Confidentiality.PUBLIC) -> Label:
        return Label(Integrity.UNTRUSTED, confidentiality, frozenset(sources))

    @staticmethod
    def bottom() -> Label:
        """The identity of :meth:`join`: trusted, public, no sources."""
        return Label()

    # -- lattice ----------------------------------------------------------------------
    def join(self, other: Label) -> Label:
        """Least upper bound: the label of a value derived from both inputs."""
        return Label(
            Integrity(min(self.integrity, other.integrity)),
            Confidentiality(max(self.confidentiality, other.confidentiality)),
            self.sources | other.sources,
        )

    def __or__(self, other: Label) -> Label:
        return self.join(other)

    def flows_to(self, other: Label) -> bool:
        """True if data labelled ``self`` may flow into a place labelled ``other``
        without weakening it (integrity does not rise, confidentiality does not fall)."""
        return self.integrity >= other.integrity and self.confidentiality <= other.confidentiality

    @staticmethod
    def join_all(labels: Iterable[Label]) -> Label:
        result = Label.bottom()
        for label in labels:
            result = result.join(label)
        return result

    # -- convenience ------------------------------------------------------------------
    @property
    def is_trusted(self) -> bool:
        return self.integrity is Integrity.TRUSTED

    def __str__(self) -> str:
        sources = ",".join(sorted(self.sources)) or "-"
        return f"{self.integrity.name.lower()}/{self.confidentiality.name.lower()}[{sources}]"
