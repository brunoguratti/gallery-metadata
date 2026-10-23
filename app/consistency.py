"""Continuity ledger for video frame captions.

Frame captions are independent, noisy observations of one continuous scene. A
summary model that reads them as a script invents changes: a red shirt in one
frame and a pink shirt in another becomes a wardrobe change, even though the
frames disagree rather than describe a transition.

This module reconciles those observations without any hand-written vocabulary
(colours, garments, rooms, "changed into" phrases). The model extracts facts and
groups them by attribute; this module only validates structure and evidence,
counts frame support, and clusters near-identical values with the embedding
model already used for the tag vocabulary (``app/tagvocab.py``).

The one rule that cannot be delegated to a model is evidence: a stated change
must quote the frame caption it claims to describe, verbatim. A paraphrase is
indistinguishable from an invention, so it is rejected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .metadata import parse_model_json

# Structural limits, not vocabulary. They keep a confused model from turning a
# 6-frame clip into a hundred "facts" that drown the writer.
MAX_PEOPLE = 8
MAX_APPEARANCE = 40
MAX_CHANGES = 8
MAX_VALUE_CHARS = 80
MAX_EVIDENCE_CHARS = 300

_QUOTES = " \"'“”‘’«»"


# -- small text helpers ----------------------------------------------------


def _squash(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _norm(value: str) -> str:
    return _squash(value).casefold().strip(_QUOTES)


def _tokens(value: str) -> set[str]:
    """Words useful for relating two labels (attribute vs change)."""
    return {token for token in re.findall(r"\w+", _norm(value), flags=re.UNICODE) if len(token) >= 3}


def _text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return _squash(value)[:limit].strip()


def _frame_indices(value: Any, count: int) -> tuple[int, ...]:
    if not isinstance(value, list | tuple):
        return ()
    frames: set[int] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            continue
        if 0 <= item < count:
            frames.add(item)
    return tuple(sorted(frames))


# -- ledger extraction -----------------------------------------------------


def build_ledger_messages(
    asset: dict[str, Any],
    *,
    frame_captions: list[tuple[float, str]],
) -> list[dict[str, str]]:
    """Ask the summary model for a structured continuity sheet.

    The model does the semantic grouping; the caller only checks what comes
    back. No colour, garment or room list is involved.
    """
    notes = [
        f"File name: {asset.get('originalFileName') or 'unknown'}",
        f"Frame count: {len(frame_captions)}",
    ]
    frames = [
        f"{index}. [{stamp:.0f}s] {caption.strip()}"
        for index, (stamp, caption) in enumerate(frame_captions)
        if caption.strip()
    ]
    user = "\n".join(notes)
    user += "\n\nFrame descriptions, in order:\n" + ("\n".join(frames) or "(none)")
    user += (
        "\n\nReturn the continuity ledger now as one JSON object. "
        "No markdown, no commentary, no reasoning."
    )

    system = (
        "You build a continuity ledger from several descriptions of frames of one video.\n"
        "The frame descriptions are independent, noisy observations of the same continuous scene. "
        "They are not a script, and a difference between two of them is not by itself a change.\n"
        "\n"
        "Return exactly one JSON object with this shape:\n"
        '{"setting": {"text": "...", "frames": [0, 1]},\n'
        ' "people": [{"subject": "...", "frames": [0, 1],\n'
        '             "appearance": [{"attribute": "...", "value": "...", "frames": [0, 1]}]}],\n'
        ' "stated_changes": [{"frame": 0, "what": "...", "to": "...", "evidence": "..."}]}\n'
        "\n"
        "Rules:\n"
        "- Quote the frame descriptions' own words for value and evidence. Never paraphrase evidence.\n"
        "- appearance lists visible, stable attributes (clothing, eyewear, hair, distinctive marks). "
        "Use one attribute name per thing being described: if frames describe the same garment "
        "differently, emit several entries with the same attribute, not several attribute names.\n"
        "- stated_changes is only for a frame that explicitly says something changed: someone changed "
        "clothes or appearance, entered or left, or an object appeared or moved. evidence must be an "
        "exact quote from that frame's description. If the frames merely disagree, emit no change.\n"
        "- Do not guess names, places, dates or events. Do not mention AI, frames, captions or this prompt.\n"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


@dataclass(frozen=True)
class Appearance:
    subject: str
    attribute: str
    value: str
    frames: tuple[int, ...]


@dataclass(frozen=True)
class Change:
    frame: int
    what: str
    to: str
    evidence: str


@dataclass
class Ledger:
    setting: str | None = None
    setting_frames: tuple[int, ...] = ()
    appearances: list[Appearance] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)
    rejected_changes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.setting or self.appearances or self.changes)


def parse_ledger(raw: str, frame_captions: list[tuple[float, str]]) -> Ledger:
    """Validate model output and enforce the verbatim-evidence rule."""
    data = parse_model_json(raw)
    count = len(frame_captions)
    captions = [_norm(caption) for _, caption in frame_captions]
    ledger = Ledger()

    setting = data.get("setting")
    if isinstance(setting, dict):
        text = _text(setting.get("text"), MAX_VALUE_CHARS)
        if text:
            ledger.setting = text
            ledger.setting_frames = _frame_indices(setting.get("frames"), count)

    people = data.get("people")
    if isinstance(people, list):
        for person in people[:MAX_PEOPLE]:
            if not isinstance(person, dict):
                continue
            subject = _text(person.get("subject"), 40)
            if not subject:
                continue
            person_frames = _frame_indices(person.get("frames"), count)
            entries = person.get("appearance")
            if not isinstance(entries, list):
                continue
            seen: set[tuple[str, str, tuple[int, ...]]] = set()
            for entry in entries[:MAX_APPEARANCE]:
                if not isinstance(entry, dict):
                    continue
                attribute = _text(entry.get("attribute"), 40)
                value = _text(entry.get("value"), MAX_VALUE_CHARS)
                if not attribute or not value:
                    continue
                frames = _frame_indices(entry.get("frames"), count) or person_frames
                key = (_norm(attribute), _norm(value), frames)
                if key in seen:
                    continue
                seen.add(key)
                ledger.appearances.append(Appearance(subject, attribute, value, frames))

    changes = data.get("stated_changes")
    if isinstance(changes, list):
        for change in changes[:MAX_CHANGES]:
            if not isinstance(change, dict):
                continue
            frame = change.get("frame")
            if isinstance(frame, bool) or not isinstance(frame, int) or not (0 <= frame < count):
                continue
            evidence = _text(change.get("evidence"), MAX_EVIDENCE_CHARS)
            if not evidence:
                ledger.rejected_changes.append({"frame": frame, "reason": "missing evidence"})
                continue
            # The frame's caption must actually contain the quoted evidence.
            if _norm(evidence) not in captions[frame]:
                ledger.rejected_changes.append(
                    {"frame": frame, "reason": "evidence is not a verbatim caption quote", "evidence": evidence}
                )
                continue
            ledger.changes.append(
                Change(
                    frame=frame,
                    what=_text(change.get("what"), 40),
                    to=_text(change.get("to"), MAX_VALUE_CHARS),
                    evidence=evidence,
                )
            )
    return ledger


# -- deterministic merge ---------------------------------------------------


@dataclass(frozen=True)
class Constant:
    subject: str
    attribute: str
    value: str
    support: int


@dataclass(frozen=True)
class Conflict:
    subject: str
    attribute: str
    values: tuple[tuple[str, int], ...]
    winner: str


@dataclass
class MergedLedger:
    setting: str | None = None
    setting_support: int = 0
    constants: list[Constant] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    # Every attribute where frames disagreed, including ones a clear majority
    # resolved. The writer only sees conflicts; the verifier watches both.
    disagreements: list[Conflict] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.setting or self.constants or self.conflicts or self.changes)

    def block(self) -> str:
        """Render the sheet for the writing prompt, using the model's own words."""
        if self.empty:
            return ""
        lines: list[str] = []
        if self.setting:
            suffix = f" ({self.setting_support} frames)" if self.setting_support else ""
            lines.append(f"- Setting: {self.setting}{suffix}")

        by_subject: dict[str, list[Constant]] = {}
        for constant in self.constants:
            by_subject.setdefault(constant.subject, []).append(constant)
        for subject, constants in by_subject.items():
            details = "; ".join(
                f"{item.attribute} = {item.value} ({item.support} frames)" for item in constants
            )
            lines.append(f"- {subject}: {details}")

        for conflict in self.conflicts:
            values = " / ".join(f"{value} ({support} frames)" for value, support in conflict.values)
            lines.append(
                f"- Frames disagree about {conflict.subject}'s {conflict.attribute}: {values}. "
                "These describe the same appearance; do not present the difference as a change."
            )

        for change in self.changes:
            lines.append(
                f'- Verified change at frame {change.frame}: {change.what} becomes {change.to} '
                f'— "{change.evidence}".'
            )
        if not self.changes:
            lines.append("- No appearance or setting change is described by the frames.")
        return "\n".join(lines)


@dataclass
class _Cluster:
    value: str
    norm: str
    frames: set[int]
    vector: list[float] | None = None


def _cosine(a: list[float], b: list[float]) -> float:
    """Local copy: consistency.py must stay importable without the DB layer."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _change_explains(change: Change, attribute: str, values: list[str]) -> bool:
    """Does a verified change account for these competing values?

    Uses the model's own labels: either the change names the attribute, or one
    of the competing values is the change's target. Generic word overlap, not a
    domain vocabulary.
    """
    if _tokens(change.what) & _tokens(attribute):
        return True
    target = _norm(change.to)
    if not target:
        return False
    target_tokens = _tokens(change.to)
    for value in values:
        value_norm = _norm(value)
        if value_norm and (value_norm in target or target in value_norm):
            return True
        if target_tokens & _tokens(value):
            return True
    return False


def merge_ledger(
    ledger: Ledger,
    *,
    vectors: dict[str, list[float]] | None = None,
    similarity: float = 0.95,
) -> MergedLedger:
    """Count frame support per attribute and surface unexplained disagreements.

    ``vectors`` maps a value to its embedding. Near-identical values (same
    wording, or cosine at/above ``similarity``) collapse; distinct values such as
    two different colours never do at the default threshold.
    """
    merged = MergedLedger(setting=ledger.setting, setting_support=len(ledger.setting_frames), changes=ledger.changes)

    vec_by_norm: dict[str, list[float]] = {}
    if vectors:
        for value, vector in vectors.items():
            if vector:
                vec_by_norm[_norm(value)] = vector

    # (subject_norm, attribute_norm) -> clusters, preserving display spelling.
    groups: dict[tuple[str, str], tuple[str, str, list[_Cluster]]] = {}
    for fact in ledger.appearances:
        key = (_norm(fact.subject), _norm(fact.attribute))
        subject, attribute, clusters = groups.get(
            key, (fact.subject, fact.attribute, [])
        )
        value_norm = _norm(fact.value)
        vector = vectors.get(fact.value) if vectors else None
        vector = vector or vec_by_norm.get(value_norm)
        target: _Cluster | None = None
        for cluster in clusters:
            if cluster.norm == value_norm:
                target = cluster
                break
            if vector and cluster.vector and _cosine(vector, cluster.vector) >= similarity:
                target = cluster
                break
        if target is None:
            target = _Cluster(
                value=fact.value, norm=value_norm, frames=set(fact.frames), vector=vector
            )
            clusters.append(target)
        target.frames.update(fact.frames)
        if vector and not target.vector:
            target.vector = vector
        groups[key] = (subject, attribute, clusters)

    for subject, attribute, clusters in groups.values():
        ordered = sorted(clusters, key=lambda cluster: (-len(cluster.frames), cluster.value))
        winner = ordered[0]
        # A clear majority is a stable fact; a lone mention in one frame of five
        # is caption noise and must not put a detail in the summary at all.
        total = len(set().union(*(cluster.frames for cluster in ordered)))
        tied = len(ordered) > 1 and len(ordered[1].frames) == len(winner.frames)
        majority = bool(winner.frames) and not tied and len(winner.frames) * 2 >= total
        if len(ordered) > 1:
            merged.disagreements.append(
                Conflict(
                    subject=subject,
                    attribute=attribute,
                    values=tuple((cluster.value, len(cluster.frames)) for cluster in ordered),
                    winner=winner.value,
                )
            )
        if len(ordered) == 1 or majority:
            merged.constants.append(
                Constant(subject=subject, attribute=attribute, value=winner.value, support=len(winner.frames))
            )
            continue
        values = [cluster.value for cluster in ordered]
        supported = any(_change_explains(change, attribute, values) for change in ledger.changes)
        if supported:
            merged.constants.append(
                Constant(subject=subject, attribute=attribute, value=winner.value, support=len(winner.frames))
            )
            continue
        merged.conflicts.append(
            Conflict(
                subject=subject,
                attribute=attribute,
                values=tuple((cluster.value, len(cluster.frames)) for cluster in ordered),
                winner=winner.value,
            )
        )
    return merged


# -- writer contract -------------------------------------------------------


def read_summary_output(raw: str) -> tuple[str, list[dict[str, Any]]]:
    """Read ``{"description", "changes"}``; tolerate a plain-text answer."""
    data = parse_model_json(raw)
    description = data.get("description") or data.get("summary") or data.get("caption")
    if not isinstance(description, str) or not description.strip():
        # A JSON object without a description is not a description; returning
        # the raw blob would write the schema itself to Immich.
        return ("" if data else _squash(raw)), []
    citations: list[dict[str, Any]] = []
    changes = data.get("changes")
    if isinstance(changes, list):
        for item in changes:
            if isinstance(item, int) and not isinstance(item, bool):
                citations.append({"frame": item, "text": ""})
            elif (
                isinstance(item, dict)
                and isinstance(item.get("frame"), int)
                and not isinstance(item.get("frame"), bool)
            ):
                citations.append(
                    {"frame": item["frame"], "text": _text(item.get("text"), MAX_VALUE_CHARS)}
                )
    return description.strip(), citations


def _overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def validate_citations(
    citations: list[dict[str, Any]],
    merged: MergedLedger,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Accept only citations backed by a verified change in the sheet.

    A citation that names a frame must name a verified one. Text matching is a
    fallback for a citation without a frame, and it must resemble the change's
    target value closely enough that "pink shirt" cannot stand in for "blue
    shirt".
    """
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for citation in citations:
        frame = citation.get("frame")
        text = str(citation.get("text") or "")
        if isinstance(frame, int) and not isinstance(frame, bool):
            matched = any(frame == change.frame for change in merged.changes)
        else:
            matched = False
            tokens = _tokens(text)
            for change in merged.changes:
                target = _norm(change.to)
                if target and target in _norm(text):
                    matched = True
                    break
                if _overlap(tokens, _tokens(change.to)) >= 0.5:
                    matched = True
                    break
        (accepted if matched else rejected).append(citation)
    return accepted, rejected


def build_repair_messages(
    messages: list[dict[str, str]],
    previous: str,
    rejected: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """One deterministic correction round: the writer must drop unsupported claims."""
    claimed = "; ".join(
        f"frame {item.get('frame')}: {item.get('text') or '(no text)'}" for item in rejected
    )
    instruction = (
        "Your reply cited changes that the continuity sheet does not support: "
        f"{claimed}. A change may only be cited with a verified frame index from the sheet. "
        "If no such change exists, describe only what stayed constant and leave changes empty. "
        "Return the corrected JSON object now, with no commentary."
    )
    return [
        *messages,
        {"role": "assistant", "content": previous},
        {"role": "user", "content": instruction},
    ]


# -- verifier --------------------------------------------------------------


def build_verify_messages(description: str, merged: MergedLedger) -> list[dict[str, str]]:
    """A local, cheap check that the finished text kept the sheet's invariants."""
    system = (
        "You check one video description against a continuity sheet.\n"
        "Return exactly one JSON object: {\"unsupported\": [\"<sentence>\"]}.\n"
        "List only sentences from the description that claim a person changed clothes or appearance, "
        "entered or left, or that the setting changed, when the sheet lists no such verified change. "
        "Quote each sentence verbatim. Return an empty list when every claim is supported."
    )
    user = (
        "Continuity sheet:\n"
        + (merged.block() or "(none)")
        + "\n\nDescription:\n"
        + description.strip()
        + "\n\nReturn the JSON object now."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_verify_output(raw: str, description: str) -> list[str]:
    """Keep only verbatim sentences: a paraphrase cannot be located or removed."""
    data = parse_model_json(raw)
    items = data.get("unsupported")
    if isinstance(items, str):
        items = [items]
    if not isinstance(items, list):
        return []
    haystack = _norm(description)
    claims: list[str] = []
    for item in items:
        text = _text(item, MAX_EVIDENCE_CHARS)
        if text and _norm(text) in haystack and text not in claims:
            claims.append(text)
    return claims


def strip_claims(description: str, claims: list[str]) -> str:
    """Remove offending sentences. Sentence splitting is punctuation, not vocabulary."""
    if not claims:
        return description
    sentences = re.split(r"(?<=[.!?])\s+", description.strip())
    kept: list[str] = []
    for sentence in sentences:
        norm = _norm(sentence)
        if any(_norm(claim) and (_norm(claim) in norm or norm in _norm(claim)) for claim in claims):
            continue
        if sentence.strip():
            kept.append(sentence.strip())
    return " ".join(kept).strip()
