"""Core of agent-evals: suites, deterministic scorers, the runner, reports.

Design
------
* A ``Suite`` is a name plus a list of ``Case`` objects. A case is one
  prompt plus one scorer spec. A case may also carry an optional
  ``timeout`` in seconds: if the agent takes longer, the case fails as
  timed out and the run moves on to the next case.
* A scorer spec is a plain dict, so suites can live in JSON files::

      {"type": "exact", "expected": "19"}
      {"type": "not_exact", "expected": "failed"}
      {"type": "contains", "substring": "hello"}
      {"type": "contains_all", "substrings": ["hello", "world"]}
      {"type": "contains_any", "substrings": ["hello", "hi"]}
      {"type": "not_contains", "substrings": ["as an AI", "sorry"]}
      {"type": "not_contains_all", "substrings": ["hello", "world"]}
      {"type": "not_contains_any", "substrings": ["hello", "hi"]}
      {"type": "not_keyword_order", "keywords": ["step", "verify", "done"]}
      {"type": "count", "substring": "step", "min": 2, "max": 3}
      {"type": "not_count", "substring": "step", "min": 2, "max": 3}
      {"type": "starts_with", "prefix": "The answer is"}
      {"type": "not_starts_with", "prefix": "Sorry"}
      {"type": "starts_with_any", "prefixes": ["The answer is", "Answer:"]}
      {"type": "not_starts_with_any", "prefixes": ["Sorry", "As an AI"]}
      {"type": "ends_with", "suffix": "is 42"}
      {"type": "not_ends_with", "suffix": "etc."}
      {"type": "ends_with_any", "suffixes": ["is 42", "Thank you"]}
      {"type": "not_ends_with_any", "suffixes": ["etc.", "and so on"]}
      {"type": "one_of", "values": ["yes", "no", "maybe"]}
      {"type": "not_one_of", "values": ["failed", "error"]}
      {"type": "regex_count", "pattern": "\\d+", "min": 2, "max": 3}
      {"type": "not_regex_count", "pattern": "\\d+", "min": 2, "max": 3}
      {"type": "not_regex", "patterns": ["error", "fail"]}
      {"type": "not_regex_all", "patterns": ["^\\d+$", "yes|no"]}
      {"type": "not_regex_any", "patterns": ["^\\d+$", "yes|no"]}
      {"type": "length", "min_length": 10, "max_length": 100}
      {"type": "not_length", "min_length": 10, "max_length": 100}
      {"type": "not_range", "min": 0, "max": 100}

* The ``exact`` and ``not_exact`` scorers and the string
  scorers (``contains``,
  ``contains_all``, ``contains_any``, ``not_contains``,
  ``not_contains_all``, ``not_contains_any``, ``not_keyword_order``,
  ``count``, ``not_count``,
  ``starts_with``, ``not_starts_with``, ``starts_with_any``,
  ``not_starts_with_any``, ``ends_with``,
  ``not_ends_with``, ``ends_with_any``, ``not_ends_with_any``,
  ``one_of``, ``not_one_of``), and the
  ``fuzzy``, ``not_fuzzy``, ``levenshtein``, ``not_levenshtein``,
  ``regex``, ``regex_count``, ``not_regex_count``, ``regex_any``,
  ``regex_all``,
  ``not_regex``, ``not_regex_all``, ``not_regex_any``,
  ``contains_regex``, and ``not_contains_regex`` scorers, also
  accept an optional
  ``"ignore_case": true``: the expected strings and the output are
  case-folded before comparing (the regex scorers
  match with ``re.IGNORECASE``), so ``"Hello"``
  matches ``"hello"``. Scores and partial credit are unchanged;
  the option defaults to off, and a non-boolean value is a scorer
  error.
      {"type": "regex", "pattern": "^\\d+$"}
      {"type": "contains_regex", "pattern": "^\\d+$"}
      {"type": "not_contains_regex", "pattern": "^\\d+$"}
      {"type": "json_schema", "schema": {"name": "str", "age": "int"}}
      {"type": "json_not_schema", "schema": {"error": "str"}}
      {"type": "json_path", "path": "$.result.total", "expected": 42}
      {"type": "json_path_not_exact", "path": "$.result.status",
       "expected": "failed"}
      {"type": "json_path_not_numeric", "path": "$.result.score",
       "min": 80, "max": 100}
      {"type": "json_path_not_exists", "path": "$.result.error"}
      {"type": "json_path_type", "path": "$.result.total",
       "expected_type": "int"}
      {"type": "json_path_not_type", "path": "$.result.total",
       "expected_type": "str"}
      {"type": "json_path_type_any", "path": "$.result.total",
       "expected_types": ["int", "float"]}
      {"type": "json_path_not_type_any", "path": "$.result.total",
       "expected_types": ["str", "null"]}
      {"type": "json_path_keys_all", "path": "$.result",
       "keys": ["id", "status", "total"]}
      {"type": "json_path_keys_any", "path": "$.result",
       "keys": ["id", "uuid"]}
      {"type": "json_path_not_keys_any", "path": "$.result",
       "keys": ["password", "token"]}
      {"type": "json_path_count", "path": "$.items", "min": 2, "max": 5}
      {"type": "json_path_not_count", "path": "$.items", "min": 2, "max": 5}
      {"type": "json_path_length", "path": "$.message", "min": 5, "max": 50}
      {"type": "json_path_not_length", "path": "$.message", "min": 5, "max": 50}
      {"type": "json_path_regex_count", "path": "$.message",
       "pattern": "\\d+", "min": 2, "max": 3}
      {"type": "json_path_not_regex_count", "path": "$.message",
       "pattern": "\\d+", "min": 2, "max": 3}
      {"type": "json_path_substring_count", "path": "$.message",
       "substring": "step", "min": 2, "max": 3}
      {"type": "json_path_not_substring_count", "path": "$.message",
       "substring": "step", "min": 2, "max": 3}
      {"type": "json_path_starts_with_any", "path": "$.message",
       "prefixes": ["The answer is", "Answer:"]}
      {"type": "json_path_not_starts_with_any", "path": "$.message",
       "prefixes": ["Sorry", "As an AI"]}
      {"type": "json_path_ends_with_any", "path": "$.message",
       "suffixes": ["is 42", "Thank you"]}
      {"type": "json_path_not_ends_with_any", "path": "$.message",
       "suffixes": ["etc.", "and so on"]}
      {"type": "json_subset", "expected": {"status": "ok", "total": 42}}
      {"type": "json_not_subset", "expected": {"status": "failed"}}
      {"type": "json_equals", "expected": {"status": "ok", "total": 42}}
      {"type": "json_not_equals", "expected": {"status": "failed"}}
      {"type": "fuzzy", "expected": "hello world", "threshold": 0.8}
      {"type": "not_fuzzy", "expected": "hello world", "threshold": 0.8}
      {"type": "levenshtein", "expected": "hello world", "threshold": 0.8}
      {"type": "not_levenshtein", "expected": "hello world", "threshold": 0.8}
      {"type": "numeric", "expected": 3.14159, "tolerance": 0.001}
      {"type": "not_numeric", "expected": 0, "tolerance": 0.001}
      {"type": "judge", "judge": "stub", "rubric": {"criteria": [...]}}

* A case may carry a ``weight`` (default 1.0): how much of the suite's
  total score it is worth. Scorers also return a score in [0, 1] — 1.0
  on a pass, 0.0 on a fail — and ``contains_all`` earns partial credit
  equal to the fraction of required substrings found. The report totals
  ``earned_weight`` over ``total_weight`` as ``weighted_score``.

* A case may carry a ``threshold`` in [0, 1]: the minimum score it
  needs to pass. By default a case passes only on a full score, but a
  case with ``threshold`` 0.75 passes when its scorer gives it 0.75 or
  more — so a partial-credit case can pass without earning a full
  score, and a case whose scorer passes it on a low score can still
  fail. The threshold only applies to a score the scorer actually
  produced: a timeout, an agent error, or a scorer error still fails
  the case whatever the threshold is.

* A case may carry a ``max_latency_ms`` budget: if the agent's answer
  passes its checks but took longer than the budget, the case is
  reported as a budget violation instead of a pass (``passed`` is
  false, ``budget_violated`` is true, and the latency and the budget
  are in the detail). A case that fails its checks is never also a
  budget violation, and a timed-out case is not one either.

* A case may carry a ``max_tokens`` budget: if the agent's answer
  passes its checks but the agent reported more tokens than the
  budget, the case is reported as a cost violation instead of a pass
  (``passed`` is false, ``cost_violated`` is true, and the token
  count and the budget are in the detail). It only applies when the
  agent reports a token count — an agent that returns a plain string
  reports no tokens, so its cases can never trip the budget. A case
  that fails its checks is never also a cost violation, and a
  timed-out case is not one either.

* A case may carry ``tags``, a list of labels such as ``"smoke"`` or
  ``"slow"``. Tags are recorded per result in the report and shown in
  the summary, and a suite can be filtered to the cases carrying a
  tag (see :meth:`Suite.select`) — so a quick smoke run or a
  slow-only run is one flag away. :meth:`Suite.tag_counts` lists
  every tag with its case count, and a run report carries a
  per-tag pass-rate breakdown (``RunReport.tag_breakdown``), so a
  tag that keeps failing is visible without digging through rows.

* When an ``exact`` case fails, the result carries a unified diff of
  the expected output vs the actual output (``Result.diff``, also in
  the JSON report and under the row in the text summary), so a
  regression is visible at a glance. Other scorers have no expected
  text to diff against, so they carry no diff.

* An eval set is versioned: a suite file may carry a ``"version"``
  label, and every suite and case has a content fingerprint (a short
  SHA-256 of its canonical JSON). A run report records the suite's
  version and fingerprint plus each case's fingerprint, so a later
  diff (see :mod:`agent_evals.compare`) can tell whether a score
  delta came from the agent or from the eval set changing underneath
  it. The fingerprint covers the name and the cases only — relabelling
  a version without touching a case keeps the same fingerprint.

* The agent under test is a plain callable ``agent(prompt) -> ...``. It may
  return:
    - a ``str`` (the agent's output; token count unknown),
    - a ``(output, tokens)`` tuple (output str, token count int),
    - a ``dict`` with an ``"output"`` key and an optional ``"tokens"`` key.
* Every scorer is deterministic: same output, same verdict, every run —
  except the ``judge`` scorer, which calls a judge you supply. The
  built-in ``stub`` judge is deterministic (it scores the output
  against rubric criteria mechanically, with no model and no network),
  and any other judge is a plain callable you register with
  ``run_suite`` — see :mod:`agent_evals.judge`.
"""

from __future__ import annotations

import concurrent.futures
import difflib
import hashlib
import json
import math
import queue
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from .judge import DEFAULT_JUDGES, coerce_verdict

__all__ = [
    "Case",
    "Result",
    "RunReport",
    "Suite",
    "format_summary",
    "load_report",
    "load_suite",
    "make_output_diff",
    "run_suite",
    "score_case",
]

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

# Fingerprints are the first 12 hex chars of a SHA-256 over a canonical
# JSON encoding: short enough to read, long enough that a collision
# between two distinct eval sets is not a practical concern.


def _canonical_json(data: Any) -> str:
    """Encode ``data`` as JSON with sorted keys and no whitespace, so
    the same logical content always encodes to the same string no
    matter how a dict was built or ordered."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _fingerprint(data: Any) -> str:
    """A short content hash of ``data`` (see ``_canonical_json``)."""
    return hashlib.sha256(_canonical_json(data).encode("utf-8")).hexdigest()[:12]

_TYPE_NAMES = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "number": (int, float),
}

# Type names ``json_path_type`` / ``json_path_not_type`` /
# ``json_path_type_any`` / ``json_path_not_type_any``
# accept: the ``json_schema`` names
# minus ``number`` (a path check names one concrete type, so an int
# field and a float field stay distinct), plus ``null`` for an
# explicitly-null field.
_JSON_PATH_TYPE_NAMES = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "null": type(None),
}


# ---------------------------------------------------------------------------
# Suites and cases
# ---------------------------------------------------------------------------


@dataclass
class Case:
    """One eval case: a prompt and the scorer that judges the answer.

    ``timeout`` is an optional per-case limit in seconds: if the agent
    takes longer, the case fails as timed out and the run continues.
    ``weight`` is how much of the suite's total score the case is worth
    (default 1.0); a case earns ``score * weight`` points, where the
    score is 1.0 on a pass and may be a fraction on a fail when the
    scorer gives partial credit.
    ``max_latency_ms`` is an optional per-case latency budget in
    milliseconds: a case that passes its checks but takes longer than
    the budget is reported as a budget violation instead of a pass.
    ``max_tokens`` is an optional per-case token budget: a case that
    passes its checks but whose agent reported more tokens than the
    budget is reported as a cost violation instead of a pass. The
    token budget only applies when the agent reports a token count.
    ``tags`` is an optional list of labels (e.g. ``["smoke"]``) used
    to select cases for a run; it defaults to no tags.
    ``threshold`` is an optional per-case pass threshold in [0, 1]:
    when set, a case passes when its scorer's score reaches the
    threshold, so a partial-credit case can pass without a full
    score. When unset the case passes only as its scorer says. A
    timeout, an agent error, or a scorer error still fails the case
    whatever the threshold is.
    """

    id: str
    prompt: str
    scorer: dict
    timeout: Optional[float] = None
    weight: float = 1.0
    max_latency_ms: Optional[float] = None
    max_tokens: Optional[int] = None
    threshold: Optional[float] = None
    tags: list = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "Case":
        timeout = data.get("timeout")
        if timeout is not None:
            try:
                timeout = float(timeout)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"case {data.get('id')!r}: timeout must be a number of "
                    f"seconds, got {timeout!r}"
                ) from exc
            if timeout <= 0:
                raise ValueError(
                    f"case {data.get('id')!r}: timeout must be positive, "
                    f"got {timeout!r}"
                )
        weight = data.get("weight", 1.0)
        try:
            weight = float(weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"case {data.get('id')!r}: weight must be a number, "
                f"got {weight!r}"
            ) from exc
        if weight <= 0:
            raise ValueError(
                f"case {data.get('id')!r}: weight must be positive, "
                f"got {weight!r}"
            )
        max_latency_ms = data.get("max_latency_ms")
        if max_latency_ms is not None:
            try:
                max_latency_ms = float(max_latency_ms)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"case {data.get('id')!r}: max_latency_ms must be a "
                    f"number of milliseconds, got {max_latency_ms!r}"
                ) from exc
            if max_latency_ms <= 0:
                raise ValueError(
                    f"case {data.get('id')!r}: max_latency_ms must be "
                    f"positive, got {max_latency_ms!r}"
                )
        max_tokens = data.get("max_tokens")
        if max_tokens is not None:
            # Tokens are a count, so the budget is a whole number.
            if (
                isinstance(max_tokens, bool)
                or not isinstance(max_tokens, int)
                or max_tokens <= 0
            ):
                raise ValueError(
                    f"case {data.get('id')!r}: max_tokens must be a "
                    f"positive integer, got {max_tokens!r}"
                )
        tags = data.get("tags", [])
        if not isinstance(tags, list):
            raise ValueError(
                f"case {data.get('id')!r}: tags must be a list of strings, "
                f"got {tags!r}"
            )
        threshold = data.get("threshold")
        if threshold is not None:
            # A threshold is a score in [0, 1]: bools are rejected
            # (bool is a subclass of int), and NaN/infinity fail the
            # range check below, since no comparison with them is true.
            if isinstance(threshold, bool) or not isinstance(
                threshold, (int, float)
            ):
                raise ValueError(
                    f"case {data.get('id')!r}: threshold must be a number "
                    f"in [0, 1], got {threshold!r}"
                )
            threshold = float(threshold)
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(
                    f"case {data.get('id')!r}: threshold must be in "
                    f"[0, 1], got {threshold!r}"
                )
        seen: set = set()
        clean_tags = []
        for tag in tags:
            if not isinstance(tag, str) or not tag.strip():
                raise ValueError(
                    f"case {data.get('id')!r}: tags must be non-empty "
                    f"strings, got {tag!r}"
                )
            if tag not in seen:
                seen.add(tag)
                clean_tags.append(tag)
        # Canonical order: the tag set is what identifies the case, so
        # the order tags are listed in must not change its fingerprint.
        clean_tags.sort()
        return cls(
            id=str(data["id"]),
            prompt=str(data["prompt"]),
            scorer=dict(data["scorer"]),
            timeout=timeout,
            weight=weight,
            max_latency_ms=max_latency_ms,
            max_tokens=max_tokens,
            threshold=threshold,
            tags=clean_tags,
        )

    def to_dict(self) -> dict:
        data = {"id": self.id, "prompt": self.prompt, "scorer": self.scorer}
        if self.timeout is not None:
            data["timeout"] = self.timeout
        if self.weight != 1.0:
            data["weight"] = self.weight
        if self.max_latency_ms is not None:
            data["max_latency_ms"] = self.max_latency_ms
        if self.max_tokens is not None:
            data["max_tokens"] = self.max_tokens
        if self.threshold is not None:
            data["threshold"] = self.threshold
        if self.tags:
            data["tags"] = list(self.tags)
        return data

    def fingerprint(self) -> str:
        """A short content hash of this case: its id, prompt, scorer,
        timeout, weight, latency budget, token budget, threshold, and tags. Two cases with the
        same fingerprint are the same case; a changed prompt or scorer
        changes the fingerprint, so a run diff can tell a case that
        changed from an agent that changed."""
        return _fingerprint(self.to_dict())


@dataclass
class Suite:
    """A named list of cases.

    ``version`` is an optional human label for this eval set, e.g.
    ``"1.3"`` — read from a suite file's ``"version"`` field and
    recorded in run reports. The label is not part of the suite's
    identity: :meth:`fingerprint` hashes only the name and the cases,
    so renaming a version without touching a case keeps the same
    fingerprint, and changing a case changes it even if the label
    was not bumped.
    """

    name: str
    cases: list = field(default_factory=list)
    version: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> "Suite":
        version = data.get("version")
        if version is not None and not isinstance(version, str):
            raise ValueError(
                f"suite version must be a string, got {version!r}"
            )
        return cls(
            name=str(data.get("name", "suite")),
            cases=[Case.from_dict(c) for c in data.get("cases", [])],
            version=version,
        )

    def to_dict(self) -> dict:
        data: dict = {"name": self.name, "cases": [c.to_dict() for c in self.cases]}
        if self.version is not None:
            data["version"] = self.version
        return data

    def select(self, tags: list, match: str = "any") -> "Suite":
        """Return a new suite with only the cases carrying ``tags``.

        ``match`` is ``"any"`` (default) or ``"all"``: ``"any"`` keeps
        a case carrying at least one of the tags (OR), ``"all"`` keeps
        only a case carrying every one of them (AND). An empty tag
        list returns the whole suite unchanged. The original suite is
        not modified, and the version label carries over, so a
        filtered run still records which eval set it was measured
        against (its fingerprint differs, because the cases differ).
        """
        if match not in ("any", "all"):
            raise ValueError(f"match must be 'any' or 'all', got {match!r}")
        wanted = [str(t) for t in tags]
        if not wanted:
            return Suite(name=self.name, cases=list(self.cases), version=self.version)
        if match == "any":
            kept = [c for c in self.cases if any(t in c.tags for t in wanted)]
        else:
            kept = [c for c in self.cases if all(t in c.tags for t in wanted)]
        return Suite(name=self.name, cases=kept, version=self.version)

    def exclude(self, tags: list) -> "Suite":
        """Return a new suite without the cases carrying any of ``tags``.

        A case is dropped when it carries at least one of the given
        tags, whatever its other tags are. An empty tag list returns
        the whole suite unchanged. The original suite is not modified,
        and the version label carries over. Pairs with
        :meth:`select`: select first, then exclude, so ``--tag smoke
        --exclude-tag slow`` runs the smoke cases that are not slow.
        """
        dropped = [str(t) for t in tags]
        if not dropped:
            return Suite(name=self.name, cases=list(self.cases), version=self.version)
        kept = [c for c in self.cases if not any(t in c.tags for t in dropped)]
        return Suite(name=self.name, cases=kept, version=self.version)

    def tag_counts(self) -> list:
        """Count cases per tag: a sorted list of ``(tag, count)`` pairs.

        A case carrying several tags counts once under each of them;
        untagged cases appear under no tag. An empty list means the
        suite uses no tags at all. This is what the CLI's
        ``--list-tags`` prints.
        """
        counts: dict = {}
        for case in self.cases:
            for tag in case.tags:
                counts[tag] = counts.get(tag, 0) + 1
        return sorted(counts.items())

    def fingerprint(self) -> str:
        """A short content hash of this eval set: its name and every
        case. Two suites with the same fingerprint contain the same
        cases, whatever version label they carry; a different
        fingerprint means the set itself changed, so a score delta
        between runs on the two sets may come from the set rather
        than from the agent."""
        return _fingerprint(
            {"name": self.name, "cases": [c.to_dict() for c in self.cases]}
        )


def load_suite(path: str) -> Suite:
    """Load a suite from a JSON file."""
    with open(path, encoding="utf-8") as f:
        return Suite.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------


def score_exact(output: str, expected: str, ignore_case: bool = False) -> tuple:
    """Pass when the output equals the expected string (ignoring
    surrounding whitespace on both sides).

    With ``ignore_case``, both strings are case-folded before
    comparing, so ``"Hello"`` matches ``"hello"``. Exact stays
    all-or-nothing: the score is 1.0 on a pass and 0.0 on a fail.
    """
    ok = _fold(output.strip(), ignore_case) == _fold(expected.strip(), ignore_case)
    detail = "exact match" if ok else f"expected {expected!r}, got {output!r}"
    return ok, detail, 1.0 if ok else 0.0


def score_not_exact(
    output: str, expected: str, ignore_case: bool = False
) -> tuple:
    """Pass when the output does not equal the forbidden string.

    The not-exact counterpart of ``score_exact``: where that
    scorer checks that the whole output equals an expected
    string, ``not_exact`` checks that it does not — an answer
    that must not be a canned refusal, a status that must not
    read exactly ``failed``, a summary that must not echo a
    forbidden placeholder verbatim. It delegates to ``exact``
    and negates it: surrounding whitespace is ignored on both
    sides, like ``exact``, so whitespace does not hide a
    forbidden answer, and it is whole-output equality, not
    containment, so ``"failed please"`` is not ``"failed"``.
    It is all-or-nothing like ``exact``: 1.0 when the output
    differs from ``expected``, 0.0 when it equals it, so the
    score complements ``exact``. An empty (or whitespace-only)
    ``expected`` fails only an empty output, the one string
    equal to it. A missing ``expected`` or a non-boolean
    ``ignore_case`` is a scorer error. With ``ignore_case``,
    both strings are case-folded before comparing, like
    ``exact``; the detail still names ``expected`` as written
    in the spec. The pass verdict negates ``exact`` and the
    score complements it, it agrees with a single-value
    ``not_one_of``, and a literal anchored single-pattern
    ``not_regex`` agrees the same way — those consistency
    checks are pinned in the tests.
    """
    exact_passed, _, _ = score_exact(output, expected, ignore_case)
    if exact_passed:
        return (
            False,
            f"expected output not to equal {expected.strip()!r}, "
            f"got {output.strip()!r}",
            0.0,
        )
    return True, f"output is not {expected.strip()!r}", 1.0


def _fold(text: str, ignore_case: bool) -> str:
    """Fold ``text`` for comparison when ``ignore_case`` is set.

    ``str.casefold`` is used rather than ``lower`` so non-ASCII case
    pairs (e.g. German ß/ss) compare equal too. With ``ignore_case``
    off the text is returned unchanged.
    """
    return text.casefold() if ignore_case else text


def _as_bool_option(spec: dict, key: str, kind: str) -> bool:
    """Read an optional boolean scorer option, defaulting to False.

    A non-boolean value is a scorer error: a JSON ``"false"`` string
    would otherwise silently enable the option, since ``bool("false")``
    is True.
    """
    value = spec.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(
            f"{kind} scorer requires {key!r} to be a boolean, "
            f"got {value!r}"
        )
    return value


def _validate_tolerance(tolerance: Any, kind: str) -> float:
    """Validate a scorer's numeric ``tolerance`` option.

    It must be a real number (not a bool, not a string, not NaN or
    infinity) and at least 0. Anything else is a scorer error: a
    negative tolerance would make even an exact match fail, and a
    non-numeric one would fail confusingly inside the comparison.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ValueError(
            f"{kind} scorer requires a numeric 'tolerance', "
            f"got {tolerance!r}"
        )
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"{kind} scorer requires a 'tolerance' >= 0, got {tolerance!r}"
        )
    return tolerance


def score_contains(output: str, substring: str, ignore_case: bool = False) -> tuple:
    """Pass when the output contains the substring.

    With ``ignore_case``, both the substring and the output are
    case-folded before comparing, so ``"Hello"`` matches ``"hello"``.
    """
    ok = _fold(substring, ignore_case) in _fold(output, ignore_case)
    detail = "substring found" if ok else f"{substring!r} not in output"
    return ok, detail, 1.0 if ok else 0.0


def _as_substring_list(spec: dict, kind: str, key: str = "substrings") -> list:
    """Coerce a scorer spec's list value to a list of strings."""
    values = spec.get(key)
    if not isinstance(values, list):
        raise ValueError(f"{kind} scorer requires a '{key}' list")
    return [str(s) for s in values]


def score_contains_all(
    output: str, substrings: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output contains every listed substring.

    An empty list passes: there is nothing required to be present.
    Partial credit: the score is the fraction of listed substrings
    found, so a case that gets most of the way there still earns most
    of its weight. A case only counts as passed when every substring
    is found (score 1.0). With ``ignore_case``, the comparison is
    case-insensitive; the detail still names the substrings as
    written in the spec.
    """
    folded = _fold(output, ignore_case)
    missing = [s for s in substrings if _fold(s, ignore_case) not in folded]
    if not substrings:
        return True, "all substrings found", 1.0
    score = (len(substrings) - len(missing)) / len(substrings)
    if not missing:
        return True, "all substrings found", 1.0
    return (
        False,
        f"missing substrings: {', '.join(repr(s) for s in missing)}",
        score,
    )


def score_contains_any(
    output: str, substrings: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output contains at least one listed substring.

    An empty list fails: no listed substring can be present. With
    ``ignore_case``, the comparison is case-insensitive.
    """
    folded = _fold(output, ignore_case)
    found = [s for s in substrings if _fold(s, ignore_case) in folded]
    if found:
        return True, f"found {found[0]!r}", 1.0
    return (
        False,
        "none of the substrings found: "
        + ", ".join(repr(s) for s in substrings),
        0.0,
    )


def score_keyword_order(
    output: str, keywords: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output contains every listed keyword, in order.

    The ordered counterpart of ``score_contains_all``: where that
    scorer only requires every keyword to be present, this one
    requires them in the given order — a procedure that has to
    name its steps in sequence ("gather", "verify", "submit"), a
    summary that has to cover topics in order, a reply that must
    not jump to the conclusion before the reasoning. Each keyword
    must appear after the previous one ends, so a repeated keyword
    needs a second occurrence to satisfy a second slot. An empty
    list passes: there is nothing required to be present. Partial
    credit: the score is the fraction of keywords found in order,
    counting the longest ordered prefix, so an output that gets
    the first two of three steps in sequence still earns most of
    its weight. A case only counts as passed when every keyword
    is found in order (score 1.0). With ``ignore_case``, the
    comparison is case-insensitive; the detail still names the
    keywords as written in the spec.
    """
    folded = _fold(output, ignore_case)
    if not keywords:
        return True, "all keywords found in order", 1.0
    pos = 0
    found = 0
    blocker = None
    previous = None
    for keyword in keywords:
        needle = _fold(keyword, ignore_case)
        idx = folded.find(needle, pos)
        if idx == -1:
            blocker = keyword
            break
        found += 1
        pos = idx + len(needle)
        previous = keyword
    score = found / len(keywords)
    if blocker is None:
        return True, "all keywords found in order", 1.0
    if _fold(blocker, ignore_case) in folded:
        if previous is None:
            detail = f"keyword {blocker!r} out of order"
        else:
            detail = f"keyword {blocker!r} out of order after {previous!r}"
    else:
        detail = f"keyword {blocker!r} missing"
    return False, detail, score


def score_not_keyword_order(
    output: str, keywords: list, ignore_case: bool = False
) -> tuple:
    """Pass when the keywords do not all appear in the given order.

    The not-in-order counterpart of ``score_keyword_order``: where
    that scorer checks that every listed keyword appears in the
    given order, this one checks that they do not — a reply that
    must not recite a procedure in sequence, a summary that must
    not cover topics in a set order, an answer that must leave
    at least one step out or name them out of sequence. It is
    all-or-nothing where ``keyword_order`` gives partial credit
    for the longest ordered prefix: here an output that gets
    every keyword in order scores 0.0, and one that misses or
    misorders any of them scores 1.0, however long the ordered
    prefix was. It delegates to ``keyword_order`` and negates
    the verdict, so each keyword must appear after the previous
    one ends, like ``keyword_order`` — a repeated keyword needs
    a second occurrence — and an empty keyword is present at
    every position. An empty ``keywords`` list fails, because
    ``keyword_order`` passes it vacuously — there is no listed
    keyword the output can be missing or misordering. A
    non-string keyword is a scorer error (where
    ``keyword_order`` would coerce it to a string), as are a
    missing or non-list ``keywords`` and a non-boolean
    ``ignore_case``. The score is all-or-nothing, complementing
    ``keyword_order``: 1.0 when the keywords do not all appear
    in order, 0.0 when they do. With ``ignore_case``, keywords
    and output are case-folded before comparing; the detail
    still names the keywords as written in the spec. The pass
    verdict negates ``keyword_order`` on the same keywords
    (empty list included), and a single keyword negates
    ``contains`` — those consistency checks are pinned in the
    tests.
    """
    for keyword in keywords:
        if not isinstance(keyword, str):
            raise ValueError(
                "not_keyword_order scorer requires string "
                "'keywords', "
                f"got {type(keyword).__name__}"
            )
    in_order, detail, _ = score_keyword_order(
        output, keywords, ignore_case
    )
    if in_order:
        return False, detail, 0.0
    return True, detail, 1.0


def score_not_contains(
    output: str, substrings: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output contains none of the listed substrings.

    The mirror of :func:`score_contains_all`: where that scorer
    requires every listed substring to be present, this one requires
    every listed substring to be absent — for output that must not
    leak a phrase ("as an AI"), must not apologise, or must not
    contain a forbidden token. An empty list passes vacuously: there
    is nothing forbidden to find. Partial credit: the score is the
    fraction of listed substrings absent, so an output that slips in
    one of four forbidden phrases still earns most of its weight. A
    case only counts as passed when no listed substring is found
    (score 1.0). With ``ignore_case``, the comparison is
    case-insensitive, so a forbidden phrase in any casing fails the
    case; the detail still names the substrings as written in the
    spec.
    """
    folded = _fold(output, ignore_case)
    found = [s for s in substrings if _fold(s, ignore_case) in folded]
    if not substrings:
        return True, "no forbidden substrings found", 1.0
    score = (len(substrings) - len(found)) / len(substrings)
    if not found:
        return True, "no forbidden substrings found", 1.0
    return (
        False,
        f"found forbidden substrings: {', '.join(repr(s) for s in found)}",
        score,
    )


def score_not_contains_all(
    output: str, substrings: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output is missing at least one listed substring.

    The not-all counterpart of ``score_contains_all``, mirroring
    ``json_path_not_contains_all`` on the whole output: where
    ``contains_all`` checks that every listed substring appears,
    this one checks that they do not all appear — an answer that
    must not recite every item on a list, a summary that must not
    combine every forbidden phrase, a reply that must leave at
    least one topic out. It is weaker than ``not_contains``,
    which requires every listed substring to be absent and gives
    partial credit for the fraction absent: here an output naming
    some but not all of them still passes. It delegates to
    ``contains_all`` and negates the verdict, so the substrings
    match anywhere in the output, like ``contains_all``, and an
    empty substring is present in every output. An empty
    ``substrings`` list fails, because ``contains_all`` passes it
    vacuously — there is no listed substring the output can be
    missing. A non-string substring is a scorer error, like
    ``json_path_not_contains_all`` (where ``contains_all`` would
    coerce it to a string), as are a missing or non-list
    ``substrings`` and a non-boolean ``ignore_case``. The score
    is all-or-nothing: 1.0 when at least one listed substring is
    missing, 0.0 when every one is present, with no partial
    credit mirroring the fraction ``contains_all`` found. With
    ``ignore_case``, substrings and output are case-folded before
    comparing; the detail still names the substrings as written
    in the spec. The pass verdict negates ``contains_all`` on
    the same substrings (empty list included), a single substring
    negates ``contains``, and against the string at a JSON path
    it agrees with ``json_path_not_contains_all`` — those
    consistency checks are pinned in the tests.
    """
    for substring in substrings:
        if not isinstance(substring, str):
            raise ValueError(
                "not_contains_all scorer requires string "
                "'substrings', "
                f"got {type(substring).__name__}"
            )
    all_found, detail, _ = score_contains_all(
        output, substrings, ignore_case
    )
    if all_found:
        return False, detail, 0.0
    return True, detail, 1.0


def score_not_contains_any(
    output: str, substrings: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output contains none of the listed substrings.

    The not-any counterpart of ``score_contains_any``, mirroring
    ``json_path_not_contains_any`` on the whole output: where
    ``contains_any`` checks that at least one listed substring
    appears, this one checks that none of them does — an answer
    that must not mention any of a set of forbidden terms, a
    status message that must not name any failure outcome, a
    reply that must avoid every listed topic. It reaches the
    same verdict as ``not_contains`` but is all-or-nothing where
    that scorer gives partial credit for the fraction absent:
    here a single listed substring present scores 0.0, however
    many others are absent. It delegates to ``contains_any`` and
    negates the verdict, so the substrings match anywhere in the
    output, like ``contains_any``, and an empty substring is
    present in every output. An empty ``substrings`` list
    passes, because ``contains_any`` fails it — no listed
    substring can be present, so none of them is. A non-string
    substring is a scorer error, like
    ``json_path_not_contains_any`` (where ``contains_any`` would
    coerce it to a string), as are a missing or non-list
    ``substrings`` and a non-boolean ``ignore_case``. The score
    is all-or-nothing, complementing ``contains_any``: 1.0 when
    no listed substring is present, 0.0 when at least one is.
    With ``ignore_case``, substrings and output are case-folded
    before comparing; the detail still names the substrings as
    written in the spec. The pass verdict negates
    ``contains_any`` on the same substrings (empty list
    included) and the score complements it, a single substring
    negates ``contains``, and against the string at a JSON path
    it agrees with ``json_path_not_contains_any`` — those
    consistency checks are pinned in the tests.
    """
    for substring in substrings:
        if not isinstance(substring, str):
            raise ValueError(
                "not_contains_any scorer requires string "
                "'substrings', "
                f"got {type(substring).__name__}"
            )
    any_found, detail, _ = score_contains_any(
        output, substrings, ignore_case
    )
    if any_found:
        return False, detail, 0.0
    return True, detail, 1.0


def score_count(
    output: str,
    substring: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output contains the substring a bounded number
    of times.

    The scorer for repetition: an answer that must name a term at
    least twice, a list that must have at least three items, a reply
    that must not repeat a phrase more than once. Occurrences are
    counted non-overlapping (``str.count``), so ``"aaa".count("aa")``
    is 1, not 2. At least one bound is required, and a missing bound
    is unbounded on that side, so ``{"min": 2}`` only sets a floor
    and ``{"max": 1}`` only sets a ceiling. Partial credit mirrors
    ``length``: below the minimum the score is ``n / min`` (0 when
    the substring never appears), above the maximum it falls
    linearly to 0 at twice the maximum, so an output just outside
    the range still earns most of its weight and one wildly outside
    earns nothing. A maximum of 0 gives no partial credit above it:
    any occurrence scores 0.0. With ``ignore_case``, the comparison
    is case-insensitive; the detail still names the substring as
    written in the spec.
    """
    folded = _fold(output, ignore_case)
    needle = _fold(substring, ignore_case)
    n = folded.count(needle)
    if minimum is not None and n < minimum:
        score = n / minimum if minimum else 0.0
        return (
            False,
            f"found {substring!r} {n} time(s), below minimum {minimum}",
            score,
        )
    if maximum is not None and n > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - n) / maximum)
        return (
            False,
            f"found {substring!r} {n} time(s), above maximum {maximum}",
            score,
        )
    return True, f"found {substring!r} {n} time(s)", 1.0


def score_not_count(
    output: str,
    substring: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the substring occurs outside the bounded range.

    The outside-the-bounds counterpart of ``score_count``: where
    that scorer checks that the output contains the substring at
    least ``min`` times and at most ``max`` times, this one
    checks that it does not — an answer that must not settle
    into repeating a term a set number of times, a reply that
    either barely mentions a phrase or leans on it heavily, a
    list that must come in under or over a size band rather
    than inside it. It delegates to ``count`` and negates the
    verdict, so occurrences are counted non-overlapping
    (``str.count``), like ``count`` — ``"aaa"`` contains
    ``"aa"`` once, not twice — and a missing bound is unbounded
    on that side, so ``{"min": 2}`` passes only below two
    occurrences and ``{"max": 1}`` passes only above one. A
    ``min`` of 0 always fails, because ``count`` passes it for
    every output: no count can fall below zero. The score is
    all-or-nothing, complementing ``count``: 1.0 when the count
    falls outside the band, 0.0 when it falls inside, where
    ``count`` gives partial credit on the approach to the band.
    With ``ignore_case``, the comparison is case-insensitive,
    like ``count``; the detail still names the substring as
    written in the spec. A missing or empty ``substring``, a
    non-string one, a non-integer or negative bound, ``min``
    above ``max``, neither bound given, or a non-boolean
    ``ignore_case`` is a scorer error. The pass verdict negates
    ``count`` on the same substring and bounds — that
    consistency check is pinned in the tests.
    """
    in_band, detail, _ = score_count(
        output, substring, minimum, maximum, ignore_case
    )
    if in_band:
        return False, detail, 0.0
    return True, detail, 1.0


def score_starts_with(
    output: str, prefix: str, ignore_case: bool = False
) -> tuple:
    """Pass when the output starts with the prefix string.

    Surrounding whitespace is ignored on both sides, like ``exact``
    and ``fuzzy``. Partial credit: the score is the fraction of the
    prefix the output matches from the start (the longest common
    prefix over the prefix length), so an output that gets the first
    few words right still earns part of its weight. An empty prefix
    passes vacuously: every string starts with it. With
    ``ignore_case``, the comparison is case-insensitive; the detail
    still shows the prefix as written in the spec.
    """
    out = output.strip()
    pre = prefix.strip()
    if not pre:
        return True, "starts with empty prefix", 1.0
    out_cmp = _fold(out, ignore_case)
    pre_cmp = _fold(pre, ignore_case)
    common = 0
    for a, b in zip(out_cmp, pre_cmp):
        if a != b:
            break
        common += 1
    score = common / len(pre_cmp)
    if common == len(pre_cmp):
        return True, f"starts with {pre!r}", 1.0
    return (
        False,
        f"expected output to start with {pre!r}, "
        f"matched {common} of {len(pre_cmp)} prefix characters; got {out!r}",
        score,
    )


def score_not_starts_with(
    output: str, prefix: str, ignore_case: bool = False
) -> tuple:
    """Pass when the output does not start with the prefix string.

    The not-starts-with counterpart of ``score_starts_with``:
    where that scorer checks that the whole output opens with a
    fixed lead-in, ``not_starts_with`` checks that it does not
    — an agent that has to answer without opening with "Sorry",
    a status line that must not lead with "error:", a summary
    that must not begin with a boilerplate term. It delegates
    to ``starts_with`` and negates it: the stripped output is
    compared against the stripped prefix, so leading whitespace
    in the output does not hide a forbidden lead-in. A missing
    ``prefix`` or a non-boolean ``ignore_case`` is a scorer
    error, like ``starts_with``. With ``ignore_case``, the
    comparison is case-insensitive, like ``starts_with``; the
    detail still shows the prefix as written in the spec. The
    score complements ``starts_with`` on the same output:
    ``1`` minus the fraction of the prefix the output matches
    from the start, so an output that shares no opening
    characters scores 1.0, one that nearly opens with the
    forbidden prefix still passes but earns little, and one
    that does open with it fails at 0.0. An empty (or
    whitespace-only) prefix fails: every string starts with
    it, so no string can avoid it. The pass verdict negates
    ``starts_with`` and the score complements it, and against
    the string at a JSON path it agrees with
    ``json_path_not_starts_with`` the same way — those
    consistency checks are pinned in the tests.
    """
    starts_passed, _, starts_score = score_starts_with(
        output, prefix, ignore_case
    )
    if starts_passed:
        return (
            False,
            f"expected output not to start with {prefix.strip()!r}, "
            f"got {output.strip()!r}",
            0.0,
        )
    return (
        True,
        f"does not start with {prefix.strip()!r}",
        1.0 - starts_score,
    )


def score_starts_with_any(
    output: str, prefixes: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output starts with at least one listed prefix.

    The any-of counterpart of ``score_starts_with``: where that
    scorer checks that the whole output opens with one fixed
    lead-in, ``starts_with_any`` checks that it opens with any of
    a few accepted lead-ins — an answer that may begin "The
    answer is" or "Answer:", a greeting that may open "Hello" or
    "Hi", a status line that may lead with "ok:" or "done:". It
    delegates to ``starts_with`` for each prefix, so surrounding
    whitespace is ignored on both sides, like ``starts_with``,
    and an empty (or whitespace-only) prefix in the list passes
    vacuously, because every string starts with it. An empty
    ``prefixes`` list fails: no listed prefix can match, like
    ``contains_any`` on an empty list. Partial credit like
    ``starts_with``: the score is the best prefix match fraction
    (the largest fraction of a listed prefix the output matches
    from the start), so an output that nearly opens with one of
    the accepted lead-ins still earns part of its weight; a case
    only counts as passed when some prefix matches in full
    (score 1.0). A missing or non-list ``prefixes``, a non-string
    entry, or a non-boolean ``ignore_case`` is a scorer error,
    so a suite that passes a number where a prefix belongs is
    rejected instead of silently matching its string form (where
    ``contains_any`` would coerce a non-string substring). With
    ``ignore_case``, the comparison is case-insensitive, like
    ``starts_with``; the detail still shows the prefixes as
    written in the spec. On a single prefix it agrees with
    ``starts_with`` — verdict and partial-credit score — and
    where the whole output equals a listed prefix it also
    agrees with ``one_of`` on the same list, while an output
    that merely opens with a listed prefix passes here and
    fails ``one_of`` — those consistency checks are pinned in
    the tests.
    """
    for prefix in prefixes:
        if not isinstance(prefix, str):
            raise ValueError(
                "starts_with_any scorer requires string "
                "'prefixes', "
                f"got {type(prefix).__name__}"
            )
    if not prefixes:
        return False, "no prefixes listed", 0.0
    best_score = 0.0
    for prefix in prefixes:
        passed, detail, score = score_starts_with(
            output, prefix, ignore_case
        )
        if passed:
            return True, detail, 1.0
        best_score = max(best_score, score)
    return (
        False,
        "expected output to start with one of "
        + ", ".join(repr(prefix.strip()) for prefix in prefixes)
        + f"; got {output.strip()!r}",
        best_score,
    )


def score_not_starts_with_any(
    output: str, prefixes: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output starts with none of the listed prefixes.

    The not-any-of counterpart of ``score_starts_with_any``:
    where that scorer checks that the output opens with any of
    a few accepted lead-ins, ``not_starts_with_any`` checks
    that it opens with none of a few forbidden ones — an agent
    that must not open with "Sorry" or "As an AI", a status
    line that must not lead with "error:" or "failed:", a
    summary that must not begin with boilerplate. It delegates
    to ``starts_with_any`` and negates it, so surrounding
    whitespace is ignored on both sides, like
    ``starts_with_any``, and leading whitespace in the output
    does not hide a forbidden lead-in. An empty ``prefixes``
    list passes: it forbids nothing, because
    ``starts_with_any`` fails an empty list. An empty (or
    whitespace-only) prefix in the list fails: every string
    starts with it, so no string can avoid it. The score
    complements ``starts_with_any``: ``1`` minus the best
    prefix match fraction, so an output sharing no opening
    characters with any listed prefix scores 1.0, one that
    nearly opens with a forbidden prefix still passes but
    earns little, and one that does open with a listed prefix
    fails at 0.0. A missing or non-list ``prefixes``, a
    non-string entry, or a non-boolean ``ignore_case`` is a
    scorer error, like ``starts_with_any``. With
    ``ignore_case``, the comparison is case-insensitive, like
    ``starts_with_any``; the detail still shows the prefixes
    as written in the spec. The pass verdict negates
    ``starts_with_any`` and the score complements it, and on
    a single prefix it agrees with ``not_starts_with`` —
    those consistency checks are pinned in the tests.
    """
    for prefix in prefixes:
        if not isinstance(prefix, str):
            raise ValueError(
                "not_starts_with_any scorer requires string "
                "'prefixes', "
                f"got {type(prefix).__name__}"
            )
    if not prefixes:
        return True, "no prefixes listed", 1.0
    any_passed, _, any_score = score_starts_with_any(
        output, prefixes, ignore_case
    )
    listed = ", ".join(repr(prefix.strip()) for prefix in prefixes)
    if any_passed:
        return (
            False,
            "expected output not to start with any of "
            + listed
            + f"; got {output.strip()!r}",
            0.0,
        )
    return (
        True,
        f"does not start with any of {listed}",
        1.0 - any_score,
    )


def score_ends_with(
    output: str, suffix: str, ignore_case: bool = False
) -> tuple:
    """Pass when the output ends with the suffix string.

    Surrounding whitespace is ignored on both sides, like ``exact``
    and ``fuzzy``. Partial credit: the score is the fraction of the
    suffix the output matches from the end (the longest common
    suffix over the suffix length), so an output that gets the last
    few words right still earns part of its weight. An empty suffix
    passes vacuously: every string ends with it. With
    ``ignore_case``, the comparison is case-insensitive; the detail
    still shows the suffix as written in the spec.
    """
    out = output.strip()
    suf = suffix.strip()
    if not suf:
        return True, "ends with empty suffix", 1.0
    out_cmp = _fold(out, ignore_case)
    suf_cmp = _fold(suf, ignore_case)
    common = 0
    for a, b in zip(reversed(out_cmp), reversed(suf_cmp)):
        if a != b:
            break
        common += 1
    score = common / len(suf_cmp)
    if common == len(suf_cmp):
        return True, f"ends with {suf!r}", 1.0
    return (
        False,
        f"expected output to end with {suf!r}, "
        f"matched {common} of {len(suf_cmp)} suffix characters; got {out!r}",
        score,
    )


def score_not_ends_with(
    output: str, suffix: str, ignore_case: bool = False
) -> tuple:
    """Pass when the output does not end with the suffix string.

    The not-ends-with counterpart of ``score_ends_with``:
    where that scorer checks that the whole output closes with a
    fixed sign-off, ``not_ends_with`` checks that it does not
    — an agent that has to answer without trailing off with
    "etc.", a status line that must not close with ": error", a
    summary that must not end with a boilerplate term. It delegates
    to ``ends_with`` and negates it: the stripped output is
    compared against the stripped suffix, so trailing whitespace
    in the output does not hide a forbidden sign-off. A missing
    ``suffix`` or a non-boolean ``ignore_case`` is a scorer
    error, like ``ends_with``. With ``ignore_case``, the
    comparison is case-insensitive, like ``ends_with``; the
    detail still shows the suffix as written in the spec. The
    score complements ``ends_with`` on the same output:
    ``1`` minus the fraction of the suffix the output matches
    from the end, so an output that shares no closing
    characters scores 1.0, one that nearly closes with the
    forbidden suffix still passes but earns little, and one
    that does close with it fails at 0.0. An empty (or
    whitespace-only) suffix fails: every string ends with
    it, so no string can avoid it. The pass verdict negates
    ``ends_with`` and the score complements it, and against
    the string at a JSON path it agrees with
    ``json_path_not_ends_with`` the same way — those
    consistency checks are pinned in the tests.
    """
    ends_passed, _, ends_score = score_ends_with(
        output, suffix, ignore_case
    )
    if ends_passed:
        return (
            False,
            f"expected output not to end with {suffix.strip()!r}, "
            f"got {output.strip()!r}",
            0.0,
        )
    return (
        True,
        f"does not end with {suffix.strip()!r}",
        1.0 - ends_score,
    )


def score_ends_with_any(
    output: str, suffixes: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output ends with at least one listed suffix.

    The any-of counterpart of ``score_ends_with`` and the mirror
    of ``score_starts_with_any``: where that scorer checks that
    the whole output closes with one fixed sign-off,
    ``ends_with_any`` checks that it closes with any of a few
    accepted sign-offs — an answer that may end "is 42" or
    "Thank you", a farewell that may close "goodbye" or "bye",
    a status line that may end ": ok" or ": done". It delegates
    to ``ends_with`` for each suffix, so surrounding whitespace
    is ignored on both sides, like ``ends_with``, and an empty
    (or whitespace-only) suffix in the list passes vacuously,
    because every string ends with it. An empty ``suffixes``
    list fails: no listed suffix can match, like
    ``contains_any`` on an empty list. Partial credit like
    ``ends_with``: the score is the best suffix match fraction
    (the largest fraction of a listed suffix the output matches
    from the end), so an output that nearly closes with one of
    the accepted sign-offs still earns part of its weight; a
    case only counts as passed when some suffix matches in full
    (score 1.0). A missing or non-list ``suffixes``, a
    non-string entry, or a non-boolean ``ignore_case`` is a
    scorer error, so a suite that passes a number where a
    suffix belongs is rejected instead of silently matching its
    string form (where ``contains_any`` would coerce a
    non-string substring). With ``ignore_case``, the comparison
    is case-insensitive, like ``ends_with``; the detail still
    shows the suffixes as written in the spec. On a single
    suffix it agrees with ``ends_with`` — verdict and
    partial-credit score — and where the whole output equals a
    listed suffix it also agrees with ``one_of`` on the same
    list, while an output that merely closes with a listed
    suffix passes here and fails ``one_of`` — those consistency
    checks are pinned in the tests.
    """
    for suffix in suffixes:
        if not isinstance(suffix, str):
            raise ValueError(
                "ends_with_any scorer requires string "
                "'suffixes', "
                f"got {type(suffix).__name__}"
            )
    if not suffixes:
        return False, "no suffixes listed", 0.0
    best_score = 0.0
    for suffix in suffixes:
        passed, detail, score = score_ends_with(
            output, suffix, ignore_case
        )
        if passed:
            return True, detail, 1.0
        best_score = max(best_score, score)
    return (
        False,
        "expected output to end with one of "
        + ", ".join(repr(suffix.strip()) for suffix in suffixes)
        + f"; got {output.strip()!r}",
        best_score,
    )


def score_not_ends_with_any(
    output: str, suffixes: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output ends with none of the listed suffixes.

    The not-any-of counterpart of ``score_ends_with_any`` and
    the mirror of ``score_not_starts_with_any``: where
    ``ends_with_any`` checks that the output closes with any
    of a few accepted sign-offs, ``not_ends_with_any`` checks
    that it closes with none of a few forbidden ones — an
    agent that must not trail off with "etc." or "and so
    on", a status line that must not end ": error" or
    ": failed", a summary that must not finish with
    boilerplate. It delegates to ``ends_with_any`` and
    negates it, so surrounding whitespace is ignored on both
    sides, like ``ends_with_any``, and trailing whitespace in
    the output does not hide a forbidden sign-off. An empty
    ``suffixes`` list passes: it forbids nothing, because
    ``ends_with_any`` fails an empty list. An empty (or
    whitespace-only) suffix in the list fails: every string
    ends with it, so no string can avoid it. The score
    complements ``ends_with_any``: ``1`` minus the best
    suffix match fraction, so an output sharing no closing
    characters with any listed suffix scores 1.0, one that
    nearly closes with a forbidden suffix still passes but
    earns little, and one that does close with a listed
    suffix fails at 0.0. A missing or non-list ``suffixes``,
    a non-string entry, or a non-boolean ``ignore_case`` is
    a scorer error, like ``ends_with_any``. With
    ``ignore_case``, the comparison is case-insensitive, like
    ``ends_with_any``; the detail still shows the suffixes
    as written in the spec. The pass verdict negates
    ``ends_with_any`` and the score complements it, and on
    a single suffix it agrees with ``not_ends_with`` —
    those consistency checks are pinned in the tests.
    """
    for suffix in suffixes:
        if not isinstance(suffix, str):
            raise ValueError(
                "not_ends_with_any scorer requires string "
                "'suffixes', "
                f"got {type(suffix).__name__}"
            )
    if not suffixes:
        return True, "no suffixes listed", 1.0
    any_passed, _, any_score = score_ends_with_any(
        output, suffixes, ignore_case
    )
    listed = ", ".join(repr(suffix.strip()) for suffix in suffixes)
    if any_passed:
        return (
            False,
            "expected output not to end with any of "
            + listed
            + f"; got {output.strip()!r}",
            0.0,
        )
    return (
        True,
        f"does not end with any of {listed}",
        1.0 - any_score,
    )


def _as_value_list(
    spec: dict, kind: str, allow_empty: bool = False
) -> list:
    """Coerce a scorer spec's ``values`` value to a list of strings.

    For ``one_of`` an empty list is a scorer error: a set of
    allowed values with nothing in it can never pass, so the
    suite is wrong, not the agent — the same fail-loudly rule as
    a non-string ``contains_regex`` pattern. ``not_one_of``
    passes ``allow_empty``: a set of forbidden values with
    nothing in it forbids nothing, so it passes vacuously, like
    ``not_contains`` and ``json_path_not_one_of``.
    """
    values = spec.get("values")
    if not isinstance(values, list):
        raise ValueError(f"{kind} scorer requires a 'values' list")
    if not values and not allow_empty:
        raise ValueError(f"{kind} scorer requires a non-empty 'values' list")
    return [str(v) for v in values]


def score_one_of(
    output: str, values: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output equals one of the allowed values.

    The scorer for classification-style evals: an agent that must
    answer with a label from a fixed set — "yes", "no", "maybe" — a
    verdict from a fixed vocabulary, a choice from a menu. The
    output is stripped before comparing, like ``exact``, so
    surrounding whitespace does not fail the case. It is
    all-or-nothing like ``exact``: 1.0 on a pass, 0.0 on a fail.
    With ``ignore_case``, the comparison is case-insensitive; the
    detail still names the values as written in the spec.
    """
    out = output.strip()
    folded = _fold(out, ignore_case)
    if any(folded == _fold(v.strip(), ignore_case) for v in values):
        return True, f"output is one of {values!r}", 1.0
    return (
        False,
        f"expected one of {values!r}, got {out!r}",
        0.0,
    )


def score_not_one_of(
    output: str, values: list, ignore_case: bool = False
) -> tuple:
    """Pass when the output equals none of the forbidden values.

    The not-one-of counterpart of ``score_one_of``: where that
    scorer checks that the whole output equals any of a listed
    set, ``not_one_of`` checks that it equals none of them — an
    agent that must not answer with a forbidden label, a verdict
    outside a banned vocabulary, a choice off a denylist. It
    delegates to ``one_of`` and negates it: the output is
    stripped before comparing, like ``one_of`` and ``exact``,
    so surrounding whitespace does not hide a forbidden value,
    and it is whole-output equality, not containment, so
    ``"failed please"`` is not ``"failed"``. It is
    all-or-nothing like ``one_of``: 1.0 when the output is none
    of the listed values, 0.0 otherwise. An empty ``values``
    list passes vacuously, like ``not_contains`` and
    ``json_path_not_one_of``: there is nothing forbidden to
    equal. A missing or non-list ``values``, or a non-boolean
    ``ignore_case``, is a scorer error, like ``one_of``. With
    ``ignore_case``, the comparison is case-insensitive, like
    ``one_of``; the detail still names the values as written in
    the spec. The pass verdict negates ``one_of`` and the score
    complements it, and against the string at a JSON path it
    agrees with ``json_path_not_one_of`` the same way — those
    consistency checks are pinned in the tests.
    """
    if not values:
        return True, f"output is none of {values!r}", 1.0
    one_passed, _, _ = score_one_of(output, values, ignore_case)
    if one_passed:
        return (
            False,
            f"expected output to be none of {values!r}, "
            f"got {output.strip()!r}",
            0.0,
        )
    return True, f"output is none of {values!r}", 1.0


def _as_length_bound(spec: dict, key: str, kind: str) -> Optional[int]:
    """Read an optional length bound from a scorer spec.

    A bound must be a non-negative integer: ``True``/``False`` are
    rejected (``bool`` is a subclass of ``int``), a float is only
    accepted when it is integral (``10.0``), and a string, a
    non-integral float, or a negative value is a scorer error.
    Absent means no bound on that side.
    """
    if key not in spec or spec[key] is None:
        return None
    value = spec[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{kind} scorer requires {key!r} to be a non-negative integer"
        )
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(
                f"{kind} scorer requires {key!r} to be a non-negative integer"
            )
        value = int(value)
    if value < 0:
        raise ValueError(
            f"{kind} scorer requires {key!r} to be a non-negative integer"
        )
    return value


def score_length(
    output: str,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    unit: str = "characters",
) -> tuple:
    """Pass when the output's length falls in ``[min_length, max_length]``.

    At least one bound is required; a missing bound is unbounded on
    that side, so ``{"min_length": 10}`` only sets a floor and
    ``{"max_length": 100}`` only sets a ceiling. Length is measured
    in characters by default (``len`` of the stripped output, like
    the other string scorers) or in words with ``unit="words"``
    (whitespace-split word count). Partial credit: the score falls
    linearly from 1.0 at the bound to 0.0 at a length of 0 (too
    short: score is ``n / min_length``) or at twice the maximum
    (too long: score is ``max(0, (2 * max_length - n) / max_length)``),
    so an output just outside the range still earns most of its
    weight and one wildly outside earns nothing. A bound that is
    not a non-negative integer, ``min_length`` above ``max_length``,
    or a ``unit`` other than ``"characters"`` or ``"words"`` is a
    scorer error.
    """
    if unit not in ("characters", "words"):
        raise ValueError(
            "length scorer requires 'unit' to be 'characters' or 'words'"
        )
    if min_length is None and max_length is None:
        raise ValueError(
            "length scorer requires at least one of 'min_length' or "
            "'max_length'"
        )
    if (
        min_length is not None
        and max_length is not None
        and min_length > max_length
    ):
        raise ValueError(
            "length scorer requires 'min_length' <= 'max_length'"
        )
    stripped = output.strip()
    if unit == "words":
        n = len(stripped.split())
    else:
        n = len(stripped)
    lo = f"min {min_length}" if min_length is not None else "no minimum"
    hi = f"max {max_length}" if max_length is not None else "no maximum"
    if (min_length is None or n >= min_length) and (
        max_length is None or n <= max_length
    ):
        return True, f"length {n} {unit} within [{lo}, {hi}]", 1.0
    if min_length is not None and n < min_length:
        score = n / min_length
        return (
            False,
            f"length {n} {unit} below minimum {min_length} "
            f"(score {score:.2f})",
            score,
        )
    # n > max_length here; max_length is 0 only when the output is
    # non-empty, which already scores 0.
    if max_length == 0:
        score = 0.0
    else:
        score = max(0.0, (2 * max_length - n) / max_length)
    return (
        False,
        f"length {n} {unit} above maximum {max_length} "
        f"(score {score:.2f})",
        score,
    )


def score_not_length(
    output: str,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    unit: str = "characters",
) -> tuple:
    """Pass when the output's length falls outside
    ``[min_length, max_length]``.

    The outside-the-bounds counterpart of ``score_length``: where
    that scorer checks that the output is a certain size, this
    one checks that it is not — an answer that must come in
    either terse or thorough rather than mid-length, a summary
    that must not settle into a set size band, a reply that must
    fall under or over a length range rather than inside it.
    Length is measured the same way ``length`` measures it: in
    characters by default (``len`` of the stripped output, like
    the other string scorers) or in words with ``unit="words"``
    (whitespace-split word count), so surrounding whitespace
    never counts. At least one bound is required, and a missing
    bound is unbounded on that side, so ``{"min_length": 10}``
    passes only below ten and ``{"max_length": 100}`` passes
    only above a hundred. A ``min_length`` of 0 always fails,
    because ``length`` passes it for every output: no length
    can fall below zero. The score is all-or-nothing,
    complementing ``length``: 1.0 when the length falls outside
    the band, 0.0 when it falls inside, where ``length`` gives
    partial credit on the approach to the band. A bound that is
    not a non-negative integer, ``min_length`` above
    ``max_length``, neither bound given, or a ``unit`` other
    than ``"characters"`` or ``"words"`` is a scorer error. The
    pass verdict negates ``length`` on the same bounds and
    unit — that consistency check is pinned in the tests.
    """
    if unit not in ("characters", "words"):
        raise ValueError(
            "not_length scorer requires 'unit' to be 'characters' "
            "or 'words'"
        )
    if min_length is None and max_length is None:
        raise ValueError(
            "not_length scorer requires at least one of "
            "'min_length' or 'max_length'"
        )
    if (
        min_length is not None
        and max_length is not None
        and min_length > max_length
    ):
        raise ValueError(
            "not_length scorer requires 'min_length' <= 'max_length'"
        )
    stripped = output.strip()
    if unit == "words":
        n = len(stripped.split())
    else:
        n = len(stripped)
    if min_length is not None and n < min_length:
        return (
            True,
            f"length {n} {unit} below minimum {min_length}",
            1.0,
        )
    if max_length is not None and n > max_length:
        return (
            True,
            f"length {n} {unit} above maximum {max_length}",
            1.0,
        )
    lo = f"min {min_length}" if min_length is not None else "no minimum"
    hi = f"max {max_length}" if max_length is not None else "no maximum"
    return False, f"length {n} {unit} within [{lo}, {hi}]", 0.0


def _as_range_bound(spec: dict, key: str, kind: str) -> Optional[float]:
    """Read an optional numeric range bound from a scorer spec.

    A bound must be a real number: ``True``/``False`` are rejected
    (``bool`` is a subclass of ``int``), and a string is a scorer
    error. Unlike a length bound, a range bound may be negative.
    Absent means no bound on that side.
    """
    if key not in spec or spec[key] is None:
        return None
    value = spec[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{kind} scorer requires {key!r} to be a number")
    return float(value)


def score_range(
    output: str,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    tolerance: float = 0.0,
) -> tuple:
    """Pass when the first number in the output falls in ``[min, max]``.

    At least one bound is required; a missing bound is unbounded on
    that side, so ``{"min": 0}`` only sets a floor and
    ``{"max": 100}`` only sets a ceiling. The number may be embedded
    in surrounding text (the same first-number parse as the
    ``numeric`` scorer); an output with no number fails with a
    score of 0.0. An optional ``tolerance`` widens the accepted band
    by that amount on each bounded side — the value passes when it
    falls in ``[min - tolerance, max + tolerance]`` — so a float
    answer that is close but just outside the range still passes.
    Partial credit: the score falls linearly from 1.0 at the widened
    bound to 0.0 one scale away, where the scale is the widened
    range width when both bounds are present (``max - min`` plus
    twice the tolerance) or the magnitude of the single widened
    bound otherwise — so a value just outside the widened range
    still earns most of its weight and one a full scale outside
    earns nothing. A zero scale (``min == max`` with no tolerance,
    or a lone bound of 0 with no tolerance) gives no partial
    credit: any value outside the range scores 0.0. A non-numeric
    bound, ``min`` above ``max``, or a non-numeric or negative
    ``tolerance`` is a scorer error. A tolerance of 0 keeps the
    old behaviour exactly.
    """
    tolerance = _validate_tolerance(tolerance, "range")
    if min_value is None and max_value is None:
        raise ValueError(
            "range scorer requires at least one of 'min' or 'max'"
        )
    if (
        min_value is not None
        and max_value is not None
        and min_value > max_value
    ):
        raise ValueError("range scorer requires 'min' <= 'max'")
    match = _NUMBER_RE.search(output)
    if match is None:
        return False, "no number in output", 0.0
    got = float(match.group(0))
    eff_min = None if min_value is None else min_value - tolerance
    eff_max = None if max_value is None else max_value + tolerance
    lo = f"min {eff_min}" if eff_min is not None else "no minimum"
    hi = f"max {eff_max}" if eff_max is not None else "no maximum"
    if (eff_min is None or got >= eff_min) and (
        eff_max is None or got <= eff_max
    ):
        return True, f"value {got} within [{lo}, {hi}]", 1.0
    if eff_min is not None and eff_max is not None:
        scale = eff_max - eff_min
    elif eff_min is not None:
        scale = abs(eff_min)
    else:
        scale = abs(eff_max)  # type: ignore[arg-type]
    if scale == 0:
        score = 0.0
    elif eff_min is not None and got < eff_min:
        score = max(0.0, 1.0 - (eff_min - got) / scale)
    else:
        score = max(0.0, 1.0 - (got - eff_max) / scale)  # type: ignore[operator]
    side = "below minimum" if eff_min is not None and got < eff_min else "above maximum"
    bound = eff_min if side == "below minimum" else eff_max
    return (
        False,
        f"value {got} {side} {bound} (score {score:.2f})",
        score,
    )


def score_not_range(
    output: str,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    tolerance: float = 0.0,
) -> tuple:
    """Pass when the first number in the output falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of ``score_range``: where
    that scorer checks that a value lands in a band, this one
    checks that it does not — a score that must not settle in
    the mid-range, a temperature that must fall under or over a
    safe band rather than inside it, a probability that must
    escape [0, 1] to flag a broken answer. The number is parsed
    the same way ``range`` parses it (the first number in the
    output, which may be embedded in surrounding text), and an
    output with no number fails with 0.0 rather than passing:
    there is no value to place outside the band. At least one
    bound is required, and a missing bound is unbounded on that
    side, so ``{"min": 0}`` passes only below zero and
    ``{"max": 100}`` passes only above a hundred; bounds may be
    negative, and may be integers or floats. An optional
    ``tolerance`` widens the band the same way it does for
    ``range`` — the value must fall outside
    ``[min - tolerance, max + tolerance]`` — so a float answer
    close to the range still fails here, exactly where
    ``range`` passes it. The score is all-or-nothing,
    complementing ``range``: 1.0 when the value falls outside
    the widened band, 0.0 when it falls inside, where ``range``
    gives partial credit on the approach to the band. A
    non-numeric bound, ``min`` above ``max``, neither bound
    given, or a non-numeric, negative, NaN, or infinite
    ``tolerance`` is a scorer error. The pass verdict negates
    ``range`` on the same bounds and tolerance whenever the
    output carries a number — that consistency check is pinned
    in the tests.
    """
    tolerance = _validate_tolerance(tolerance, "not_range")
    if min_value is None and max_value is None:
        raise ValueError(
            "not_range scorer requires at least one of 'min' or 'max'"
        )
    if (
        min_value is not None
        and max_value is not None
        and min_value > max_value
    ):
        raise ValueError("not_range scorer requires 'min' <= 'max'")
    match = _NUMBER_RE.search(output)
    if match is None:
        return False, "no number in output", 0.0
    got = float(match.group(0))
    eff_min = None if min_value is None else min_value - tolerance
    eff_max = None if max_value is None else max_value + tolerance
    if eff_min is not None and got < eff_min:
        return True, f"value {got} below minimum {eff_min}", 1.0
    if eff_max is not None and got > eff_max:
        return True, f"value {got} above maximum {eff_max}", 1.0
    lo = f"min {eff_min}" if eff_min is not None else "no minimum"
    hi = f"max {eff_max}" if eff_max is not None else "no maximum"
    return False, f"value {got} within [{lo}, {hi}]", 0.0


def score_regex(output: str, pattern: str, ignore_case: bool = False) -> tuple:
    """Pass when the regex matches anywhere in the output.

    With ``ignore_case``, the match is case-insensitive
    (``re.IGNORECASE``), so a pattern written in lower case still
    matches upper-case output.
    """
    flags = re.IGNORECASE if ignore_case else 0
    try:
        match = re.search(pattern, output, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    ok = match is not None
    detail = "regex matched" if ok else f"pattern {pattern!r} did not match"
    return ok, detail, 1.0 if ok else 0.0


def score_contains_regex(output: str, pattern: Any, ignore_case: bool = False) -> tuple:
    """Pass when the regex matches anywhere in the output.

    The strict counterpart of ``score_regex``: the ``pattern`` must
    be a string, so a suite that passes a number (or any other
    non-string) where a pattern belongs is a scorer error instead
    of silently matching the stringified value. An invalid regex
    is a scorer error too. With ``ignore_case``, the match is
    case-insensitive (``re.IGNORECASE``), like ``score_regex``.
    All-or-nothing: 1.0 on a match, 0.0 otherwise.
    """
    if not isinstance(pattern, str):
        raise ValueError(
            f"contains_regex scorer requires a string 'pattern', "
            f"got {type(pattern).__name__}"
        )
    flags = re.IGNORECASE if ignore_case else 0
    try:
        match = re.search(pattern, output, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    ok = match is not None
    detail = "contains_regex matched" if ok else f"pattern {pattern!r} did not match"
    return ok, detail, 1.0 if ok else 0.0


def score_not_contains_regex(
    output: str, pattern: Any, ignore_case: bool = False
) -> tuple:
    """Pass when the regex matches nowhere in the output.

    The not-contains counterpart of ``score_contains_regex``:
    where that scorer checks that the whole output mentions
    something shaped like a pattern, this one checks that it
    does not — an answer that must not leak a phone number or
    an order code, a summary that must not cite a date, a reply
    that must contain no digits at all. It delegates to
    ``contains_regex`` and negates the verdict, so the pattern
    matches anywhere in the output (``re.search``): ``\\d+``
    fails on digits anywhere in it, while ``^USR-\\d+$`` only
    fails when the whole output is such a code. The ``pattern``
    must be a string, like ``contains_regex``, so a suite that
    passes a number where a pattern belongs is a scorer error
    instead of silently matching the stringified value, and an
    invalid regex is a scorer error too. With ``ignore_case``,
    the match is case-insensitive (``re.IGNORECASE``), like
    ``contains_regex``; the detail still names the pattern as
    written in the spec. The score is all-or-nothing,
    complementing ``contains_regex``: 1.0 when the pattern
    matches nowhere, 0.0 when it matches anywhere. An empty
    pattern fails on any output, because it matches
    everywhere, so no output can avoid it. A missing or
    non-string ``pattern``, an invalid regex, or a non-boolean
    ``ignore_case`` is a scorer error. The pass verdict negates
    ``contains_regex`` and the score complements it, a
    single-pattern ``not_regex`` agrees the same way, and
    against the string at a JSON path it agrees with
    ``json_path_not_contains_regex`` — those consistency
    checks are pinned in the tests.
    """
    if not isinstance(pattern, str):
        raise ValueError(
            "not_contains_regex scorer requires a string 'pattern', "
            f"got {type(pattern).__name__}"
        )
    flags = re.IGNORECASE if ignore_case else 0
    try:
        re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    matched, _, _ = score_contains_regex(output, pattern, ignore_case)
    if matched:
        return False, f"pattern {pattern!r} matched", 0.0
    return True, f"pattern {pattern!r} did not match", 1.0


def score_regex_count(
    output: str,
    pattern: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when a regex matches a bounded number of times.

    The regex counterpart of ``score_count``: an answer that must
    cite a date at least twice, a list that must have at least three
    numbered items, a reply that must not repeat a boilerplate
    phrase more than once. Matches are counted non-overlapping
    (``re.finditer`` advances past each match, so ``"aa"`` matches
    once in ``"aaa"``, not twice), and a pattern with capturing
    groups still counts matches, not groups. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{\"min\": 2}`` only sets a floor and ``{\"max\": 1}`` only sets
    a ceiling. Partial credit mirrors ``count``: below the minimum
    the score is ``n / min`` (0 when the pattern never matches),
    above the maximum it falls linearly to 0 at twice the maximum,
    so an output just outside the range still earns most of its
    weight and one wildly outside earns nothing. A maximum of 0
    gives no partial credit above it: any match scores 0.0. The
    ``pattern`` must be a string and a valid regex — a non-string
    pattern or an invalid regex is a scorer error, like
    ``contains_regex``. With ``ignore_case``, the match is
    case-insensitive (``re.IGNORECASE``); the detail still names
    the pattern as written in the spec.
    """
    flags = re.IGNORECASE if ignore_case else 0
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    n = sum(1 for _ in compiled.finditer(output))
    if minimum is not None and n < minimum:
        score = n / minimum if minimum else 0.0
        return (
            False,
            f"pattern {pattern!r} matched {n} time(s), below minimum {minimum}",
            score,
        )
    if maximum is not None and n > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - n) / maximum)
        return (
            False,
            f"pattern {pattern!r} matched {n} time(s), above maximum {maximum}",
            score,
        )
    return True, f"pattern {pattern!r} matched {n} time(s)", 1.0


def score_not_regex_count(
    output: str,
    pattern: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when a regex matches a number of times outside the bounds.

    The outside-the-bounds counterpart of ``score_regex_count``:
    where that scorer checks that the pattern matches at least
    ``min`` times and at most ``max`` times, this one checks
    that it does not — an answer that must not cite a set
    number of dates, a reply that either barely numbers its
    items or numbers far too many, a summary that must come in
    under or over a match-count band rather than inside it. It
    delegates to ``regex_count`` and negates the verdict, so
    matches are counted non-overlapping (``re.finditer``
    advances past each match, so ``"aa"`` matches once in
    ``"aaa"``, not twice), a pattern with capturing groups
    still counts matches, not groups, and an empty pattern
    matches at every position, like ``regex_count``. A missing
    bound is unbounded on that side, so ``{"min": 2}`` passes
    only below two matches and ``{"max": 1}`` passes only
    above one. A ``min`` of 0 always fails, because
    ``regex_count`` passes it for every output: no match count
    can fall below zero. The score is all-or-nothing,
    complementing ``regex_count``: 1.0 when the match count
    falls outside the band, 0.0 when it falls inside, where
    ``regex_count`` gives partial credit on the approach to
    the band. The ``pattern`` must be a string and a valid
    regex — a non-string pattern or an invalid regex is a
    scorer error, like ``regex_count``. With ``ignore_case``,
    the match is case-insensitive (``re.IGNORECASE``), like
    ``regex_count``; the detail still names the pattern as
    written in the spec. A non-integer or negative bound,
    ``min`` above ``max``, neither bound given, or a
    non-boolean ``ignore_case`` is a scorer error. The pass
    verdict negates ``regex_count`` on the same pattern and
    bounds — that consistency check is pinned in the tests.
    """
    in_band, detail, _ = score_regex_count(
        output, pattern, minimum, maximum, ignore_case
    )
    if in_band:
        return False, detail, 0.0
    return True, detail, 1.0


def score_regex_any(
    output: str, patterns: list, ignore_case: bool = False
) -> tuple:
    """Pass when at least one listed regex matches anywhere in the output.

    The regex counterpart of ``score_contains_any``: where that scorer
    requires one of several literal substrings to appear, this one
    requires one of several patterns to match — an answer that may
    give a date as ``2027-01-09`` or as ``Jan 9``, a verdict that may
    be ``yes`` or ``no`` in any casing, a code snippet that may use
    either of two spellings. An empty list fails: no listed pattern
    can match. Every pattern is compiled up front, so an invalid
    regex is a scorer error even when an earlier pattern already
    matched, and a non-string pattern is one too, like
    ``contains_regex``. With ``ignore_case``, the match is
    case-insensitive (``re.IGNORECASE``). All-or-nothing, like
    ``contains_any``: 1.0 on a match, 0.0 otherwise.
    """
    flags = re.IGNORECASE if ignore_case else 0
    compiled = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "regex_any scorer requires string 'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            compiled.append((pattern, re.compile(pattern, flags)))
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    for pattern, regex in compiled:
        if regex.search(output) is not None:
            return True, f"pattern {pattern!r} matched", 1.0
    return (
        False,
        "none of the patterns matched: "
        + ", ".join(repr(p) for p in patterns),
        0.0,
    )


def score_regex_all(
    output: str, patterns: list, ignore_case: bool = False
) -> tuple:
    """Pass when every listed regex matches anywhere in the output.

    The regex counterpart of ``score_contains_all``: where that scorer
    requires every listed literal substring to appear, this one
    requires every listed pattern to match — an answer that has to
    give both a date and a verdict, a code snippet that has to use a
    required import and a required call, a reply that must name a
    term and cite a number. An empty list passes vacuously, like
    ``contains_all``: there is nothing required to be present.
    Partial credit like ``contains_all``: the score is the fraction
    of listed patterns that matched, so a case that gets most of the
    way there still earns most of its weight. A case only counts as
    passed when every pattern matched (score 1.0). Every pattern is
    compiled up front, so an invalid regex is a scorer error even
    when an earlier pattern already failed to match, and a non-string
    pattern is one too, like ``contains_regex``. With ``ignore_case``,
    the match is case-insensitive (``re.IGNORECASE``).
    """
    flags = re.IGNORECASE if ignore_case else 0
    compiled = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "regex_all scorer requires string 'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            compiled.append((pattern, re.compile(pattern, flags)))
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    if not patterns:
        return True, "all patterns matched", 1.0
    missing = [
        pattern for pattern, regex in compiled
        if regex.search(output) is None
    ]
    score = (len(patterns) - len(missing)) / len(patterns)
    if not missing:
        return True, "all patterns matched", 1.0
    return (
        False,
        "patterns did not match: "
        + ", ".join(repr(p) for p in missing),
        score,
    )


def score_not_regex(
    output: str, patterns: list, ignore_case: bool = False
) -> tuple:
    """Pass when none of the listed regexes matches the output.

    The bare not-regex counterpart of ``score_regex``, mirroring
    ``json_path_not_regex`` on the whole output: where ``regex``
    checks that a pattern matches, this one checks that none of
    several patterns does — an answer that must not look like an
    error code, a status that must not read ``fail`` or ``error``,
    a summary that must not contain a forbidden token shape. The
    patterns match anywhere in the output, like ``regex_all``
    (``re.search``), so ``^USR-\\d+$`` anchors the whole output
    while ``\\d+`` only needs digits somewhere in it; an empty
    pattern matches everywhere, so it always fails. An empty
    ``patterns`` list passes vacuously, like ``regex_all`` and
    ``not_contains``: there is nothing forbidden to find. Partial
    credit like ``not_contains``: the score is the fraction of
    listed patterns that did not match, so an output that trips
    one of four forbidden patterns still earns most of its
    weight, and a case only counts as passed when no listed
    pattern matched (score 1.0). Every pattern is compiled up
    front, so an invalid regex is a scorer error even when an
    earlier pattern already matched, and a non-string pattern is
    one too, like ``contains_regex``. A missing or non-list
    ``patterns``, or a non-boolean ``ignore_case``, is a scorer
    error. With ``ignore_case``, the match is case-insensitive
    (``re.IGNORECASE``). The pass verdict negates ``regex_any``
    on the same patterns (empty list included), the score
    complements ``regex_all``, a single pattern negates
    ``regex``, and against the string at a JSON path it agrees
    with ``json_path_not_regex`` — those consistency checks are
    pinned in the tests.
    """
    flags = re.IGNORECASE if ignore_case else 0
    compiled = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "not_regex scorer requires string 'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            compiled.append((pattern, re.compile(pattern, flags)))
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    if not patterns:
        return True, "no patterns matched", 1.0
    matched = [
        pattern for pattern, regex in compiled
        if regex.search(output) is not None
    ]
    score = (len(patterns) - len(matched)) / len(patterns)
    if not matched:
        return True, "no patterns matched", 1.0
    return (
        False,
        "patterns matched: " + ", ".join(repr(p) for p in matched),
        score,
    )


def score_not_regex_all(
    output: str, patterns: list, ignore_case: bool = False
) -> tuple:
    """Pass when not every listed regex matches anywhere in the output.

    The not-all counterpart of ``score_regex_all``, mirroring
    ``json_path_not_regex_all`` on the whole output: where
    ``regex_all`` checks that every listed pattern matches, this
    one checks that they do not all match — an answer that must
    not combine every forbidden shape, a summary that must not
    carry both a date and a verdict pattern, a reply that must
    not use both a required import and a required call. It is
    weaker than ``not_regex``, which requires none of the listed
    patterns to match and gives partial credit for the fraction
    not matched: here an output matching some but not all of
    them still passes. It delegates to ``regex_all`` and negates
    the verdict, so the patterns match anywhere in the output
    (``re.search``), like ``regex_all``; ``^USR-\\d+$`` anchors
    the whole output while ``\\d+`` only needs digits somewhere
    in it, and an empty pattern matches everywhere. An empty
    ``patterns`` list fails, because ``regex_all`` passes it
    vacuously — there is no listed pattern the output can fail
    to match. Every pattern is compiled up front, so an invalid
    regex is a scorer error even when an earlier pattern already
    failed to match, and a non-string pattern is one too, like
    ``contains_regex``. A missing or non-list ``patterns``, or a
    non-boolean ``ignore_case``, is a scorer error. The score is
    all-or-nothing: 1.0 when at least one listed pattern does
    not match, 0.0 when every one does, with no partial credit
    mirroring the fraction ``regex_all`` matched. With
    ``ignore_case``, the match is case-insensitive
    (``re.IGNORECASE``). The pass verdict negates ``regex_all``
    on the same patterns (empty list included), and against the
    string at a JSON path it agrees with
    ``json_path_not_regex_all`` — those consistency checks are
    pinned in the tests.
    """
    flags = re.IGNORECASE if ignore_case else 0
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "not_regex_all scorer requires string 'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    all_matched, detail, _ = score_regex_all(output, patterns, ignore_case)
    if all_matched:
        return False, detail, 0.0
    return True, detail, 1.0


def score_not_regex_any(
    output: str, patterns: list, ignore_case: bool = False
) -> tuple:
    """Pass when none of the listed regexes matches anywhere in
    the output.

    The not-any counterpart of ``score_regex_any``, mirroring
    ``json_path_not_regex_any`` on the whole output: where
    ``regex_any`` checks that at least one listed pattern
    matches, this one checks that none of them does — an
    answer that must not carry any forbidden shape, a status
    that must not read as an error code or a retry marker, a
    summary that must not cite a date or a verdict pattern. It
    is stricter than ``not_regex_all``, which only requires
    that not every pattern matches: here an output matching
    even one of them fails. It delegates to ``regex_any`` and
    negates the verdict, so the patterns match anywhere in
    the output (``re.search``), like ``regex_any``;
    ``^USR-\\d+$`` anchors the whole output while ``\\d+``
    only needs digits somewhere in it, and an empty pattern
    matches everywhere. An empty ``patterns`` list passes
    vacuously, because ``regex_any`` fails it — there is no
    listed pattern the output can match. Every pattern is
    compiled up front, so an invalid regex is a scorer error
    even when an earlier pattern already matched, and a
    non-string pattern is one too, like ``contains_regex``. A
    missing or non-list ``patterns``, or a non-boolean
    ``ignore_case``, is a scorer error. The score is
    all-or-nothing: 1.0 when no listed pattern matches, 0.0
    when at least one does, with no partial credit for the
    fraction not matched the way ``not_regex`` gives. With
    ``ignore_case``, the match is case-insensitive
    (``re.IGNORECASE``). The pass verdict negates
    ``regex_any`` on the same patterns (empty list included)
    and the score complements it, a single pattern negates
    ``regex``, and against the string at a JSON path it agrees
    with ``json_path_not_regex_any`` — those consistency
    checks are pinned in the tests.
    """
    flags = re.IGNORECASE if ignore_case else 0
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "not_regex_any scorer requires string 'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    any_matched, detail, _ = score_regex_any(output, patterns, ignore_case)
    if any_matched:
        return False, detail, 0.0
    return True, detail, 1.0


def score_word_count(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the output has a bounded number of words.

    The word-count counterpart of ``score_length`` with
    ``unit="words"``: an answer that has to be at least a paragraph,
    a summary that has to fit in a tweet, a reply that must not
    ramble. Words are the whitespace-separated tokens of the
    stripped output, the same word count ``length`` uses, so
    punctuation stays attached to its word and runs of whitespace
    count as one separator. At least one bound is required, and a
    missing bound is unbounded on that side, so ``{"min": 10}``
    only sets a floor and ``{"max": 50}`` only sets a ceiling.
    Partial credit mirrors ``count``: below the minimum the score
    is ``n / min`` (0 when the output has no words), above the
    maximum it falls linearly to 0 at twice the maximum, so an
    output just outside the range still earns most of its weight
    and one wildly outside earns nothing. A maximum of 0 gives no
    partial credit above it: any word scores 0.0. Case is
    irrelevant to counting words, so there is no ``ignore_case``
    option — the count is the same whatever the casing.
    """
    n = len(output.strip().split())
    if minimum is not None and n < minimum:
        score = n / minimum if minimum else 0.0
        return (
            False,
            f"word count {n}, below minimum {minimum}",
            score,
        )
    if maximum is not None and n > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - n) / maximum)
        return (
            False,
            f"word count {n}, above maximum {maximum}",
            score,
        )
    return True, f"word count {n}", 1.0


def score_not_word_count(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the output's word count falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of ``score_word_count``:
    where that scorer checks that the output has a bounded
    number of words, this one checks that it does not — an
    answer that must come in either terse or thorough rather
    than mid-length, a summary that must not settle into a set
    word-count band, a reply that must fall under or over a
    word range rather than inside it. Words are counted the
    same way ``word_count`` counts them: the
    whitespace-separated tokens of the stripped output, so
    punctuation stays attached to its word and runs of
    whitespace count as one separator. At least one bound is
    required, and a missing bound is unbounded on that side,
    so ``{"min": 10}`` passes only below ten words and
    ``{"max": 50}`` passes only above fifty. A ``min`` of 0
    always fails, because ``word_count`` passes it for every
    output: no word count can fall below zero. The score is
    all-or-nothing, complementing ``word_count``: 1.0 when the
    count falls outside the band, 0.0 when it falls inside,
    where ``word_count`` gives partial credit on the approach
    to the band. Case is irrelevant to counting words, so
    there is no ``ignore_case`` option, like ``word_count``. A
    non-integer or negative bound, ``min`` above ``max``, or
    neither bound given is a scorer error. The pass verdict
    negates ``word_count`` on the same bounds, and the same
    bounds agree with ``not_length`` with ``unit="words"`` —
    both consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_word_count scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_word_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    n = len(output.strip().split())
    if minimum is not None and n < minimum:
        return True, f"word count {n} below minimum {minimum}", 1.0
    if maximum is not None and n > maximum:
        return True, f"word count {n} above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"word count {n} within [{lo}, {hi}]", 0.0


def score_unique_words(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output has a bounded number of distinct words.

    The vocabulary counterpart of ``score_word_count``: an answer
    that has to use at least five different terms, a summary that
    must not repeat the same word over and over, a reply that must
    stay lexically varied. Words are the whitespace-separated
    tokens of the stripped output, the same word count ``length``
    uses, and distinctness is by exact token, so ``"hello,"`` and
    ``"hello"`` are different words. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 5}`` only sets a floor and ``{"max": 20}`` only sets
    a ceiling. Partial credit mirrors ``count``: below the minimum
    the score is ``n / min`` (0 when the output has no words),
    above the maximum it falls linearly to 0 at twice the maximum,
    so an output just outside the range still earns most of its
    weight and one wildly outside earns nothing. A maximum of 0
    gives no partial credit above it: any word scores 0.0. With
    ``ignore_case``, words are case-folded before deduping, so
    ``"The"`` and ``"the"`` count as one word; the detail still
    names the count, not the folded words.
    """
    words = output.strip().split()
    if ignore_case:
        words = [word.casefold() for word in words]
    n = len(set(words))
    if minimum is not None and n < minimum:
        score = n / minimum if minimum else 0.0
        return (
            False,
            f"unique word count {n}, below minimum {minimum}",
            score,
        )
    if maximum is not None and n > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - n) / maximum)
        return (
            False,
            f"unique word count {n}, above maximum {maximum}",
            score,
        )
    return True, f"unique word count {n}", 1.0


def score_not_unique_words(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's distinct word count falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of ``score_unique_words``:
    where that scorer checks that the output has a bounded
    number of distinct words, this one checks that it does
    not — an answer that must stay either terse in vocabulary
    or richly varied rather than settle into a set band, a
    summary that must not use a middling number of different
    terms, a reply that must fall under or over a distinct-word
    range rather than inside it. Words are counted the same
    way ``unique_words`` counts them: the whitespace-separated
    tokens of the stripped output, distinctness by exact token,
    so ``"hello,"`` and ``"hello"`` are different words and
    repeats count once. At least one bound is required, and a
    missing bound is unbounded on that side, so ``{"min": 5}``
    passes only below five distinct words and ``{"max": 20}``
    passes only above twenty. A ``min`` of 0 always fails,
    because ``unique_words`` passes it for every output: no
    distinct word count can fall below zero. The score is
    all-or-nothing, complementing ``unique_words``: 1.0 when
    the count falls outside the band, 0.0 when it falls
    inside, where ``unique_words`` gives partial credit on the
    approach to the band. With ``ignore_case``, words are
    case-folded before deduping like ``unique_words``, so
    ``"The"`` and ``"the"`` count as one word; the detail
    still names the count, not the folded words. A
    non-integer or negative bound, ``min`` above ``max``,
    neither bound given, or a non-boolean ``ignore_case`` is
    a scorer error. The pass verdict negates ``unique_words``
    on the same bounds (and the same ``ignore_case``) — that
    consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_unique_words scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_unique_words scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    words = output.strip().split()
    if ignore_case:
        words = [word.casefold() for word in words]
    n = len(set(words))
    if minimum is not None and n < minimum:
        return (
            True,
            f"unique word count {n} below minimum {minimum}",
            1.0,
        )
    if maximum is not None and n > maximum:
        return (
            True,
            f"unique word count {n} above maximum {maximum}",
            1.0,
        )
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"unique word count {n} within [{lo}, {hi}]", 0.0


def _split_sentences(text: str) -> list:
    """Split stripped ``text`` into its sentences.

    Sentences are the non-empty segments split on runs of terminal
    punctuation (``.``, ``!``, ``?``), so an unterminated trailing
    sentence still counts — ``"Hello world"`` is one sentence,
    ``"Hello. World."`` is two — and repeated punctuation
    (``"Wait... Really?"``) is one terminator, not three. The split
    is deliberately naive: it knows nothing about abbreviations, so
    ``"Mr. Smith went home."`` counts as two sentences.
    """
    text = text.strip()
    if not text:
        return []
    return [segment for segment in re.split(r"[.!?]+", text) if segment.strip()]


def score_sentence_count(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the output has a bounded number of sentences.

    The sentence-count counterpart of ``score_word_count``: an
    answer that has to be at least two sentences, a summary that
    has to fit in one sentence, a reply that must not ramble on
    for a paragraph. Sentences are the non-empty segments of the
    stripped output split on runs of terminal punctuation
    (``.``, ``!``, ``?``), so an unterminated trailing sentence
    still counts — ``"Hello world"`` is one sentence, ``"Hello.
    World."`` is two — and repeated punctuation (``"Wait... Really?"``)
    is one terminator, not three. The split is deliberately naive:
    it knows nothing about abbreviations, so ``"Mr. Smith went
    home."`` counts as two sentences. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 2}`` only sets a floor and ``{"max": 1}`` only sets
    a ceiling. Partial credit mirrors ``count``: below the minimum
    the score is ``n / min`` (0 when the output has no sentences),
    above the maximum it falls linearly to 0 at twice the maximum,
    so an output just outside the range still earns most of its
    weight and one wildly outside earns nothing. A maximum of 0
    gives no partial credit above it: any sentence scores 0.0.
    Case is irrelevant to counting sentences, so there is no
    ``ignore_case`` option — the count is the same whatever the
    casing.
    """
    n = len(_split_sentences(output))
    if minimum is not None and n < minimum:
        score = n / minimum if minimum else 0.0
        return (
            False,
            f"sentence count {n}, below minimum {minimum}",
            score,
        )
    if maximum is not None and n > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - n) / maximum)
        return (
            False,
            f"sentence count {n}, above maximum {maximum}",
            score,
        )
    return True, f"sentence count {n}", 1.0


def score_not_sentence_count(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the output's sentence count falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of ``score_sentence_count``:
    where that scorer checks that the output has a bounded
    number of sentences, this one checks that it does not — an
    answer that must come in either a single sentence or a
    fuller explanation rather than a set sentence-count band, a
    summary that must not settle into a middling number of
    sentences, a reply that must fall under or over a sentence
    range rather than inside it. Sentences are counted the
    same way ``sentence_count`` counts them: the non-empty
    segments of the stripped output split on runs of terminal
    punctuation (``.``, ``!``, ``?``), so an unterminated
    trailing sentence still counts — ``"Hello world"`` is one
    sentence, ``"Hello. World."`` is two — and repeated
    punctuation (``"Wait... Really?"``) is one terminator, not
    three. The split is deliberately naive: it knows nothing
    about abbreviations, so ``"Mr. Smith went home."`` counts
    as two sentences. At least one bound is required, and a
    missing bound is unbounded on that side, so ``{"min": 2}``
    passes only below two sentences and ``{"max": 5}`` passes
    only above five. A ``min`` of 0 always fails, because
    ``sentence_count`` passes it for every output: no sentence
    count can fall below zero. The score is all-or-nothing,
    complementing ``sentence_count``: 1.0 when the count falls
    outside the band, 0.0 when it falls inside, where
    ``sentence_count`` gives partial credit on the approach to
    the band. Case is irrelevant to counting sentences, so
    there is no ``ignore_case`` option, like
    ``sentence_count``. A non-integer or negative bound,
    ``min`` above ``max``, or neither bound given is a scorer
    error. The pass verdict negates ``sentence_count`` on the
    same bounds — that consistency check is pinned in the
    tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_sentence_count scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_sentence_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    n = len(_split_sentences(output))
    if minimum is not None and n < minimum:
        return True, f"sentence count {n} below minimum {minimum}", 1.0
    if maximum is not None and n > maximum:
        return True, f"sentence count {n} above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"sentence count {n} within [{lo}, {hi}]", 0.0


def score_avg_sentence_length(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the output's average words per sentence falls in
    ``[min, max]``.

    The average-length counterpart of ``score_sentence_count``: an
    answer whose sentences have to stay short and punchy, a summary
    that must not ramble in long sentences, a reply that must read
    at a steady pace. Sentences are split exactly like
    ``sentence_count`` (see :func:`_split_sentences`), and words
    are the whitespace-separated tokens of each sentence, counted
    the same way ``word_count`` counts words — so a token glued to
    its neighbour by punctuation with no space between them still
    counts inside its own sentence (``"one...two"`` is two
    one-word sentences, not one word in two sentences). The split
    inherits ``sentence_count``'s naive abbreviation behaviour:
    ``"Mr. Smith went home."`` counts as two sentences. At least
    one bound is required, and a missing bound is unbounded on
    that side, so ``{"min": 8}`` only sets a floor and ``{"max":
    25}`` only sets a ceiling. Partial credit mirrors ``count``:
    below the minimum the score is ``avg / min``, above the
    maximum it falls linearly to 0 at twice the maximum, so an
    output just outside the range still earns most of its weight
    and one wildly outside earns nothing. A maximum of 0 gives no
    partial credit above it: any sentence scores 0.0. An output
    with no sentences has no average to measure: it scores 0.0
    unless the minimum is 0 (or there is no minimum), in which
    case an average of 0 is in range and it passes. Case is
    irrelevant to counting words and sentences, so there is no
    ``ignore_case`` option — the average is the same whatever the
    casing.
    """
    sentences = _split_sentences(output)
    total_words = sum(len(sentence.split()) for sentence in sentences)
    n = len(sentences)
    if n == 0:
        if minimum is not None and minimum > 0:
            return False, "no sentences in output", 0.0
        return True, "average sentence length 0.00 words (0 words in 0 sentences)", 1.0
    avg = total_words / n
    detail = (
        f"average sentence length {avg:.2f} words "
        f"({total_words} words in {n} sentence(s))"
    )
    if minimum is not None and avg < minimum:
        score = avg / minimum
        return (
            False,
            f"{detail}, below minimum {minimum}",
            score,
        )
    if maximum is not None and avg > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - avg) / maximum)
        return (
            False,
            f"{detail}, above maximum {maximum}",
            score,
        )
    return True, detail, 1.0


def score_not_avg_sentence_length(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the output's average words per sentence falls
    outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_avg_sentence_length``: where that scorer checks
    that the output's average words per sentence falls in a
    bounded range, this one checks that it does not — an
    answer that must read either in short punches or in long
    flowing sentences rather than settle into a middling
    pace, a summary that must fall under or over an
    average-length band rather than inside it. The average
    is measured the same way ``avg_sentence_length``
    measures it: sentences are split exactly like
    ``sentence_count`` (see :func:`_split_sentences`), and
    words are the whitespace-separated tokens of each
    sentence, counted the same way ``word_count`` counts
    words — so a token glued to its neighbour by punctuation
    with no space between them still counts inside its own
    sentence (``"one...two"`` is two one-word sentences, not
    one word in two sentences). The split inherits
    ``sentence_count``'s naive abbreviation behaviour:
    ``"Mr. Smith went home."`` counts as two sentences. At
    least one bound is required, and a missing bound is
    unbounded on that side, so ``{"min": 8}`` passes only
    below that average and ``{"max": 25}`` passes only
    above it. A ``min`` of 0 with no ``max`` always fails,
    because ``avg_sentence_length`` passes it for every
    output: no average can fall below zero. An output with
    no sentences has an average of 0 for this check, so it
    passes only when that falls below a positive ``min``,
    negating ``avg_sentence_length`` there too. The score
    is all-or-nothing, complementing
    ``avg_sentence_length``: 1.0 when the average falls
    outside the band, 0.0 when it falls inside, where
    ``avg_sentence_length`` gives partial credit on the
    approach to the band. Case is irrelevant to counting
    words and sentences, so there is no ``ignore_case``
    option, like ``avg_sentence_length``. A non-integer or
    negative bound, ``min`` above ``max``, or neither bound
    given is a scorer error. The pass verdict negates
    ``avg_sentence_length`` on the same bounds — that
    consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_avg_sentence_length scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_avg_sentence_length scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    sentences = _split_sentences(output)
    total_words = sum(len(sentence.split()) for sentence in sentences)
    n = len(sentences)
    avg = total_words / n if n else 0.0
    detail = (
        f"average sentence length {avg:.2f} words "
        f"({total_words} words in {n} sentence(s))"
    )
    if minimum is not None and avg < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and avg > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


def score_sentence_length_variance(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the output's sentence-length variance falls in
    ``[min, max]``.

    The variance counterpart of ``score_avg_sentence_length``:
    where the average says how long sentences are, the variance
    says how much their lengths vary — an answer whose sentences
    have to stay a steady length, a summary that must mix short
    punches with longer ones, a reply that must not drone on at
    one fixed length. The variance is the population variance of
    the per-sentence word counts (the mean of the squared
    deviations from the mean length), so a single sentence always
    has a variance of 0 and two sentences of 2 and 4 words have a
    variance of 1.0. Sentences are split exactly like
    ``sentence_count`` (see :func:`_split_sentences`), and words
    are the whitespace-separated tokens of each sentence, counted
    the same way ``word_count`` counts words. The split inherits
    ``sentence_count``'s naive abbreviation behaviour: ``"Mr.
    Smith went home."`` counts as two sentences. At least one
    bound is required, and a missing bound is unbounded on that
    side, so ``{"min": 1}`` only sets a floor and ``{"max": 4}``
    only sets a ceiling. Bounds are non-negative numbers — a
    variance is a squared word count, so it can be fractional and
    is never negative. Partial credit mirrors ``count``: below
    the minimum the score is ``variance / min``, above the
    maximum it falls linearly to 0 at twice the maximum, so an
    output just outside the range still earns most of its weight
    and one wildly outside earns nothing. A maximum of 0 gives no
    partial credit above it: any variation in sentence length
    scores 0.0. An output with no sentences has no variance to
    measure: it scores 0.0 unless the minimum is 0 (or there is
    no minimum), in which case a variance of 0 is in range and it
    passes. Case is irrelevant to counting words and sentences,
    so there is no ``ignore_case`` option — the variance is the
    same whatever the casing.
    """
    sentences = _split_sentences(output)
    lengths = [len(sentence.split()) for sentence in sentences]
    n = len(lengths)
    if n == 0:
        if minimum is not None and minimum > 0:
            return False, "no sentences in output", 0.0
        return True, "sentence length variance 0.00 (0 sentences)", 1.0
    mean = sum(lengths) / n
    variance = sum((length - mean) ** 2 for length in lengths) / n
    detail = (
        f"sentence length variance {variance:.2f} "
        f"(sentence lengths {', '.join(str(length) for length in lengths)})"
    )
    if minimum is not None and variance < minimum:
        score = variance / minimum
        return (
            False,
            f"{detail}, below minimum {minimum}",
            score,
        )
    if maximum is not None and variance > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - variance) / maximum)
        return (
            False,
            f"{detail}, above maximum {maximum}",
            score,
        )
    return True, detail, 1.0


def score_not_sentence_length_variance(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the output's sentence-length variance falls
    outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_sentence_length_variance``: where that scorer
    checks that the output's sentence-length variance falls
    in a bounded range, this one checks that it does not —
    an answer whose sentences must read either at a steady
    length or with wide swings rather than settle into a
    middling spread, a summary that must fall under or over
    a variance band rather than inside it. The variance is
    measured the same way ``sentence_length_variance``
    measures it: the population variance of the per-sentence
    word counts (the mean of the squared deviations from
    the mean length), so a single sentence always has a
    variance of 0 and two sentences of 2 and 4 words have a
    variance of 1.0. Sentences are split exactly like
    ``sentence_count`` (see :func:`_split_sentences`), and
    words are the whitespace-separated tokens of each
    sentence, counted the same way ``word_count`` counts
    words. The split inherits ``sentence_count``'s naive
    abbreviation behaviour: ``"Mr. Smith went home."``
    counts as two sentences. At least one bound is
    required, and a missing bound is unbounded on that
    side, so ``{"min": 1}`` passes only below that variance
    and ``{"max": 4}`` passes only above it. Bounds are
    non-negative numbers — a variance is a squared word
    count, so it can be fractional and is never negative.
    A ``min`` of 0 with no ``max`` always fails, because
    ``sentence_length_variance`` passes it for every
    output: no variance can fall below zero. An output with
    no sentences has a variance of 0 for this check, so it
    passes only when that falls below a positive ``min``,
    negating ``sentence_length_variance`` there too. The
    score is all-or-nothing, complementing
    ``sentence_length_variance``: 1.0 when the variance
    falls outside the band, 0.0 when it falls inside,
    where ``sentence_length_variance`` gives partial credit
    on the approach to the band. Case is irrelevant to
    counting words and sentences, so there is no
    ``ignore_case`` option, like
    ``sentence_length_variance``. A non-numeric,
    non-finite, boolean, or negative bound, ``min`` above
    ``max``, or neither bound given is a scorer error. The
    pass verdict negates ``sentence_length_variance`` on
    the same bounds — that consistency check is pinned in
    the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_sentence_length_variance scorer requires at least "
            "one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_sentence_length_variance scorer requires 'min' <= "
            f"'max', got {minimum} > {maximum}"
        )
    sentences = _split_sentences(output)
    lengths = [len(sentence.split()) for sentence in sentences]
    n = len(lengths)
    if n == 0:
        variance = 0.0
        detail = "sentence length variance 0.00 (0 sentences)"
    else:
        mean = sum(lengths) / n
        variance = sum((length - mean) ** 2 for length in lengths) / n
        detail = (
            f"sentence length variance {variance:.2f} "
            f"(sentence lengths {', '.join(str(length) for length in lengths)})"
        )
    if minimum is not None and variance < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and variance > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


def score_avg_word_length(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the output's average word length falls in ``[min, max]``.

    The average-length counterpart of ``score_avg_sentence_length``,
    measured in characters per word instead of words per sentence:
    an answer whose words have to stay short and plain, a summary
    that must not lean on long jargon, a reply that must not read
    like a thesaurus. Words are the whitespace-separated tokens of
    the stripped output, counted the same way ``word_count`` counts
    words, and a word's length is its character count with
    punctuation attached, so ``"hello,"`` is 6 characters, not 5 —
    the tokenization is deliberately naive, it knows nothing about
    punctuation, the same limit ``unique_words`` has. The average
    is the total character count divided by the word count, so
    ``"hello world"`` averages 5.0. At least one bound is required,
    and a missing bound is unbounded on that side, so ``{"min": 4}``
    only sets a floor and ``{"max": 8}`` only sets a ceiling.
    Bounds are non-negative numbers — an average word length is a
    mean of character counts, so it can be fractional and is never
    negative. Partial credit mirrors ``count``: below the minimum
    the score is ``avg / min``, above the maximum it falls
    linearly to 0 at twice the maximum, so an output just outside
    the range still earns most of its weight and one wildly outside
    earns nothing. A maximum of 0 gives no partial credit above
    it: any word scores 0.0. An output with no words has no average
    to measure: it scores 0.0 unless the minimum is 0 (or there is
    no minimum), in which case an average of 0 is in range and it
    passes. Case is irrelevant to counting word lengths, so there
    is no ``ignore_case`` option — the average is the same whatever
    the casing.
    """
    words = output.strip().split()
    n = len(words)
    if n == 0:
        if minimum is not None and minimum > 0:
            return False, "no words in output", 0.0
        return True, "average word length 0.00 characters (0 words)", 1.0
    total_chars = sum(len(word) for word in words)
    avg = total_chars / n
    detail = (
        f"average word length {avg:.2f} characters "
        f"({total_chars} characters in {n} word(s))"
    )
    if minimum is not None and avg < minimum:
        score = avg / minimum
        return (
            False,
            f"{detail}, below minimum {minimum}",
            score,
        )
    if maximum is not None and avg > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - avg) / maximum)
        return (
            False,
            f"{detail}, above maximum {maximum}",
            score,
        )
    return True, detail, 1.0


def score_not_avg_word_length(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the output's average word length falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_avg_word_length``: where that scorer checks that
    the output's average word length falls in a bounded
    range, this one checks that it does not — an answer
    whose words must read either short and plain or long
    and technical rather than settle into a middling
    length, a summary that must fall under or over an
    average-length band rather than inside it. The average
    is measured the same way ``avg_word_length`` measures
    it: words are the whitespace-separated tokens of the
    stripped output, counted the same way ``word_count``
    counts words, and a word's length is its character
    count with punctuation attached, so ``"hello,"`` is 6
    characters, not 5 — the tokenization is deliberately
    naive, it knows nothing about punctuation, the same
    limit ``unique_words`` has. The average is the total
    character count divided by the word count, so
    ``"hello world"`` averages 5.0. At least one bound is
    required, and a missing bound is unbounded on that
    side, so ``{"min": 4}`` passes only below that average
    and ``{"max": 8}`` passes only above it. Bounds are
    non-negative numbers — an average word length is a
    mean of character counts, so it can be fractional and
    is never negative. A ``min`` of 0 with no ``max``
    always fails, because ``avg_word_length`` passes it
    for every output: no average can fall below zero. An
    output with no words has an average of 0 for this
    check, so it passes only when that falls below a
    positive ``min``, negating ``avg_word_length`` there
    too. The score is all-or-nothing, complementing
    ``avg_word_length``: 1.0 when the average falls
    outside the band, 0.0 when it falls inside, where
    ``avg_word_length`` gives partial credit on the
    approach to the band. Case is irrelevant to counting
    word lengths, so there is no ``ignore_case`` option,
    like ``avg_word_length``. A non-numeric, non-finite,
    boolean, or negative bound, ``min`` above ``max``, or
    neither bound given is a scorer error. The pass
    verdict negates ``avg_word_length`` on the same
    bounds — that consistency check is pinned in the
    tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_avg_word_length scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_avg_word_length scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    words = output.strip().split()
    n = len(words)
    if n == 0:
        avg = 0.0
        detail = "average word length 0.00 characters (0 words)"
    else:
        total_chars = sum(len(word) for word in words)
        avg = total_chars / n
        detail = (
            f"average word length {avg:.2f} characters "
            f"({total_chars} characters in {n} word(s))"
        )
    if minimum is not None and avg < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and avg > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


def score_word_length_variance(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the output's word-length variance falls in ``[min, max]``.

    The variance counterpart of ``score_avg_word_length``: where the
    average says how long the output's words are, the variance says
    how much their lengths vary — an answer whose words have to stay
    a steady length, a summary that must mix short words with longer
    ones, a reply that must not drone on in words of one fixed
    length. The variance is the population variance of the per-word
    character counts (the mean of the squared deviations from the
    mean length), so a single word always has a variance of 0 and
    words of 1 and 3 characters have a variance of 1.0. Words are
    the whitespace-separated tokens of the stripped output, counted
    the same way ``word_count`` counts words, and a word's length
    is its character count with punctuation attached, so
    ``"hello,"`` is 6 characters, not 5 — the tokenization is
    deliberately naive, it knows nothing about punctuation, the
    same limit ``unique_words`` has. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 1}`` only sets a floor and ``{"max": 9}`` only sets a
    ceiling. Bounds are non-negative numbers — a variance is a
    squared character count, so it can be fractional and is never
    negative. Partial credit mirrors ``count``: below the minimum
    the score is ``variance / min``, above the maximum it falls
    linearly to 0 at twice the maximum, so an output just outside
    the range still earns most of its weight and one wildly outside
    earns nothing. A maximum of 0 gives no partial credit above
    it: any variation in word length scores 0.0. An output with no
    words has no variance to measure: it scores 0.0 unless the
    minimum is 0 (or there is no minimum), in which case a variance
    of 0 is in range and it passes. Case is irrelevant to counting
    word lengths, so there is no ``ignore_case`` option — the
    variance is the same whatever the casing.
    """
    words = output.strip().split()
    lengths = [len(word) for word in words]
    n = len(lengths)
    if n == 0:
        if minimum is not None and minimum > 0:
            return False, "no words in output", 0.0
        return True, "word length variance 0.00 (0 words)", 1.0
    mean = sum(lengths) / n
    variance = sum((length - mean) ** 2 for length in lengths) / n
    detail = (
        f"word length variance {variance:.2f} "
        f"(word lengths {', '.join(str(length) for length in lengths)})"
    )
    if minimum is not None and variance < minimum:
        score = variance / minimum
        return (
            False,
            f"{detail}, below minimum {minimum}",
            score,
        )
    if maximum is not None and variance > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - variance) / maximum)
        return (
            False,
            f"{detail}, above maximum {maximum}",
            score,
        )
    return True, detail, 1.0


def score_not_word_length_variance(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the output's word-length variance falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_word_length_variance``: where that scorer checks
    that the output's word-length variance falls in a bounded
    range, this one checks that it does not — an answer
    whose words must read either at a steady length or with
    wide swings rather than settle into a middling spread,
    a summary that must fall under or over a variance band
    rather than inside it. The variance is measured the
    same way ``word_length_variance`` measures it: the
    population variance of the per-word character counts
    (the mean of the squared deviations from the mean
    length), so a single word always has a variance of 0
    and words of 1 and 3 characters have a variance of 1.0.
    Words are the whitespace-separated tokens of the
    stripped output, counted the same way ``word_count``
    counts words, and a word's length is its character
    count with punctuation attached, so ``"hello,"`` is 6
    characters, not 5 — the tokenization is deliberately
    naive, it knows nothing about punctuation, the same
    limit ``unique_words`` has. At least one bound is
    required, and a missing bound is unbounded on that
    side, so ``{"min": 1}`` passes only below that variance
    and ``{"max": 9}`` passes only above it. Bounds are
    non-negative numbers — a variance is a squared
    character count, so it can be fractional and is never
    negative. A ``min`` of 0 with no ``max`` always fails,
    because ``word_length_variance`` passes it for every
    output: no variance can fall below zero. An output with
    no words has a variance of 0 for this check, so it
    passes only when that falls below a positive ``min``,
    negating ``word_length_variance`` there too. The score
    is all-or-nothing, complementing
    ``word_length_variance``: 1.0 when the variance falls
    outside the band, 0.0 when it falls inside, where
    ``word_length_variance`` gives partial credit on the
    approach to the band. Case is irrelevant to counting
    word lengths, so there is no ``ignore_case`` option,
    like ``word_length_variance``. A non-numeric,
    non-finite, boolean, or negative bound, ``min`` above
    ``max``, or neither bound given is a scorer error. The
    pass verdict negates ``word_length_variance`` on the
    same bounds — that consistency check is pinned in the
    tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_word_length_variance scorer requires at least "
            "one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_word_length_variance scorer requires 'min' <= "
            f"'max', got {minimum} > {maximum}"
        )
    words = output.strip().split()
    lengths = [len(word) for word in words]
    n = len(lengths)
    if n == 0:
        variance = 0.0
        detail = "word length variance 0.00 (0 words)"
    else:
        mean = sum(lengths) / n
        variance = sum((length - mean) ** 2 for length in lengths) / n
        detail = (
            f"word length variance {variance:.2f} "
            f"(word lengths {', '.join(str(length) for length in lengths)})"
        )
    if minimum is not None and variance < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and variance > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


def _count_syllables(word: str) -> int:
    """Count the syllables in one word, heuristically.

    A syllable is a run of vowel letters (``a``, ``e``, ``i``, ``o``,
    ``u``, ``y``) in the word's letters — non-letters are stripped,
    so ``"don't"`` counts as ``"dont"`` and ``"42"`` has no letters
    and no syllables. A silent trailing ``e`` does not count
    (``"cake"`` is one syllable), unless it is the word's only vowel
    (``"the"`` is still one), and a trailing ``le`` after a
    consonant is its own syllable (``"table"`` is two). The count
    is deliberately naive: it knows nothing about diphthongs beyond
    the vowel-run rule, so ``"beautiful"`` counts as three
    (``eau``-``i``-``u``) and ``"poetry"`` as two, and a word with
    no vowel letters at all still counts as one syllable — every
    word is at least one syllable, so the syllable count is never
    below the word count for ordinary text.
    """
    letters = "".join(ch for ch in word.lower() if ch.isalpha())
    if not letters:
        return 0
    vowels = "aeiouy"
    count = 0
    prev_vowel = False
    for ch in letters:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if letters.endswith("e") and count > 1:
        count -= 1
    if (
        letters.endswith("le")
        and len(letters) > 2
        and letters[-3] not in vowels
    ):
        count += 1
    return max(1, count)


def score_readability(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the output's Flesch reading ease falls in
    ``[min, max]``.

    The readability counterpart of ``score_avg_sentence_length``:
    an answer that has to read at a school level, a summary that
    must stay plain and readable, a reply that must not read like
    a legal contract. Reading ease is the Flesch formula
    ``206.835 - 1.015 * (words / sentences) - 84.6 * (syllables /
    words)`` — higher is easier to read (90-100 is very easy,
    60-70 is plain English, 0-30 is very difficult), and it can
    fall below 0 for dense text or above 100 for very simple text,
    so the bounds are plain numbers, not confined to [0, 100].
    Sentences are split exactly like ``sentence_count`` (see
    :func:`_split_sentences`), words are the whitespace-separated
    tokens of each sentence, counted the same way ``word_count``
    counts words, and syllables are counted by the naive heuristic
    in :func:`_count_syllables` — the same naive abbreviation
    behaviour is inherited, so ``"Mr. Smith went home."`` counts
    as two sentences. At least one bound is required, and a
    missing bound is unbounded on that side, so ``{"min": 60}``
    only sets a floor and ``{"max": 90}`` only sets a ceiling.
    Partial credit mirrors ``count``: below the minimum the score
    is ``value / min`` (clamped at 0, since a reading ease can be
    negative), above the maximum it falls linearly to 0 at twice
    the maximum, so an output just outside the range still earns
    most of its weight and one wildly outside earns nothing. A
    maximum of 0 gives no partial credit above it, so any readable
    text scores 0.0, and a minimum at or below 0 gives no partial
    credit below it either — there is no linear scale from 0 down
    to a non-positive floor. An output with no words has no
    readability to measure: it scores as 0.0, so it passes exactly
    when 0 is in range (the minimum is 0 or absent) and fails
    with 0.0 otherwise. Case is irrelevant to counting words,
    sentences, and syllables, so there is no ``ignore_case``
    option — the score is the same whatever the casing.
    """
    sentences = _split_sentences(output)
    words = [word for sentence in sentences for word in sentence.split()]
    n_words = len(words)
    n_sentences = len(sentences)
    if n_words == 0:
        syllables = 0
        value = 0.0
    else:
        syllables = sum(_count_syllables(word) for word in words)
        value = (
            206.835
            - 1.015 * (n_words / n_sentences)
            - 84.6 * (syllables / n_words)
        )
    detail = (
        f"readability {value:.2f} (Flesch reading ease; {n_words} word(s), "
        f"{n_sentences} sentence(s), {syllables} syllable(s))"
    )
    if minimum is not None and value < minimum:
        if minimum > 0:
            score = max(0.0, value / minimum)
        else:
            score = 0.0
        return (
            False,
            f"{detail}, below minimum {minimum}",
            score,
        )
    if maximum is not None and value > maximum:
        if maximum > 0:
            score = max(0.0, (2 * maximum - value) / maximum)
        else:
            score = 0.0
        return (
            False,
            f"{detail}, above maximum {maximum}",
            score,
        )
    return True, detail, 1.0


def score_not_readability(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the output's Flesch reading ease falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of ``score_readability``:
    where that scorer checks that the output's Flesch reading
    ease falls in a bounded range, this one checks that it
    does not — an answer that must read either very plainly
    or very densely rather than settle into a middling
    register, a summary that must fall under or over a
    reading-ease band rather than inside it. Reading ease is
    measured the same way ``readability`` measures it: the
    Flesch formula ``206.835 - 1.015 * (words / sentences) -
    84.6 * (syllables / words)``, higher is easier, and it can
    fall below 0 for dense text or above 100 for very simple
    text, so the bounds are plain numbers, not confined to
    [0, 100], and may be negative. Sentences are split
    exactly like ``sentence_count``, words are the
    whitespace-separated tokens of each sentence, and
    syllables are counted by the naive heuristic in
    :func:`_count_syllables` — the same naive abbreviation
    behaviour is inherited, so ``"Mr. Smith went home."``
    counts as two sentences. At least one bound is required,
    and a missing bound is unbounded on that side, so
    ``{"min": 60}`` passes only below that reading ease and
    ``{"max": 90}`` passes only above it. An output with no
    words has a reading ease of 0 for this check, so it
    passes exactly when 0 falls outside the band, negating
    ``readability`` there too. The score is all-or-nothing,
    complementing ``readability``: 1.0 when the reading ease
    falls outside the band, 0.0 when it falls inside, where
    ``readability`` gives partial credit on the approach to
    the band. Case is irrelevant to counting words,
    sentences, and syllables, so there is no ``ignore_case``
    option, like ``readability``. A non-numeric, non-finite,
    or boolean bound, ``min`` above ``max``, or neither
    bound given is a scorer error. The pass verdict negates
    ``readability`` on the same bounds — that consistency
    check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_readability scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_readability scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    sentences = _split_sentences(output)
    words = [word for sentence in sentences for word in sentence.split()]
    n_words = len(words)
    n_sentences = len(sentences)
    if n_words == 0:
        syllables = 0
        value = 0.0
    else:
        syllables = sum(_count_syllables(word) for word in words)
        value = (
            206.835
            - 1.015 * (n_words / n_sentences)
            - 84.6 * (syllables / n_words)
        )
    detail = (
        f"readability {value:.2f} (Flesch reading ease; {n_words} word(s), "
        f"{n_sentences} sentence(s), {syllables} syllable(s))"
    )
    if minimum is not None and value < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and value > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


def score_syllable_count(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the output has a bounded number of syllables.

    The syllable-count counterpart of ``score_word_count``: an
    answer that has to be at least a paragraph of spoken length, a
    summary that has to fit in a breath, a reply that must not
    drone on in long words. Syllables are counted with the same
    naive heuristic ``readability`` uses (:func:`_count_syllables`):
    a syllable is a run of vowel letters, a silent trailing ``e``
    does not count unless it is the word's only vowel, and a
    trailing ``le`` after a consonant is its own syllable — so
    ``"cake"`` is one syllable, ``"table"`` is two, and
    ``"beautiful"`` is three. Words are the whitespace-separated
    tokens of the stripped output, counted the same way
    ``word_count`` counts words, and a token with no letters at
    all (``"42"``) has no syllables, so a number-heavy output can
    have fewer syllables than words. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 5}`` only sets a floor and ``{"max": 20}`` only sets
    a ceiling. Partial credit mirrors ``count``: below the minimum
    the score is ``n / min`` (0 when the output has no syllables),
    above the maximum it falls linearly to 0 at twice the maximum,
    so an output just outside the range still earns most of its
    weight and one wildly outside earns nothing. A maximum of 0
    gives no partial credit above it: any syllable scores 0.0.
    Case is irrelevant to counting syllables, so there is no
    ``ignore_case`` option — the count is the same whatever the
    casing.
    """
    n = sum(_count_syllables(word) for word in output.strip().split())
    if minimum is not None and n < minimum:
        score = n / minimum if minimum else 0.0
        return (
            False,
            f"syllable count {n}, below minimum {minimum}",
            score,
        )
    if maximum is not None and n > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - n) / maximum)
        return (
            False,
            f"syllable count {n}, above maximum {maximum}",
            score,
        )
    return True, f"syllable count {n}", 1.0


def score_not_syllable_count(
    output: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the output's syllable count falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_syllable_count``: where that scorer checks that
    the output has a bounded number of syllables, this one
    checks that it does not — an answer that must come in
    either terse or thorough in spoken length rather than
    mid-length, a summary that must not settle into a set
    syllable-count band, a reply that must fall under or
    over a syllable range rather than inside it. Syllables
    are counted the same way ``syllable_count`` counts them,
    with the same naive heuristic ``readability`` uses
    (:func:`_count_syllables`): a syllable is a run of vowel
    letters, a silent trailing ``e`` does not count unless
    it is the word's only vowel, and a trailing ``le`` after
    a consonant is its own syllable — so ``"cake"`` is one
    syllable, ``"table"`` is two, and ``"beautiful"`` is
    three. Words are the whitespace-separated tokens of the
    stripped output, counted the same way ``word_count``
    counts words, and a token with no letters at all
    (``"42"``) has no syllables, so a number-heavy output
    can have fewer syllables than words. At least one bound
    is required, and a missing bound is unbounded on that
    side, so ``{"min": 5}`` passes only below five syllables
    and ``{"max": 20}`` passes only above twenty. A ``min``
    of 0 always fails, because ``syllable_count`` passes it
    for every output: no syllable count can fall below
    zero. An output with no words has no syllables, so it
    passes exactly when 0 falls outside the band, negating
    ``syllable_count`` there too. The score is
    all-or-nothing, complementing ``syllable_count``: 1.0
    when the count falls outside the band, 0.0 when it
    falls inside, where ``syllable_count`` gives partial
    credit on the approach to the band. Case is irrelevant
    to counting syllables, so there is no ``ignore_case``
    option, like ``syllable_count``. A non-integer,
    negative, or boolean bound, ``min`` above ``max``, or
    neither bound given is a scorer error. The pass verdict
    negates ``syllable_count`` on the same bounds — that
    consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_syllable_count scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_syllable_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    n = sum(_count_syllables(word) for word in output.strip().split())
    if minimum is not None and n < minimum:
        return True, f"syllable count {n} below minimum {minimum}", 1.0
    if maximum is not None and n > maximum:
        return True, f"syllable count {n} above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"syllable count {n} within [{lo}, {hi}]", 0.0


def score_type_token_ratio(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's type-token ratio falls in ``[min, max]``.

    The lexical-diversity counterpart of ``score_unique_words``: an
    answer that has to stay varied instead of repeating the same few
    words, a summary that must not loop on one phrase, a reply that
    must keep its vocabulary fresh. The ratio is the distinct-word
    count divided by the total word count, so 1.0 means every word is
    different and a low ratio means the output repeats itself — a
    ratio of 0.5 on ten words is five distinct words used twice each.
    Words are the whitespace-separated tokens of the stripped output,
    counted the same way ``word_count`` counts words, and distinctness
    is by exact token like ``unique_words``, so ``"hello,"`` and
    ``"hello"`` are different words — the tokenization is deliberately
    naive, it knows nothing about punctuation. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 0.5}`` only sets a floor and ``{"max": 0.9}`` only sets a
    ceiling, and bounds must lie in [0, 1] because a ratio is a
    fraction of the output's words. Partial credit mirrors ``count``:
    below the minimum the score is ``ratio / min``, above the maximum
    it falls linearly to 0 at twice the maximum, so an output just
    outside the range still earns most of its weight and one wildly
    outside earns nothing. A maximum of 0 gives no partial credit
    above it: any word scores 0.0. An output with no words has no
    ratio to measure: it scores 0.0 unless the minimum is 0 (or there
    is no minimum), in which case a ratio of 0 is in range and it
    passes. With ``ignore_case``, words are case-folded before
    deduping, so ``"The"`` and ``"the"`` count as one word; the detail
    still names the ratio, not the folded words.
    """
    words = output.strip().split()
    total = len(words)
    if total == 0:
        if minimum is not None and minimum > 0:
            return False, "no words in output", 0.0
        return True, "type-token ratio 0.000 (0 of 0 words)", 1.0
    folded = [_fold(word, ignore_case) for word in words]
    unique = len(set(folded))
    ratio = unique / total
    if minimum is not None and ratio < minimum:
        score = ratio / minimum
        return (
            False,
            f"type-token ratio {ratio:.3f} ({unique} of {total} words), "
            f"below minimum {minimum}",
            score,
        )
    if maximum is not None and ratio > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - ratio) / maximum)
        return (
            False,
            f"type-token ratio {ratio:.3f} ({unique} of {total} words), "
            f"above maximum {maximum}",
            score,
        )
    return (
        True,
        f"type-token ratio {ratio:.3f} ({unique} of {total} words)",
        1.0,
    )



def score_not_type_token_ratio(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's type-token ratio falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_type_token_ratio``: where that scorer checks that
    the output's lexical diversity falls in a bounded range,
    this one checks that it does not — an answer that must
    either repeat a tight vocabulary or range widely rather
    than settle into a middling diversity, a summary that
    must fall under or over a type-token-ratio band rather
    than inside it. The ratio is measured the same way
    ``type_token_ratio`` measures it: the distinct-word count
    divided by the total word count, where words are the
    whitespace-separated tokens of the stripped output and
    distinctness is by exact token like ``unique_words``, so
    ``"hello,"`` and ``"hello"`` are different words — the
    tokenization is deliberately naive, it knows nothing
    about punctuation. At least one bound is required, and a
    missing bound is unbounded on that side, so
    ``{"min": 0.5}`` passes only below that ratio and
    ``{"max": 0.9}`` passes only above it; bounds must lie
    in [0, 1] because a ratio is a fraction of the output's
    words. A ``min`` of 0 with no ``max``, or a ``max`` of
    1 with no ``min``, always fails, because
    ``type_token_ratio`` passes it for every output: no
    ratio can fall below zero or above one. An output with
    no words has a ratio of 0 for this check, so it passes
    only when that falls below a positive ``min``, negating
    ``type_token_ratio`` there too. The score is
    all-or-nothing, complementing ``type_token_ratio``: 1.0
    when the ratio falls outside the band, 0.0 when it
    falls inside, where ``type_token_ratio`` gives partial
    credit on the approach to the band. With
    ``ignore_case``, words are case-folded before deduping,
    so ``"The"`` and ``"the"`` count as one word, like
    ``type_token_ratio``. A non-numeric, non-finite, or
    boolean bound, a bound outside [0, 1], ``min`` above
    ``max``, neither bound given, or a non-boolean
    ``ignore_case`` is a scorer error. The pass verdict
    negates ``type_token_ratio`` on the same bounds — that
    consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_type_token_ratio scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_type_token_ratio scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    words = output.strip().split()
    total = len(words)
    unique = len({_fold(word, ignore_case) for word in words})
    ratio = unique / total if total else 0.0
    detail = f"type-token ratio {ratio:.3f} ({unique} of {total} words)"
    if minimum is not None and ratio < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and ratio > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0

def score_hapax_ratio(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's hapax ratio falls in ``[min, max]``.

    The hapax counterpart of ``score_type_token_ratio``: where the
    type-token ratio counts distinct words, the hapax ratio counts
    words used exactly once — the hapax legomena — divided by the
    total word count, so 1.0 means no word is repeated and a low
    ratio means the output leans on a few words over and over. The
    two measures differ whenever a word repeats: "one two one" has
    a type-token ratio of 2/3 (two distinct words) but a hapax
    ratio of 1/3 (only "two" is used once). Words are the
    whitespace-separated tokens of the stripped output, counted the
    same way ``word_count`` counts words, and distinctness is by
    exact token like ``unique_words``, so ``"hello,"`` and
    ``"hello"`` are different words — the tokenization is
    deliberately naive, it knows nothing about punctuation. At
    least one bound is required, and a missing bound is unbounded
    on that side, so ``{"min": 0.5}`` only sets a floor and
    ``{"max": 0.9}`` only sets a ceiling, and bounds must lie in
    [0, 1] because a ratio is a fraction of the output's words.
    Partial credit mirrors ``count``: below the minimum the score
    is ``ratio / min``, above the maximum it falls linearly to 0
    at twice the maximum, so an output just outside the range
    still earns most of its weight and one wildly outside earns
    nothing. A maximum of 0 gives no partial credit above it: any
    word scores 0.0. An output with no words has no ratio to
    measure: it scores 0.0 unless the minimum is 0 (or there is no
    minimum), in which case a ratio of 0 is in range and it
    passes. With ``ignore_case``, words are case-folded before
    counting, so ``"The"`` and ``"the"`` count as one word used
    twice, not two words used once; the detail still names the
    ratio, not the folded words.
    """
    words = output.strip().split()
    total = len(words)
    if total == 0:
        if minimum is not None and minimum > 0:
            return False, "no words in output", 0.0
        return True, "hapax ratio 0.000 (0 of 0 words used once)", 1.0
    folded = [_fold(word, ignore_case) for word in words]
    counts = Counter(folded)
    hapax = sum(1 for count in counts.values() if count == 1)
    ratio = hapax / total
    if minimum is not None and ratio < minimum:
        score = ratio / minimum
        return (
            False,
            f"hapax ratio {ratio:.3f} ({hapax} of {total} words used "
            f"once), below minimum {minimum}",
            score,
        )
    if maximum is not None and ratio > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - ratio) / maximum)
        return (
            False,
            f"hapax ratio {ratio:.3f} ({hapax} of {total} words used "
            f"once), above maximum {maximum}",
            score,
        )
    return (
        True,
        f"hapax ratio {ratio:.3f} ({hapax} of {total} words used once)",
        1.0,
    )


def score_not_hapax_ratio(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's hapax ratio falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_hapax_ratio``: where that scorer checks that
    the share of words used exactly once falls in a
    bounded range, this one checks that it does not — an
    answer that must either lean on a tight repeated
    vocabulary or use almost every word once rather than
    settle into a middling hapax share, a summary that
    must fall under or over a hapax-ratio band rather
    than inside it. The ratio is measured the same way
    ``hapax_ratio`` measures it: the count of words used
    exactly once — the hapax legomena — divided by the
    total word count, where words are the
    whitespace-separated tokens of the stripped output
    and distinctness is by exact token like
    ``unique_words``, so ``"hello,"`` and ``"hello"`` are
    different words — the tokenization is deliberately
    naive, it knows nothing about punctuation. At least
    one bound is required, and a missing bound is
    unbounded on that side, so ``{"min": 0.5}`` passes
    only below that ratio and ``{"max": 0.9}`` passes
    only above it; bounds must lie in [0, 1] because a
    ratio is a fraction of the output's words. A ``min``
    of 0 with no ``max``, or a ``max`` of 1 with no
    ``min``, always fails, because ``hapax_ratio``
    passes it for every output: no ratio can fall below
    zero or above one. An output with no words has a
    ratio of 0 for this check, so it passes only when
    that falls below a positive ``min``, negating
    ``hapax_ratio`` there too. The score is
    all-or-nothing, complementing ``hapax_ratio``: 1.0
    when the ratio falls outside the band, 0.0 when it
    falls inside, where ``hapax_ratio`` gives partial
    credit on the approach to the band. With
    ``ignore_case``, words are case-folded before
    counting, so ``"The"`` and ``"the"`` count as one
    word used twice, not two words used once, like
    ``hapax_ratio``. A non-numeric, non-finite, or
    boolean bound, a bound outside [0, 1], ``min`` above
    ``max``, neither bound given, or a non-boolean
    ``ignore_case`` is a scorer error. The pass verdict
    negates ``hapax_ratio`` on the same bounds — that
    consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_hapax_ratio scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_hapax_ratio scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    words = output.strip().split()
    total = len(words)
    counts = Counter(_fold(word, ignore_case) for word in words)
    hapax = sum(1 for count in counts.values() if count == 1)
    ratio = hapax / total if total else 0.0
    detail = f"hapax ratio {ratio:.3f} ({hapax} of {total} words used once)"
    if minimum is not None and ratio < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and ratio > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


#: The built-in English stopword list for ``score_stopword_ratio``.
#: A small, fixed list of function words — articles, pronouns,
#: prepositions, conjunctions, and auxiliary verbs — all lowercase,
#: so matching is by exact token unless ``ignore_case`` folds the
#: output first. It is deliberately short and generic, not a
#: domain vocabulary: it knows nothing about the output's subject,
#: and adding domain words to it is a suite author's job, not this
#: scorer's.
STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "same",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def score_stopword_ratio(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's stopword ratio falls in ``[min, max]``.

    The stopword counterpart of ``score_hapax_ratio``: where the
    hapax ratio counts words used exactly once, the stopword ratio
    counts words that are in the built-in English stopword list
    (``STOPWORDS``) divided by the total word count, so 1.0 means
    the output is nothing but function words and a low ratio means
    it is dense with content words. A summary that must stay
    information-dense pins a low ceiling; a natural reply that
    must not read like a keyword list pins a floor. Words are the
    whitespace-separated tokens of the stripped output, counted the
    same way ``word_count`` counts words, and a word is a stopword
    by exact token like ``unique_words``, so ``"the,"`` and
    ``"the"`` are different words and only the second is a
    stopword — the tokenization is deliberately naive, it knows
    nothing about punctuation. The list itself is lowercase, so
    without ``ignore_case`` a capitalised ``"The"`` at the start
    of a sentence is not a stopword; with ``ignore_case`` words
    are case-folded before comparing, so it is. At least one bound
    is required, and a missing bound is unbounded on that side, so
    ``{"min": 0.1}`` only sets a floor and ``{"max": 0.4}`` only
    sets a ceiling, and bounds must lie in [0, 1] because a ratio
    is a fraction of the output's words. Partial credit mirrors
    ``count``: below the minimum the score is ``ratio / min``,
    above the maximum it falls linearly to 0 at twice the maximum,
    so an output just outside the range still earns most of its
    weight and one wildly outside earns nothing. A maximum of 0
    gives no partial credit above it: any stopword scores 0.0. An
    output with no words has no ratio to measure: it scores 0.0
    unless the minimum is 0 (or there is no minimum), in which
    case a ratio of 0 is in range and it passes.
    """
    words = output.strip().split()
    total = len(words)
    if total == 0:
        if minimum is not None and minimum > 0:
            return False, "no words in output", 0.0
        return True, "stopword ratio 0.000 (0 of 0 words are stopwords)", 1.0
    folded = [_fold(word, ignore_case) for word in words]
    stopwords = sum(1 for word in folded if word in STOPWORDS)
    ratio = stopwords / total
    if minimum is not None and ratio < minimum:
        score = ratio / minimum
        return (
            False,
            f"stopword ratio {ratio:.3f} ({stopwords} of {total} words "
            f"are stopwords), below minimum {minimum}",
            score,
        )
    if maximum is not None and ratio > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - ratio) / maximum)
        return (
            False,
            f"stopword ratio {ratio:.3f} ({stopwords} of {total} words "
            f"are stopwords), above maximum {maximum}",
            score,
        )
    return (
        True,
        f"stopword ratio {ratio:.3f} ({stopwords} of {total} words "
        f"are stopwords)",
        1.0,
    )


def score_not_stopword_ratio(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's stopword ratio falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_stopword_ratio``: where that scorer checks that
    the share of words in the built-in English stopword
    list (``STOPWORDS``) falls in a bounded range, this
    one checks that it does not — an answer that must
    either stay information-dense with almost no filler
    or read naturally with plenty of function words
    rather than settle into a middling stopword share, a
    summary that must fall under or over a stopword-ratio
    band rather than inside it. The ratio is measured the
    same way ``stopword_ratio`` measures it: the count of
    words in ``STOPWORDS`` divided by the total word
    count, where words are the whitespace-separated
    tokens of the stripped output and a word is a
    stopword by exact token like ``unique_words``, so
    ``"the,"`` and ``"the"`` are different words and only
    the second is a stopword — the tokenization is
    deliberately naive, it knows nothing about
    punctuation. The list itself is lowercase, so without
    ``ignore_case`` a capitalised ``"The"`` is not a
    stopword; with ``ignore_case`` words are case-folded
    before comparing, so it is, like ``stopword_ratio``.
    At least one bound is required, and a missing bound
    is unbounded on that side, so ``{"min": 0.1}`` passes
    only below that ratio and ``{"max": 0.4}`` passes
    only above it; bounds must lie in [0, 1] because a
    ratio is a fraction of the output's words. A ``min``
    of 0 with no ``max``, or a ``max`` of 1 with no
    ``min``, always fails, because ``stopword_ratio``
    passes it for every output: no ratio can fall below
    zero or above one. An output with no words has a
    ratio of 0 for this check, so it passes only when
    that falls below a positive ``min``, negating
    ``stopword_ratio`` there too. The score is
    all-or-nothing, complementing ``stopword_ratio``:
    1.0 when the ratio falls outside the band, 0.0 when
    it falls inside, where ``stopword_ratio`` gives
    partial credit on the approach to the band. A
    non-numeric, non-finite, or boolean bound, a bound
    outside [0, 1], ``min`` above ``max``, neither bound
    given, or a non-boolean ``ignore_case`` is a scorer
    error. The pass verdict negates ``stopword_ratio``
    on the same bounds — that consistency check is
    pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_stopword_ratio scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_stopword_ratio scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    words = output.strip().split()
    total = len(words)
    folded = [_fold(word, ignore_case) for word in words]
    stopwords = sum(1 for word in folded if word in STOPWORDS)
    ratio = stopwords / total if total else 0.0
    detail = (
        f"stopword ratio {ratio:.3f} ({stopwords} of {total} words "
        f"are stopwords)"
    )
    if minimum is not None and ratio < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and ratio > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


def score_content_word_ratio(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's content word ratio falls in ``[min, max]``.

    The complement of ``score_stopword_ratio``: where the stopword
    ratio counts words in the built-in English stopword list
    (``STOPWORDS``), the content word ratio counts the words that
    are not in that list divided by the total word count, so 1.0
    means the output is nothing but content words and a low ratio
    means it is padded with function words — the same fraction as
    ``1 - stopword_ratio``. A summary that must stay
    information-dense pins a floor directly, instead of capping
    filler with a ``stopword_ratio`` ceiling; a natural reply that
    must not read like a keyword list pins a ceiling. Words are
    the whitespace-separated tokens of the stripped output,
    counted the same way ``word_count`` counts words, and a word
    is a content word by exact token like ``unique_words``, so
    ``"the,"`` and ``"the"`` are different words and the first is
    a content word even though the second is a stopword — the
    tokenization is deliberately naive, it knows nothing about
    punctuation. The list itself is lowercase, so without
    ``ignore_case`` a capitalised ``"The"`` at the start of a
    sentence is a content word; with ``ignore_case`` words are
    case-folded before comparing, so it is a stopword. At least
    one bound is required, and a missing bound is unbounded on
    that side, so ``{"min": 0.6}`` only sets a floor and ``{"max":
    0.9}`` only sets a ceiling, and bounds must lie in [0, 1]
    because a ratio is a fraction of the output's words. Partial
    credit mirrors ``count``: below the minimum the score is
    ``ratio / min``, above the maximum it falls linearly to 0 at
    twice the maximum, so an output just outside the range still
    earns most of its weight and one wildly outside earns
    nothing. A maximum of 0 gives no partial credit above it: any
    content word scores 0.0. An output with no words has no ratio
    to measure: it scores 0.0 unless the minimum is 0 (or there
    is no minimum), in which case a ratio of 0 is in range and it
    passes.
    """
    words = output.strip().split()
    total = len(words)
    if total == 0:
        if minimum is not None and minimum > 0:
            return False, "no words in output", 0.0
        return (
            True,
            "content word ratio 0.000 (0 of 0 words are content words)",
            1.0,
        )
    folded = [_fold(word, ignore_case) for word in words]
    content = sum(1 for word in folded if word not in STOPWORDS)
    ratio = content / total
    if minimum is not None and ratio < minimum:
        score = ratio / minimum
        return (
            False,
            f"content word ratio {ratio:.3f} ({content} of {total} words "
            f"are content words), below minimum {minimum}",
            score,
        )
    if maximum is not None and ratio > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - ratio) / maximum)
        return (
            False,
            f"content word ratio {ratio:.3f} ({content} of {total} words "
            f"are content words), above maximum {maximum}",
            score,
        )
    return (
        True,
        f"content word ratio {ratio:.3f} ({content} of {total} words "
        f"are content words)",
        1.0,
    )


def score_not_content_word_ratio(
    output: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's content word ratio falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_content_word_ratio``: where that scorer checks
    that the share of words not in the built-in English
    stopword list (``STOPWORDS``) falls in a bounded
    range, this one checks that it does not — an answer
    that must either stay padded with function words or
    read as dense content rather than settle into a
    middling content-word share, a summary that must fall
    under or over a content-word-ratio band rather than
    inside it. The ratio is measured the same way
    ``content_word_ratio`` measures it: the count of words
    not in ``STOPWORDS`` divided by the total word count,
    where words are the whitespace-separated tokens of the
    stripped output and a word is a content word by exact
    token like ``unique_words``, so ``"the,"`` and
    ``"the"`` are different words and the first is a
    content word even though the second is a stopword —
    the tokenization is deliberately naive, it knows
    nothing about punctuation. The list itself is
    lowercase, so without ``ignore_case`` a capitalised
    ``"The"`` is a content word; with ``ignore_case``
    words are case-folded before comparing, so it is a
    stopword, like ``content_word_ratio``. At least one
    bound is required, and a missing bound is unbounded
    on that side, so ``{"min": 0.6}`` passes only below
    that ratio and ``{"max": 0.9}`` passes only above it;
    bounds must lie in [0, 1] because a ratio is a
    fraction of the output's words. A ``min`` of 0 with
    no ``max``, or a ``max`` of 1 with no ``min``, always
    fails, because ``content_word_ratio`` passes it for
    every output: no ratio can fall below zero or above
    one. An output with no words has a ratio of 0 for
    this check, so it passes only when that falls below
    a positive ``min``, negating ``content_word_ratio``
    there too. The score is all-or-nothing, complementing
    ``content_word_ratio``: 1.0 when the ratio falls
    outside the band, 0.0 when it falls inside, where
    ``content_word_ratio`` gives partial credit on the
    approach to the band. A non-numeric, non-finite, or
    boolean bound, a bound outside [0, 1], ``min`` above
    ``max``, neither bound given, or a non-boolean
    ``ignore_case`` is a scorer error. The pass verdict
    negates ``content_word_ratio`` on the same bounds —
    that consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_content_word_ratio scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_content_word_ratio scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    words = output.strip().split()
    total = len(words)
    folded = [_fold(word, ignore_case) for word in words]
    content = sum(1 for word in folded if word not in STOPWORDS)
    ratio = content / total if total else 0.0
    detail = (
        f"content word ratio {ratio:.3f} ({content} of {total} words "
        f"are content words)"
    )
    if minimum is not None and ratio < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and ratio > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


def _as_density_bound(spec: dict, key: str, kind: str) -> Optional[float]:
    """Read an optional keyword-density bound from a scorer spec.

    A bound must be a real number in [0, 1]: ``True``/``False`` are
    rejected (``bool`` is a subclass of ``int``), and a string, NaN,
    infinity, or a value below 0 or above 1 is a scorer error — a
    density is a fraction of the output's words, so it can never
    fall outside [0, 1]. Absent means no bound on that side.
    """
    if key not in spec or spec[key] is None:
        return None
    value = spec[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{kind} scorer requires {key!r} to be a number in [0, 1]"
        )
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(
            f"{kind} scorer requires {key!r} to be a number in [0, 1], "
            f"got {value!r}"
        )
    return value


def _as_variance_bound(spec: dict, key: str, kind: str) -> Optional[float]:
    """Read an optional non-negative-number bound from a scorer spec.

    Shared by the ``sentence_length_variance``,
    ``avg_word_length``, and ``word_length_variance`` scorers, whose
    values are fractional but never negative. A bound must be a finite
    non-negative number: ``True``/``False`` are rejected (``bool`` is a
    subclass of ``int``), and a string, NaN, infinity, or a negative
    value is a scorer error — a variance is a squared word count and an
    average word length is a mean of character counts, so either
    can be fractional but never negative. Absent means no bound on
    that side.
    """
    if key not in spec or spec[key] is None:
        return None
    value = spec[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{kind} scorer requires {key!r} to be a non-negative number"
        )
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"{kind} scorer requires {key!r} to be a non-negative number, "
            f"got {value!r}"
        )
    return value


def _as_keyword_list(spec: dict, kind: str) -> list:
    """Read a scorer spec's ``keywords`` value as a list of strings.

    The list must be present, non-empty, and hold only single
    whitespace-free words: an empty list would make every density
    0, and a keyword with a space in it could never match a
    whitespace-split word, so both are scorer errors instead of
    silently passing or failing.
    """
    keywords = spec.get("keywords")
    if not isinstance(keywords, list) or not keywords:
        raise ValueError(
            f"{kind} scorer requires a non-empty 'keywords' list"
        )
    for keyword in keywords:
        if not isinstance(keyword, str) or keyword.split() != [keyword]:
            raise ValueError(
                f"{kind} scorer requires 'keywords' to be non-empty "
                f"single words, got {keyword!r}"
            )
    return keywords


def score_keyword_density(
    output: str,
    keywords: list,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's keyword density falls in ``[min, max]``.

    The density counterpart of ``score_word_count``: an answer that
    has to name a term in about one word in ten, a summary that must
    not stuff a keyword, a reply that must stay on topic without
    repeating the same word. Density is keyword occurrences divided
    by total words, where words are the whitespace-separated tokens
    of the stripped output (the same word count ``length`` uses with
    ``"unit": "words"``) and an occurrence is a token that equals one
    of the keywords exactly, so ``"step,"`` is not ``"step"`` and
    ``"stepping"`` is not ``"step"``. At least one bound is required,
    and a missing bound is unbounded on that side, so ``{"min":
    0.02}`` only sets a floor and ``{"max": 0.10}`` only sets a
    ceiling. Partial credit mirrors ``count``: below the minimum the
    score is ``density / min`` (0 when no keyword appears), above
    the maximum it falls linearly to 0 at twice the maximum, so an
    output just outside the range still earns most of its weight and
    one wildly outside earns nothing. A maximum of 0 gives no
    partial credit above it: any keyword occurrence scores 0.0. An
    output with no words has no density to measure: it scores 0.0
    unless the minimum is 0 (or there is no minimum), in which case
    a density of 0 is in range and it passes. With ``ignore_case``,
    keywords and words are case-folded before comparing, so
    ``"Step"`` matches ``"step"``; the detail still names the
    density, not the folded words.
    """
    words = output.strip().split()
    total = len(words)
    if total == 0:
        if minimum is not None and minimum > 0:
            return False, "no words in output", 0.0
        return True, "keyword density 0.000 (0 of 0 words)", 1.0
    folded_keywords = {_fold(keyword, ignore_case) for keyword in keywords}
    hits = sum(
        1 for word in words if _fold(word, ignore_case) in folded_keywords
    )
    density = hits / total
    if minimum is not None and density < minimum:
        score = density / minimum
        return (
            False,
            f"keyword density {density:.3f} ({hits} of {total} words), "
            f"below minimum {minimum}",
            score,
        )
    if maximum is not None and density > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - density) / maximum)
        return (
            False,
            f"keyword density {density:.3f} ({hits} of {total} words), "
            f"above maximum {maximum}",
            score,
        )
    return (
        True,
        f"keyword density {density:.3f} ({hits} of {total} words)",
        1.0,
    )


def score_not_keyword_density(
    output: str,
    keywords: list,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the output's keyword density falls outside
    ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_keyword_density``: where that scorer checks that
    the output's keyword density falls in a bounded range,
    this one checks that it does not — an answer that must
    either barely name a term or lean on it heavily rather
    than settle into a middling density, a summary that must
    fall under or over a keyword-density band rather than
    inside it. Density is measured the same way
    ``keyword_density`` measures it: keyword occurrences
    divided by total words, where words are the
    whitespace-separated tokens of the stripped output and an
    occurrence is a token that equals one of the keywords
    exactly, so ``"step,"`` is not ``"step"`` and
    ``"stepping"`` is not ``"step"``. At least one bound is
    required, and a missing bound is unbounded on that side,
    so ``{"min": 0.02}`` passes only below that density and
    ``{"max": 0.10}`` passes only above it; bounds must lie
    in [0, 1] because a density is a fraction of the
    output's words. A ``min`` of 0 with no ``max``, or a
    ``max`` of 1 with no ``min``, always fails, because
    ``keyword_density`` passes it for every output: no
    density can fall below zero or above one. An output
    with no words has a density of 0 for this check, so it
    passes only when that falls below a positive ``min``,
    negating ``keyword_density`` there too. The score is
    all-or-nothing, complementing ``keyword_density``: 1.0
    when the density falls outside the band, 0.0 when it
    falls inside, where ``keyword_density`` gives partial
    credit on the approach to the band. With
    ``ignore_case``, keywords and words are case-folded
    before comparing, so ``"Step"`` matches ``"step"``,
    like ``keyword_density``. An empty or missing
    ``keywords`` list, a non-string or multi-word keyword,
    a non-numeric bound, a bound outside [0, 1], ``min``
    above ``max``, neither bound given, or a non-boolean
    ``ignore_case`` is a scorer error. The pass verdict
    negates ``keyword_density`` on the same keywords and
    bounds — that consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "not_keyword_density scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "not_keyword_density scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    words = output.strip().split()
    total = len(words)
    folded_keywords = {_fold(keyword, ignore_case) for keyword in keywords}
    hits = sum(
        1 for word in words if _fold(word, ignore_case) in folded_keywords
    )
    density = hits / total if total else 0.0
    detail = f"keyword density {density:.3f} ({hits} of {total} words)"
    if minimum is not None and density < minimum:
        return True, f"{detail}, below minimum {minimum}", 1.0
    if maximum is not None and density > maximum:
        return True, f"{detail}, above maximum {maximum}", 1.0
    lo = f"min {minimum}" if minimum is not None else "no minimum"
    hi = f"max {maximum}" if maximum is not None else "no maximum"
    return False, f"{detail} within [{lo}, {hi}]", 0.0


def _check_shape(value: Any, schema: Any, path: str = "$") -> Optional[str]:
    """Return the first shape mismatch as a string, or None if it matches.

    A schema is either:
      * a type name (``"str"``, ``"int"``, ``"float"``, ``"bool"``,
        ``"list"``, ``"dict"``, ``"number"``),
      * a dict of ``field -> subschema`` for objects (a field name ending
        in ``"?"`` is optional),
      * a one-element list ``[subschema]`` for arrays of that shape.
    """
    if isinstance(schema, str):
        want = _TYPE_NAMES.get(schema)
        if want is None:
            raise ValueError(f"unknown type name in schema: {schema!r}")
        # bool is a subclass of int; treat them as distinct types.
        if isinstance(value, bool) and want is not bool:
            return f"{path}: expected {schema}, got bool"
        if not isinstance(value, want):
            return f"{path}: expected {schema}, got {type(value).__name__}"
        return None
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            return f"{path}: expected object, got {type(value).__name__}"
        for key, subschema in schema.items():
            optional = key.endswith("?")
            field = key[:-1] if optional else key
            if field not in value:
                if optional:
                    continue
                return f"{path}: missing key {field!r}"
            err = _check_shape(value[field], subschema, f"{path}.{field}")
            if err is not None:
                return err
        return None
    if isinstance(schema, list):
        if len(schema) != 1:
            raise ValueError("array schema must have exactly one element")
        if not isinstance(value, list):
            return f"{path}: expected array, got {type(value).__name__}"
        for i, item in enumerate(value):
            err = _check_shape(item, schema[0], f"{path}[{i}]")
            if err is not None:
                return err
        return None
    raise ValueError(f"invalid schema: {schema!r}")


def score_json_schema(output: str, schema: Any) -> tuple:
    """Pass when the output is valid JSON with the given shape."""
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    err = _check_shape(value, schema)
    if err is None:
        return True, "JSON shape matches", 1.0
    return False, err, 0.0


def _validate_schema(schema: Any, path: str = "$") -> None:
    """Raise ``ValueError`` if ``schema`` is not a well-formed shape.

    Walks the whole schema eagerly, unlike ``_check_shape``, which
    only reaches the subschemas the value actually touches: a
    malformed subschema hiding behind an absent optional field or
    past an earlier mismatch is still a scorer error, not a pass.
    """
    if isinstance(schema, str):
        if schema not in _TYPE_NAMES:
            raise ValueError(
                f"unknown type name in schema at {path}: {schema!r}"
            )
        return
    if isinstance(schema, dict):
        for key, subschema in schema.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"invalid schema at {path}: field name {key!r} "
                    "is not a string"
                )
            field = key[:-1] if key.endswith("?") else key
            _validate_schema(subschema, f"{path}.{field}")
        return
    if isinstance(schema, list):
        if len(schema) != 1:
            raise ValueError(
                f"array schema at {path} must have exactly one element"
            )
        _validate_schema(schema[0], f"{path}[]")
        return
    raise ValueError(f"invalid schema at {path}: {schema!r}")


def score_json_not_schema(output: str, schema: Any) -> tuple:
    """Pass when the output JSON does not have the given shape.

    The not-shape counterpart of ``score_json_schema``: where that
    scorer checks that the output JSON matches a shape, this one
    checks that it does not — a response that must not come back
    as an error object, a payload that must not fall back to a
    legacy shape, a result that must not be a bare list of
    strings. The shape language is the same one ``json_schema``
    uses: a type name (``"str"``, ``"int"``, ``"float"``,
    ``"bool"``, ``"list"``, ``"dict"``, ``"number"``), a dict of
    ``field -> subschema`` for objects (a field name ending in
    ``"?"`` is optional, and extra fields in the output do not
    stop the shape from matching), or a one-element list
    ``[subschema]`` for arrays, and ``bool`` is never accepted as
    ``int`` or ``number``, so ``true`` does not match either. An
    empty object schema ``{}`` matches any output object, so it
    fails there, while a non-object output cannot match it and
    passes. An output that is not valid JSON fails with a score
    of 0.0 rather than passing — unparseable output is not
    evidence the forbidden shape is absent, so this is not a bare
    negation of ``json_schema`` on that input. A missing
    ``schema``, or a malformed one anywhere in the schema (an
    unknown type name, an array schema without exactly one
    element, a non-string field name, or a subschema that is not
    a type name, object, or array schema), is a scorer error,
    checked over the whole schema before the output is read, so
    a malformed subschema behind an absent optional field cannot
    slip through as a pass. The score is all-or-nothing, like
    ``json_schema``: 1.0 when the shape does not match, 0.0 when
    it does, so on valid JSON the verdict negates ``json_schema``
    and the score complements it — that consistency check is
    pinned in the tests.
    """
    _validate_schema(schema)
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    err = _check_shape(value, schema)
    if err is not None:
        return True, f"JSON shape does not match: {err}", 1.0
    return (
        False,
        f"expected JSON not to match schema {schema!r}, got {value!r}",
        0.0,
    )


def _parse_json_path(path: str) -> list:
    """Parse a JSON path into steps: dict keys (str) and indices (int).

    Accepts an optional leading ``$`` (``$.a.b`` or ``$a.b``) or a bare
    dotted path (``a.b``). Array indices use bracket syntax: ``a[0].b``.
    """
    if not isinstance(path, str) or not path:
        raise ValueError("json_path scorer requires a non-empty 'path' string")
    rest = path[1:] if path.startswith("$") else path
    if rest.startswith("."):
        rest = rest[1:]
    if not rest:
        return []
    steps: list = []
    for segment in rest.split("."):
        if not segment:
            raise ValueError(f"invalid JSON path {path!r}: empty segment")
        key, _, brackets = segment.partition("[")
        if key:
            steps.append(key)
        while brackets:
            index, sep, brackets = brackets.partition("]")
            if not sep or not index.isdigit():
                raise ValueError(f"invalid JSON path {path!r}: bad index")
            steps.append(int(index))
            if brackets and not brackets.startswith("["):
                raise ValueError(f"invalid JSON path {path!r}: bad index")
            brackets = brackets[1:] if brackets.startswith("[") else brackets
    return steps


def _extract_json_path(value: Any, steps: list, path: str) -> tuple:
    """Walk ``steps`` through ``value``; return (found, extracted)."""
    current = value
    walked = "$"
    for step in steps:
        if isinstance(step, str):
            walked += f".{step}"
            if not isinstance(current, dict) or step not in current:
                return False, f"path {path!r}: no key {step!r} at {walked}"
            current = current[step]
        else:
            walked += f"[{step}]"
            if not isinstance(current, list) or step >= len(current):
                return False, f"path {path!r}: no index {step} at {walked}"
            current = current[step]
    return True, current


def _values_equal(got: Any, expected: Any, tolerance: float) -> bool:
    """Equality for a json_path comparison, with bool/int kept distinct.

    Numbers compare within ``tolerance`` when it is nonzero; everything
    else compares with plain equality.
    """
    if isinstance(got, bool) or isinstance(expected, bool):
        return got is expected
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(got) - float(expected)) <= tolerance
    return got == expected


def score_json_path(
    output: str, path: str, expected: Any, tolerance: float = 0.0
) -> tuple:
    """Pass when the value at ``path`` in the output JSON equals ``expected``.

    ``path`` is a dotted JSON path with optional ``$`` prefix and ``[n]``
    array indices, e.g. ``$.result.total`` or ``items[0].name``. A missing
    key or index fails the case; a malformed path raises ``ValueError``.
    """
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if _values_equal(extracted, expected, float(tolerance)):
        return True, f"{path} == {expected!r}", 1.0
    return False, f"expected {path} == {expected!r}, got {extracted!r}", 0.0


def score_json_path_not_exact(
    output: str, path: str, expected: Any, tolerance: float = 0.0
) -> tuple:
    """Pass when the value at ``path`` in the output JSON is not ``expected``.

    The not-exact counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected
    value, this one checks that it does not — an agent that must
    not return a forbidden status, a total that must not be a
    canned placeholder, a verdict that must not read exactly
    ``failed``. The comparison is the same equality ``json_path``
    uses (numbers compare within an optional ``tolerance``; a
    bool is never equal to an int), so a value of ``42`` matches
    a forbidden ``42`` or ``42.0``, but a value of ``true`` never
    matches a forbidden ``1``, and any JSON value can be
    forbidden, including ``null``, a list, or an object (tolerance
    applies to a top-level number at the path, as in
    ``json_path``). The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.result.status`` and ``items[0].state`` both
    work. An output that is not valid JSON fails with a score of
    0.0, and a missing key or index fails the same way — a value
    that is not there is not evidence it differs from the
    forbidden one, so this is not a bare negation of
    ``json_path`` on those inputs. A missing ``path`` or
    ``expected``, a malformed path, or a non-numeric, negative,
    NaN, or infinite ``tolerance`` is a scorer error. The score
    is all-or-nothing, like ``json_path``: 1.0 when the value
    differs, 0.0 otherwise, so on a value that is present the
    verdict negates ``json_path`` and the score complements it.
    It agrees with a single-value ``json_path_not_one_of``, and a
    string value scored the same way agrees with bare
    ``not_exact`` on that string — those consistency checks are
    pinned in the tests.
    """
    tolerance = _validate_tolerance(tolerance, "json_path_not_exact")
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if _values_equal(extracted, expected, tolerance):
        return (
            False,
            f"expected {path} != {expected!r}, got {extracted!r}",
            0.0,
        )
    return True, f"{path} != {expected!r}", 1.0


def score_json_path_numeric(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    tolerance: float = 0.0,
) -> tuple:
    """Pass when the number at ``path`` in the output JSON falls in ``[min, max]``.

    The numeric counterpart of ``score_json_path``: where ``json_path``
    checks that the value at a path equals an expected value,
    ``json_path_numeric`` checks that a numeric value at a path falls
    in a bounded range — an agent that returns ``{"result": {"score":
    87}}`` scored against a band of 80 to 100, a confidence that has
    to stay in [0, 1], a latency field that must stay under a ceiling.
    The path is the same dotted language ``json_path`` uses (optional
    ``$`` prefix, ``[n]`` array indices), so ``$.result.score`` and
    ``items[0].price`` both work. At least one bound is required, and
    a missing bound is unbounded on that side, so ``{"min": 80}`` only
    sets a floor and ``{"max": 100}`` only sets a ceiling; bounds may
    be negative, and may be integers or floats. An optional
    ``tolerance`` widens the accepted band by that amount on each
    bounded side, the same widening ``range`` applies. An output that
    is not valid JSON fails with a score of 0.0, a missing key or
    index fails the same way, and a value at the path that is not a
    number (a string, a bool, null, an object) fails too — a bool is
    never accepted as a number, the same rule ``json_path`` applies.
    A malformed path is a scorer error. Partial credit mirrors
    ``range`` (the ``count``/``length`` convention for numbers): the
    score falls linearly from 1.0 at the widened bound to 0.0 one
    scale away, where the scale is the widened range width when both
    bounds are present or the magnitude of the single widened bound
    otherwise, so a value just outside the band still earns most of
    its weight and one a full scale outside earns nothing. A zero
    scale (``min == max`` with no tolerance, or a lone bound of 0
    with no tolerance) gives no partial credit: any value outside
    the range scores 0.0. A non-numeric bound, ``min`` above ``max``,
    or a non-numeric, negative, NaN, or infinite ``tolerance`` is a
    scorer error, and a tolerance of 0 keeps the old behaviour
    exactly.
    """
    tolerance = _validate_tolerance(tolerance, "json_path_numeric")
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_numeric scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_numeric scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if isinstance(extracted, bool) or not isinstance(extracted, (int, float)):
        return (
            False,
            f"expected {path} to be a number, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    got = float(extracted)
    eff_min = None if minimum is None else minimum - tolerance
    eff_max = None if maximum is None else maximum + tolerance
    lo = f"min {eff_min}" if eff_min is not None else "no minimum"
    hi = f"max {eff_max}" if eff_max is not None else "no maximum"
    if (eff_min is None or got >= eff_min) and (
        eff_max is None or got <= eff_max
    ):
        return True, f"{path} = {got} within [{lo}, {hi}]", 1.0
    if eff_min is not None and eff_max is not None:
        scale = eff_max - eff_min
    elif eff_min is not None:
        scale = abs(eff_min)
    else:
        scale = abs(eff_max)  # type: ignore[arg-type]
    if scale == 0:
        score = 0.0
    elif eff_min is not None and got < eff_min:
        score = max(0.0, 1.0 - (eff_min - got) / scale)
    else:
        score = max(0.0, 1.0 - (got - eff_max) / scale)  # type: ignore[operator]
    side = "below minimum" if eff_min is not None and got < eff_min else "above maximum"
    bound = eff_min if side == "below minimum" else eff_max
    return (
        False,
        f"{path} = {got} {side} {bound} (score {score:.2f})",
        score,
    )

def score_json_path_not_numeric(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    tolerance: float = 0.0,
) -> tuple:
    """Pass when the number at ``path`` in the output JSON falls
    outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_numeric``: where that scorer checks that a
    numeric value at a path falls in a bounded range, this one
    checks that it does not — a score field that must not settle
    in the mid-range, a confidence that must escape [0, 1] to
    flag a broken answer, a latency field that must fall under
    or over a safe band rather than inside it. The path is the
    same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.result.score`` and
    ``items[0].price`` both work. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 80}`` passes only below eighty and ``{"max": 100}``
    passes only above a hundred; bounds may be negative, and may
    be integers or floats. An optional ``tolerance`` widens the
    band the same way it does for ``json_path_numeric`` — the
    value must fall outside ``[min - tolerance, max +
    tolerance]`` — so a float answer close to the range still
    fails here, exactly where ``json_path_numeric`` passes it.
    An output that is not valid JSON fails with a score of 0.0
    rather than passing, a missing key or index fails the same
    way, and a value at the path that is not a number — a
    string, a bool, null, an object — fails too, because a bool
    is never accepted as a number; on those inputs this is not
    a bare negation of ``json_path_numeric``, which also fails
    them. The score is all-or-nothing, complementing
    ``json_path_numeric`` on a numeric value: 1.0 when the
    value falls outside the widened band, 0.0 when it falls
    inside, where ``json_path_numeric`` gives partial credit on
    the approach to the band. A missing ``path``, a malformed
    path, a non-numeric bound, ``min`` above ``max``, neither
    bound given, or a non-numeric, negative, NaN, or infinite
    ``tolerance`` is a scorer error. On a numeric value the
    pass verdict negates ``json_path_numeric`` on the same path
    and bounds, and the same number scored the same way agrees
    with ``not_range`` on the bare number — those consistency
    checks are pinned in the tests.
    """
    tolerance = _validate_tolerance(tolerance, "json_path_not_numeric")
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_numeric scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_numeric scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if isinstance(extracted, bool) or not isinstance(extracted, (int, float)):
        return (
            False,
            f"expected {path} to be a number, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    got = float(extracted)
    eff_min = None if minimum is None else minimum - tolerance
    eff_max = None if maximum is None else maximum + tolerance
    if eff_min is not None and got < eff_min:
        return True, f"{path} = {got} below minimum {eff_min}", 1.0
    if eff_max is not None and got > eff_max:
        return True, f"{path} = {got} above maximum {eff_max}", 1.0
    lo = f"min {eff_min}" if eff_min is not None else "no minimum"
    hi = f"max {eff_max}" if eff_max is not None else "no maximum"
    return False, f"{path} = {got} within [{lo}, {hi}]", 0.0


def score_json_path_count(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the number of items at ``path`` in the output JSON falls in ``[min, max]``.

    The count counterpart of ``score_json_path_numeric``: where that
    scorer checks that a number at a path falls in a range,
    ``json_path_count`` checks that the number of items at a path
    falls in a range — an agent that returns ``{"items": [...]}``
    scored against a band of 2 to 5 results, a config object that
    has to carry at least three keys, a list that must stay under a
    ceiling. The count is the array length for a list, or the key
    count for an object. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.items`` and ``result.tags`` both work. At least
    one bound is required, and a missing bound is unbounded on that
    side, so ``{"min": 2}`` only sets a floor and ``{"max": 5}``
    only sets a ceiling; bounds are non-negative integers, since a
    count is a whole number. An output that is not valid JSON fails
    with a score of 0.0, a missing key or index fails the same way,
    and a value at the path that is not a list or an object — a
    string, a number, a bool, null — fails too, because a scalar
    has no items to count. A malformed path is a scorer error.
    Partial credit mirrors ``count`` (the ``length`` convention for
    counts): below the minimum the score is ``n / min`` (0 when the
    container is empty), above the maximum it falls linearly to 0
    at twice the maximum, so a value just outside the band still
    earns most of its weight and one wildly outside earns nothing.
    A maximum of 0 gives no partial credit above it: any item
    scores 0.0. A non-integer or negative bound, ``min`` above
    ``max``, or neither bound given is a scorer error.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_count scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, (list, dict)):
        return (
            False,
            f"expected {path} to be a list or object, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    n = len(extracted)
    if minimum is not None and n < minimum:
        score = n / minimum if minimum else 0.0
        return (
            False,
            f"{path} has {n} item(s), below minimum {minimum}",
            score,
        )
    if maximum is not None and n > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - n) / maximum)
        return (
            False,
            f"{path} has {n} item(s), above maximum {maximum}",
            score,
        )
    return True, f"{path} has {n} item(s)", 1.0


def score_json_path_not_count(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the number of items at ``path`` in the output JSON
    falls outside ``[min, max]``.

    The outside-the-bounds counterpart of ``score_json_path_count``:
    where that scorer checks that the number of items at a path
    falls in a range, this one checks that it does not — an agent
    whose result list must not settle into a set size band, a
    config object that must carry either very few keys or many, a
    list that must come in under or over a size band rather than
    inside it. The count is the array length for a list, or the
    key count for an object, like ``json_path_count``, so a list
    of three and a dict of three keys are both a count of 3. The
    path is the same dotted language ``json_path`` uses (optional
    ``$`` prefix, ``[n]`` array indices), so ``$.items`` and
    ``result.tags`` both work. At least one bound is required, and
    a missing bound is unbounded on that side, so ``{"min": 2}``
    passes only below two items and ``{"max": 5}`` passes only
    above five; bounds are non-negative integers, since a count
    is a whole number. A ``min`` of 0 always fails on a countable
    value, because ``json_path_count`` passes it for every count:
    no count can fall below zero. An output that is not valid
    JSON fails with a score of 0.0 rather than passing, a missing
    key or index fails the same way, and a value at the path that
    is not a list or an object — a string, a number, a bool,
    null — fails too, because a scalar has no items to count; on
    those inputs this is not a bare negation of
    ``json_path_count``, which also fails them. The score is
    all-or-nothing, complementing ``json_path_count`` on a
    countable value: 1.0 when the count falls outside the band,
    0.0 when it falls inside, where ``json_path_count`` gives
    partial credit on the approach to the band. A missing
    ``path``, a malformed path, a non-integer or negative bound,
    ``min`` above ``max``, or neither bound given is a scorer
    error. On a countable value the pass verdict negates
    ``json_path_count`` on the same path and bounds, and the same
    count scored the same way agrees with ``not_count`` on the
    bare output — those consistency checks are pinned in the
    tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_count scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, (list, dict)):
        return (
            False,
            f"expected {path} to be a list or object, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    n = len(extracted)
    if minimum is not None and n < minimum:
        return (
            True,
            f"{path} has {n} item(s), below minimum {minimum}",
            1.0,
        )
    if maximum is not None and n > maximum:
        return (
            True,
            f"{path} has {n} item(s), above maximum {maximum}",
            1.0,
        )
    return False, f"{path} has {n} item(s)", 0.0


def score_json_path_length(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the length of the value at ``path`` in the output JSON falls in ``[min, max]``.

    The length counterpart of ``score_json_path_count``: where that
    scorer counts the items of a list or an object at a path,
    ``json_path_length`` measures the length of whatever sits at
    the path — the character count for a string, the item count
    for a list, the key count for an object — an agent that has to
    return a summary of 20 to 200 characters, a title that must
    stay under 60 characters, a list that must hold 2 to 5 results.
    The path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.message`` and ``results[0].title`` both work. At least one
    bound is required, and a missing bound is unbounded on that
    side, so ``{\"min\": 5}`` only sets a floor and ``{\"max\": 50}``
    only sets a ceiling; bounds are non-negative integers, since
    a length is a whole number. An output that is not valid JSON
    fails with a score of 0.0, a missing key or index fails the
    same way, and a value at the path that is not a string, a list,
    or an object — a number, a bool, null — fails too, because a
    scalar has no length to measure. A malformed path is a scorer
    error. Partial credit mirrors ``count`` (the ``length``
    convention for counts): below the minimum the score is
    ``n / min`` (0 when the value is empty), above the maximum it
    falls linearly to 0 at twice the maximum, so a value just
    outside the band still earns most of its weight and one wildly
    outside earns nothing. A maximum of 0 gives no partial credit
    above it: any non-empty value scores 0.0. A non-integer or
    negative bound, ``min`` above ``max``, or neither bound given
    is a scorer error.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_length scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_length scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, (str, list, dict)):
        return (
            False,
            f"expected {path} to be a string, list or object, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    n = len(extracted)
    if minimum is not None and n < minimum:
        score = n / minimum if minimum else 0.0
        return (
            False,
            f"{path} has length {n}, below minimum {minimum}",
            score,
        )
    if maximum is not None and n > maximum:
        if maximum == 0:
            score = 0.0
        else:
            score = max(0.0, (2 * maximum - n) / maximum)
        return (
            False,
            f"{path} has length {n}, above maximum {maximum}",
            score,
        )
    return True, f"{path} has length {n}", 1.0


def score_json_path_not_length(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the length of the value at ``path`` in the output
    JSON falls outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_length``: where that scorer checks that the
    length of the value at a path falls in a range, this one
    checks that it does not — a summary that must come in either
    terse or thorough rather than mid-length, a title that must
    not settle into a set size band, a result list that must hold
    either very few items or many. The length is the character
    count for a string, the item count for a list, or the key
    count for an object, like ``json_path_length``, so a string
    of three characters, a list of three, and a dict of three
    keys are all a length of 3. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix, ``[n]``
    array indices), so ``$.message`` and ``results[0].title``
    both work. At least one bound is required, and a missing
    bound is unbounded on that side, so ``{"min": 5}`` passes
    only below five and ``{"max": 50}`` passes only above fifty;
    bounds are non-negative integers, since a length is a whole
    number. A ``min`` of 0 always fails on a measurable value,
    because ``json_path_length`` passes it for every length: no
    length can fall below zero. An output that is not valid JSON
    fails with a score of 0.0 rather than passing, a missing key
    or index fails the same way, and a value at the path that is
    not a string, a list, or an object — a number, a bool, null
    — fails too, because a scalar has no length to measure; on
    those inputs this is not a bare negation of
    ``json_path_length``, which also fails them. The score is
    all-or-nothing, complementing ``json_path_length`` on a
    measurable value: 1.0 when the length falls outside the band,
    0.0 when it falls inside, where ``json_path_length`` gives
    partial credit on the approach to the band. A missing
    ``path``, a malformed path, a non-integer or negative bound,
    ``min`` above ``max``, or neither bound given is a scorer
    error. On a measurable value the pass verdict negates
    ``json_path_length`` on the same path and bounds, and the
    same length scored the same way agrees with
    ``json_path_not_count`` on a container — those consistency
    checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_length scorer requires at least one of "
            "'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_length scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, (str, list, dict)):
        return (
            False,
            f"expected {path} to be a string, list or object, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    n = len(extracted)
    if minimum is not None and n < minimum:
        return (
            True,
            f"{path} has length {n}, below minimum {minimum}",
            1.0,
        )
    if maximum is not None and n > maximum:
        return (
            True,
            f"{path} has length {n}, above maximum {maximum}",
            1.0,
        )
    return False, f"{path} has length {n}", 0.0


def score_json_path_exists(
    output: str,
    path: str,
    non_null: bool = False,
) -> tuple:
    """Pass when the value at ``path`` in the output JSON exists.

    The existence counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_exists`` checks only that the path resolves — an
    agent that has to return a ``result.id`` at all, a response that
    must carry an ``error`` field whether or not it is set, a
    payload that must include a ``metadata`` object. Any value
    counts as existing, including a falsy one: ``0``, ``false``,
    ``""``, an empty list, and ``null`` all pass, because presence
    is not truthiness. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.result.id`` and ``items[0].name`` both work.
    An optional ``non_null`` requires the value not be null, so a
    field that is present but explicitly null fails when it is set.
    An output that is not valid JSON fails with a score of 0.0, and
    a missing key or index fails the same way. A malformed path, or
    a non-boolean ``non_null``, is a scorer error. The score is
    all-or-nothing, like ``exact``: 1.0 on a pass, 0.0 on a fail —
    existence is binary, so there is no partial credit to give.
    """
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if non_null and extracted is None:
        return False, f"{path} is null", 0.0
    return True, f"{path} exists", 1.0


def score_json_path_not_exists(output: str, path: str) -> tuple:
    """Pass when no value at ``path`` exists in the output JSON.

    The not-existence counterpart of ``score_json_path_exists``:
    where that scorer checks that a path resolves, this one checks
    that it does not — an agent that must not return an ``error``
    field on success, a response that must not leak a ``debug``
    object, a payload that must omit a deprecated key. Any present
    value counts as existing, including a falsy one: ``0``,
    ``false``, ``""``, an empty list, and ``null`` all fail,
    because presence is not truthiness — this complements
    ``json_path_exists`` without its ``non_null`` option, so a
    present ``null`` is still present. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix, ``[n]``
    array indices), so ``$.result.error`` and ``items[0].error``
    both work; the root path ``$`` always exists, so it always
    fails. An output that is not valid JSON fails with a score of
    0.0 rather than passing — unparseable output is not evidence
    the field is absent, so this is not a bare negation of
    ``json_path_exists`` on that input. A missing ``path`` or a
    malformed path is a scorer error. The score is all-or-nothing,
    like ``json_path_exists``: 1.0 when the path is absent, 0.0
    otherwise, so on valid JSON the verdict negates
    ``json_path_exists`` and the score complements it — that
    consistency check is pinned in the tests.
    """
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if found:
        return (
            False,
            f"expected {path} to not exist, got {extracted!r}",
            0.0,
        )
    return True, f"{path} does not exist", 1.0



def score_json_path_type(
    output: str, path: str, expected_type: Any
) -> tuple:
    """Pass when the value at ``path`` in the output JSON has the
    named type.

    The path-level counterpart of the ``json_schema`` shape check:
    where that scorer checks the whole output against a shape,
    ``json_path_type`` checks one field whose type matters but
    whose value varies — a ``result.total`` that must come back a
    number rather than a numeric string, an ``items`` field that
    must be a list, an ``error`` field that must be explicitly
    null on success. ``expected_type`` is one of ``"str"``,
    ``"int"``, ``"float"``, ``"bool"``, ``"list"``, ``"dict"``, or
    ``"null"`` — the ``json_schema`` type names minus ``"number"``
    (a path check names one concrete type, so ``42`` is an
    ``"int"`` and not a ``"float"``, while ``42.0`` is a
    ``"float"`` and not an ``"int"``), plus ``"null"``, which only
    an explicitly null value matches. ``bool`` is never accepted
    as ``int`` or ``float``, like ``json_schema``: ``true`` is a
    ``"bool"`` and nothing else. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix, ``[n]``
    array indices), so ``$.result.total`` and ``items[0].name``
    both work, and the root path ``$`` checks the whole document.
    An output that is not valid JSON fails with a score of 0.0,
    and a missing key or index fails the same way — an absent
    field has no type, so it does not match even ``"null"``. A
    missing ``path``, a malformed path, or a missing, non-string,
    or unknown ``expected_type`` is a scorer error, checked before
    the output is read. The score is all-or-nothing, like
    ``json_path_exists``: 1.0 on a pass, 0.0 on a fail — a value
    either has the type or it does not. On a single field it
    agrees with ``json_schema`` given that field's type name
    (for every name the two share) — that consistency check is
    pinned in the tests.
    """
    if (
        not isinstance(expected_type, str)
        or expected_type not in _JSON_PATH_TYPE_NAMES
    ):
        raise ValueError(
            "json_path_type scorer requires 'expected_type' to be "
            "one of 'str', 'int', 'float', 'bool', 'list', 'dict', "
            f"'null', got {expected_type!r}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if extracted is None:
        actual = "null"
    elif isinstance(extracted, bool):
        actual = "bool"
    else:
        actual = type(extracted).__name__
    if actual == expected_type:
        return True, f"{path} is {expected_type}", 1.0
    return (
        False,
        f"expected {path} to be {expected_type}, got {actual}",
        0.0,
    )


def score_json_path_not_type(
    output: str, path: str, expected_type: Any
) -> tuple:
    """Pass when the value at ``path`` in the output JSON does not
    have the named type.

    The not-type counterpart of ``score_json_path_type``: where
    that scorer checks that a field has a named type, this one
    checks that it does not — a ``result.total`` that must not
    come back as a numeric string, an ``error`` field that must
    not be null on failure, an ``items`` field that must not
    collapse to a bare object. ``expected_type`` names the
    forbidden type and takes the same names ``json_path_type``
    does — ``"str"``, ``"int"``, ``"float"``, ``"bool"``,
    ``"list"``, ``"dict"``, or ``"null"`` — with the same
    distinctions: ``bool`` is never ``int`` or ``float``, so
    ``true`` passes a not-``"int"`` check, and ``42`` passes a
    not-``"float"`` check while ``42.0`` fails a not-``"float"``
    one. Only an explicitly null value is ``"null"``, so ``0``,
    ``false``, and ``""`` all pass a not-``"null"`` check. The
    path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.result.total`` and ``items[0].name`` both work, and the
    root path ``$`` checks the whole document. An output that
    is not valid JSON fails with a score of 0.0 rather than
    passing — unparseable output is not evidence the forbidden
    type is absent — and a missing key or index fails the same
    way, because an absent field has no type to clear, so this
    is not a bare negation of ``json_path_type`` on those
    inputs. A missing ``path``, a malformed path, or a missing,
    non-string, or unknown ``expected_type`` is a scorer error,
    checked before the output is read, like ``json_path_type``.
    The score is all-or-nothing, like ``json_path_type``: 1.0
    when the value has some other type, 0.0 otherwise, so on a
    present value the verdict negates ``json_path_type`` and
    the score complements it — that consistency check is
    pinned in the tests.
    """
    if (
        not isinstance(expected_type, str)
        or expected_type not in _JSON_PATH_TYPE_NAMES
    ):
        raise ValueError(
            "json_path_not_type scorer requires 'expected_type' to be "
            "one of 'str', 'int', 'float', 'bool', 'list', 'dict', "
            f"'null', got {expected_type!r}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if extracted is None:
        actual = "null"
    elif isinstance(extracted, bool):
        actual = "bool"
    else:
        actual = type(extracted).__name__
    if actual != expected_type:
        return True, f"{path} is {actual}, not {expected_type}", 1.0
    return (
        False,
        f"expected {path} not to be {expected_type}, got {actual}",
        0.0,
    )


def score_json_path_type_any(
    output: str, path: str, expected_types: Any
) -> tuple:
    """Pass when the value at ``path`` in the output JSON has one
    of the named types.

    The any-of counterpart of ``score_json_path_type``: where
    that scorer checks that a field has one named type, this
    one checks that it has any of a list of them — a
    ``result.total`` that may legitimately come back an ``int``
    or a ``float`` but never a numeric string, an ``error``
    field that may be a ``str`` or explicitly ``null``, an
    ``items`` field that may be a ``list`` or a ``dict``.
    ``expected_types`` is a list of the same names
    ``json_path_type`` takes — ``"str"``, ``"int"``,
    ``"float"``, ``"bool"``, ``"list"``, ``"dict"``, or
    ``"null"`` — with the same distinctions: ``bool`` is never
    ``int`` or ``float``, so ``true`` matches only ``"bool"``
    even in a list naming ``"int"``, and ``42`` matches
    ``"int"`` but not ``"float"`` while ``42.0`` matches
    ``"float"`` but not ``"int"`` (listing both is how a
    numeric field accepts either). Only an explicitly null
    value is ``"null"``, so ``0``, ``false``, and ``""`` do
    not match a list naming only ``"null"``. An empty
    ``expected_types`` list fails: no listed type can match,
    like ``starts_with_any`` on an empty list. The path is the
    same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.result.total`` and
    ``items[0].name`` both work, and the root path ``$`` checks
    the whole document. An output that is not valid JSON fails
    with a score of 0.0, and a missing key or index fails the
    same way — an absent field has no type, so it matches no
    listed name, not even ``"null"``. A missing ``path``, a
    malformed path, or a missing or non-list
    ``expected_types``, or a non-string or unknown entry in
    it, is a scorer error, checked before the output is read,
    like ``json_path_type``. The score is all-or-nothing, like
    ``json_path_type``: 1.0 when the value's type is listed,
    0.0 otherwise, so on a single-name list the verdict and
    score agree with ``json_path_type`` — that consistency
    check is pinned in the tests.
    """
    if not isinstance(expected_types, list):
        raise ValueError(
            "json_path_type_any scorer requires an "
            "'expected_types' list"
        )
    for expected_type in expected_types:
        if (
            not isinstance(expected_type, str)
            or expected_type not in _JSON_PATH_TYPE_NAMES
        ):
            raise ValueError(
                "json_path_type_any scorer requires "
                "'expected_types' entries to be one of 'str', "
                "'int', 'float', 'bool', 'list', 'dict', 'null', "
                f"got {expected_type!r}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if extracted is None:
        actual = "null"
    elif isinstance(extracted, bool):
        actual = "bool"
    else:
        actual = type(extracted).__name__
    if actual in expected_types:
        return (
            True,
            f"{path} is {actual}, one of "
            f"{', '.join(expected_types)}",
            1.0,
        )
    if not expected_types:
        return (
            False,
            f"expected {path} to be one of no listed types, "
            f"got {actual}",
            0.0,
        )
    return (
        False,
        f"expected {path} to be one of "
        f"{', '.join(expected_types)}, got {actual}",
        0.0,
    )


def score_json_path_not_type_any(
    output: str, path: str, expected_types: Any
) -> tuple:
    """Pass when the value at ``path`` in the output JSON has none
    of the named types.

    The not-any counterpart of ``score_json_path_type_any``:
    where that scorer checks that a field has one of a list of
    types, this one checks that it has none of them — a
    ``result.total`` that must not come back a numeric string
    or ``null``, an ``error`` field that must not be a bare
    ``str`` or ``bool``, an ``items`` field that must not
    collapse to a ``dict`` or ``null``. ``expected_types`` is
    a list of the forbidden type names, taking the same names
    ``json_path_type`` does — ``"str"``, ``"int"``,
    ``"float"``, ``"bool"``, ``"list"``, ``"dict"``, or
    ``"null"`` — with the same distinctions: ``bool`` is never
    ``int`` or ``float``, so ``true`` passes a list naming
    ``"int"`` and ``"float"``, and ``42`` passes a list naming
    only ``"float"`` while ``42.0`` fails one naming
    ``"float"``. Only an explicitly null value is ``"null"``,
    so ``0``, ``false``, and ``""`` all pass a list naming
    only ``"null"``. An empty ``expected_types`` list passes:
    no listed type is forbidden, like ``not_starts_with_any``
    on an empty list. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.result.total`` and ``items[0].name`` both
    work, and the root path ``$`` checks the whole document.
    An output that is not valid JSON fails with a score of
    0.0 rather than passing — unparseable output is not
    evidence the forbidden types are absent — and a missing
    key or index fails the same way, because an absent field
    has no type to clear, so this is not a bare negation of
    ``json_path_type_any`` on those inputs. A missing
    ``path``, a malformed path, or a missing or non-list
    ``expected_types``, or a non-string or unknown entry in
    it, is a scorer error, checked before the output is read,
    like ``json_path_type_any``. The score is all-or-nothing,
    like ``json_path_type_any``: 1.0 when the value's type is
    not listed, 0.0 otherwise, so on a present value the
    verdict negates ``json_path_type_any`` and the score
    complements it, and on a single-name list it agrees with
    ``json_path_not_type`` — both consistency checks are
    pinned in the tests.
    """
    if not isinstance(expected_types, list):
        raise ValueError(
            "json_path_not_type_any scorer requires an "
            "'expected_types' list"
        )
    for expected_type in expected_types:
        if (
            not isinstance(expected_type, str)
            or expected_type not in _JSON_PATH_TYPE_NAMES
        ):
            raise ValueError(
                "json_path_not_type_any scorer requires "
                "'expected_types' entries to be one of 'str', "
                "'int', 'float', 'bool', 'list', 'dict', 'null', "
                f"got {expected_type!r}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if extracted is None:
        actual = "null"
    elif isinstance(extracted, bool):
        actual = "bool"
    else:
        actual = type(extracted).__name__
    if actual not in expected_types:
        if not expected_types:
            return True, f"{path} is {actual}, no listed types", 1.0
        return (
            True,
            f"{path} is {actual}, none of "
            f"{', '.join(expected_types)}",
            1.0,
        )
    return (
        False,
        f"expected {path} not to be one of "
        f"{', '.join(expected_types)}, got {actual}",
        0.0,
    )


def score_json_path_keys_all(
    output: str, path: str, keys: Any
) -> tuple:
    """Pass when the object at ``path`` in the output JSON has
    every listed key.

    The object-shape counterpart of ``score_contains_all``:
    where that scorer checks that every listed substring is
    present in the output text, this one checks that every
    listed key is present on the object at a path — a
    ``result`` object that must carry ``id``, ``status``, and
    ``total`` whatever their values, a ``metadata`` object
    that must name its ``source`` and ``version``, a
    ``user`` object that must not drop its ``email``. Only
    presence counts, like ``json_path_exists``: a key whose
    value is ``null``, ``0``, ``false``, or ``""`` is still
    present, extra keys on the object are fine, and the
    values themselves are not checked. An empty ``keys``
    list passes on a present object: there is nothing
    required to be present, like ``contains_all``. The path
    is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.result`` and ``results[0]`` both work, and the root
    path ``$`` checks the whole document. An output that is
    not valid JSON fails with a score of 0.0, a missing key
    or index fails the same way, and a value at the path
    that is not an object — a list, a string, a number, a
    bool, or ``null`` — fails too, even for an empty
    ``keys`` list: there is no object whose keys could be
    checked. A missing ``path``, a malformed path, or a
    missing or non-list ``keys``, or a non-string entry in
    it, is a scorer error, checked before the output is
    read. Partial credit, like ``contains_all``: the score
    is the fraction of listed keys present, so an object
    carrying two of three required keys earns two thirds of
    its weight, and a case only counts as passed when every
    key is present (score 1.0). On a single-key list the
    verdict and score agree with ``json_path_exists`` on
    that key under the object — that consistency check is
    pinned in the tests.
    """
    if not isinstance(keys, list):
        raise ValueError(
            "json_path_keys_all scorer requires a 'keys' list"
        )
    for key in keys:
        if not isinstance(key, str):
            raise ValueError(
                "json_path_keys_all scorer requires 'keys' "
                f"entries to be strings, got {key!r}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, dict):
        if extracted is None:
            actual = "null"
        elif isinstance(extracted, bool):
            actual = "bool"
        else:
            actual = type(extracted).__name__
        return (
            False,
            f"expected {path} to be an object, got {actual}",
            0.0,
        )
    if not keys:
        return True, f"{path} has all keys, no listed keys", 1.0
    missing = [key for key in keys if key not in extracted]
    score = (len(keys) - len(missing)) / len(keys)
    if not missing:
        return (
            True,
            f"{path} has all keys: "
            + ", ".join(repr(key) for key in keys),
            1.0,
        )
    return (
        False,
        f"{path} missing keys: "
        + ", ".join(repr(key) for key in missing),
        score,
    )


def score_json_path_keys_any(
    output: str, path: str, keys: Any
) -> tuple:
    """Pass when the object at ``path`` in the output JSON has
    at least one listed key.

    The any-of counterpart of ``score_json_path_keys_all``:
    where that scorer checks that every listed key is present
    on the object at a path, this one checks that at least
    one of them is — a ``result`` object that may carry its
    identifier as ``id`` or ``uuid``, a ``contact`` object
    reachable by ``email`` or ``phone``, an ``error`` object
    naming either a ``code`` or a ``message``. Only presence
    counts, like ``json_path_exists``: a key whose value is
    ``null``, ``0``, ``false``, or ``""`` is still present,
    extra keys on the object are fine, and the values
    themselves are not checked. An empty ``keys`` list
    fails: no listed key can be present, like
    ``contains_any`` on an empty list. The path is the same
    dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.result`` and
    ``results[0]`` both work, and the root path ``$`` checks
    the whole document. An output that is not valid JSON
    fails with a score of 0.0, a missing key or index fails
    the same way, and a value at the path that is not an
    object — a list, a string, a number, a bool, or
    ``null`` — fails too, even for an empty ``keys`` list:
    there is no object whose keys could be checked. A
    missing ``path``, a malformed path, or a missing or
    non-list ``keys``, or a non-string entry in it, is a
    scorer error, checked before the output is read, like
    ``json_path_keys_all``. The score is all-or-nothing,
    like ``contains_any``: 1.0 when at least one listed key
    is present, 0.0 otherwise, so on a single-key list the
    verdict and score agree with both
    ``json_path_keys_all`` and ``json_path_exists`` on that
    key under the object — those consistency checks are
    pinned in the tests.
    """
    if not isinstance(keys, list):
        raise ValueError(
            "json_path_keys_any scorer requires a 'keys' list"
        )
    for key in keys:
        if not isinstance(key, str):
            raise ValueError(
                "json_path_keys_any scorer requires 'keys' "
                f"entries to be strings, got {key!r}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, dict):
        if extracted is None:
            actual = "null"
        elif isinstance(extracted, bool):
            actual = "bool"
        else:
            actual = type(extracted).__name__
        return (
            False,
            f"expected {path} to be an object, got {actual}",
            0.0,
        )
    present = [key for key in keys if key in extracted]
    if present:
        return (
            True,
            f"{path} has key {present[0]!r}, one of "
            + ", ".join(repr(key) for key in keys),
            1.0,
        )
    if not keys:
        return (
            False,
            f"{path} has none of no listed keys",
            0.0,
        )
    return (
        False,
        f"{path} has none of the keys: "
        + ", ".join(repr(key) for key in keys),
        0.0,
    )


def score_json_path_not_keys_any(
    output: str, path: str, keys: Any
) -> tuple:
    """Pass when the object at ``path`` in the output JSON has
    none of the listed keys.

    The not-any counterpart of ``score_json_path_keys_any``:
    where that scorer checks that at least one listed key is
    present on the object at a path, this one checks that
    none of them is — a ``result`` object that must not leak
    ``password`` or ``token``, a ``user`` object that must
    not expose ``ssn`` or ``secret``, a public ``profile``
    that must not carry ``email`` or ``phone``. Only presence
    counts, like ``json_path_exists``: a key whose value is
    ``null``, ``0``, ``false``, or ``""`` is still present
    and fails, extra unlisted keys on the object are fine,
    and the values themselves are not checked. An empty
    ``keys`` list passes on a present object: there is
    nothing forbidden to be present, like
    ``json_path_not_type_any``. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.result`` and
    ``results[0]`` both work, and the root path ``$`` checks
    the whole document. An output that is not valid JSON
    fails with a score of 0.0 rather than passing, a missing
    key or index fails the same way, and a value at the
    path that is not an object — a list, a string, a
    number, a bool, or ``null`` — fails too, even for an
    empty ``keys`` list: there is no object whose keys
    could be checked. A missing ``path``, a malformed path,
    or a missing or non-list ``keys``, or a non-string
    entry in it, is a scorer error, checked before the
    output is read, like ``json_path_keys_any``. The score
    is all-or-nothing and complements
    ``json_path_keys_any`` on a present object: 1.0 when no
    listed key is present, 0.0 otherwise, so on a
    single-key list the verdict and score are the negation
    of ``json_path_keys_any`` and of ``json_path_exists``
    on that key under the object — those consistency checks
    are pinned in the tests.
    """
    if not isinstance(keys, list):
        raise ValueError(
            "json_path_not_keys_any scorer requires a 'keys' list"
        )
    for key in keys:
        if not isinstance(key, str):
            raise ValueError(
                "json_path_not_keys_any scorer requires 'keys' "
                f"entries to be strings, got {key!r}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, dict):
        if extracted is None:
            actual = "null"
        elif isinstance(extracted, bool):
            actual = "bool"
        else:
            actual = type(extracted).__name__
        return (
            False,
            f"expected {path} to be an object, got {actual}",
            0.0,
        )
    present = [key for key in keys if key in extracted]
    if present:
        return (
            False,
            f"{path} has forbidden key {present[0]!r}, one of "
            + ", ".join(repr(key) for key in keys),
            0.0,
        )
    if not keys:
        return True, f"{path} has none of no listed keys", 1.0
    return (
        True,
        f"{path} has none of the keys: "
        + ", ".join(repr(key) for key in keys),
        1.0,
    )


def score_json_path_regex(
    output: str,
    path: str,
    pattern: Any,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON matches a regex.

    The regex counterpart of ``score_json_path``: where that scorer
    checks that the value at a path equals an expected value,
    ``json_path_regex`` checks that a string at a path matches a
    pattern — an agent that has to return an id shaped like
    ``USR-1234``, a status field that must read ``ok`` or ``done``,
    a timestamp in ISO form. The pattern matches anywhere in the
    string, like ``regex`` (``re.search``), so ``^USR-\\d+$`` anchors
    the whole value while ``\\d+`` only needs digits somewhere in
    it. The path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.result.id`` and ``items[0].name`` both work. An output that
    is not valid JSON fails with a score of 0.0, a missing key or
    index fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too, because
    only a string has text to match (a number ``42`` does not match
    ``^\\d+$``). A malformed path, a missing or non-string
    ``pattern``, or an invalid regex is a scorer error, like
    ``contains_regex``. With ``ignore_case``, the match is
    case-insensitive (``re.IGNORECASE``). The score is
    all-or-nothing, like ``regex``: 1.0 on a match, 0.0 otherwise.
    """
    if not isinstance(pattern, str):
        raise ValueError(
            "json_path_regex scorer requires a string 'pattern', "
            f"got {type(pattern).__name__}"
        )
    flags = re.IGNORECASE if ignore_case else 0
    try:
        compiled = re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    if compiled.search(extracted) is not None:
        return True, f"pattern {pattern!r} matched at {path}", 1.0
    return False, f"pattern {pattern!r} did not match at {path}", 0.0


def score_json_path_not_regex(
    output: str,
    path: str,
    patterns: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON matches none of the listed regexes.

    The not-regex counterpart of ``score_json_path_regex``: where that
    scorer checks that a string at a path matches a pattern, this one
    checks that a string at a path matches none of several patterns —
    an agent that has to return a message that must not look like an
    error code, a status field that must not read ``fail`` or
    ``error``, a summary that must not contain a forbidden token
    shape. The patterns match anywhere in the string, like
    ``regex_all`` (``re.search``), so ``^USR-\\d+$`` anchors the whole
    value while ``\\d+`` only needs digits somewhere in it. The path
    is the same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.result.id`` and
    ``items[0].name`` both work. An output that is not valid JSON
    fails with a score of 0.0, a missing key or index fails the same
    way, and a value at the path that is not a string — a number, a
    bool, null, an object — fails too, because only a string has text
    to match (a number ``42`` does not match ``^\\d+$``). An empty
    ``patterns`` list passes vacuously, like ``regex_all``: there is
    nothing forbidden to find. Partial credit like ``not_contains``:
    the score is the fraction of listed patterns that did not match,
    so a value that trips one of four forbidden patterns still earns
    most of its weight. A case only counts as passed when no listed
    pattern matched (score 1.0). Every pattern is compiled up front,
    so an invalid regex is a scorer error even when an earlier
    pattern already matched, and a non-string pattern is one too,
    like ``contains_regex``. A malformed path is a scorer error too.
    With ``ignore_case``, the match is case-insensitive
    (``re.IGNORECASE``).
    """
    flags = re.IGNORECASE if ignore_case else 0
    compiled = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "json_path_not_regex scorer requires string 'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            compiled.append((pattern, re.compile(pattern, flags)))
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    if not patterns:
        return True, f"no patterns matched at {path}", 1.0
    matched = [
        pattern for pattern, regex in compiled
        if regex.search(extracted) is not None
    ]
    score = (len(patterns) - len(matched)) / len(patterns)
    if not matched:
        return True, f"no patterns matched at {path}", 1.0
    return (
        False,
        "patterns matched at "
        f"{path}: " + ", ".join(repr(p) for p in matched),
        score,
    )

def score_json_path_contains(
    output: str,
    path: str,
    substring: Any,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON contains a substring.

    The substring counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_contains`` checks that a string at a path contains a
    substring — an agent that has to return a message mentioning
    ``"hello"``, a status field that must contain ``"ok"``, a summary
    that must name a term. The substring matches anywhere in the
    string, like ``contains`` (``in``), so ``"ell"`` matches
    ``"hello"``. The path is the same dotted language ``json_path``
    uses (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.message`` and ``items[0].name`` both work. An output that is
    not valid JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a string
    — a number, a bool, null, an object — fails too, because only a
    string has text to search (a number ``42`` does not contain
    ``"42"``). A malformed path, or a missing or non-string
    ``substring``, is a scorer error, like ``contains_regex``. With
    ``ignore_case``, both the substring and the value are
    case-folded before comparing, like ``contains``. The score is
    all-or-nothing, like ``contains``: 1.0 on a match, 0.0 otherwise.
    An empty substring passes vacuously: every string contains it.
    """
    if not isinstance(substring, str):
        raise ValueError(
            "json_path_contains scorer requires a string 'substring', "
            f"got {type(substring).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    if _fold(substring, ignore_case) in _fold(extracted, ignore_case):
        return True, f"substring {substring!r} found at {path}", 1.0
    return False, f"substring {substring!r} not found at {path}", 0.0


def score_json_path_not_contains(
    output: str,
    path: str,
    substrings: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON contains none of the substrings.

    The not-contains counterpart of ``score_json_path_contains``: where that
    scorer checks that a string at a path contains a substring, this one
    checks that a string at a path contains none of the listed substrings
    — an agent that has to return a message that must not say "as an AI",
    a status field that must not apologise, a summary that must not leak
    a forbidden token. The substrings match anywhere in the string, like
    ``not_contains`` (``in``), so ``"sorry"`` fails a value of "sorry
    about that". The path is the same dotted language ``json_path``
    uses (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.message`` and ``items[0].name`` both work. An output that is
    not valid JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a string
    — a number, a bool, null, an object — fails too, because only a
    string has text to search (a number ``42`` does not contain
    ``"42"``). A malformed path, or a missing or non-list
    ``substrings``, or a non-string element of it, is a scorer error,
    like ``contains_regex``. With ``ignore_case``, both the
    substrings and the value are case-folded before comparing, like
    ``not_contains``. Partial credit like ``not_contains``: the score
    is the fraction of listed substrings absent, so a value that
    slips in one of four forbidden phrases still earns most of its
    weight. An empty ``substrings`` list passes vacuously: there is
    nothing forbidden to find.
    """
    for substring in substrings:
        if not isinstance(substring, str):
            raise ValueError(
                "json_path_not_contains scorer requires string "
                "'substrings', "
                f"got {type(substring).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_contains(
        extracted, substrings, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_regex_any(
    output: str,
    path: str,
    patterns: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when at least one listed regex matches anywhere in the string at ``path``.

    The regex-any counterpart of ``score_json_path_regex``: where that
    scorer requires one pattern to match the string at a path, this
    one requires one of several patterns to match — an agent that has
    to return a status that may read ``ok`` or ``done``, a date field
    that may be ``2027-01-09`` or ``Jan 9``, a code field that may use
    either of two spellings. The patterns match anywhere in the
    string, like ``regex_any`` (``re.search``), so ``^USR-\\d+$``
    anchors the whole value while ``\\d+`` only needs digits
    somewhere in it. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.result.id`` and ``items[0].name`` both work. An
    output that is not valid JSON fails with a score of 0.0, a missing
    key or index fails the same way, and a value at the path that is
    not a string — a number, a bool, null, an object — fails too,
    because only a string has text to match (a number ``42`` does not
    match ``^\\d+$``). An empty ``patterns`` list fails, like
    ``regex_any``: no listed pattern can match. Every pattern is
    compiled up front, so an invalid regex is a scorer error even
    when an earlier pattern already matched, and a non-string pattern
    is one too, like ``contains_regex``. A malformed path is a scorer
    error too. With ``ignore_case``, the match is case-insensitive
    (``re.IGNORECASE``). The score is all-or-nothing, like
    ``regex_any``: 1.0 on a match, 0.0 otherwise.
    """
    flags = re.IGNORECASE if ignore_case else 0
    compiled = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "json_path_regex_any scorer requires string 'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            compiled.append((pattern, re.compile(pattern, flags)))
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    for pattern, regex in compiled:
        if regex.search(extracted) is not None:
            return True, f"pattern {pattern!r} matched at {path}", 1.0
    return (
        False,
        "none of the patterns matched at "
        f"{path}: " + ", ".join(repr(p) for p in patterns),
        0.0,
    )


def score_json_path_regex_all(
    output: str,
    path: str,
    patterns: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when every listed regex matches anywhere in the string at ``path``.

    The regex-all counterpart of ``score_json_path_regex``: where that
    scorer requires one pattern to match the string at a path, this
    one requires every listed pattern to match — an agent that has to
    return a status that reads ``ok`` and carries a date, a summary
    that has to name a term and cite a number, a code field that has
    to use a required import and a required call. The patterns match
    anywhere in the string, like ``regex_all`` (``re.search``), so
    ``^USR-\\d+$`` anchors the whole value while ``\\d+`` only needs
    digits somewhere in it. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.result.id`` and ``items[0].name`` both work. An
    output that is not valid JSON fails with a score of 0.0, a missing
    key or index fails the same way, and a value at the path that is
    not a string — a number, a bool, null, an object — fails too,
    because only a string has text to match (a number ``42`` does not
    match ``^\\d+$``). An empty ``patterns`` list passes vacuously,
    like ``regex_all``: there is nothing required to be present.
    Partial credit like ``regex_all``: the score is the fraction of
    listed patterns that matched, so a value that matches two of
    three patterns still earns most of its weight. A case only counts
    as passed when every pattern matched (score 1.0). Every pattern
    is compiled up front, so an invalid regex is a scorer error even
    when an earlier pattern already failed to match, and a non-string
    pattern is one too, like ``contains_regex``. A malformed path is
    a scorer error too. With ``ignore_case``, the match is
    case-insensitive (``re.IGNORECASE``).
    """
    flags = re.IGNORECASE if ignore_case else 0
    compiled = []
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "json_path_regex_all scorer requires string 'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            compiled.append((pattern, re.compile(pattern, flags)))
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    if not patterns:
        return True, f"all patterns matched at {path}", 1.0
    missing = [
        pattern for pattern, regex in compiled
        if regex.search(extracted) is None
    ]
    score = (len(patterns) - len(missing)) / len(patterns)
    if not missing:
        return True, f"all patterns matched at {path}", 1.0
    return (
        False,
        "patterns did not match at "
        f"{path}: " + ", ".join(repr(p) for p in missing),
        score,
    )


def score_json_path_not_regex_all(
    output: str,
    path: str,
    patterns: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when not every listed regex matches anywhere in the
    string at ``path``.

    The not-all counterpart of ``score_json_path_regex_all``:
    where that scorer checks that every listed pattern matches
    a string at a path, this one checks that they do not all
    match — an agent whose message must not combine every
    forbidden shape, a summary that must not carry both a date
    and a verdict pattern, a code field that must not use both
    a required import and a required call. It is weaker than
    ``json_path_not_regex``, which requires none of the listed
    patterns to match: here a value matching some but not all
    of them still passes. It delegates to ``regex_all`` on the
    extracted string and negates the verdict, so the patterns
    match anywhere in the value (``re.search``), like
    ``json_path_regex_all``. An empty ``patterns`` list fails,
    because ``regex_all`` passes it vacuously — there is no
    listed pattern the value can fail to match. The path is
    the same dotted language ``json_path`` uses (optional
    ``$`` prefix, ``[n]`` array indices), so ``$.message``
    and ``items[0].name`` both work. An output that is not
    valid JSON fails with a score of 0.0 rather than passing,
    a missing key or index fails the same way, and a value at
    the path that is not a string — a number, a bool, null,
    an object — fails too, because only a string has text to
    match, so a number ``42`` is not cleared of matching
    ``^\\d+$`` even though its string form would; on those
    inputs this is not a bare negation of
    ``json_path_regex_all``, which also fails them. Every
    pattern is compiled up front, so an invalid regex is a
    scorer error even when an earlier pattern already failed
    to match, and a non-string pattern is one too, like
    ``contains_regex``. A malformed path is a scorer error
    too. The score is all-or-nothing: 1.0 when at least one
    listed pattern does not match, 0.0 when every one does,
    with no partial credit mirroring the fraction
    ``json_path_regex_all`` matched. With ``ignore_case``,
    the match is case-insensitive (``re.IGNORECASE``). On a
    string value the pass verdict negates
    ``json_path_regex_all`` — that consistency check is
    pinned in the tests.
    """
    flags = re.IGNORECASE if ignore_case else 0
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "json_path_not_regex_all scorer requires string "
                "'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    all_matched, detail, _ = score_regex_all(
        extracted, patterns, ignore_case
    )
    if all_matched:
        return False, f"{detail} at {path}", 0.0
    return True, f"{detail} at {path}", 1.0


def score_json_path_not_regex_any(
    output: str,
    path: str,
    patterns: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when none of the listed regexes matches anywhere in
    the string at ``path``.

    The not-any counterpart of ``score_json_path_regex_any``:
    where that scorer checks that at least one listed pattern
    matches a string at a path, this one checks that none of
    them does — an agent whose message must not carry any
    forbidden shape, a status field that must not read as an
    error code or a retry marker, a summary that must not cite
    a date or a verdict pattern. It is stricter than
    ``json_path_not_regex_all``, which only requires that not
    every pattern matches: here a value matching even one of
    them fails. It delegates to ``regex_any`` on the extracted
    string and negates the verdict, so the patterns match
    anywhere in the value (``re.search``), like
    ``json_path_regex_any``. An empty ``patterns`` list passes
    vacuously, because ``regex_any`` fails it — there is no
    listed pattern the value can match. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.message`` and
    ``items[0].name`` both work. An output that is not valid
    JSON fails with a score of 0.0 rather than passing, a
    missing key or index fails the same way, and a value at
    the path that is not a string — a number, a bool, null,
    an object — fails too, because only a string has text to
    match, so a number ``42`` is not cleared of matching
    ``^\\d+$`` even though its string form would; on those
    inputs this is not a bare negation of
    ``json_path_regex_any``, which also fails them. Every
    pattern is compiled up front, so an invalid regex is a
    scorer error even when an earlier pattern already matched,
    and a non-string pattern is one too, like
    ``contains_regex``. A malformed path is a scorer error
    too. The score is all-or-nothing: 1.0 when no listed
    pattern matches, 0.0 when at least one does, with no
    partial credit for the fraction not matched the way
    ``json_path_not_regex`` gives. With ``ignore_case``, the
    match is case-insensitive (``re.IGNORECASE``). On a string
    value the pass verdict negates ``json_path_regex_any``
    and the score complements it — that consistency check is
    pinned in the tests.
    """
    flags = re.IGNORECASE if ignore_case else 0
    for pattern in patterns:
        if not isinstance(pattern, str):
            raise ValueError(
                "json_path_not_regex_any scorer requires string "
                "'patterns', "
                f"got {type(pattern).__name__}"
            )
        try:
            re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    any_matched, detail, _ = score_regex_any(
        extracted, patterns, ignore_case
    )
    if any_matched:
        return False, f"{detail} at {path}", 0.0
    return True, f"{detail} at {path}", 1.0


def score_json_path_one_of(
    output: str,
    path: str,
    values: list,
    tolerance: float = 0.0,
) -> tuple:
    """Pass when the value at ``path`` in the output JSON equals one of ``values``.

    The one-of counterpart of ``score_json_path``: where that scorer
    checks that the value at a path equals one expected value, this
    one checks that it equals any of a listed set — an agent that has
    to return a status that may read ``ok``, ``done``, or ``pending``,
    a verdict from a fixed vocabulary, a choice from a menu. The
    comparison is the same equality ``json_path`` uses (numbers
    compare within an optional ``tolerance``; a bool is never equal
    to an int), so a value of ``42`` matches a listed ``42`` or
    ``42.0``, but a value of ``true`` never matches a listed ``1``.
    The path is the same dotted language ``json_path`` uses (optional
    ``$`` prefix, ``[n]`` array indices), so ``$.result.status`` and
    ``items[0].state`` both work. An output that is not valid JSON
    fails with a score of 0.0, and a missing key or index fails the
    same way. An empty ``values`` list fails, like ``regex_any``: no
    listed value can match. A malformed path, a missing or non-list
    ``values``, or a non-numeric, negative, NaN, or infinite
    ``tolerance`` is a scorer error. The score is all-or-nothing,
    like ``json_path``: 1.0 on a match, 0.0 otherwise.
    """
    tolerance = _validate_tolerance(tolerance, "json_path_one_of")
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    for expected in values:
        if _values_equal(extracted, expected, tolerance):
            return True, f"{path} is one of {values!r}", 1.0
    return (
        False,
        f"expected {path} to be one of {values!r}, got {extracted!r}",
        0.0,
    )


def score_json_path_not_one_of(
    output: str,
    path: str,
    values: list,
    tolerance: float = 0.0,
) -> tuple:
    """Pass when the value at ``path`` in the output JSON equals none of ``values``.

    The not-one-of counterpart of ``score_json_path_one_of``: where
    that scorer checks that the value at a path equals any of a
    listed set, this one checks that it equals none of them — an
    agent that must not return a forbidden status, a verdict outside
    a banned vocabulary, a choice off a denylist. The comparison is
    the same equality ``json_path`` uses (numbers compare within an
    optional ``tolerance``; a bool is never equal to an int), so a
    value of ``42`` matches a listed ``42`` or ``42.0``, but a value
    of ``true`` never matches a listed ``1``. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix, ``[n]``
    array indices), so ``$.result.status`` and ``items[0].state``
    both work. An output that is not valid JSON fails with a score
    of 0.0, and a missing key or index fails the same way. An empty
    ``values`` list passes vacuously, like ``not_contains`` and
    ``not_regex``: there is nothing forbidden to match. A malformed
    path, a missing or non-list ``values``, or a non-numeric,
    negative, NaN, or infinite ``tolerance`` is a scorer error. The
    score is all-or-nothing, like ``json_path_one_of``: 1.0 when the
    value is none of the listed values, 0.0 otherwise. Against
    the bare string it agrees with ``not_one_of`` the same way
    — that consistency check is pinned in the tests.
    """
    tolerance = _validate_tolerance(tolerance, "json_path_not_one_of")
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    for expected in values:
        if _values_equal(extracted, expected, tolerance):
            return (
                False,
                f"expected {path} to be none of {values!r}, "
                f"got {extracted!r}",
                0.0,
            )
    return True, f"{path} is none of {values!r}", 1.0


def score_json_path_starts_with(
    output: str,
    path: str,
    prefix: Any,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON starts with a prefix.

    The starts-with counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_starts_with`` checks that a string at a path opens
    with a fixed lead-in — an agent that has to return a message
    starting with "The answer is", a status field that must open
    with "ok:", a summary that must lead with a term. It compares
    the stripped value against the stripped prefix, like
    ``starts_with``, so leading whitespace in the value does not
    fail the case. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.message`` and ``items[0].name`` both work. An
    output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the path
    that is not a string — a number, a bool, null, an object —
    fails too, because only a string has text to match, so a number
    ``42`` does not start with ``"4"`` even though its string form
    would. A malformed path, or a missing or non-string ``prefix``,
    is a scorer error, like ``contains_regex``. With
    ``ignore_case``, the comparison is case-insensitive, like
    ``starts_with``. It gives partial credit like ``starts_with``:
    the score is the fraction of the prefix the value matches from
    the start, so a value that gets the first few words right still
    earns part of its weight. An empty prefix passes vacuously:
    every string starts with it.
    """
    if not isinstance(prefix, str):
        raise ValueError(
            "json_path_starts_with scorer requires a string 'prefix', "
            f"got {type(prefix).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_starts_with(extracted, prefix, ignore_case)
    return passed, f"{detail} at {path}", score


def score_json_path_starts_with_any(
    output: str,
    path: str,
    prefixes: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON starts
    with at least one listed prefix.

    The starts-with-any counterpart of ``score_json_path`` and
    the JSON-path counterpart of ``score_starts_with_any``:
    where ``json_path_starts_with`` checks that a string at a
    path opens with one fixed lead-in,
    ``json_path_starts_with_any`` checks that it opens with any
    of a few accepted lead-ins — an agent that has to return a
    message starting with "The answer is" or "Answer:", a
    greeting field that may open "Hello" or "Hi", a status
    field that may lead with "ok:" or "done:". It delegates to
    ``starts_with_any`` on the extracted string, so surrounding
    whitespace is ignored on both sides, like ``starts_with``,
    and an empty (or whitespace-only) prefix in the list passes
    vacuously, because every string starts with it. An empty
    ``prefixes`` list fails: no listed prefix can match, like
    ``starts_with_any`` on an empty list. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.message`` and
    ``items[0].name`` both work. An output that is not valid
    JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too,
    because only a string has text to match, so a number ``42``
    does not start with ``"4"`` even though its string form
    would. A malformed path, or a missing or non-list
    ``prefixes``, or a non-string element of it, is a scorer
    error, like ``json_path_contains_any``. It gives partial
    credit like ``starts_with_any``: the score is the best
    prefix match fraction (the largest fraction of a listed
    prefix the value matches from the start), so a value that
    nearly opens with one of the accepted lead-ins still earns
    part of its weight; a case only counts as passed when some
    prefix matches in full (score 1.0). With ``ignore_case``,
    the comparison is case-insensitive, like
    ``starts_with_any``; the detail still shows the prefixes
    as written in the spec. The same string scored the same
    way agrees with ``starts_with_any`` on the bare string,
    and on a single prefix it agrees with
    ``json_path_starts_with`` — those consistency checks are
    pinned in the tests.
    """
    for prefix in prefixes:
        if not isinstance(prefix, str):
            raise ValueError(
                "json_path_starts_with_any scorer requires string "
                "'prefixes', "
                f"got {type(prefix).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_starts_with_any(
        extracted, prefixes, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_ends_with(
    output: str,
    path: str,
    suffix: Any,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON ends with a suffix.

    The ends-with counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_ends_with`` checks that a string at a path closes
    with a fixed sign-off — an agent that has to return a message
    ending with "is 42", a status field that must close with ": ok",
    a summary that must end with a term. It compares the stripped
    value against the stripped suffix, like ``ends_with``, so
    trailing whitespace in the value does not fail the case. The
    path is the same dotted language ``json_path`` uses (optional
    ``$`` prefix, ``[n]`` array indices), so ``$.message`` and
    ``items[0].name`` both work. An output that is not valid JSON
    fails with a score of 0.0, a missing key or index fails the same
    way, and a value at the path that is not a string — a number, a
    bool, null, an object — fails too, because only a string has
    text to match, so a number ``42`` does not end with ``"2"``
    even though its string form would. A malformed path, or a
    missing or non-string ``suffix``, is a scorer error, like
    ``contains_regex``. With ``ignore_case``, the comparison is
    case-insensitive, like ``ends_with``. It gives partial credit
    like ``ends_with``: the score is the fraction of the suffix the
    value matches from the end, so a value that gets the last few
    words right still earns part of its weight. An empty suffix
    passes vacuously: every string ends with it.
    """
    if not isinstance(suffix, str):
        raise ValueError(
            "json_path_ends_with scorer requires a string 'suffix', "
            f"got {type(suffix).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_ends_with(extracted, suffix, ignore_case)
    return passed, f"{detail} at {path}", score


def score_json_path_ends_with_any(
    output: str,
    path: str,
    suffixes: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON ends
    with at least one listed suffix.

    The ends-with-any counterpart of ``score_json_path`` and
    the JSON-path counterpart of ``score_ends_with_any`` and
    the mirror of ``score_json_path_starts_with_any``: where
    ``json_path_ends_with`` checks that a string at a path
    closes with one fixed sign-off,
    ``json_path_ends_with_any`` checks that it closes with any
    of a few accepted sign-offs — an agent that has to return a
    message ending with "is 42" or "Thank you", a farewell
    field that may close "goodbye" or "bye", a status field
    that may end ": ok" or ": done". It delegates to
    ``ends_with_any`` on the extracted string, so surrounding
    whitespace is ignored on both sides, like ``ends_with``,
    and an empty (or whitespace-only) suffix in the list passes
    vacuously, because every string ends with it. An empty
    ``suffixes`` list fails: no listed suffix can match, like
    ``ends_with_any`` on an empty list. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.message`` and
    ``items[0].name`` both work. An output that is not valid
    JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too,
    because only a string has text to match, so a number ``42``
    does not end with ``"2"`` even though its string form
    would. A malformed path, or a missing or non-list
    ``suffixes``, or a non-string element of it, is a scorer
    error, like ``json_path_contains_any``. It gives partial
    credit like ``ends_with_any``: the score is the best
    suffix match fraction (the largest fraction of a listed
    suffix the value matches from the end), so a value that
    nearly closes with one of the accepted sign-offs still earns
    part of its weight; a case only counts as passed when some
    suffix matches in full (score 1.0). With ``ignore_case``,
    the comparison is case-insensitive, like
    ``ends_with_any``; the detail still shows the suffixes
    as written in the spec. The same string scored the same
    way agrees with ``ends_with_any`` on the bare string,
    and on a single suffix it agrees with
    ``json_path_ends_with`` — those consistency checks are
    pinned in the tests.
    """
    for suffix in suffixes:
        if not isinstance(suffix, str):
            raise ValueError(
                "json_path_ends_with_any scorer requires string "
                "'suffixes', "
                f"got {type(suffix).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_ends_with_any(
        extracted, suffixes, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_fuzzy(
    output: str,
    path: str,
    expected: Any,
    threshold: float = 0.8,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON is close
    enough to an expected string.

    The fuzzy counterpart of ``score_json_path``: where that scorer
    checks that the value at a path equals an expected value,
    ``json_path_fuzzy`` checks that a string at a path is similar
    enough to an expected string — an agent that has to return a
    message rephrasing "hello world", a summary that should read
    close to a reference answer, a title that may differ by a word.
    Similarity is :class:`difflib.SequenceMatcher`'s ratio on the
    stripped strings, like ``fuzzy`` — deterministic, standard
    library only, no model — and the case passes when the ratio
    reaches ``threshold`` (default 0.8), which must be in [0, 1].
    The path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so ``$.message``
    and ``items[0].name`` both work. An output that is not valid
    JSON fails with a score of 0.0, a missing key or index fails the
    same way, and a value at the path that is not a string — a
    number, a bool, null, an object — fails too, because only a
    string has text to compare, so a number ``42`` is not similar
    to ``"42"`` even though its string form would be. A malformed
    path, a missing or non-string ``expected``, a non-numeric
    ``threshold``, or a ``threshold`` outside [0, 1] is a scorer
    error, like ``contains_regex``. With ``ignore_case``, both
    strings are case-folded before the ratio is computed, like
    ``fuzzy``. It gives partial credit like ``fuzzy``: the score is
    the ratio itself, so a near miss still earns most of its weight.
    An exact match is a ratio of 1.0; an empty ``expected`` only
    matches an empty value at the path.
    """
    if not isinstance(expected, str):
        raise ValueError(
            "json_path_fuzzy scorer requires a string 'expected', "
            f"got {type(expected).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_fuzzy(extracted, expected, threshold, ignore_case)
    return passed, f"{detail} at {path}", score


def score_json_path_levenshtein(
    output: str,
    path: str,
    expected: Any,
    threshold: float = 0.8,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON is close
    enough to an expected string, measured by edit distance.

    The levenshtein counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_levenshtein`` checks that a string at a path is
    close enough to an expected string — an agent that has to return
    a code snippet with at most a one-character typo, a command with
    a misspelled flag, a short answer where a single wrong letter
    should hurt more than it would in a paragraph. Similarity is
    ``1 - distance / max_len``, where ``distance`` is the
    Levenshtein edit distance and ``max_len`` is the longer of the
    two stripped strings, like ``levenshtein`` — deterministic,
    standard library only, no model — and the case passes when the
    similarity reaches ``threshold`` (default 0.8), which must be
    in [0, 1]. The path is the same dotted language ``json_path``
    uses (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.message`` and ``items[0].name`` both work. An output that
    is not valid JSON fails with a score of 0.0, a missing key or
    index fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too, because
    only a string has text to compare, so a number ``42`` is not
    close to ``"42"`` even though its string form would be. A
    malformed path, a missing or non-string ``expected``, a
    non-numeric ``threshold``, or a ``threshold`` outside [0, 1] is
    a scorer error, like ``contains_regex``. With ``ignore_case``,
    both strings are case-folded before the distance is computed,
    like ``levenshtein``. It gives partial credit like
    ``levenshtein``: the score is the similarity itself, so a near
    miss still earns most of its weight. An exact match is a
    similarity of 1.0; two empty strings match at 1.0, and an empty
    string against a non-empty one scores 0.0.
    """
    if not isinstance(expected, str):
        raise ValueError(
            "json_path_levenshtein scorer requires a string 'expected', "
            f"got {type(expected).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_levenshtein(
        extracted, expected, threshold, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_word_count(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    bounded number of words.

    The word-count counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_word_count`` checks that a string at a path has a
    bounded word count — an agent that has to return a summary of 10
    to 50 words, a title that must stay under 12 words, a reply
    that must be at least a sentence. Words are the
    whitespace-separated tokens of the stripped value, like
    ``word_count``, so punctuation stays attached to its word and
    runs of whitespace count as one separator. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix, ``[n]``
    array indices), so ``$.summary`` and ``items[0].title`` both
    work. At least one bound is required, and a missing bound is
    unbounded on that side, so ``{\"min\": 10}`` only sets a floor and
    ``{\"max\": 50}`` only sets a ceiling; bounds are non-negative
    integers, since a word count is a whole number. An output that
    is not valid JSON fails with a score of 0.0, a missing key or
    index fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too, because
    only a string has words to count, so a number ``42`` has no word
    count even though its string form would be one word. A malformed
    path is a scorer error. It gives partial credit like
    ``word_count``: below the minimum the score is ``n / min`` (0
    when the value has no words), above the maximum it falls
    linearly to 0 at twice the maximum, so a value just outside the
    range still earns most of its weight and one wildly outside
    earns nothing. A maximum of 0 gives no partial credit above it:
    any word scores 0.0. Case is irrelevant to counting words, so
    there is no ``ignore_case`` option, like ``word_count``. A
    non-integer or negative bound, ``min`` above ``max``, or neither
    bound given is a scorer error. The same string scored the same
    way agrees with ``word_count`` on the bare string — that
    consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_word_count scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_word_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_word_count(extracted, minimum, maximum)
    return passed, f"{detail} at {path}", score


def score_json_path_not_word_count(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    number of words outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_word_count``: where that scorer checks that
    a string at a path has a bounded word count, this one checks
    that it does not — a summary that must come in either terse
    or thorough rather than mid-length, a title that must not
    settle into a set word-count band, a reply that must fall
    under or over a word range rather than inside it. Words are
    counted the same way ``json_path_word_count`` counts them:
    the whitespace-separated tokens of the stripped value, so
    punctuation stays attached to its word and runs of
    whitespace count as one separator. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 10}`` passes only below ten words and
    ``{"max": 50}`` passes only above fifty; bounds are
    non-negative integers, since a word count is a whole number.
    A ``min`` of 0 always fails on a string value, because
    ``json_path_word_count`` passes it for every word count: no
    word count can fall below zero. An output that is not valid
    JSON fails with a score of 0.0 rather than passing, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an
    object — fails too, because only a string has words to
    count, so a number ``42`` has no word count even though its
    string form would be one word; on those inputs this is not
    a bare negation of ``json_path_word_count``, which also
    fails them. The score is all-or-nothing, complementing
    ``json_path_word_count`` on a string value: 1.0 when the
    count falls outside the band, 0.0 when it falls inside,
    where ``json_path_word_count`` gives partial credit on the
    approach to the band. Case is irrelevant to counting words,
    so there is no ``ignore_case`` option, like
    ``json_path_word_count``. A missing ``path``, a malformed
    path, a non-integer or negative bound, ``min`` above
    ``max``, or neither bound given is a scorer error. On a
    string value the pass verdict negates
    ``json_path_word_count`` on the same path and bounds, and
    the same string scored the same way agrees with
    ``not_word_count`` on the bare string — both consistency
    checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_word_count scorer requires at least one "
            "of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_word_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_word_count(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_unique_words(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    bounded number of distinct words.

    The unique-words counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_unique_words`` checks that a string at a path uses
    a bounded vocabulary — an agent that has to return a summary
    of at least five different terms, a list of tags that must not
    repeat itself, a reply that must stay lexically varied. Words
    are the whitespace-separated tokens of the stripped value, like
    ``unique_words``, so punctuation stays attached to its word and
    runs of whitespace count as one separator, and distinctness is
    by exact token, so ``"hello,"`` and ``"hello"`` are different
    words. The path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.summary`` and ``items[0].title`` both work. At least one
    bound is required, and a missing bound is unbounded on that
    side, so ``{"min": 5}`` only sets a floor and ``{"max": 20}``
    only sets a ceiling; bounds are non-negative integers, since a
    distinct-word count is a whole number. An output that is not
    valid JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too, because
    only a string has words to count, so a number ``42`` has no
    distinct-word count even though its string form would be one
    word. A malformed path is a scorer error. It gives partial
    credit like ``unique_words``: below the minimum the score is
    ``n / min`` (0 when the value has no words), above the maximum
    it falls linearly to 0 at twice the maximum, so a value just
    outside the range still earns most of its weight and one wildly
    outside earns nothing. A maximum of 0 gives no partial credit
    above it: any word scores 0.0. With ``ignore_case``, words are
    case-folded before deduping, so ``"The"`` and ``"the"`` count as
    one word; the detail still names the count, not the folded
    words. A non-integer or negative bound, ``min`` above ``max``,
    or neither bound given is a scorer error. The same string
    scored the same way agrees with ``unique_words`` on the bare
    string — that consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_unique_words scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_unique_words scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_unique_words(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_unique_words(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    number of distinct words outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_unique_words``: where that scorer checks
    that a string at a path uses a bounded vocabulary, this one
    checks that it does not — a summary that must stay either
    terse in vocabulary or richly varied rather than settle into
    a set band, a list of tags that must not use a middling
    number of different terms, a reply that must fall under or
    over a distinct-word range rather than inside it. Words are
    counted the same way ``json_path_unique_words`` counts them:
    the whitespace-separated tokens of the stripped value,
    distinctness by exact token, so ``"hello,"`` and ``"hello"``
    are different words and repeats count once. The path is the
    same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 5}`` passes only below five distinct words and
    ``{"max": 20}`` passes only above twenty; bounds are
    non-negative integers, since a distinct-word count is a
    whole number. A ``min`` of 0 always fails on a string value,
    because ``json_path_unique_words`` passes it for every
    distinct-word count: no count can fall below zero. An output
    that is not valid JSON fails with a score of 0.0 rather than
    passing, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a bool,
    null, an object — fails too, because only a string has words
    to count, so a number ``42`` has no distinct-word count even
    though its string form would be one word; on those inputs
    this is not a bare negation of ``json_path_unique_words``,
    which also fails them. The score is all-or-nothing,
    complementing ``json_path_unique_words`` on a string value:
    1.0 when the count falls outside the band, 0.0 when it falls
    inside, where ``json_path_unique_words`` gives partial
    credit on the approach to the band. With ``ignore_case``,
    words are case-folded before deduping like
    ``json_path_unique_words``, so ``"The"`` and ``"the"`` count
    as one word; the detail still names the count, not the
    folded words. A missing ``path``, a malformed path, a
    non-integer or negative bound, ``min`` above ``max``,
    neither bound given, or a non-boolean ``ignore_case`` is a
    scorer error. On a string value the pass verdict negates
    ``json_path_unique_words`` on the same path, bounds, and
    ``ignore_case``, and the same string scored the same way
    agrees with ``not_unique_words`` on the bare string — both
    consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_unique_words scorer requires at least "
            "one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_unique_words scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_unique_words(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_sentence_count(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    bounded number of sentences.

    The sentence-count counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_sentence_count`` checks that a string at a path has
    a bounded sentence count — an agent that has to return a summary
    of at least two sentences, a reply that must fit in one
    sentence, an answer that must not ramble on for a paragraph.
    Sentences are the non-empty segments of the stripped value split
    on runs of terminal punctuation (``.``, ``!``, ``?``), like
    ``sentence_count``, so an unterminated trailing sentence still
    counts — ``"Hello world"`` is one sentence, ``"Hello. World."``
    is two — and repeated punctuation (``"Wait... Really?"``) is one
    terminator, not three. The split is deliberately naive: it knows
    nothing about abbreviations, so ``"Mr. Smith went home."``
    counts as two sentences. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both work. At
    least one bound is required, and a missing bound is unbounded on
    that side, so ``{"min": 2}`` only sets a floor and ``{"max": 5}``
    only sets a ceiling; bounds are non-negative integers, since a
    sentence count is a whole number. An output that is not valid
    JSON fails with a score of 0.0, a missing key or index fails the
    same way, and a value at the path that is not a string — a
    number, a bool, null, an object — fails too, because only a
    string has sentences to count, so a number ``42`` has no
    sentence count even though its string form would be one word.
    A malformed path is a scorer error. It gives partial credit like
    ``sentence_count``: below the minimum the score is ``n / min``
    (0 when the value has no sentences), above the maximum it falls
    linearly to 0 at twice the maximum, so a value just outside the
    range still earns most of its weight and one wildly outside
    earns nothing. A maximum of 0 gives no partial credit above it:
    any sentence scores 0.0. Case is irrelevant to counting
    sentences, so there is no ``ignore_case`` option, like
    ``sentence_count``. A non-integer or negative bound, ``min``
    above ``max``, or neither bound given is a scorer error. The
    same string scored the same way agrees with ``sentence_count``
    on the bare string — that consistency check is pinned in the
    tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_sentence_count scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_sentence_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_sentence_count(extracted, minimum, maximum)
    return passed, f"{detail} at {path}", score


def score_json_path_not_sentence_count(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    number of sentences outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_sentence_count``: where that scorer checks
    that a string at a path has a bounded number of sentences,
    this one checks that it does not — a summary that must come
    in either a single sentence or a fuller explanation rather
    than a set sentence-count band, a reply that must not settle
    into a middling number of sentences, an answer that must
    fall under or over a sentence range rather than inside it.
    Sentences are counted the same way
    ``json_path_sentence_count`` counts them: the non-empty
    segments of the stripped value split on runs of terminal
    punctuation (``.``, ``!``, ``?``), so an unterminated
    trailing sentence still counts — ``"Hello world"`` is one
    sentence, ``"Hello. World."`` is two — and repeated
    punctuation (``"Wait... Really?"``) is one terminator, not
    three. The split is deliberately naive: it knows nothing
    about abbreviations, so ``"Mr. Smith went home."`` counts
    as two sentences. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both work.
    At least one bound is required, and a missing bound is
    unbounded on that side, so ``{"min": 2}`` passes only below
    two sentences and ``{"max": 5}`` passes only above five;
    bounds are non-negative integers, since a sentence count is
    a whole number. A ``min`` of 0 always fails on a string
    value, because ``json_path_sentence_count`` passes it for
    every sentence count: no count can fall below zero. An
    output that is not valid JSON fails with a score of 0.0
    rather than passing, a missing key or index fails the same
    way, and a value at the path that is not a string — a
    number, a bool, null, an object — fails too, because only a
    string has sentences to count, so a number ``42`` has no
    sentence count even though its string form would be one
    word; on those inputs this is not a bare negation of
    ``json_path_sentence_count``, which also fails them. The
    score is all-or-nothing, complementing
    ``json_path_sentence_count`` on a string value: 1.0 when
    the count falls outside the band, 0.0 when it falls inside,
    where ``json_path_sentence_count`` gives partial credit on
    the approach to the band. Case is irrelevant to counting
    sentences, so there is no ``ignore_case`` option, like
    ``json_path_sentence_count``. A missing ``path``, a
    malformed path, a non-integer or negative bound, ``min``
    above ``max``, or neither bound given is a scorer error. On
    a string value the pass verdict negates
    ``json_path_sentence_count`` on the same path and bounds,
    and the same string scored the same way agrees with
    ``not_sentence_count`` on the bare string — both
    consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_sentence_count scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_sentence_count scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_sentence_count(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_avg_sentence_length(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has an
    average words per sentence in a bounded range.

    The average-length counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_avg_sentence_length`` checks that a string at a path
    has sentences of a bounded average length — an agent that has
    to return a summary whose sentences stay short and punchy, a
    reply that must not ramble in long sentences, an answer that
    must read at a steady pace. Sentences are split exactly like
    ``sentence_count`` (see :func:`_split_sentences`), and words
    are the whitespace-separated tokens of each sentence, counted
    the same way ``word_count`` counts words — so a token glued to
    its neighbour by punctuation with no space between them still
    counts inside its own sentence (``"one...two"`` is two
    one-word sentences, not one word in two sentences). The split
    inherits ``sentence_count``'s naive abbreviation behaviour:
    ``"Mr. Smith went home."`` counts as two sentences. The path
    is the same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is required,
    and a missing bound is unbounded on that side, so ``{"min": 8}``
    only sets a floor and ``{"max": 25}`` only sets a ceiling;
    bounds are non-negative integers, since a word count per
    sentence is a whole number. An output that is not valid JSON
    fails with a score of 0.0, a missing key or index fails the
    same way, and a value at the path that is not a string — a
    number, a bool, null, an object — fails too, because only a
    string has sentences to measure, so a number ``42`` has no
    average sentence length even though its string form would be
    one word. A malformed path is a scorer error. It gives partial
    credit like ``avg_sentence_length``: below the minimum the
    score is ``avg / min``, above the maximum it falls linearly to
    0 at twice the maximum, so a value just outside the range still
    earns most of its weight and one wildly outside earns nothing.
    A maximum of 0 gives no partial credit above it: any sentence
    scores 0.0. A value with no sentences has no average to
    measure: it scores 0.0 unless the minimum is 0 (or there is no
    minimum), in which case an average of 0 is in range and it
    passes. Case is irrelevant to counting words and sentences, so
    there is no ``ignore_case`` option, like
    ``avg_sentence_length``. A non-integer or negative bound,
    ``min`` above ``max``, or neither bound given is a scorer
    error. The same string scored the same way agrees with
    ``avg_sentence_length`` on the bare string — that consistency
    check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_avg_sentence_length scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_avg_sentence_length scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_avg_sentence_length(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_avg_sentence_length(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has an
    average words per sentence outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_avg_sentence_length``: where that scorer
    checks that a string at a path has sentences of a bounded
    average length, this one checks that it does not — a summary
    that must read either in short punches or in long flowing
    sentences rather than settle into a middling pace, a reply
    that must fall under or over an average-length band rather
    than inside it. The average is measured the same way
    ``json_path_avg_sentence_length`` measures it: sentences are
    split exactly like ``sentence_count`` (see
    :func:`_split_sentences`), and words are the
    whitespace-separated tokens of each sentence, counted the
    same way ``word_count`` counts words — so a token glued to
    its neighbour by punctuation with no space between them
    still counts inside its own sentence (``"one...two"`` is
    two one-word sentences, not one word in two sentences). The
    split inherits ``sentence_count``'s naive abbreviation
    behaviour: ``"Mr. Smith went home."`` counts as two
    sentences. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both
    work. At least one bound is required, and a missing bound
    is unbounded on that side, so ``{"min": 8}`` passes only
    below that average and ``{"max": 25}`` passes only above
    it; bounds are non-negative integers, since a word count
    per sentence is a whole number. A ``min`` of 0 with no
    ``max`` always fails on a string value, because
    ``json_path_avg_sentence_length`` passes it for every
    average: no average can fall below zero. A value with no
    sentences has an average of 0 for this check, so it passes
    only when that falls below a positive ``min``, negating
    ``json_path_avg_sentence_length`` there too. An output that
    is not valid JSON fails with a score of 0.0 rather than
    passing, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a bool,
    null, an object — fails too, because only a string has
    sentences to measure, so a number ``42`` has no average
    sentence length even though its string form would be one
    word; on those inputs this is not a bare negation of
    ``json_path_avg_sentence_length``, which also fails them.
    The score is all-or-nothing, complementing
    ``json_path_avg_sentence_length`` on a string value: 1.0
    when the average falls outside the band, 0.0 when it falls
    inside, where ``json_path_avg_sentence_length`` gives
    partial credit on the approach to the band. Case is
    irrelevant to counting words and sentences, so there is no
    ``ignore_case`` option, like
    ``json_path_avg_sentence_length``. A missing ``path``, a
    malformed path, a non-integer or negative bound, ``min``
    above ``max``, or neither bound given is a scorer error.
    On a string value the pass verdict negates
    ``json_path_avg_sentence_length`` on the same path and
    bounds, and the same string scored the same way agrees
    with ``not_avg_sentence_length`` on the bare string — both
    consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_avg_sentence_length scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_avg_sentence_length scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_avg_sentence_length(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_sentence_length_variance(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    sentence-length variance in a bounded range.

    The variance counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_sentence_length_variance`` checks that a string at
    a path has sentences whose lengths vary by a bounded amount —
    an agent that has to return a summary whose sentences stay a
    steady length, a reply that must mix short punches with longer
    ones, an answer that must not drone on at one fixed length. The
    variance is the population variance of the per-sentence word
    counts, like ``sentence_length_variance``, so a single sentence
    always has a variance of 0 and two sentences of 2 and 4 words
    have a variance of 1.0. Sentences are split exactly like
    ``sentence_count`` (see :func:`_split_sentences`), and words
    are the whitespace-separated tokens of each sentence, counted
    the same way ``word_count`` counts words — so a token glued to
    its neighbour by punctuation with no space between them still
    counts inside its own sentence (``"one...two"`` is two
    one-word sentences, not one word in two sentences). The split
    inherits ``sentence_count``'s naive abbreviation behaviour:
    ``"Mr. Smith went home."`` counts as two sentences. The path
    is the same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is required,
    and a missing bound is unbounded on that side, so ``{"min": 1}``
    only sets a floor and ``{"max": 4}`` only sets a ceiling;
    bounds are non-negative numbers — a variance is a squared word
    count, so it can be fractional and is never negative. An output
    that is not valid JSON fails with a score of 0.0, a missing key
    or index fails the same way, and a value at the path that is
    not a string — a number, a bool, null, an object — fails too,
    because only a string has sentences to measure, so a number
    ``42`` has no sentence-length variance even though its string
    form would be one word. A malformed path is a scorer error. It
    gives partial credit like ``sentence_length_variance``: below
    the minimum the score is ``variance / min``, above the maximum
    it falls linearly to 0 at twice the maximum, so a value just
    outside the range still earns most of its weight and one wildly
    outside earns nothing. A maximum of 0 gives no partial credit
    above it: any variation in sentence length scores 0.0 — though
    a single sentence, whose variance is 0, still passes. A value
    with no sentences has no variance to measure: it scores 0.0
    unless the minimum is 0 (or there is no minimum), in which case
    a variance of 0 is in range and it passes. Case is irrelevant
    to counting words and sentences, so there is no ``ignore_case``
    option, like ``sentence_length_variance``. A non-number or
    negative bound, ``min`` above ``max``, or neither bound given
    is a scorer error. The same string scored the same way agrees
    with ``sentence_length_variance`` on the bare string — that
    consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_sentence_length_variance scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_sentence_length_variance scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_sentence_length_variance(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score

def score_json_path_not_sentence_length_variance(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    sentence-length variance outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_sentence_length_variance``: where that
    scorer checks that a string at a path has sentences whose
    lengths vary by a bounded amount, this one checks that it
    does not — a summary that must read either at a steady
    length or with wide swings rather than settle into a
    middling spread, a reply that must fall under or over a
    variance band rather than inside it. The variance is
    measured the same way
    ``json_path_sentence_length_variance`` measures it: the
    population variance of the per-sentence word counts, so a
    single sentence always has a variance of 0 and two
    sentences of 2 and 4 words have a variance of 1.0.
    Sentences are split exactly like ``sentence_count`` (see
    :func:`_split_sentences`), and words are the
    whitespace-separated tokens of each sentence, counted the
    same way ``word_count`` counts words — so a token glued to
    its neighbour by punctuation with no space between them
    still counts inside its own sentence (``"one...two"`` is
    two one-word sentences, not one word in two sentences).
    The split inherits ``sentence_count``'s naive abbreviation
    behaviour: ``"Mr. Smith went home."`` counts as two
    sentences. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both
    work. At least one bound is required, and a missing bound
    is unbounded on that side, so ``{"min": 1}`` passes only
    below that variance and ``{"max": 4}`` passes only above
    it; bounds are non-negative numbers — a variance is a
    squared word count, so it can be fractional and is never
    negative. A ``min`` of 0 with no ``max`` always fails on
    a string value, because
    ``json_path_sentence_length_variance`` passes it for every
    variance: no variance can fall below zero. A value with
    no sentences has a variance of 0 for this check, so it
    passes only when that falls below a positive ``min``,
    negating ``json_path_sentence_length_variance`` there
    too. An output that is not valid JSON fails with a score
    of 0.0 rather than passing, a missing key or index fails
    the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too,
    because only a string has sentences to measure, so a
    number ``42`` has no sentence-length variance even though
    its string form would be one word; on those inputs this
    is not a bare negation of
    ``json_path_sentence_length_variance``, which also fails
    them. The score is all-or-nothing, complementing
    ``json_path_sentence_length_variance`` on a string value:
    1.0 when the variance falls outside the band, 0.0 when it
    falls inside, where
    ``json_path_sentence_length_variance`` gives partial
    credit on the approach to the band. Case is irrelevant to
    counting words and sentences, so there is no
    ``ignore_case`` option, like
    ``json_path_sentence_length_variance``. A missing
    ``path``, a malformed path, a non-numeric, non-finite,
    boolean, or negative bound, ``min`` above ``max``, or
    neither bound given is a scorer error. On a string value
    the pass verdict negates
    ``json_path_sentence_length_variance`` on the same path
    and bounds, and the same string scored the same way
    agrees with ``not_sentence_length_variance`` on the bare
    string — both consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_sentence_length_variance scorer requires "
            "at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_sentence_length_variance scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_sentence_length_variance(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_avg_word_length(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has an
    average word length in a bounded range.

    The average-word-length counterpart of ``score_json_path``:
    where that scorer checks that the value at a path equals an
    expected value, ``json_path_avg_word_length`` checks that a
    string at a path has words of a bounded average length — an
    agent that has to return a summary whose words stay short and
    plain, a reply that must not lean on long jargon, an answer
    that must not read like a thesaurus. Words are the
    whitespace-separated tokens of the stripped value, counted the
    same way ``word_count`` counts words, and a word's length is
    its character count with punctuation attached, like
    ``avg_word_length``, so ``"hello,"`` is 6 characters, not 5 —
    the tokenization is deliberately naive, it knows nothing about
    punctuation, the same limit ``unique_words`` has. The average
    is the total character count divided by the word count, so
    ``"hello world"`` averages 5.0. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix, ``[n]``
    array indices), so ``$.summary`` and ``items[0].title`` both
    work. At least one bound is required, and a missing bound is
    unbounded on that side, so ``{"min": 4}`` only sets a floor and
    ``{"max": 8}`` only sets a ceiling; bounds are non-negative
    numbers — an average word length is a mean of character counts,
    so it can be fractional and is never negative. An output that
    is not valid JSON fails with a score of 0.0, a missing key or
    index fails the same way, and a value at the path that is not
    a string — a number, a bool, null, an object — fails too,
    because only a string has words to measure, so a number ``42``
    has no average word length even though its string form would be
    one word. A malformed path is a scorer error. It gives partial
    credit like ``avg_word_length``: below the minimum the score is
    ``avg / min``, above the maximum it falls linearly to 0 at
    twice the maximum, so a value just outside the range still
    earns most of its weight and one wildly outside earns nothing.
    A maximum of 0 gives no partial credit above it: any word
    scores 0.0. A value with no words has no average to measure:
    it scores 0.0 unless the minimum is 0 (or there is no minimum),
    in which case an average of 0 is in range and it passes. Case
    is irrelevant to counting word lengths, so there is no
    ``ignore_case`` option, like ``avg_word_length``. A non-number
    or negative bound, ``min`` above ``max``, or neither bound
    given is a scorer error. The same string scored the same way
    agrees with ``avg_word_length`` on the bare string — that
    consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_avg_word_length scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_avg_word_length scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_avg_word_length(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_avg_word_length(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has an
    average word length outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_avg_word_length``: where that scorer checks
    that a string at a path has words of a bounded average
    length, this one checks that it does not — a summary that
    must read either short and plain or long and technical
    rather than settle into a middling length, a reply that
    must fall under or over an average-length band rather than
    inside it. The average is measured the same way
    ``json_path_avg_word_length`` measures it: words are the
    whitespace-separated tokens of the stripped value, counted
    the same way ``word_count`` counts words, and a word's
    length is its character count with punctuation attached,
    like ``avg_word_length``, so ``"hello,"`` is 6 characters,
    not 5 — the tokenization is deliberately naive, it knows
    nothing about punctuation, the same limit ``unique_words``
    has. The average is the total character count divided by
    the word count, so ``"hello world"`` averages 5.0. The
    path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.summary`` and ``items[0].title`` both work. At least
    one bound is required, and a missing bound is unbounded on
    that side, so ``{"min": 4}`` passes only below that
    average and ``{"max": 8}`` passes only above it; bounds
    are non-negative numbers — an average word length is a
    mean of character counts, so it can be fractional and is
    never negative. A ``min`` of 0 with no ``max`` always
    fails on a string value, because
    ``json_path_avg_word_length`` passes it for every average:
    no average can fall below zero. A value with no words has
    an average of 0 for this check, so it passes only when
    that falls below a positive ``min``, negating
    ``json_path_avg_word_length`` there too. An output that is
    not valid JSON fails with a score of 0.0 rather than
    passing, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a
    bool, null, an object — fails too, because only a string
    has words to measure, so a number ``42`` has no average
    word length even though its string form would be one
    word; on those inputs this is not a bare negation of
    ``json_path_avg_word_length``, which also fails them. The
    score is all-or-nothing, complementing
    ``json_path_avg_word_length`` on a string value: 1.0 when
    the average falls outside the band, 0.0 when it falls
    inside, where ``json_path_avg_word_length`` gives partial
    credit on the approach to the band. Case is irrelevant to
    counting word lengths, so there is no ``ignore_case``
    option, like ``json_path_avg_word_length``. A missing
    ``path``, a malformed path, a non-numeric, non-finite,
    boolean, or negative bound, ``min`` above ``max``, or
    neither bound given is a scorer error. On a string value
    the pass verdict negates ``json_path_avg_word_length`` on
    the same path and bounds, and the same string scored the
    same way agrees with ``not_avg_word_length`` on the bare
    string — both consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_avg_word_length scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_avg_word_length scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_avg_word_length(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_word_length_variance(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    word-length variance in a bounded range.

    The word-length-variance counterpart of ``score_json_path``:
    where that scorer checks that the value at a path equals an
    expected value, ``json_path_word_length_variance`` checks that
    a string at a path has word lengths that vary by a bounded
    amount — an agent that has to return a summary whose words stay
    a steady length, a reply that must mix short words with longer
    ones, an answer that must not drone on in words of one fixed
    length. The variance is the population variance of the
    per-word character counts (the mean of the squared deviations
    from the mean length), like ``word_length_variance``, so a
    single word always has a variance of 0 and words of 1 and 3
    characters have a variance of 1.0. Words are the
    whitespace-separated tokens of the stripped value, counted the
    same way ``word_count`` counts words, and a word's length is
    its character count with punctuation attached, like
    ``word_length_variance``, so ``"hello,"`` is 6 characters, not
    5 — the tokenization is deliberately naive, it knows nothing
    about punctuation, the same limit ``unique_words`` has. The
    path is the same dotted language ``json_path`` uses (optional
    ``$`` prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is required,
    and a missing bound is unbounded on that side, so ``{"min": 1}``
    only sets a floor and ``{"max": 9}`` only sets a ceiling;
    bounds are non-negative numbers — a variance is a squared
    character count, so it can be fractional and is never negative.
    An output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an object —
    fails too, because only a string has words to measure, so a
    number ``42`` has no word-length variance even though its
    string form would be one word. A malformed path is a scorer
    error. It gives partial credit like ``word_length_variance``:
    below the minimum the score is ``variance / min``, above the
    maximum it falls linearly to 0 at twice the maximum, so a value
    just outside the range still earns most of its weight and one
    wildly outside earns nothing. A maximum of 0 gives no partial
    credit above it: any variation in word length scores 0.0 —
    though a single word, whose variance is 0, still passes. A
    value with no words has no variance to measure: it scores 0.0
    unless the minimum is 0 (or there is no minimum), in which
    case a variance of 0 is in range and it passes. Case is
    irrelevant to counting word lengths, so there is no
    ``ignore_case`` option, like ``word_length_variance``. A
    non-number or negative bound, ``min`` above ``max``, or neither
    bound given is a scorer error. The same string scored the same
    way agrees with ``word_length_variance`` on the bare string —
    that consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_word_length_variance scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_word_length_variance scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_word_length_variance(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_word_length_variance(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    word-length variance outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_word_length_variance``: where that scorer
    checks that a string at a path has word lengths that vary
    by a bounded amount, this one checks that it does not — a
    summary that must read either at a steady word length or
    with wide swings rather than settle into a middling
    spread, a reply that must fall under or over a variance
    band rather than inside it. The variance is measured the
    same way ``json_path_word_length_variance`` measures it:
    the population variance of the per-word character counts
    (the mean of the squared deviations from the mean
    length), like ``word_length_variance``, so a single word
    always has a variance of 0 and words of 1 and 3
    characters have a variance of 1.0. Words are the
    whitespace-separated tokens of the stripped value, counted
    the same way ``word_count`` counts words, and a word's
    length is its character count with punctuation attached,
    like ``word_length_variance``, so ``"hello,"`` is 6
    characters, not 5 — the tokenization is deliberately
    naive, it knows nothing about punctuation, the same limit
    ``unique_words`` has. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both
    work. At least one bound is required, and a missing bound
    is unbounded on that side, so ``{"min": 1}`` passes only
    below that variance and ``{"max": 9}`` passes only above
    it; bounds are non-negative numbers — a variance is a
    squared character count, so it can be fractional and is
    never negative. A ``min`` of 0 with no ``max`` always
    fails on a string value, because
    ``json_path_word_length_variance`` passes it for every
    variance: no variance can fall below zero. A value with
    no words has a variance of 0 for this check, so it passes
    only when that falls below a positive ``min``, negating
    ``json_path_word_length_variance`` there too. An output
    that is not valid JSON fails with a score of 0.0 rather
    than passing, a missing key or index fails the same way,
    and a value at the path that is not a string — a number,
    a bool, null, an object — fails too, because only a
    string has words to measure, so a number ``42`` has no
    word-length variance even though its string form would be
    one word; on those inputs this is not a bare negation of
    ``json_path_word_length_variance``, which also fails
    them. The score is all-or-nothing, complementing
    ``json_path_word_length_variance`` on a string value: 1.0
    when the variance falls outside the band, 0.0 when it
    falls inside, where ``json_path_word_length_variance``
    gives partial credit on the approach to the band. Case is
    irrelevant to counting word lengths, so there is no
    ``ignore_case`` option, like
    ``json_path_word_length_variance``. A missing ``path``, a
    malformed path, a non-numeric, non-finite, boolean, or
    negative bound, ``min`` above ``max``, or neither bound
    given is a scorer error. On a string value the pass
    verdict negates ``json_path_word_length_variance`` on the
    same path and bounds, and the same string scored the same
    way agrees with ``not_word_length_variance`` on the bare
    string — both consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_word_length_variance scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_word_length_variance scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_word_length_variance(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_readability(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    Flesch reading ease in a bounded range.

    The readability counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_readability`` checks that a string at a path reads
    at a bounded level — an agent that has to return a summary that
    stays plain and readable, a reply that must not read like a
    legal contract, an answer that has to read at a school level.
    Reading ease is the Flesch formula, like ``readability``, so
    it can fall below 0 for dense text or above 100 for very simple
    text, and the bounds are plain numbers, not confined to
    [0, 100] — a negative minimum is allowed. Sentences are split
    exactly like ``sentence_count``, words are the
    whitespace-separated tokens of each sentence, and syllables are
    counted by the naive heuristic in :func:`_count_syllables`,
    like ``readability``, so the same naive abbreviation behaviour
    is inherited and ``"Mr. Smith went home."`` counts as two
    sentences. The path is the same dotted language ``json_path``
    uses (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.summary`` and ``items[0].title`` both work. At least one
    bound is required, and a missing bound is unbounded on that
    side, so ``{"min": 60}`` only sets a floor and ``{"max": 90}``
    only sets a ceiling. An output that is not valid JSON fails
    with a score of 0.0, a missing key or index fails the same way,
    and a value at the path that is not a string — a number, a
    bool, null, an object — fails too, because only a string has
    words to measure, so a number ``42`` has no reading ease even
    though its string form would be one word. A malformed path is
    a scorer error. It gives partial credit like ``readability``:
    below the minimum the score is ``value / min`` (clamped at 0,
    since a reading ease can be negative), above the maximum it
    falls linearly to 0 at twice the maximum, so a value just
    outside the range still earns most of its weight and one wildly
    outside earns nothing. A maximum of 0 gives no partial credit
    above it: any readable text scores 0.0 — though a value with
    no words, whose ease is 0, still passes. A minimum at or below
    0 gives no partial credit below it either — there is no linear
    scale from 0 down to a non-positive floor. A value with no
    words has no readability to measure: it scores 0.0 unless the
    minimum is 0 (or there is no minimum), in which case an ease of
    0 is in range and it passes. Case is irrelevant to counting
    words, sentences, and syllables, so there is no
    ``ignore_case`` option, like ``readability``. A non-number or
    non-finite bound, ``min`` above ``max``, or neither bound given
    is a scorer error. The same string scored the same way agrees
    with ``readability`` on the bare string — that consistency
    check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_readability scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_readability scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_readability(extracted, minimum, maximum)
    return passed, f"{detail} at {path}", score



def score_json_path_not_readability(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    Flesch reading ease outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_readability``: where that scorer checks
    that a string at a path reads at a bounded level, this one
    checks that it does not — a summary that must read either
    very plainly or very densely rather than settle into a
    middling register, a reply that must fall under or over a
    reading-ease band rather than inside it. Reading ease is
    measured the same way ``json_path_readability`` measures
    it: the Flesch formula ``206.835 - 1.015 * (words /
    sentences) - 84.6 * (syllables / words)``, like
    ``readability``, higher is easier, and it can fall below 0
    for dense text or above 100 for very simple text, so the
    bounds are plain numbers, not confined to [0, 100], and
    may be negative. Sentences are split exactly like
    ``sentence_count``, words are the whitespace-separated
    tokens of each sentence, and syllables are counted by the
    naive heuristic in :func:`_count_syllables` — the same
    naive abbreviation behaviour is inherited, so
    ``"Mr. Smith went home."`` counts as two sentences. The
    path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.summary`` and ``items[0].title`` both work. At least
    one bound is required, and a missing bound is unbounded
    on that side, so ``{"min": 60}`` passes only below that
    reading ease and ``{"max": 90}`` passes only above it. A
    value with no words has a reading ease of 0 for this
    check, so it passes exactly when 0 falls outside the
    band, negating ``json_path_readability`` there too. An
    output that is not valid JSON fails with a score of 0.0
    rather than passing, a missing key or index fails the
    same way, and a value at the path that is not a string —
    a number, a bool, null, an object — fails too, because
    only a string has words to measure, so a number ``42``
    has no reading ease even though its string form would be
    one word; on those inputs this is not a bare negation of
    ``json_path_readability``, which also fails them. The
    score is all-or-nothing, complementing
    ``json_path_readability`` on a string value: 1.0 when the
    reading ease falls outside the band, 0.0 when it falls
    inside, where ``json_path_readability`` gives partial
    credit on the approach to the band. Case is irrelevant to
    counting words, sentences, and syllables, so there is no
    ``ignore_case`` option, like ``json_path_readability``. A
    missing ``path``, a malformed path, a non-numeric,
    non-finite, or boolean bound, ``min`` above ``max``, or
    neither bound given is a scorer error. On a string value
    the pass verdict negates ``json_path_readability`` on the
    same path and bounds, and the same string scored the same
    way agrees with ``not_readability`` on the bare string —
    both consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_readability scorer requires at least "
            "one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_readability scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_readability(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_syllable_count(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    bounded number of syllables.

    The syllable-count counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_syllable_count`` checks that a string at a path has a
    bounded syllable count — an agent that has to return a summary of
    a spoken length, a reply that must fit in a breath, an answer
    that must not drone on in long words. Syllables are counted with
    the same naive heuristic ``syllable_count`` uses
    (:func:`_count_syllables`): a syllable is a run of vowel letters,
    a silent trailing ``e`` does not count unless it is the word's
    only vowel, and a trailing ``le`` after a consonant is its own
    syllable — so ``"cake"`` is one syllable, ``"table"`` is two, and
    ``"beautiful"`` is three. Words are the whitespace-separated
    tokens of the stripped value, like ``syllable_count``, and a token
    with no letters at all (``"42"``) has no syllables, so a
    number-heavy value can have fewer syllables than words. The path
    is the same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is required, and
    a missing bound is unbounded on that side, so ``{"min": 5}`` only
    sets a floor and ``{"max": 20}`` only sets a ceiling; bounds are
    non-negative integers, since a syllable count is a whole number.
    An output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the path
    that is not a string — a number, a bool, null, an object — fails
    too, because only a string has syllables to count, so a number
    ``42`` has no syllable count even though its string form would be
    one word. A malformed path is a scorer error. It gives partial
    credit like ``syllable_count``: below the minimum the score is
    ``n / min`` (0 when the value has no syllables), above the maximum
    it falls linearly to 0 at twice the maximum, so a value just
    outside the range still earns most of its weight and one wildly
    outside earns nothing. A maximum of 0 gives no partial credit
    above it: any syllable scores 0.0. Case is irrelevant to counting
    syllables, so there is no ``ignore_case`` option, like
    ``syllable_count``. A non-integer or negative bound, ``min``
    above ``max``, or neither bound given is a scorer error. The same
    string scored the same way agrees with ``syllable_count`` on the
    bare string — that consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_syllable_count scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_syllable_count scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_syllable_count(extracted, minimum, maximum)
    return passed, f"{detail} at {path}", score


def score_json_path_not_syllable_count(
    output: str,
    path: str,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    syllable count outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_syllable_count``: where that scorer checks
    that a string at a path has a bounded syllable count, this
    one checks that it does not — a summary that must come in
    either terse or thorough in spoken length rather than
    mid-length, a reply that must not settle into a set
    syllable-count band, an answer that must fall under or over
    a syllable range rather than inside it. Syllables are
    counted the same way ``json_path_syllable_count`` counts
    them, with the same naive heuristic ``syllable_count`` uses
    (:func:`_count_syllables`): a syllable is a run of vowel
    letters, a silent trailing ``e`` does not count unless it
    is the word's only vowel, and a trailing ``le`` after a
    consonant is its own syllable — so ``"cake"`` is one
    syllable, ``"table"`` is two, and ``"beautiful"`` is three.
    Words are the whitespace-separated tokens of the stripped
    value, like ``syllable_count``, and a token with no letters
    at all (``"42"``) has no syllables, so a number-heavy value
    can have fewer syllables than words. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 5}`` passes only below five syllables and
    ``{"max": 20}`` passes only above twenty; bounds are
    non-negative integers, since a syllable count is a whole
    number. A ``min`` of 0 always fails, because
    ``json_path_syllable_count`` passes it for every string
    value: no syllable count can fall below zero. A value with
    no words has no syllables, so it passes exactly when 0
    falls outside the band, negating
    ``json_path_syllable_count`` there too. An output that is
    not valid JSON fails with a score of 0.0 rather than
    passing, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a bool,
    null, an object — fails too, because only a string has
    syllables to count, so a number ``42`` has no syllable
    count even though its string form would be one word; on
    those inputs this is not a bare negation of
    ``json_path_syllable_count``, which also fails them. The
    score is all-or-nothing, complementing
    ``json_path_syllable_count`` on a string value: 1.0 when
    the count falls outside the band, 0.0 when it falls inside,
    where ``json_path_syllable_count`` gives partial credit on
    the approach to the band. Case is irrelevant to counting
    syllables, so there is no ``ignore_case`` option, like
    ``json_path_syllable_count``. A missing ``path``, a
    malformed path, a non-integer, negative, or boolean bound,
    ``min`` above ``max``, or neither bound given is a scorer
    error. On a string value the pass verdict negates
    ``json_path_syllable_count`` on the same path and bounds,
    and the same string scored the same way agrees with
    ``not_syllable_count`` on the bare string — both
    consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_syllable_count scorer requires at least "
            "one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_syllable_count scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_syllable_count(
        extracted, minimum, maximum
    )
    return passed, f"{detail} at {path}", score


def score_json_path_type_token_ratio(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    type-token ratio in a bounded range.

    The type-token-ratio counterpart of ``score_json_path``: where
    that scorer checks that the value at a path equals an expected
    value, ``json_path_type_token_ratio`` checks that a string at a
    path stays lexically varied — an agent that has to return a
    summary that does not loop on one phrase, a reply that must
    keep its vocabulary fresh, an answer that must not repeat the
    same few words. The ratio is the distinct-word count divided
    by the total word count, like ``type_token_ratio``, so 1.0
    means every word is different and a low ratio means the value
    repeats itself — a ratio of 0.5 on ten words is five distinct
    words used twice each. Words are the whitespace-separated
    tokens of the stripped value, counted the same way
    ``word_count`` counts words, and distinctness is by exact
    token like ``unique_words``, so ``"hello,"`` and ``"hello"``
    are different words — the tokenization is deliberately naive,
    it knows nothing about punctuation. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is required,
    and a missing bound is unbounded on that side, so
    ``{"min": 0.5}`` only sets a floor and ``{"max": 0.9}`` only
    sets a ceiling, and bounds must lie in [0, 1] because a ratio
    is a fraction of the value's words. An output that is not
    valid JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too,
    because only a string has words to measure, so a number
    ``42`` has no type-token ratio even though its string form
    would be one word. A malformed path is a scorer error. It
    gives partial credit like ``type_token_ratio``: below the
    minimum the score is ``ratio / min``, above the maximum it
    falls linearly to 0 at twice the maximum, so a value just
    outside the range still earns most of its weight and one
    wildly outside earns nothing. A maximum of 0 gives no partial
    credit above it: any word scores 0.0. A value with no words
    has no ratio to measure: it scores 0.0 unless the minimum is
    0 (or there is no minimum), in which case a ratio of 0 is in
    range and it passes. With ``ignore_case``, words are
    case-folded before deduping, so ``"The"`` and ``"the"`` count
    as one word; the detail still names the ratio, not the folded
    words. A non-number bound, a bound outside [0, 1], ``min``
    above ``max``, or neither bound given is a scorer error. The
    same string scored the same way agrees with
    ``type_token_ratio`` on the bare string — that consistency
    check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_type_token_ratio scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_type_token_ratio scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_type_token_ratio(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_type_token_ratio(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    type-token ratio outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_type_token_ratio``: where that scorer checks
    that a string at a path stays lexically varied within a
    bounded range, this one checks that it does not — a summary
    that must either repeat a tight vocabulary or range widely
    rather than settle into a middling diversity, a reply that
    must fall under or over a type-token-ratio band rather than
    inside it. The ratio is measured the same way
    ``json_path_type_token_ratio`` measures it, like
    ``type_token_ratio``: the distinct-word count divided by the
    total word count, so 1.0 means every word is different and a
    low ratio means the value repeats itself — a ratio of 0.5 on
    ten words is five distinct words used twice each. Words are
    the whitespace-separated tokens of the stripped value,
    counted the same way ``word_count`` counts words, and
    distinctness is by exact token like ``unique_words``, so
    ``"hello,"`` and ``"hello"`` are different words — the
    tokenization is deliberately naive, it knows nothing about
    punctuation. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both work.
    At least one bound is required, and a missing bound is
    unbounded on that side, so ``{"min": 0.5}`` passes only below
    that ratio and ``{"max": 0.9}`` passes only above it; bounds
    must lie in [0, 1] because a ratio is a fraction of the
    value's words. A ``min`` of 0 with no ``max``, or a ``max``
    of 1 with no ``min``, always fails, because
    ``json_path_type_token_ratio`` passes it for every string
    value: no ratio can fall below zero or above one. A value
    with no words has a ratio of 0 for this check, so it passes
    only when that falls below a positive ``min``, negating
    ``json_path_type_token_ratio`` there too. An output that is
    not valid JSON fails with a score of 0.0 rather than
    passing, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a bool,
    null, an object — fails too, because only a string has words
    to measure, so a number ``42`` has no type-token ratio even
    though its string form would be one word; on those inputs
    this is not a bare negation of
    ``json_path_type_token_ratio``, which also fails them. The
    score is all-or-nothing, complementing
    ``json_path_type_token_ratio`` on a string value: 1.0 when
    the ratio falls outside the band, 0.0 when it falls inside,
    where ``json_path_type_token_ratio`` gives partial credit on
    the approach to the band. With ``ignore_case``, words are
    case-folded before deduping, so ``"The"`` and ``"the"`` count
    as one word, like ``json_path_type_token_ratio``; the detail
    still names the ratio, not the folded words. A missing
    ``path``, a malformed path, a non-numeric, non-finite, or
    boolean bound, a bound outside [0, 1], ``min`` above
    ``max``, neither bound given, or a non-boolean
    ``ignore_case`` is a scorer error. On a string value the
    pass verdict negates ``json_path_type_token_ratio`` on the
    same path and bounds, and the same string scored the same
    way agrees with ``not_type_token_ratio`` on the bare string
    — both consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_type_token_ratio scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_type_token_ratio scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_type_token_ratio(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_hapax_ratio(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    hapax ratio in a bounded range.

    The hapax-ratio counterpart of ``score_json_path``: where
    that scorer checks that the value at a path equals an expected
    value, ``json_path_hapax_ratio`` checks that a string at a
    path does not lean on a few words over and over — an agent
    that has to return a summary that keeps saying something new,
    a reply that must not loop on one phrase, an answer that must
    not repeat the same few words. The ratio is the count of
    words used exactly once divided by the total word count, like
    ``hapax_ratio``, so 1.0 means no word is repeated and a low
    ratio means the value leans on a few words — a ratio of 0.5
    on four words is two words used once each. Words are the
    whitespace-separated tokens of the stripped value, counted
    the same way ``word_count`` counts words, and distinctness
    is by exact token like ``unique_words``, so ``"hello,"`` and
    ``"hello"`` are different words — the tokenization is
    deliberately naive, it knows nothing about punctuation. The
    path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.summary`` and ``items[0].title`` both work. At least one
    bound is required, and a missing bound is unbounded on that
    side, so ``{"min": 0.5}`` only sets a floor and ``{"max":
    0.9}`` only sets a ceiling, and bounds must lie in [0, 1]
    because a ratio is a fraction of the value's words. An
    output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an object
    — fails too, because only a string has words to measure, so
    a number ``42`` has no hapax ratio even though its string
    form would be one word. A malformed path is a scorer error.
    It gives partial credit like ``hapax_ratio``: below the
    minimum the score is ``ratio / min``, above the maximum it
    falls linearly to 0 at twice the maximum, so a value just
    outside the range still earns most of its weight and one
    wildly outside earns nothing. A maximum of 0 gives no partial
    credit above it: any word scores 0.0. A value with no words
    has no ratio to measure: it scores 0.0 unless the minimum is
    0 (or there is no minimum), in which case a ratio of 0 is in
    range and it passes. With ``ignore_case``, words are
    case-folded before counting, so ``"The"`` and ``"the"`` count
    as one word used twice, not two words used once; the detail
    still names the ratio, not the folded words. A non-number
    bound, a bound outside [0, 1], ``min`` above ``max``, or
    neither bound given is a scorer error. The same string
    scored the same way agrees with ``hapax_ratio`` on the bare
    string — that consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_hapax_ratio scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_hapax_ratio scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_hapax_ratio(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_hapax_ratio(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    hapax ratio outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_hapax_ratio``: where that scorer checks
    that a string at a path does not lean on a few words over
    and over within a bounded range, this one checks that it
    does not stay in that range — a summary that must either
    lean on a tight repeated vocabulary or use almost every
    word once rather than settle into a middling hapax share,
    a reply that must fall under or over a hapax-ratio band
    rather than inside it. The ratio is measured the same way
    ``json_path_hapax_ratio`` measures it, like
    ``hapax_ratio``: the count of words used exactly once
    divided by the total word count, so 1.0 means no word is
    repeated and a low ratio means the value leans on a few
    words — a ratio of 0.5 on four words is two words used
    once each. Words are the whitespace-separated tokens of
    the stripped value, counted the same way ``word_count``
    counts words, and distinctness is by exact token like
    ``unique_words``, so ``"hello,"`` and ``"hello"`` are
    different words — the tokenization is deliberately naive,
    it knows nothing about punctuation. The path is the same
    dotted language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is
    required, and a missing bound is unbounded on that side,
    so ``{"min": 0.5}`` passes only below that ratio and
    ``{"max": 0.9}`` passes only above it; bounds must lie in
    [0, 1] because a ratio is a fraction of the value's words.
    A ``min`` of 0 with no ``max``, or a ``max`` of 1 with no
    ``min``, always fails, because
    ``json_path_hapax_ratio`` passes it for every string
    value: no ratio can fall below zero or above one. A value
    with no words has a ratio of 0 for this check, so it passes
    only when that falls below a positive ``min``, negating
    ``json_path_hapax_ratio`` there too. An output that is
    not valid JSON fails with a score of 0.0 rather than
    passing, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a bool,
    null, an object — fails too, because only a string has
    words to measure, so a number ``42`` has no hapax ratio
    even though its string form would be one word; on those
    inputs this is not a bare negation of
    ``json_path_hapax_ratio``, which also fails them. The
    score is all-or-nothing, complementing
    ``json_path_hapax_ratio`` on a string value: 1.0 when the
    ratio falls outside the band, 0.0 when it falls inside,
    where ``json_path_hapax_ratio`` gives partial credit on
    the approach to the band. With ``ignore_case``, words are
    case-folded before counting, so ``"The"`` and ``"the"``
    count as one word used twice, not two words used once,
    like ``json_path_hapax_ratio``; the detail still names
    the ratio, not the folded words. A missing ``path``, a
    malformed path, a non-numeric, non-finite, or boolean
    bound, a bound outside [0, 1], ``min`` above ``max``,
    neither bound given, or a non-boolean ``ignore_case`` is
    a scorer error. On a string value the pass verdict negates
    ``json_path_hapax_ratio`` on the same path and bounds, and
    the same string scored the same way agrees with
    ``not_hapax_ratio`` on the bare string — both consistency
    checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_hapax_ratio scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_hapax_ratio scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_hapax_ratio(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_stopword_ratio(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    stopword ratio in a bounded range.

    The stopword-ratio counterpart of ``score_json_path``: where
    that scorer checks that the value at a path equals an expected
    value, ``json_path_stopword_ratio`` checks that a string at a
    path stays information-dense — an agent that has to return a
    summary that must not be padded with function words, a reply
    that must read like natural language rather than a keyword
    list, an answer whose filler must stay under a ceiling. The
    ratio is the count of words in the built-in English stopword
    list (``STOPWORDS``) divided by the total word count, like
    ``stopword_ratio``, so 1.0 means the value is nothing but
    function words and a low ratio means it is dense with content
    words — a ratio of 0.5 on six words is three stopwords. Words
    are the whitespace-separated tokens of the stripped value,
    counted the same way ``word_count`` counts words, and a word
    is a stopword by exact token like ``unique_words``, so
    ``"the,"`` and ``"the"`` are different words and only the
    second is a stopword — the tokenization is deliberately naive,
    it knows nothing about punctuation. The list itself is
    lowercase, so without ``ignore_case`` a capitalised ``"The"``
    at the start of a sentence is not a stopword; with
    ``ignore_case`` words are case-folded before comparing, so it
    is. The path is the same dotted language ``json_path`` uses
    (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.summary`` and ``items[0].title`` both work. At least one
    bound is required, and a missing bound is unbounded on that
    side, so ``{"min": 0.1}`` only sets a floor and ``{"max":
    0.4}`` only sets a ceiling, and bounds must lie in [0, 1]
    because a ratio is a fraction of the value's words. An
    output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an object
    — fails too, because only a string has words to measure, so
    a number ``42`` has no stopword ratio even though its string
    form would be one word. A malformed path is a scorer error.
    It gives partial credit like ``stopword_ratio``: below the
    minimum the score is ``ratio / min``, above the maximum it
    falls linearly to 0 at twice the maximum, so a value just
    outside the range still earns most of its weight and one
    wildly outside earns nothing. A maximum of 0 gives no partial
    credit above it: any stopword scores 0.0. A value with no
    words has no ratio to measure: it scores 0.0 unless the
    minimum is 0 (or there is no minimum), in which case a ratio
    of 0 is in range and it passes. A non-number bound, a bound
    outside [0, 1], ``min`` above ``max``, or neither bound given
    is a scorer error. The same string scored the same way agrees
    with ``stopword_ratio`` on the bare string — that consistency
    check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_stopword_ratio scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_stopword_ratio scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_stopword_ratio(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_stopword_ratio(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    stopword ratio outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_stopword_ratio``: where that scorer checks
    that a string at a path stays information-dense within a
    bounded range, this one checks that it does not stay in
    that range — a summary that must either stay
    information-dense with almost no filler or read naturally
    with plenty of function words rather than settle into a
    middling stopword share, a reply that must fall under or
    over a stopword-ratio band rather than inside it. The
    ratio is measured the same way
    ``json_path_stopword_ratio`` measures it, like
    ``stopword_ratio``: the count of words in the built-in
    English stopword list (``STOPWORDS``) divided by the total
    word count, so 1.0 means the value is nothing but function
    words and a low ratio means it is dense with content
    words — a ratio of 0.5 on six words is three stopwords.
    Words are the whitespace-separated tokens of the stripped
    value, counted the same way ``word_count`` counts words,
    and a word is a stopword by exact token like
    ``unique_words``, so ``"the,"`` and ``"the"`` are
    different words and only the second is a stopword — the
    tokenization is deliberately naive, it knows nothing about
    punctuation. The list itself is lowercase, so without
    ``ignore_case`` a capitalised ``"The"`` at the start of a
    sentence is not a stopword; with ``ignore_case`` words are
    case-folded before comparing, so it is, like
    ``json_path_stopword_ratio``; the detail still names the
    ratio, not the folded words. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is
    required, and a missing bound is unbounded on that side,
    so ``{"min": 0.1}`` passes only below that ratio and
    ``{"max": 0.4}`` passes only above it; bounds must lie in
    [0, 1] because a ratio is a fraction of the value's words.
    A ``min`` of 0 with no ``max``, or a ``max`` of 1 with no
    ``min``, always fails, because
    ``json_path_stopword_ratio`` passes it for every string
    value: no ratio can fall below zero or above one. A value
    with no words has a ratio of 0 for this check, so it passes
    only when that falls below a positive ``min``, negating
    ``json_path_stopword_ratio`` there too. An output that is
    not valid JSON fails with a score of 0.0 rather than
    passing, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a bool,
    null, an object — fails too, because only a string has
    words to measure, so a number ``42`` has no stopword ratio
    even though its string form would be one word; on those
    inputs this is not a bare negation of
    ``json_path_stopword_ratio``, which also fails them. The
    score is all-or-nothing, complementing
    ``json_path_stopword_ratio`` on a string value: 1.0 when
    the ratio falls outside the band, 0.0 when it falls
    inside, where ``json_path_stopword_ratio`` gives partial
    credit on the approach to the band. A missing ``path``, a
    malformed path, a non-numeric, non-finite, or boolean
    bound, a bound outside [0, 1], ``min`` above ``max``,
    neither bound given, or a non-boolean ``ignore_case`` is
    a scorer error. On a string value the pass verdict negates
    ``json_path_stopword_ratio`` on the same path and bounds,
    and the same string scored the same way agrees with
    ``not_stopword_ratio`` on the bare string — both
    consistency checks are pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_stopword_ratio scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_stopword_ratio scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_stopword_ratio(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_content_word_ratio(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    content word ratio in a bounded range.

    The content-word-ratio counterpart of ``score_json_path``:
    where that scorer checks that the value at a path equals an
    expected value, ``json_path_content_word_ratio`` checks that
    a string at a path stays information-dense — an agent that
    has to return a summary that must not be padded with
    function words, a reply that must read like natural language
    rather than a keyword list, an answer whose content must
    clear a floor. The ratio is the count of words not in the
    built-in English stopword list (``STOPWORDS``) divided by
    the total word count, like ``content_word_ratio``, so 1.0
    means the value is nothing but content words and a low
    ratio means it is padded with function words — the same
    fraction as ``1 - stopword_ratio`` — a ratio of 0.5 on six
    words is three content words. Words are the
    whitespace-separated tokens of the stripped value, counted
    the same way ``word_count`` counts words, and a word is a
    content word by exact token like ``unique_words``, so
    ``"the,"`` and ``"the"`` are different words and the first
    is a content word even though the second is a stopword —
    the tokenization is deliberately naive, it knows nothing
    about punctuation. The list itself is lowercase, so without
    ``ignore_case`` a capitalised ``"The"`` at the start of a
    sentence is a content word; with ``ignore_case`` words are
    case-folded before comparing, so it is a stopword. The path
    is the same dotted language ``json_path`` uses (optional
    ``$`` prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is
    required, and a missing bound is unbounded on that side, so
    ``{"min": 0.6}`` only sets a floor and ``{"max": 0.9}`` only
    sets a ceiling, and bounds must lie in [0, 1] because a
    ratio is a fraction of the value's words. An output that is
    not valid JSON fails with a score of 0.0, a missing key or
    index fails the same way, and a value at the path that is
    not a string — a number, a bool, null, an object — fails
    too, because only a string has words to measure, so a
    number ``42`` has no content word ratio even though its
    string form would be one word. A malformed path is a scorer
    error. It gives partial credit like ``content_word_ratio``:
    below the minimum the score is ``ratio / min``, above the
    maximum it falls linearly to 0 at twice the maximum, so a
    value just outside the range still earns most of its weight
    and one wildly outside earns nothing. A maximum of 0 gives
    no partial credit above it: any content word scores 0.0. A
    value with no words has no ratio to measure: it scores 0.0
    unless the minimum is 0 (or there is no minimum), in which
    case a ratio of 0 is in range and it passes. A non-number
    bound, a bound outside [0, 1], ``min`` above ``max``, or
    neither bound given is a scorer error. The same string
    scored the same way agrees with ``content_word_ratio`` on
    the bare string — that consistency check is pinned in the
    tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_content_word_ratio scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_content_word_ratio scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_content_word_ratio(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_content_word_ratio(
    output: str,
    path: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    content word ratio outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_content_word_ratio``: where that scorer
    checks that a string at a path stays information-dense
    within a bounded range, this one checks that it does not
    stay in that range — a summary that must either stay
    padded with function words or read as dense content
    rather than settle into a middling content-word share, a
    reply that must fall under or over a content-word-ratio
    band rather than inside it. The ratio is measured the
    same way ``json_path_content_word_ratio`` measures it,
    like ``content_word_ratio``: the count of words not in
    the built-in English stopword list (``STOPWORDS``)
    divided by the total word count, so 1.0 means the value
    is nothing but content words and a low ratio means it is
    padded with function words — the same fraction as
    ``1 - stopword_ratio`` — a ratio of 0.5 on six words is
    three content words. Words are the whitespace-separated
    tokens of the stripped value, counted the same way
    ``word_count`` counts words, and a word is a content
    word by exact token like ``unique_words``, so ``"the,"``
    and ``"the"`` are different words and the first is a
    content word even though the second is a stopword — the
    tokenization is deliberately naive, it knows nothing
    about punctuation. The list itself is lowercase, so
    without ``ignore_case`` a capitalised ``"The"`` at the
    start of a sentence is a content word; with
    ``ignore_case`` words are case-folded before comparing,
    so it is a stopword, like
    ``json_path_content_word_ratio``; the detail still names
    the ratio, not the folded words. The path is the same
    dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is
    required, and a missing bound is unbounded on that side,
    so ``{"min": 0.6}`` passes only below that ratio and
    ``{"max": 0.9}`` passes only above it; bounds must lie
    in [0, 1] because a ratio is a fraction of the value's
    words. A ``min`` of 0 with no ``max``, or a ``max`` of
    1 with no ``min``, always fails, because
    ``json_path_content_word_ratio`` passes it for every
    string value: no ratio can fall below zero or above
    one. A value with no words has a ratio of 0 for this
    check, so it passes only when that falls below a
    positive ``min``, negating
    ``json_path_content_word_ratio`` there too. An output
    that is not valid JSON fails with a score of 0.0 rather
    than passing, a missing key or index fails the same
    way, and a value at the path that is not a string — a
    number, a bool, null, an object — fails too, because
    only a string has words to measure, so a number ``42``
    has no content word ratio even though its string form
    would be one word; on those inputs this is not a bare
    negation of ``json_path_content_word_ratio``, which
    also fails them. The score is all-or-nothing,
    complementing ``json_path_content_word_ratio`` on a
    string value: 1.0 when the ratio falls outside the
    band, 0.0 when it falls inside, where
    ``json_path_content_word_ratio`` gives partial credit
    on the approach to the band. A missing ``path``, a
    malformed path, a non-numeric, non-finite, or boolean
    bound, a bound outside [0, 1], ``min`` above ``max``,
    neither bound given, or a non-boolean ``ignore_case``
    is a scorer error. On a string value the pass verdict
    negates ``json_path_content_word_ratio`` on the same
    path and bounds, and the same string scored the same
    way agrees with ``not_content_word_ratio`` on the bare
    string — both consistency checks are pinned in the
    tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_content_word_ratio scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_content_word_ratio scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_content_word_ratio(
        extracted, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_keyword_density(
    output: str,
    path: str,
    keywords: list,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    keyword density in a bounded range.

    The keyword-density counterpart of ``score_json_path``: where
    that scorer checks that the value at a path equals an expected
    value, ``json_path_keyword_density`` checks that a string at a
    path names its terms often enough without stuffing them — an
    agent that has to return a summary that stays on topic, a
    reply whose keywords must appear in about one word in ten, an
    answer that must not repeat the same term. Density is keyword
    occurrences divided by total words, like ``keyword_density``,
    where words are the whitespace-separated tokens of the
    stripped value and an occurrence is a token that equals one
    of the ``keywords`` exactly, so ``"step,"`` is not ``"step"``
    and ``"stepping"`` is not ``"step"`` — the tokenization is
    deliberately naive, it knows nothing about punctuation. The
    ``keywords`` list must be present, non-empty, and hold only
    single whitespace-free words, the same requirement
    ``keyword_density`` makes: an empty list would make every
    density 0, and a keyword with a space in it could never match
    a whitespace-split word. Without ``ignore_case`` a capitalised
    ``"Step"`` does not match ``"step"``; with ``ignore_case``
    keywords and words are case-folded before comparing, so it
    does. The path is the same dotted language ``json_path``
    uses (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.summary`` and ``items[0].title`` both work. At least one
    bound is required, and a missing bound is unbounded on that
    side, so ``{"min": 0.02}`` only sets a floor and ``{"max":
    0.10}`` only sets a ceiling, and bounds must lie in [0, 1]
    because a density is a fraction of the value's words. An
    output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an
    object — fails too, because only a string has words to
    measure, so a number ``42`` has no keyword density even
    though its string form would be one word. A malformed path
    is a scorer error. It gives partial credit like
    ``keyword_density``: below the minimum the score is
    ``density / min``, above the maximum it falls linearly to 0
    at twice the maximum, so a value just outside the range
    still earns most of its weight and one wildly outside earns
    nothing. A maximum of 0 gives no partial credit above it:
    any keyword occurrence scores 0.0. A value with no words has
    no density to measure: it scores 0.0 unless the minimum is 0
    (or there is no minimum), in which case a density of 0 is in
    range and it passes. A missing or empty ``keywords`` list, a
    non-string or multi-word keyword, a non-number bound, a
    bound outside [0, 1], ``min`` above ``max``, or neither
    bound given is a scorer error. The same string scored the
    same way agrees with ``keyword_density`` on the bare string
    — that consistency check is pinned in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_keyword_density scorer requires at least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_keyword_density scorer requires 'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_keyword_density(
        extracted, keywords, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_keyword_density(
    output: str,
    path: str,
    keywords: list,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON has a
    keyword density outside ``[min, max]``.

    The outside-the-bounds counterpart of
    ``score_json_path_keyword_density``: where that scorer
    checks that a string at a path names its terms often
    enough without stuffing them, this one checks that it
    does not settle into that range — a summary that must
    either barely name a term or lean on it heavily rather
    than sit at a middling density, a reply that must fall
    under or over a keyword-density band rather than inside
    it. Density is measured the same way
    ``json_path_keyword_density`` measures it, like
    ``keyword_density``: keyword occurrences divided by
    total words, where words are the whitespace-separated
    tokens of the stripped value and an occurrence is a
    token that equals one of the ``keywords`` exactly, so
    ``"step,"`` is not ``"step"`` and ``"stepping"`` is not
    ``"step"`` — the tokenization is deliberately naive, it
    knows nothing about punctuation. The ``keywords`` list
    must be present, non-empty, and hold only single
    whitespace-free words, the same requirement
    ``json_path_keyword_density`` makes: an empty list would
    make every density 0, and a keyword with a space in it
    could never match a whitespace-split word. Without
    ``ignore_case`` a capitalised ``"Step"`` does not match
    ``"step"``; with ``ignore_case`` keywords and words are
    case-folded before comparing, so it does, like
    ``json_path_keyword_density``; the detail still names
    the density, not the folded words. The path is the same
    dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. At least one bound is
    required, and a missing bound is unbounded on that side,
    so ``{"min": 0.02}`` passes only below that density and
    ``{"max": 0.10}`` passes only above it; bounds must lie
    in [0, 1] because a density is a fraction of the value's
    words. A ``min`` of 0 with no ``max``, or a ``max`` of
    1 with no ``min``, always fails, because
    ``json_path_keyword_density`` passes it for every string
    value: no density can fall below zero or above one. A
    value with no words has a density of 0 for this check,
    so it passes only when that falls below a positive
    ``min``, negating ``json_path_keyword_density`` there
    too. An output that is not valid JSON fails with a score
    of 0.0 rather than passing, a missing key or index fails
    the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too,
    because only a string has words to measure, so a number
    ``42`` has no keyword density even though its string
    form would be one word; on those inputs this is not a
    bare negation of ``json_path_keyword_density``, which
    also fails them. The score is all-or-nothing,
    complementing ``json_path_keyword_density`` on a string
    value: 1.0 when the density falls outside the band, 0.0
    when it falls inside, where
    ``json_path_keyword_density`` gives partial credit on
    the approach to the band. A missing ``path``, a malformed
    path, a missing or empty ``keywords`` list, a non-string
    or multi-word keyword, a non-numeric, non-finite, or
    boolean bound, a bound outside [0, 1], ``min`` above
    ``max``, neither bound given, or a non-boolean
    ``ignore_case`` is a scorer error. On a string value the
    pass verdict negates ``json_path_keyword_density`` on
    the same path, keywords, and bounds, and the same string
    scored the same way agrees with ``not_keyword_density``
    on the bare string — both consistency checks are pinned
    in the tests.
    """
    if minimum is None and maximum is None:
        raise ValueError(
            "json_path_not_keyword_density scorer requires at "
            "least one of 'min' or 'max'"
        )
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            "json_path_not_keyword_density scorer requires "
            "'min' <= 'max', "
            f"got {minimum} > {maximum}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_keyword_density(
        extracted, keywords, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_keyword_order(
    output: str,
    path: str,
    keywords: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON contains
    every listed keyword, in order.

    The keyword-order counterpart of ``score_json_path``: where
    that scorer checks that the value at a path equals an expected
    value, ``json_path_keyword_order`` checks that a string at a
    path names its steps in sequence — an agent that has to return
    a summary covering gather, then verify, then submit, a plan
    field that must not jump to the conclusion before the
    reasoning. It delegates to ``keyword_order`` on the extracted
    string, so each keyword must appear after the previous one
    ends and a repeated keyword needs a second occurrence to
    satisfy a second slot. An empty list passes: there is nothing
    required to be present. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both work.
    An output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an
    object — fails too, because only a string can contain
    keywords in order, so a number ``42`` has no keyword order
    even though its string form might. A malformed path is a
    scorer error. It gives partial credit like ``keyword_order``:
    the score is the fraction of keywords found in order,
    counting the longest ordered prefix, so a value that gets the
    first two of three steps in sequence still earns most of its
    weight. With ``ignore_case``, keywords and value are
    case-folded before comparing; the detail still names the
    keywords as written in the spec. A missing or non-list
    ``keywords`` or a non-boolean ``ignore_case`` is a scorer
    error. The same string scored the same way agrees with
    ``keyword_order`` on the bare string — that consistency check
    is pinned in the tests.
    """
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_keyword_order(
        extracted, keywords, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_keyword_order(
    output: str,
    path: str,
    keywords: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON does not
    contain every listed keyword, in order.

    The not-in-order counterpart of ``score_json_path_keyword_order``:
    where that scorer checks that a string at a path names its
    steps in sequence, this one checks that it does not — an agent
    whose summary must not recite a procedure in sequence, a plan
    field that must leave at least one step out or name them out
    of sequence. It delegates to ``keyword_order`` on the extracted
    string and negates the verdict, so each keyword must appear
    after the previous one ends, like ``json_path_keyword_order``
    — a repeated keyword needs a second occurrence — and an empty
    keyword is present at every position. An empty ``keywords``
    list fails, because ``json_path_keyword_order`` passes it
    vacuously — there is no listed keyword the value can be
    missing or misordering. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both work.
    An output that is not valid JSON fails with a score of 0.0
    rather than passing, a missing key or index fails the same
    way, and a value at the path that is not a string — a number,
    a bool, null, an object — fails too, because only a string
    can contain keywords in order, so a number ``42`` is not
    cleared of naming ``"4"`` before ``"2"`` even though its
    string form would; on those inputs this is not a bare
    negation of ``json_path_keyword_order``, which also fails
    them. The score is all-or-nothing, complementing
    ``json_path_keyword_order`` on a string value: 1.0 when the
    keywords do not all appear in order, 0.0 when they do, where
    ``json_path_keyword_order`` gives partial credit for the
    longest ordered prefix. With ``ignore_case``, keywords and
    value are case-folded before comparing; the detail still
    names the keywords as written in the spec. A non-string
    keyword is a scorer error (where ``json_path_keyword_order``
    would coerce it to a string), checked over the whole list up
    front, as are a missing or non-list ``keywords``, a
    non-boolean ``ignore_case``, and a malformed path. On a
    string value the pass verdict negates
    ``json_path_keyword_order``, and the same string scored the
    same way agrees with ``not_keyword_order`` on the bare
    string — those consistency checks are pinned in the tests.
    """
    for keyword in keywords:
        if not isinstance(keyword, str):
            raise ValueError(
                "json_path_not_keyword_order scorer requires string "
                "'keywords', "
                f"got {type(keyword).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    in_order, detail, _ = score_keyword_order(
        extracted, keywords, ignore_case
    )
    if in_order:
        return False, f"{detail} at {path}", 0.0
    return True, f"{detail} at {path}", 1.0


def score_json_path_contains_all(
    output: str,
    path: str,
    substrings: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON contains
    every listed substring.

    The contains-all counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_contains_all`` checks that a string at a path names
    every required term — an agent that has to return a summary
    mentioning both ``"hello"`` and ``"world"``, a message that must
    name a term and a date, a plan field that must cover each topic.
    It delegates to ``contains_all`` on the extracted string, so the
    substrings match anywhere in the value and an empty list passes
    vacuously: there is nothing required to be present. The path is
    the same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. An output that is not valid JSON
    fails with a score of 0.0, a missing key or index fails the same
    way, and a value at the path that is not a string — a number, a
    bool, null, an object — fails too, because only a string can
    contain substrings, so a number ``42`` does not contain ``"42"``
    even though its string form would. A malformed path, or a
    missing or non-list ``substrings``, or a non-string element of
    it, is a scorer error, like ``json_path_not_contains``. It gives
    partial credit like ``contains_all``: the score is the fraction
    of listed substrings found, so a value that names two of three
    required terms still earns most of its weight. With
    ``ignore_case``, substrings and value are case-folded before
    comparing; the detail still names the substrings as written in
    the spec. The same string scored the same way agrees with
    ``contains_all`` on the bare string — that consistency check is
    pinned in the tests.
    """
    for substring in substrings:
        if not isinstance(substring, str):
            raise ValueError(
                "json_path_contains_all scorer requires string "
                "'substrings', "
                f"got {type(substring).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_contains_all(
        extracted, substrings, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_contains_all(
    output: str,
    path: str,
    substrings: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON is missing
    at least one listed substring.

    The not-all counterpart of ``score_json_path_contains_all``:
    where that scorer checks that a string at a path names every
    required term, this one checks that it does not name them all
    — an agent whose summary must not recite every item on a
    list, a message that must not combine every forbidden phrase,
    a plan field that must leave at least one topic out. It is
    weaker than ``json_path_not_contains``, which requires every
    listed substring to be absent: here a value naming some but
    not all of them still passes. It delegates to
    ``contains_all`` on the extracted string and negates the
    verdict, so the substrings match anywhere in the value. An
    empty ``substrings`` list fails, because ``contains_all``
    passes it vacuously — there is no listed substring the
    value can be missing. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both work.
    An output that is not valid JSON fails with a score of 0.0
    rather than passing, a missing key or index fails the same
    way, and a value at the path that is not a string — a
    number, a bool, null, an object — fails too, because
    only a string can contain substrings, so a number ``42`` is
    not cleared of containing ``"42"`` even though its string
    form would; on those inputs this is not a bare negation of
    ``json_path_contains_all``, which also fails them. A
    malformed path, or a missing or non-list ``substrings``, or a
    non-string element of it, is a scorer error, like
    ``json_path_contains_all``. The score is all-or-nothing:
    1.0 when at least one listed substring is missing, 0.0 when
    every one is present, with no partial credit mirroring the
    fraction ``json_path_contains_all`` found. With
    ``ignore_case``, substrings and value are case-folded before
    comparing; the detail still names the substrings as written
    in the spec. On a string value the pass verdict negates
    ``json_path_contains_all`` — that consistency check is
    pinned in the tests.
    """
    for substring in substrings:
        if not isinstance(substring, str):
            raise ValueError(
                "json_path_not_contains_all scorer requires string "
                "'substrings', "
                f"got {type(substring).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    all_found, detail, _ = score_contains_all(
        extracted, substrings, ignore_case
    )
    if all_found:
        return False, f"{detail} at {path}", 0.0
    return True, f"{detail} at {path}", 1.0


def score_json_path_contains_any(
    output: str,
    path: str,
    substrings: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON contains
    at least one listed substring.

    The contains-any counterpart of ``score_json_path``: where that
    scorer checks that the value at a path equals an expected value,
    ``json_path_contains_any`` checks that a string at a path names
    at least one accepted term — an agent that has to return a
    summary greeting with ``"hello"`` or ``"hi"``, a status message
    that must mention one of a set of outcomes, a plan field that
    must name any one of several topics. It delegates to
    ``contains_any`` on the extracted string, so the substrings
    match anywhere in the value and an empty list fails: no listed
    substring can be present. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.summary`` and ``items[0].title`` both work.
    An output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an
    object — fails too, because only a string can contain
    substrings, so a number ``42`` does not contain ``"42"`` even
    though its string form would. A malformed path, or a missing
    or non-list ``substrings``, or a non-string element of it, is
    a scorer error, like ``json_path_contains_all``. It is
    all-or-nothing like ``contains_any``: 1.0 when at least one
    listed substring is present, 0.0 otherwise, with no partial
    credit for naming several. With ``ignore_case``, substrings
    and value are case-folded before comparing; the detail still
    names the substrings as written in the spec. The same string
    scored the same way agrees with ``contains_any`` on the bare
    string — that consistency check is pinned in the tests.
    """
    for substring in substrings:
        if not isinstance(substring, str):
            raise ValueError(
                "json_path_contains_any scorer requires string "
                "'substrings', "
                f"got {type(substring).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_contains_any(
        extracted, substrings, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_contains_any(
    output: str,
    path: str,
    substrings: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON contains
    none of the listed substrings.

    The not-any counterpart of ``score_json_path_contains_any``:
    where that scorer checks that a string at a path names at
    least one accepted term, this one checks that it names none
    of them — an agent whose summary must not mention any of a
    set of forbidden terms, a status message that must not name
    any failure outcome, a plan field that must avoid every
    listed topic. It delegates to ``contains_any`` on the
    extracted string and negates the verdict, so the substrings
    match anywhere in the value. An empty ``substrings`` list
    passes, because ``contains_any`` fails it — no listed
    substring can be present, so none of them is. The path is
    the same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.summary`` and
    ``items[0].title`` both work. An output that is not valid
    JSON fails with a score of 0.0 rather than passing, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an
    object — fails too, because only a string can contain
    substrings, so a number ``42`` is not cleared of containing
    ``"42"`` even though its string form would; on those inputs
    this is not a bare negation of ``json_path_contains_any``,
    which also fails them. The score is all-or-nothing,
    complementing ``json_path_contains_any`` on a string value:
    1.0 when no listed substring is present, 0.0 when at least
    one is, where ``json_path_not_contains`` on the same list
    gives partial credit for the fraction absent. With
    ``ignore_case``, substrings and value are case-folded before
    comparing; the detail still names the substrings as written
    in the spec. On a string value the pass verdict negates
    ``json_path_contains_any`` and the score complements it —
    that consistency check is pinned in the tests.
    """
    for substring in substrings:
        if not isinstance(substring, str):
            raise ValueError(
                "json_path_not_contains_any scorer requires string "
                "'substrings', "
                f"got {type(substring).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    any_found, detail, _ = score_contains_any(
        extracted, substrings, ignore_case
    )
    if any_found:
        return False, f"{detail} at {path}", 0.0
    return True, f"{detail} at {path}", 1.0


def score_json_path_contains_regex(
    output: str,
    path: str,
    pattern: Any,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON contains
    a match for a regex pattern.

    The JSON-path counterpart of ``score_contains_regex``: where
    that scorer checks that the whole output contains a match,
    ``json_path_contains_regex`` checks that a string at a path
    does — an agent that has to return a message mentioning an
    order number, a summary that must cite a date, a status field
    that must contain a code shaped like ``USR-1234`` somewhere in
    it. It delegates to ``contains_regex`` on the extracted
    string, so the pattern matches anywhere in the value
    (``re.search``): ``\\d+`` only needs digits somewhere in it,
    while ``^USR-\\d+$`` anchors the whole value — on a string
    value that is the same match ``json_path_regex`` makes, and
    the consistency check against it is pinned in the tests. The
    ``pattern`` must be a string, like ``contains_regex``, so a
    suite that passes a number where a pattern belongs is a
    scorer error instead of silently matching the stringified
    value, and an invalid regex is a scorer error too; both are
    checked before the output is parsed, like
    ``json_path_regex``. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.message`` and ``items[0].title`` both work.
    An output that is not valid JSON fails with a score of 0.0, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an
    object — fails too, because only a string has text to search,
    so a number ``42`` does not contain a match for ``\\d+`` even
    though its string form would. With ``ignore_case``, the match
    is case-insensitive (``re.IGNORECASE``), like
    ``contains_regex``; the detail still names the pattern as
    written in the spec. The score is all-or-nothing, like
    ``contains_regex``: 1.0 on a match, 0.0 otherwise. An empty
    pattern passes vacuously on any string value: it matches
    everywhere. A missing ``path``, a malformed path, a missing
    or non-string ``pattern``, an invalid regex, or a
    non-boolean ``ignore_case`` is a scorer error. The same
    string scored the same way agrees with ``contains_regex`` on
    the bare string — that consistency check is pinned in the
    tests.
    """
    if not isinstance(pattern, str):
        raise ValueError(
            "json_path_contains_regex scorer requires a string "
            "'pattern', "
            f"got {type(pattern).__name__}"
        )
    flags = re.IGNORECASE if ignore_case else 0
    try:
        re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_contains_regex(
        extracted, pattern, ignore_case
    )
    return passed, f"{detail} at {path}", score



def score_json_path_not_contains_regex(
    output: str,
    path: str,
    pattern: Any,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON contains
    no match for a regex pattern.

    The not-contains counterpart of
    ``score_json_path_contains_regex``: where that scorer checks
    that a string at a path mentions something shaped like a
    pattern, ``json_path_not_contains_regex`` checks that it
    does not — an agent whose message must not leak a phone
    number or an order code, a summary that must not cite a
    date, a status field that must contain no digits at all. It
    delegates to ``contains_regex`` on the extracted string and
    negates the verdict, so the pattern matches anywhere in the
    value (``re.search``): ``\\d+`` fails on digits anywhere in
    it, while ``^USR-\\d+$`` only fails when the whole value is
    such a code. The ``pattern`` must be a string, like
    ``contains_regex``, so a suite that passes a number where a
    pattern belongs is a scorer error instead of silently
    matching the stringified value, and an invalid regex is a
    scorer error too; both are checked before the output is
    parsed, like ``json_path_contains_regex``. The path is the
    same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.message`` and
    ``items[0].title`` both work. An output that is not valid
    JSON fails with a score of 0.0 rather than passing, a
    missing key or index fails the same way, and a value at the
    path that is not a string — a number, a bool, null, an
    object — fails too, because only a string has text to
    search, so a number ``42`` is not cleared of containing a
    match for ``\\d+`` even though its string form would; on
    those inputs this is not a bare negation of
    ``json_path_contains_regex``, which also fails them. With
    ``ignore_case``, the match is case-insensitive
    (``re.IGNORECASE``), like ``contains_regex``; the detail
    still names the pattern as written in the spec. The score
    is all-or-nothing, complementing
    ``json_path_contains_regex`` on a string value: 1.0 when
    the pattern matches nowhere, 0.0 when it matches anywhere.
    An empty pattern fails on any string value: it matches
    everywhere, so no string can avoid it. A missing ``path``,
    a malformed path, a missing or non-string ``pattern``, an
    invalid regex, or a non-boolean ``ignore_case`` is a scorer
    error. On a string value the pass verdict negates
    ``json_path_contains_regex`` and the score complements it —
    that consistency check is pinned in the tests.
    """
    if not isinstance(pattern, str):
        raise ValueError(
            "json_path_not_contains_regex scorer requires a string "
            "'pattern', "
            f"got {type(pattern).__name__}"
        )
    flags = re.IGNORECASE if ignore_case else 0
    try:
        re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    matched, _, _ = score_contains_regex(
        extracted, pattern, ignore_case
    )
    if matched:
        return (
            False,
            f"pattern {pattern!r} matched at {path}",
            0.0,
        )
    return True, f"pattern {pattern!r} did not match at {path}", 1.0


def score_json_path_regex_count(
    output: str,
    path: str,
    pattern: Any,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when a regex matches a bounded number of times in the
    string at ``path`` in the output JSON.

    The JSON-path counterpart of ``score_regex_count``: where that
    scorer counts matches in the whole output, this one counts
    them in a string at a path — a message that must cite a date
    at least twice, a summary whose numbered items must number
    at least three, a status field that must not repeat a code
    more than once. It delegates to ``regex_count`` on the
    extracted string, so matches are counted non-overlapping
    (``re.finditer`` advances past each match, so ``"aa"``
    matches once in ``"aaa"``, not twice), a pattern with
    capturing groups still counts matches, not groups, and an
    empty pattern matches at every position. At least one bound
    is required, and a missing bound is unbounded on that side,
    so ``{"min": 2}`` only sets a floor and ``{"max": 1}`` only
    sets a ceiling. Partial credit mirrors ``regex_count``:
    below the minimum the score is ``n / min``, above the
    maximum it falls linearly to 0 at twice the maximum, and a
    maximum of 0 gives no partial credit above it. The
    ``pattern`` must be a string, like ``regex_count``, so a
    suite that passes a number where a pattern belongs is a
    scorer error instead of silently matching the stringified
    value, and an invalid regex is a scorer error too; both are
    checked before the output is parsed, like
    ``json_path_contains_regex``. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix, ``[n]``
    array indices), so ``$.message`` and ``items[0].title`` both
    work. An output that is not valid JSON fails with a score
    of 0.0, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a bool,
    null, an object — fails too, because only a string has text
    to search, so a number ``42`` has no matches for ``\\d+``
    even though its string form would. With ``ignore_case``,
    the match is case-insensitive (``re.IGNORECASE``), like
    ``regex_count``; the detail still names the pattern as
    written in the spec. A missing ``path``, a malformed path,
    a missing or non-string ``pattern``, an invalid regex, a
    non-integer or negative bound, ``min`` above ``max``,
    neither bound given, or a non-boolean ``ignore_case`` is a
    scorer error. The same string scored the same way agrees
    with ``regex_count`` on the bare string — that consistency
    check is pinned in the tests.
    """
    if not isinstance(pattern, str):
        raise ValueError(
            "json_path_regex_count scorer requires a string "
            "'pattern', "
            f"got {type(pattern).__name__}"
        )
    flags = re.IGNORECASE if ignore_case else 0
    try:
        re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_regex_count(
        extracted, pattern, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score

def score_json_path_not_regex_count(
    output: str,
    path: str,
    pattern: Any,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when a regex matches a number of times outside the
    bounds in the string at ``path`` in the output JSON.

    The outside-the-bounds counterpart of
    ``score_json_path_regex_count``: where that scorer checks
    that the pattern matches at least ``min`` times and at most
    ``max`` times in a string at a path, this one checks that
    it does not — a message that must not cite a set number of
    dates, a summary that either barely numbers its items or
    numbers far too many, a status field whose code count must
    come in under or over a band rather than inside it. It
    delegates to ``not_regex_count`` on the extracted string,
    so matches are counted non-overlapping (``re.finditer``
    advances past each match, so ``"aa"`` matches once in
    ``"aaa"``, not twice), a pattern with capturing groups
    still counts matches, not groups, and an empty pattern
    matches at every position, like ``json_path_regex_count``.
    At least one bound is required, and a missing bound is
    unbounded on that side, so ``{"min": 2}`` passes only
    below two matches and ``{"max": 1}`` passes only above
    one. A ``min`` of 0 always fails on a string value,
    because ``json_path_regex_count`` passes it for every
    match count: no count can fall below zero. The score is
    all-or-nothing, complementing ``json_path_regex_count``
    on a string value: 1.0 when the match count falls outside
    the band, 0.0 when it falls inside, where
    ``json_path_regex_count`` gives partial credit on the
    approach to the band. The ``pattern`` must be a string,
    like ``json_path_regex_count``, so a suite that passes a
    number where a pattern belongs is a scorer error instead
    of silently matching the stringified value, and an invalid
    regex is a scorer error too; both are checked before the
    output is parsed, like ``json_path_regex_count``. The path
    is the same dotted language ``json_path`` uses (optional
    ``$`` prefix, ``[n]`` array indices), so ``$.message`` and
    ``items[0].title`` both work. An output that is not valid
    JSON fails with a score of 0.0 rather than passing, a
    missing key or index fails the same way, and a value at
    the path that is not a string — a number, a bool, null,
    an object — fails too, because only a string has text to
    search, so a number ``42`` is not cleared of matching
    ``\\d+`` a bounded number of times even though its string
    form would; on those inputs this is not a bare negation
    of ``json_path_regex_count``, which also fails them. With
    ``ignore_case``, the match is case-insensitive
    (``re.IGNORECASE``), like ``json_path_regex_count``; the
    detail still names the pattern as written in the spec. A
    missing ``path``, a malformed path, a missing or
    non-string ``pattern``, an invalid regex, a non-integer
    or negative bound, ``min`` above ``max``, neither bound
    given, or a non-boolean ``ignore_case`` is a scorer
    error. On a string value the pass verdict negates
    ``json_path_regex_count`` on the same path, pattern, and
    bounds, and the same string scored the same way agrees
    with ``not_regex_count`` on the bare string — those
    consistency checks are pinned in the tests.
    """
    if not isinstance(pattern, str):
        raise ValueError(
            "json_path_not_regex_count scorer requires a string "
            "'pattern', "
            f"got {type(pattern).__name__}"
        )
    flags = re.IGNORECASE if ignore_case else 0
    try:
        re.compile(pattern, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_regex_count(
        extracted, pattern, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_substring_count(
    output: str,
    path: str,
    substring: Any,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when a literal substring occurs a bounded number of
    times in the string at ``path`` in the output JSON.

    The JSON-path counterpart of ``count``: where that scorer
    counts occurrences of a substring in the whole output, this
    one counts them in a string at a path — a message that must
    name a term at least twice, a summary whose steps must
    number at least three, a status field that must not repeat
    a phrase more than once. (``json_path_count`` counts the
    items of a list or object at a path instead.) It delegates
    to ``count`` on the extracted string, so occurrences are
    counted non-overlapping (``str.count``), like ``count`` —
    ``"aaa"`` contains ``"aa"`` once, not twice — and the
    substring is literal, not a regex, so ``"."`` counts full
    stops, not any character. At least one bound is required,
    and a missing bound is unbounded on that side, so
    ``{"min": 2}`` only sets a floor and ``{"max": 1}`` only
    sets a ceiling. Partial credit mirrors ``count``: below
    the minimum the score is ``n / min``, above the maximum it
    falls linearly to 0 at twice the maximum, and a maximum
    of 0 gives no partial credit above it. The ``substring``
    must be a non-empty string, like ``count``, so a suite
    that passes a number where a substring belongs, or an
    empty substring (which ``str.count`` would count at every
    position), is a scorer error instead of silently matching
    the stringified value; it is checked before the output is
    parsed, like ``json_path_regex_count`` checks its
    ``pattern``. The path is the same dotted language
    ``json_path`` uses (optional ``$`` prefix, ``[n]`` array
    indices), so ``$.message`` and ``items[0].title`` both
    work. An output that is not valid JSON fails with a score
    of 0.0, a missing key or index fails the same way, and a
    value at the path that is not a string — a number, a
    bool, null, an object — fails too, because only a string
    has text to search, so a number ``42`` contains no
    occurrences of ``"42"`` even though its string form would.
    With ``ignore_case``, both the substring and the value are
    case-folded before comparing, like ``count``; the detail
    still names the substring as written in the spec. A
    missing ``path``, a malformed path, a missing, empty, or
    non-string ``substring``, a non-integer or negative
    bound, ``min`` above ``max``, neither bound given, or a
    non-boolean ``ignore_case`` is a scorer error. The same
    string scored the same way agrees with ``count`` on the
    bare string, partial credit included — that consistency
    check is pinned in the tests.
    """
    if not isinstance(substring, str):
        raise ValueError(
            "json_path_substring_count scorer requires a string "
            "'substring', "
            f"got {type(substring).__name__}"
        )
    if not substring:
        raise ValueError(
            "json_path_substring_count scorer requires a "
            "non-empty 'substring' string"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_count(
        extracted, substring, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_substring_count(
    output: str,
    path: str,
    substring: Any,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
    ignore_case: bool = False,
) -> tuple:
    """Pass when a literal substring occurs a number of times
    outside the bounds in the string at ``path`` in the output
    JSON.

    The outside-the-bounds counterpart of
    ``score_json_path_substring_count``: where that scorer
    checks that the substring occurs at least ``min`` times
    and at most ``max`` times in a string at a path, this one
    checks that it does not — a message that must not name a
    term a set number of times, a summary that either barely
    mentions a phrase or leans on it heavily, a status field
    whose step count must come in under or over a band rather
    than inside it. It delegates to ``not_count`` on the
    extracted string, so occurrences are counted
    non-overlapping (``str.count``), like
    ``json_path_substring_count`` — ``"aaa"`` contains
    ``"aa"`` once, not twice — and the substring is literal,
    not a regex, so ``"."`` counts full stops, not any
    character. At least one bound is required, and a missing
    bound is unbounded on that side, so ``{"min": 2}`` passes
    only below two occurrences and ``{"max": 1}`` passes only
    above one. A ``min`` of 0 always fails on a string value,
    because ``json_path_substring_count`` passes it for every
    occurrence count: no count can fall below zero. The score
    is all-or-nothing, complementing
    ``json_path_substring_count`` on a string value: 1.0 when
    the occurrence count falls outside the band, 0.0 when it
    falls inside, where ``json_path_substring_count`` gives
    partial credit on the approach to the band. The
    ``substring`` must be a non-empty string, like
    ``json_path_substring_count``, so a suite that passes a
    number where a substring belongs, or an empty substring
    (which ``str.count`` would count at every position), is a
    scorer error instead of silently matching the stringified
    value; it is checked before the output is parsed, like
    ``json_path_substring_count``. The path is the same
    dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.message`` and
    ``items[0].title`` both work. An output that is not valid
    JSON fails with a score of 0.0 rather than passing, a
    missing key or index fails the same way, and a value at
    the path that is not a string — a number, a bool, null,
    an object — fails too, because only a string has text to
    search, so a number ``42`` is not cleared of containing
    ``"42"`` a bounded number of times even though its string
    form would; on those inputs this is not a bare negation
    of ``json_path_substring_count``, which also fails them.
    With ``ignore_case``, both the substring and the value
    are case-folded before comparing, like
    ``json_path_substring_count``; the detail still names the
    substring as written in the spec. A missing ``path``, a
    malformed path, a missing, empty, or non-string
    ``substring``, a non-integer or negative bound, ``min``
    above ``max``, neither bound given, or a non-boolean
    ``ignore_case`` is a scorer error. On a string value the
    pass verdict negates ``json_path_substring_count`` on the
    same path, substring, and bounds, and the same string
    scored the same way agrees with ``not_count`` on the bare
    string — those consistency checks are pinned in the
    tests.
    """
    if not isinstance(substring, str):
        raise ValueError(
            "json_path_not_substring_count scorer requires a "
            "string 'substring', "
            f"got {type(substring).__name__}"
        )
    if not substring:
        raise ValueError(
            "json_path_not_substring_count scorer requires a "
            "non-empty 'substring' string"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_count(
        extracted, substring, minimum, maximum, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_starts_with(
    output: str,
    path: str,
    prefix: Any,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON does not
    start with a prefix.

    The not-starts-with counterpart of ``score_json_path_starts_with``:
    where that scorer checks that a string at a path opens with a
    fixed lead-in, ``json_path_not_starts_with`` checks that it does
    not — an agent that has to return a message that must not open
    with "Sorry", a status field that must not lead with "error:", a
    summary that must not begin with a boilerplate term. It
    delegates to ``starts_with`` on the extracted string and
    negates it (the bare ``not_starts_with`` scorer does the
    same to the whole output): the stripped value is compared
    against the stripped prefix, so
    leading whitespace in the value does not hide a forbidden
    lead-in. The path is the same dotted language ``json_path``
    uses (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.message`` and ``items[0].name`` both work. An output that is
    not valid JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too, because
    only a string has text to match, so a number ``42`` is not
    cleared of starting with ``"4"`` even though its string form
    would. A malformed path, or a missing or non-string ``prefix``,
    is a scorer error, like ``json_path_starts_with``. With
    ``ignore_case``, the comparison is case-insensitive, like
    ``starts_with``. The score complements
    ``json_path_starts_with`` on the same value: ``1`` minus the
    fraction of the prefix the value matches from the start, so a
    value that shares no opening characters scores 1.0, one that
    nearly opens with the forbidden prefix still passes but earns
    little, and one that does open with it fails at 0.0. An empty
    (or whitespace-only) prefix fails: every string starts with it,
    so no string can avoid it. For a valid string value the pass
    verdict negates ``json_path_starts_with`` and the score
    complements it, and against the bare string it agrees with
    ``not_starts_with`` the same way — those consistency checks
    are pinned in the tests.
    """
    if not isinstance(prefix, str):
        raise ValueError(
            "json_path_not_starts_with scorer requires a string "
            "'prefix', "
            f"got {type(prefix).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    starts_passed, _, starts_score = score_starts_with(
        extracted, prefix, ignore_case
    )
    if starts_passed:
        return (
            False,
            f"expected {path} not to start with {prefix.strip()!r}, "
            f"got {extracted.strip()!r}",
            0.0,
        )
    return (
        True,
        f"does not start with {prefix.strip()!r} at {path}",
        1.0 - starts_score,
    )

def score_json_path_not_starts_with_any(
    output: str,
    path: str,
    prefixes: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON starts
    with none of the listed prefixes.

    The not-any-of counterpart of
    ``score_json_path_starts_with_any`` and the JSON-path
    counterpart of ``score_not_starts_with_any``: where
    ``json_path_starts_with_any`` checks that a string at a
    path opens with any of a few accepted lead-ins,
    ``json_path_not_starts_with_any`` checks that it opens
    with none of a few forbidden ones — an agent that has to
    return a message that must not open with "Sorry" or "As
    an AI", a status field that must not lead with "error:"
    or "failed:", a summary that must not begin with
    boilerplate. It delegates to ``not_starts_with_any`` on
    the extracted string, so surrounding whitespace is
    ignored on both sides, like ``starts_with_any``, and
    leading whitespace in the value does not hide a
    forbidden lead-in. An empty ``prefixes`` list passes: it
    forbids nothing, because ``json_path_starts_with_any``
    fails an empty list. An empty (or whitespace-only)
    prefix in the list fails: every string starts with it,
    so no string can avoid it. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.message`` and
    ``items[0].name`` both work. An output that is not valid
    JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not
    a string — a number, a bool, null, an object — fails
    too, because only a string has text to match, so a
    number ``42`` is not cleared of starting with ``"4"``
    even though its string form would. A malformed path, or
    a missing or non-list ``prefixes``, or a non-string
    element of it, is a scorer error, like
    ``json_path_starts_with_any``. The score complements
    ``json_path_starts_with_any``: ``1`` minus the best
    prefix match fraction, so a value sharing no opening
    characters with any listed prefix scores 1.0, one that
    nearly opens with a forbidden prefix still passes but
    earns little, and one that does open with a listed
    prefix fails at 0.0. With ``ignore_case``, the
    comparison is case-insensitive, like
    ``not_starts_with_any``; the detail still shows the
    prefixes as written in the spec. For a valid string
    value the pass verdict negates
    ``json_path_starts_with_any`` and the score complements
    it, on a single prefix it agrees with
    ``json_path_not_starts_with``, and against the bare
    string it agrees with ``not_starts_with_any`` the same
    way — those consistency checks are pinned in the tests.
    """
    for prefix in prefixes:
        if not isinstance(prefix, str):
            raise ValueError(
                "json_path_not_starts_with_any scorer requires "
                "string 'prefixes', "
                f"got {type(prefix).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_starts_with_any(
        extracted, prefixes, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_ends_with(
    output: str,
    path: str,
    suffix: Any,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON does not
    end with a suffix.

    The not-ends-with counterpart of ``score_json_path_ends_with``:
    where that scorer checks that a string at a path closes with a
    fixed sign-off, ``json_path_not_ends_with`` checks that it does
    not — an agent that has to return a message that must not trail
    off with "etc.", a status field that must not close with
    ": error", a summary that must not end with a boilerplate term.
    It delegates to ``ends_with`` on the extracted string and
    negates it (the bare ``not_ends_with`` scorer does the
    same to the whole output): the
    stripped value is compared against the stripped suffix, so
    trailing whitespace in the value does not hide a forbidden
    sign-off. The path is the same dotted language ``json_path``
    uses (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.message`` and ``items[0].name`` both work. An output that is
    not valid JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too, because
    only a string has text to match, so a number ``42`` is not
    cleared of ending with ``"2"`` even though its string form
    would. A malformed path, or a missing or non-string ``suffix``,
    is a scorer error, like ``json_path_ends_with``. With
    ``ignore_case``, the comparison is case-insensitive, like
    ``ends_with``. The score complements
    ``json_path_ends_with`` on the same value: ``1`` minus the
    fraction of the suffix the value matches from the end, so a
    value that shares no closing characters scores 1.0, one that
    nearly closes with the forbidden suffix still passes but earns
    little, and one that does close with it fails at 0.0. An empty
    (or whitespace-only) suffix fails: every string ends with it,
    so no string can avoid it. For a valid string value the pass
    verdict negates ``json_path_ends_with`` and the score
    complements it, and against the bare string it agrees with
    ``not_ends_with`` the same way — those consistency checks
    are pinned in the tests.
    """
    if not isinstance(suffix, str):
        raise ValueError(
            "json_path_not_ends_with scorer requires a string "
            "'suffix', "
            f"got {type(suffix).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    ends_passed, _, ends_score = score_ends_with(
        extracted, suffix, ignore_case
    )
    if ends_passed:
        return (
            False,
            f"expected {path} not to end with {suffix.strip()!r}, "
            f"got {extracted.strip()!r}",
            0.0,
        )
    return (
        True,
        f"does not end with {suffix.strip()!r} at {path}",
        1.0 - ends_score,
    )


def score_json_path_not_ends_with_any(
    output: str,
    path: str,
    suffixes: list,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON ends
    with none of the listed suffixes.

    The not-any-of counterpart of
    ``score_json_path_ends_with_any`` and the JSON-path
    counterpart of ``score_not_ends_with_any``: where
    ``json_path_ends_with_any`` checks that a string at a
    path closes with any of a few accepted sign-offs,
    ``json_path_not_ends_with_any`` checks that it closes
    with none of a few forbidden ones — an agent that has to
    return a message that must not trail off with "etc." or
    "and so on", a status field that must not end ": error"
    or ": failed", a summary that must not finish with
    boilerplate. It delegates to ``not_ends_with_any`` on
    the extracted string, so surrounding whitespace is
    ignored on both sides, like ``ends_with_any``, and
    trailing whitespace in the value does not hide a
    forbidden sign-off. An empty ``suffixes`` list passes: it
    forbids nothing, because ``json_path_ends_with_any``
    fails an empty list. An empty (or whitespace-only)
    suffix in the list fails: every string ends with it,
    so no string can avoid it. The path is the same dotted
    language ``json_path`` uses (optional ``$`` prefix,
    ``[n]`` array indices), so ``$.message`` and
    ``items[0].name`` both work. An output that is not valid
    JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not
    a string — a number, a bool, null, an object — fails
    too, because only a string has text to match, so a
    number ``42`` is not cleared of ending with ``"2"``
    even though its string form would. A malformed path, or
    a missing or non-list ``suffixes``, or a non-string
    element of it, is a scorer error, like
    ``json_path_ends_with_any``. The score complements
    ``json_path_ends_with_any``: ``1`` minus the best
    suffix match fraction, so a value sharing no closing
    characters with any listed suffix scores 1.0, one that
    nearly closes with a forbidden suffix still passes but
    earns little, and one that does close with a listed
    suffix fails at 0.0. With ``ignore_case``, the
    comparison is case-insensitive, like
    ``not_ends_with_any``; the detail still shows the
    suffixes as written in the spec. For a valid string
    value the pass verdict negates
    ``json_path_ends_with_any`` and the score complements
    it, on a single suffix it agrees with
    ``json_path_not_ends_with``, and against the bare
    string it agrees with ``not_ends_with_any`` the same
    way — those consistency checks are pinned in the tests.
    """
    for suffix in suffixes:
        if not isinstance(suffix, str):
            raise ValueError(
                "json_path_not_ends_with_any scorer requires "
                "string 'suffixes', "
                f"got {type(suffix).__name__}"
            )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    passed, detail, score = score_not_ends_with_any(
        extracted, suffixes, ignore_case
    )
    return passed, f"{detail} at {path}", score


def score_json_path_not_fuzzy(
    output: str,
    path: str,
    expected: Any,
    threshold: float = 0.8,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON is not
    similar enough to an expected string.

    The not-fuzzy counterpart of ``score_json_path_fuzzy``: where
    that scorer checks that a string at a path is similar enough to
    an expected string, ``json_path_not_fuzzy`` checks that it is
    not — an agent that has to return a fresh message that must not
    read like a canned "hello world", a summary that must not echo
    the reference answer, a title that must differ from a forbidden
    one by more than a word. It delegates to ``fuzzy`` on the
    extracted string and negates it (the bare ``not_fuzzy``
    scorer does the same to the whole output): similarity is
    :class:`difflib.SequenceMatcher`'s
    ratio on the stripped strings, like ``fuzzy`` — deterministic,
    standard library only, no model — and the case passes when the
    ratio falls below ``threshold`` (default 0.8), which must be in
    [0, 1]. The path is the same dotted language ``json_path``
    uses (optional ``$`` prefix, ``[n]`` array indices), so
    ``$.message`` and ``items[0].name`` both work. An output that is
    not valid JSON fails with a score of 0.0, a missing key or index
    fails the same way, and a value at the path that is not a
    string — a number, a bool, null, an object — fails too, because
    only a string has text to compare, so a number ``42`` is not
    cleared of resembling ``"42"`` even though its string form
    would. A malformed path, a missing or non-string ``expected``,
    a non-numeric ``threshold``, or a ``threshold`` outside [0, 1]
    is a scorer error, like ``json_path_fuzzy``. With
    ``ignore_case``, both strings are case-folded before the ratio
    is computed, like ``fuzzy``. The score complements
    ``json_path_fuzzy`` on the same value: ``1`` minus the
    similarity ratio, so a wholly dissimilar value scores 1.0, one
    that nearly reaches the threshold still passes but earns
    little, and an exact match fails at 0.0. A ``threshold`` of 0
    fails every string value, because every ratio reaches it, and
    an empty ``expected`` fails only an empty value at the path,
    the one string similar to it. For a valid string value the
    pass verdict negates ``json_path_fuzzy`` and the score
    complements it, and against the bare string it negates
    ``fuzzy`` the same way — those consistency checks are pinned
    in the tests.
    """
    if not isinstance(expected, str):
        raise ValueError(
            "json_path_not_fuzzy scorer requires a string "
            "'expected', "
            f"got {type(expected).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    fuzzy_passed, _, ratio = score_fuzzy(
        extracted, expected, threshold, ignore_case
    )
    if fuzzy_passed:
        return (
            False,
            f"expected {path} not to be similar to "
            f"{expected.strip()!r}: similarity {ratio:.2f} >= "
            f"threshold {float(threshold):.2f}",
            1.0 - ratio,
        )
    return (
        True,
        f"similarity {ratio:.2f} < threshold "
        f"{float(threshold):.2f} at {path}",
        1.0 - ratio,
    )


def score_json_path_not_levenshtein(
    output: str,
    path: str,
    expected: Any,
    threshold: float = 0.8,
    ignore_case: bool = False,
) -> tuple:
    """Pass when the string at ``path`` in the output JSON is not
    close enough to an expected string, measured by edit distance.

    The not-levenshtein counterpart of
    ``score_json_path_levenshtein``: where that scorer checks that a
    string at a path is close enough to an expected string,
    ``json_path_not_levenshtein`` checks that it is not — an agent
    that has to return a fresh code snippet that must not be a
    one-character edit of a forbidden one, a command that must
    differ from a canned command by more than a misspelled flag, a
    short answer that must not be within a letter or two of a
    leaked one. It delegates to ``levenshtein`` on the extracted
    string and negates it (the bare ``not_levenshtein`` scorer
    does the same to the whole output): similarity is ``1 - distance / max_len``, where
    ``distance`` is the Levenshtein edit distance and ``max_len``
    is the longer of the two stripped strings, like
    ``levenshtein`` — deterministic, standard library only, no
    model — and the case passes when the similarity falls below
    ``threshold`` (default 0.8), which must be in [0, 1]. The path
    is the same dotted language ``json_path`` uses (optional ``$``
    prefix, ``[n]`` array indices), so ``$.message`` and
    ``items[0].name`` both work. An output that is not valid JSON
    fails with a score of 0.0, a missing key or index fails the
    same way, and a value at the path that is not a string — a
    number, a bool, null, an object — fails too, because only a
    string has text to compare, so a number ``42`` is not cleared
    of being close to ``"42"`` even though its string form would
    be. A malformed path, a missing or non-string ``expected``, a
    non-numeric ``threshold``, or a ``threshold`` outside [0, 1]
    is a scorer error, like ``json_path_levenshtein``. With
    ``ignore_case``, both strings are case-folded before the
    distance is computed, like ``levenshtein``. The score
    complements ``json_path_levenshtein`` on the same value: ``1``
    minus the similarity, so a wholly dissimilar value scores
    1.0, one that nearly reaches the threshold still passes but
    earns little, and an exact match fails at 0.0. A ``threshold``
    of 0 fails every string value, because every similarity
    reaches it, and an empty ``expected`` fails only an empty
    value at the path, the one string close to it. For a valid
    string value the pass verdict negates
    ``json_path_levenshtein`` and the score complements it, and
    against the bare string it agrees with ``not_levenshtein``
    the same way — those consistency checks are pinned in the
    tests.
    """
    if not isinstance(expected, str):
        raise ValueError(
            "json_path_not_levenshtein scorer requires a string "
            "'expected', "
            f"got {type(expected).__name__}"
        )
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    steps = _parse_json_path(path)
    found, extracted = _extract_json_path(value, steps, path)
    if not found:
        return False, extracted, 0.0
    if not isinstance(extracted, str):
        return (
            False,
            f"expected {path} to be a string, "
            f"got {type(extracted).__name__}",
            0.0,
        )
    lev_passed, detail, similarity = score_levenshtein(
        extracted, expected, threshold, ignore_case
    )
    if lev_passed:
        return (
            False,
            f"expected {path} not to be close to "
            f"{expected.strip()!r}: {detail}",
            1.0 - similarity,
        )
    return True, f"{detail} at {path}", 1.0 - similarity


def _count_leaves(value: Any) -> int:
    """Count the scalar leaves in an expected JSON value: one per
    scalar, the sum of the elements for a list, the sum of the values
    for a dict. Used to weight partial credit for a subset match."""
    if isinstance(value, dict):
        return sum(_count_leaves(v) for v in value.values())
    if isinstance(value, list):
        return sum(_count_leaves(v) for v in value)
    return 1


def _subset_check(
    expected: Any, actual: Any, path: str, tolerance: float
) -> tuple:
    """Compare ``expected`` against ``actual`` as a subset.

    Returns ``(matched, total, mismatches)``: ``matched``/``total``
    count the expected leaf values that matched, and ``mismatches``
    are human-readable strings naming what did not match. Dicts
    match by subset — every expected key must be present, extra
    actual keys are ignored — and lists match pairwise by position
    with the same length; a dict inside a list is itself a subset
    match, so an expected list item only pins the fields it names.
    """
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return 0, _count_leaves(expected), [
                f"{path}: expected object, got {type(actual).__name__}"
            ]
        matched, total, mismatches = 0, 0, []
        for key, sub_expected in expected.items():
            child = f"{path}.{key}"
            if key not in actual:
                total += _count_leaves(sub_expected)
                mismatches.append(f"missing key {key!r} at {child}")
                continue
            m, t, errs = _subset_check(sub_expected, actual[key], child, tolerance)
            matched += m
            total += t
            mismatches.extend(errs)
        return matched, total, mismatches
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return 0, _count_leaves(expected), [
                f"{path}: expected array, got {type(actual).__name__}"
            ]
        if len(actual) != len(expected):
            return 0, _count_leaves(expected), [
                f"{path}: expected array of length {len(expected)}, "
                f"got {len(actual)}"
            ]
        matched, total, mismatches = 0, 0, []
        for i, (sub_expected, sub_actual) in enumerate(zip(expected, actual)):
            m, t, errs = _subset_check(
                sub_expected, sub_actual, f"{path}[{i}]", tolerance
            )
            matched += m
            total += t
            mismatches.extend(errs)
        return matched, total, mismatches
    if _values_equal(actual, expected, tolerance):
        return 1, 1, []
    return 0, 1, [f"expected {path} == {expected!r}, got {actual!r}"]


def score_json_subset(output: str, expected: Any, tolerance: float = 0.0) -> tuple:
    """Pass when the output JSON contains every expected value.

    ``expected`` is an object: every key it names must be present in
    the output with a matching value, recursively, while extra keys
    in the output are ignored — the check is a subset match, not a
    full equality. Numbers compare with an optional ``tolerance``;
    ``bool`` is never accepted as ``int``. Partial credit: the score
    is the fraction of expected leaf values that matched, so a case
    that gets most of the fields right still earns most of its
    weight. An empty expected object passes vacuously. A non-object
    ``expected`` raises ``ValueError``.
    """
    if not isinstance(expected, dict):
        raise ValueError("json_subset scorer requires an 'expected' object")
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    matched, total, mismatches = _subset_check(
        expected, value, "$", float(tolerance)
    )
    if not mismatches:
        return True, "JSON subset matches", 1.0
    score = (matched / total) if total else 1.0
    return False, "; ".join(mismatches), score


def score_json_not_subset(
    output: str, expected: Any, tolerance: float = 0.0
) -> tuple:
    """Pass when the output JSON does not contain every expected value.

    The not-subset counterpart of ``score_json_subset``: where that
    scorer checks that the output JSON contains every field of an
    expected object with a matching value, this one checks that it
    does not — a response that must not carry a forbidden
    status/total pair, a payload that must not echo a canned error
    shape, a result that must not contain a known-bad combination
    of fields even alongside extra ones. The comparison is the
    same subset match ``json_subset`` uses: ``expected`` is an
    object, nested objects match by subset recursively, lists
    match pairwise by position with the same length (a dict inside
    a list is itself a subset match), extra keys in the output do
    not stop the subset from matching, numbers compare numerically
    (``1`` equals ``1.0``) or within an optional ``tolerance``,
    recursively, and ``bool`` is never accepted as ``int``, so
    ``true`` does not match ``1``. An empty ``expected`` object
    matches any output object, so it fails there, while a
    non-object output cannot contain the subset and passes. An
    output that is not valid JSON fails with a score of 0.0
    rather than passing — unparseable output is not evidence the
    forbidden fields are absent, so this is not a bare negation
    of ``json_subset`` on that input. A missing or non-object
    ``expected``, an ``expected`` that is not valid strict JSON
    (not serialisable, or containing NaN/Infinity), or a
    non-numeric, negative, NaN, or infinite ``tolerance`` is a
    scorer error. The score is all-or-nothing, unlike the
    partial credit ``json_subset`` gives: 1.0 when the subset
    does not match, 0.0 when it does, so on valid JSON the
    verdict negates ``json_subset`` — that consistency check is
    pinned in the tests.
    """
    if not isinstance(expected, dict):
        raise ValueError(
            "json_not_subset scorer requires an 'expected' object"
        )
    tolerance = _validate_tolerance(tolerance, "json_not_subset")
    try:
        json.dumps(expected, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "json_not_subset scorer requires an 'expected' object "
            f"that is valid JSON: {exc}"
        ) from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    _, _, mismatches = _subset_check(expected, value, "$", tolerance)
    if mismatches:
        return (
            True,
            f"JSON subset does not match: {'; '.join(mismatches)}",
            1.0,
        )
    return (
        False,
        f"expected JSON not to contain subset {expected!r}, "
        f"got {value!r}",
        0.0,
    )


def _json_multiset_match(
    got: list, expected: list, ignore_order: bool, tolerance: float
) -> bool:
    """Whether ``got`` matches ``expected`` as a multiset under
    :func:`_json_values_equal` with the given ``tolerance``.

    Greedy pairing can miss a valid match — e.g. expected ``[1.0,
    1.2]`` vs got ``[1.1, 1.0]`` with tolerance 0.15 pairs 1.1 with
    1.0 and then has nothing left for 1.2, even though 1.1 matches
    1.2 and 1.0 matches 1.0 — so this is a maximum bipartite
    matching (Kuhn's algorithm). Lists here are small eval values,
    so the quadratic worst case is fine.
    """
    match_to: dict = {}

    def _try_match(gi: int, seen: set) -> bool:
        for ei, e in enumerate(expected):
            if ei in seen:
                continue
            if not _json_values_equal(got[gi], e, ignore_order, tolerance):
                continue
            seen.add(ei)
            if ei not in match_to or _try_match(match_to[ei], seen):
                match_to[ei] = gi
                return True
        return False

    for gi in range(len(got)):
        if not _try_match(gi, set()):
            return False
    return True


def _json_values_equal(
    got: Any, expected: Any, ignore_order: bool = False, tolerance: float = 0.0
) -> bool:
    """Deep equality for JSON values, with bool/int kept distinct.

    Numbers compare numerically, so ``1`` equals ``1.0``; with a
    nonzero ``tolerance`` they compare within that tolerance
    instead. ``True`` never equals ``1``. Dicts compare key by key —
    extra keys fail, unlike ``json_subset`` — and lists compare
    pairwise by position unless ``ignore_order`` is set, in which
    case they compare as multisets (each element encoded as
    canonical JSON, so nested structure is covered too). With a
    nonzero tolerance the multiset comparison matches elements
    pairwise instead, since canonical encodings cannot express
    "within tolerance".
    """
    if isinstance(got, bool) or isinstance(expected, bool):
        return got is expected
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(got) - float(expected)) <= tolerance
    if isinstance(got, dict) and isinstance(expected, dict):
        if set(got) != set(expected):
            return False
        return all(
            _json_values_equal(got[k], expected[k], ignore_order, tolerance)
            for k in expected
        )
    if isinstance(got, list) and isinstance(expected, list):
        if len(got) != len(expected):
            return False
        if ignore_order:
            if tolerance == 0.0:
                return sorted(_canonical_json(v) for v in got) == sorted(
                    _canonical_json(v) for v in expected
                )
            return _json_multiset_match(got, expected, ignore_order, tolerance)
        return all(
            _json_values_equal(a, b, ignore_order, tolerance)
            for a, b in zip(got, expected)
        )
    return got == expected


def score_json_equals(
    output: str,
    expected: Any,
    ignore_order: bool = False,
    tolerance: float = 0.0,
) -> tuple:
    """Pass when the output JSON is deeply equal to ``expected``.

    Unlike ``json_subset``, this is full equality: extra keys in the
    output fail the case, and lists must match pairwise by position
    (or as multisets with ``ignore_order``). Numbers compare
    numerically, so ``1`` equals ``1.0``; with a ``tolerance`` they
    compare within that tolerance instead, recursively, so a float
    answer that is close but not exact still passes. ``bool`` is
    never accepted as ``int``, so ``true`` does not equal ``1`` and
    ``1`` does not equal ``"1"``. An output that is not valid JSON
    scores 0.0, and an ``expected`` that is not valid strict JSON
    (not serialisable, or containing NaN/Infinity) is a scorer
    error, as is a non-numeric or negative ``tolerance``.
    """
    tolerance = _validate_tolerance(tolerance, "json_equals")
    try:
        json.dumps(expected, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "json_equals scorer requires an 'expected' value that is "
            f"valid JSON: {exc}"
        ) from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    if _json_values_equal(value, expected, ignore_order, tolerance):
        return True, "JSON values are equal", 1.0
    return False, f"expected {expected!r}, got {value!r}", 0.0


def score_json_not_equals(
    output: str,
    expected: Any,
    ignore_order: bool = False,
    tolerance: float = 0.0,
) -> tuple:
    """Pass when the output JSON is not deeply equal to ``expected``.

    The not-equality counterpart of ``score_json_equals``: where
    that scorer checks that the whole output JSON equals an
    expected value, this one checks that it does not — a response
    that must not be exactly a canned error object, a payload
    that must not echo a forbidden placeholder verbatim, a result
    that must differ from a known-bad answer. The comparison is
    the same deep equality ``json_equals`` uses: object key order
    does not matter, extra keys make the values differ, lists
    compare pairwise by position unless ``ignore_order`` compares
    them as multisets (nested arrays too, duplicates included),
    numbers compare numerically (``1`` equals ``1.0``) or within
    an optional ``tolerance``, recursively, and ``bool`` is never
    accepted as ``int``, so ``true`` does not equal ``1`` and
    ``1`` does not equal ``"1"``. An output that is not valid
    JSON fails with a score of 0.0 rather than passing —
    unparseable output is not evidence it differs from the
    forbidden value, so this is not a bare negation of
    ``json_equals`` on that input. A missing ``expected``, an
    ``expected`` that is not valid strict JSON (not serialisable,
    or containing NaN/Infinity), a non-boolean ``ignore_order``,
    or a non-numeric, negative, NaN, or infinite ``tolerance``
    is a scorer error. The score is all-or-nothing, like
    ``json_equals``: 1.0 when the values differ, 0.0 otherwise,
    so on valid JSON the verdict negates ``json_equals`` and the
    score complements it — that consistency check is pinned in
    the tests.
    """
    tolerance = _validate_tolerance(tolerance, "json_not_equals")
    try:
        json.dumps(expected, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "json_not_equals scorer requires an 'expected' value that is "
            f"valid JSON: {exc}"
        ) from exc
    try:
        value = json.loads(output)
    except json.JSONDecodeError as exc:
        return False, f"output is not valid JSON: {exc}", 0.0
    if _json_values_equal(value, expected, ignore_order, tolerance):
        return (
            False,
            f"expected JSON not to equal {expected!r}, got {value!r}",
            0.0,
        )
    return True, "JSON values are not equal", 1.0


def score_numeric(output: str, expected: float, tolerance: float = 0.0) -> tuple:
    """Pass when the first number in the output is within ``tolerance`` of
    ``expected``. The number may be embedded in surrounding text."""
    match = _NUMBER_RE.search(output)
    if match is None:
        return False, "no number in output", 0.0
    got = float(match.group(0))
    diff = abs(got - float(expected))
    ok = diff <= float(tolerance)
    detail = (
        f"got {got} (diff {diff})"
        if ok
        else f"expected {expected} ± {tolerance}, got {got} (diff {diff})"
    )
    return ok, detail, 1.0 if ok else 0.0


def score_not_numeric(
    output: str, expected: float, tolerance: float = 0.0
) -> tuple:
    """Pass when the first number in the output falls outside
    ``tolerance`` of ``expected``.

    The outside-the-tolerance counterpart of ``score_numeric``:
    where that scorer checks that a value lands within a
    tolerance of an expected number, this one checks that it
    does not — a measurement that must differ from a forbidden
    zero, a score that must move away from a stale value, a
    probability that must not sit at the coin-flip point. The
    number is parsed the same way ``numeric`` parses it (the
    first number in the output, which may be embedded in
    surrounding text), and an output with no number fails with
    0.0 rather than passing: there is no value to place outside
    the tolerance. A value exactly ``tolerance`` away fails,
    exactly where ``numeric`` passes it, and a tolerance of 0
    passes every number except ``expected`` itself. The score
    is all-or-nothing, like ``numeric``, so it complements
    ``numeric`` on the same output: 1.0 when the difference
    exceeds the tolerance, 0.0 when it does not. A missing or
    non-numeric ``expected`` (a bool, a string, NaN, or
    infinity included), or a non-numeric, negative, NaN, or
    infinite ``tolerance``, is a scorer error. The pass verdict
    negates ``numeric`` on the same expected value and
    tolerance whenever the output carries a number — that
    consistency check is pinned in the tests.
    """
    tolerance = _validate_tolerance(tolerance, "not_numeric")
    if (
        isinstance(expected, bool)
        or not isinstance(expected, (int, float))
        or not math.isfinite(float(expected))
    ):
        raise ValueError(
            "not_numeric scorer requires a numeric 'expected', "
            f"got {expected!r}"
        )
    expected = float(expected)
    match = _NUMBER_RE.search(output)
    if match is None:
        return False, "no number in output", 0.0
    got = float(match.group(0))
    diff = abs(got - expected)
    if diff > tolerance:
        return (
            True,
            f"got {got} outside {expected} ± {tolerance} (diff {diff})",
            1.0,
        )
    return (
        False,
        f"expected outside {expected} ± {tolerance}, "
        f"got {got} (diff {diff})",
        0.0,
    )


def score_fuzzy(
    output: str, expected: str, threshold: float = 0.8, ignore_case: bool = False
) -> tuple:
    """Pass when the output is close enough to the expected string.

    Similarity is :class:`difflib.SequenceMatcher`'s ratio on the
    stripped strings — deterministic, standard library only, no
    model. Pass when the ratio reaches ``threshold`` (default 0.8),
    which must be in [0, 1]. Partial credit: the score is the ratio
    itself, so a near miss still earns most of its weight. An exact
    match is a ratio of 1.0; an empty expected string only matches
    an empty output. With ``ignore_case``, both strings are
    case-folded before the ratio is computed, so ``"Hello World"``
    and ``"hello world"`` score 1.0.
    """
    threshold = float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("fuzzy scorer requires a 'threshold' in [0, 1]")
    ratio = difflib.SequenceMatcher(
        None,
        _fold(output.strip(), ignore_case),
        _fold(expected.strip(), ignore_case),
    ).ratio()
    ok = ratio >= threshold
    detail = (
        f"similarity {ratio:.2f} >= threshold {threshold:.2f}"
        if ok
        else f"similarity {ratio:.2f} < threshold {threshold:.2f}"
    )
    return ok, detail, ratio


def score_not_fuzzy(
    output: str, expected: str, threshold: float = 0.8, ignore_case: bool = False
) -> tuple:
    """Pass when the output is not similar enough to the expected
    string.

    The not-fuzzy counterpart of ``score_fuzzy``: where that scorer
    checks that the whole output is similar enough to an expected
    string, ``not_fuzzy`` checks that it is not — an agent that has
    to write a fresh greeting that must not read like a canned
    "hello world", a summary that must not echo the reference
    answer, a title that must differ from a forbidden one by more
    than a word. It delegates to ``fuzzy`` and negates it:
    similarity is :class:`difflib.SequenceMatcher`'s ratio on the
    stripped strings, like ``fuzzy`` — deterministic, standard
    library only, no model — and the case passes when the ratio
    falls below ``threshold`` (default 0.8), which must be in
    [0, 1]. A missing ``expected``, a non-numeric ``threshold``, a
    ``threshold`` outside [0, 1], or a non-boolean ``ignore_case``
    is a scorer error, like ``fuzzy``. With ``ignore_case``, both
    strings are case-folded before the ratio is computed, like
    ``fuzzy``. The score complements ``fuzzy`` on the same output:
    ``1`` minus the similarity ratio, so a wholly dissimilar
    output scores 1.0, one that nearly reaches the threshold
    still passes but earns little, and an exact match fails at
    0.0. A ``threshold`` of 0 fails every output, because every
    ratio reaches it, and an empty ``expected`` fails only an
    empty output, the one string similar to it. The pass verdict
    negates ``fuzzy`` and the score complements it, and against
    the string at a JSON path it agrees with
    ``json_path_not_fuzzy`` the same way — those consistency
    checks are pinned in the tests.
    """
    threshold = float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("not_fuzzy scorer requires a 'threshold' in [0, 1]")
    fuzzy_passed, _, ratio = score_fuzzy(
        output, expected, threshold, ignore_case
    )
    if fuzzy_passed:
        return (
            False,
            f"expected output not to be similar to "
            f"{expected.strip()!r}: similarity {ratio:.2f} >= "
            f"threshold {threshold:.2f}",
            1.0 - ratio,
        )
    return (
        True,
        f"similarity {ratio:.2f} < threshold {threshold:.2f}",
        1.0 - ratio,
    )


def _levenshtein_distance(a: str, b: str) -> int:
    """The edit distance between ``a`` and ``b``: the minimum number
    of single-character insertions, deletions, and substitutions
    needed to turn one into the other.

    Classic dynamic programming with two rows, so the memory is
    O(min(len(a), len(b))) instead of the full matrix. Deterministic,
    standard library only, no model.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Keep the shorter string as the row, so the working row is small.
    if len(a) > len(b):
        a, b = b, a
    previous = list(range(len(a) + 1))
    for j, b_char in enumerate(b, start=1):
        current = [j]
        for i, a_char in enumerate(a, start=1):
            cost = 0 if a_char == b_char else 1
            current.append(
                min(
                    previous[i] + 1,  # deletion
                    current[i - 1] + 1,  # insertion
                    previous[i - 1] + cost,  # substitution
                )
            )
        previous = current
    return previous[-1]


def score_levenshtein(
    output: str, expected: str, threshold: float = 0.8, ignore_case: bool = False
) -> tuple:
    """Pass when the output is close enough to the expected string,
    measured by edit distance.

    Similarity is ``1 - distance / max_len``, where ``distance`` is
    the Levenshtein edit distance and ``max_len`` is the longer of
    the two stripped strings — so a one-character typo in a long
    answer scores near 1.0 and a short answer with the same typo
    scores much lower, which is what an edit-distance scorer is
    for: it charges per edit, where ``fuzzy`` (SequenceMatcher)
    charges per matching block. Pass when the similarity reaches
    ``threshold`` (default 0.8), which must be in [0, 1]. Partial
    credit: the score is the similarity itself, so a near miss
    still earns most of its weight. An exact match is a similarity
    of 1.0; two empty strings match at 1.0, and an empty string
    against a non-empty one scores 0.0. With ``ignore_case``, both
    strings are case-folded before the distance is computed, so
    ``"Hello World"`` and ``"hello world"`` score 1.0.
    """
    threshold = float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("levenshtein scorer requires a 'threshold' in [0, 1]")
    out = _fold(output.strip(), ignore_case)
    exp = _fold(expected.strip(), ignore_case)
    max_len = max(len(out), len(exp))
    if max_len == 0:
        similarity = 1.0
        distance = 0
    else:
        distance = _levenshtein_distance(out, exp)
        similarity = 1.0 - distance / max_len
    ok = similarity >= threshold
    detail = (
        f"levenshtein distance {distance}, similarity {similarity:.2f} "
        f">= threshold {threshold:.2f}"
        if ok
        else f"levenshtein distance {distance}, similarity {similarity:.2f} "
        f"< threshold {threshold:.2f}"
    )
    return ok, detail, similarity


def score_not_levenshtein(
    output: str, expected: str, threshold: float = 0.8, ignore_case: bool = False
) -> tuple:
    """Pass when the output is not close enough to the expected
    string, measured by edit distance.

    The not-levenshtein counterpart of ``score_levenshtein``:
    where that scorer checks that the whole output is close
    enough to an expected string, ``not_levenshtein`` checks
    that it is not — an agent that has to write a fresh code
    snippet that must not be a one-character edit of a forbidden
    one, a command that must differ from a canned command by
    more than a misspelled flag, a short answer that must not
    be within a letter or two of a leaked one. It delegates to
    ``levenshtein`` and negates it: similarity is
    ``1 - distance / max_len``, where ``distance`` is the
    Levenshtein edit distance and ``max_len`` is the longer of
    the two stripped strings, like ``levenshtein`` —
    deterministic, standard library only, no model — and the
    case passes when the similarity falls below ``threshold``
    (default 0.8), which must be in [0, 1]. A missing
    ``expected``, a non-numeric ``threshold``, a ``threshold``
    outside [0, 1], or a non-boolean ``ignore_case`` is a scorer
    error, like ``levenshtein``. With ``ignore_case``, both
    strings are case-folded before the distance is computed,
    like ``levenshtein``. The score complements ``levenshtein``
    on the same output: ``1`` minus the similarity, so a wholly
    dissimilar output scores 1.0, one that nearly reaches the
    threshold still passes but earns little, and an exact match
    fails at 0.0. A ``threshold`` of 0 fails every output,
    because every similarity reaches it, and an empty
    ``expected`` fails only an empty output, the one string
    close to it. The pass verdict negates ``levenshtein`` and
    the score complements it, and against the string at a JSON
    path it agrees with ``json_path_not_levenshtein`` the same
    way — those consistency checks are pinned in the tests.
    """
    threshold = float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "not_levenshtein scorer requires a 'threshold' in [0, 1]"
        )
    lev_passed, detail, similarity = score_levenshtein(
        output, expected, threshold, ignore_case
    )
    if lev_passed:
        return (
            False,
            f"expected output not to be close to "
            f"{expected.strip()!r}: {detail}",
            1.0 - similarity,
        )
    return True, detail, 1.0 - similarity


def score_judge(output: str, case: Case, judges: Optional[dict] = None) -> tuple:
    """Score one case's output with a judge.

    The scorer spec names the judge (default ``"stub"``) and carries a
    ``rubric`` dict::

        {"type": "judge", "judge": "stub", "rubric": {"criteria": [...]}}

    ``judges`` maps judge names to callables
    ``judge(prompt, output, rubric) -> JudgeVerdict | dict``; when it
    is None the built-in registry (:data:`agent_evals.judge.DEFAULT_JUDGES`,
    just the deterministic stub judge) is used. A judge that raises, or
    returns something that is not a verdict, is a scorer error. The
    detail carries the judge's rationale, so the report says *why* the
    output scored the way it did.
    """
    spec = case.scorer
    rubric = spec.get("rubric")
    if not isinstance(rubric, dict):
        raise ValueError("judge scorer requires a 'rubric' object")
    name = str(spec.get("judge", "stub"))
    registry = DEFAULT_JUDGES if judges is None else judges
    judge = registry.get(name)
    if judge is None:
        known = ", ".join(sorted(registry)) or "(none)"
        raise ValueError(
            f"unknown judge {name!r}; known judges: {known}"
        )
    if not callable(judge):
        raise ValueError(f"judge {name!r} is not callable")
    try:
        verdict = coerce_verdict(judge(case.prompt, output, rubric))
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - a failing judge is a scorer error
        raise ValueError(f"judge {name!r} failed: {exc}") from exc
    detail = f"judge {name!r}: score {verdict.score:.2f}"
    if verdict.rationale:
        detail += f" — {verdict.rationale}"
    return verdict.passed, detail, verdict.score


# Every scorer ``score_case`` knows, in the same order as the README
# table: (type, a minimal valid example spec, one-line description).
# The example specs are real specs — ``score_case`` accepts each one —
# so the registry doubles as the source of truth for ``--list-scorers``
# and as the consistency check that the listing never drifts from the
# dispatcher: a scorer added to ``score_case`` without a registry entry
# (or vice versa) fails the tests in ``tests/test_list_scorers.py``.
# The descriptions mirror the README table's "passes when" column; keep
# the two in sync when either changes.
SCORER_TYPES = (
    ("exact", {"expected": "19"},
     "output equals the expected string"),
    ("not_exact", {"expected": "failed"},
     "output does not equal the expected string"),
    ("contains", {"substring": "hello"},
     "output contains the substring"),
    ("contains_all", {"substrings": ["hello", "world"]},
     "output contains every listed substring"),
    ("contains_any", {"substrings": ["hello", "hi"]},
     "output contains at least one listed substring"),
    ("keyword_order", {"keywords": ["step", "verify", "done"]},
     "the output contains the keywords in the given order"),
    ("not_keyword_order", {"keywords": ["step", "verify", "done"]},
     "the output does not contain the keywords in the given order"),
    ("not_contains", {"substrings": ["as an AI", "sorry"]},
     "output contains none of the listed substrings"),
    ("not_contains_all", {"substrings": ["hello", "world"]},
     "output is missing at least one listed substring"),
    ("not_contains_any", {"substrings": ["hello", "hi"]},
     "none of the listed substrings appears in the output"),
    ("count", {"substring": "step", "min": 2, "max": 3},
     "output contains the substring a bounded number of times"),
    ("not_count", {"substring": "step", "min": 2, "max": 3},
     "output contains the substring a number of times outside the bounded range"),
    ("regex", {"pattern": r"^\d+$"},
     "the regex matches anywhere in the output"),
    ("regex_count", {"pattern": r"\d+", "min": 2, "max": 3},
     "the regex matches a bounded number of times"),
    ("not_regex_count", {"pattern": r"\d+", "min": 2, "max": 3},
     "the regex matches a number of times outside the bounded range"),
    ("regex_any", {"patterns": [r"^\d+$", "yes|no"]},
     "at least one of the listed regexes matches anywhere in the output"),
    ("regex_all", {"patterns": [r"^\d+$", "yes|no"]},
     "every listed regex matches anywhere in the output"),
    ("not_regex", {"patterns": [r"error", r"fail"]},
     "the output matches none of the listed regexes"),
    ("not_regex_all", {"patterns": [r"^\d+$", "yes|no"]},
     "not every listed regex matches anywhere in the output"),
    ("not_regex_any", {"patterns": [r"^\d+$", "yes|no"]},
     "none of the listed regexes matches anywhere in the output"),
    ("word_count", {"min": 10, "max": 50},
     "the output has a bounded number of words"),
    ("not_word_count", {"min": 10, "max": 50},
     "the output has a number of words outside the bounded range"),
    ("unique_words", {"min": 5, "max": 20},
     "the output has a bounded number of distinct words"),
    ("not_unique_words", {"min": 5, "max": 20},
     "the output has a number of distinct words outside the bounded range"),
    ("sentence_count", {"min": 2, "max": 5},
     "the output has a bounded number of sentences"),
    ("not_sentence_count", {"min": 2, "max": 5},
     "the output has a number of sentences outside the bounded range"),
    ("keyword_density", {"keywords": ["step", "verify"], "min": 0.02, "max": 0.10},
     "keyword density falls in a bounded range"),
    ("not_keyword_density", {"keywords": ["step", "verify"], "min": 0.02, "max": 0.10},
     "keyword density falls outside the bounded range"),
    ("avg_sentence_length", {"min": 8, "max": 25},
     "average words per sentence falls in a bounded range"),
    ("not_avg_sentence_length", {"min": 8, "max": 25},
     "average words per sentence falls outside the bounded range"),
    ("sentence_length_variance", {"min": 1, "max": 4},
     "sentence-length variance falls in a bounded range"),
    ("not_sentence_length_variance", {"min": 1, "max": 4},
     "sentence-length variance falls outside the bounded range"),
    ("avg_word_length", {"min": 4, "max": 8},
     "average word length in characters falls in a bounded range"),
    ("not_avg_word_length", {"min": 4, "max": 8},
     "average word length in characters falls outside the bounded range"),
    ("word_length_variance", {"min": 1, "max": 9},
     "word-length variance falls in a bounded range"),
    ("not_word_length_variance", {"min": 1, "max": 9},
     "word-length variance falls outside the bounded range"),
    ("readability", {"min": 60, "max": 90},
     "Flesch reading ease falls in a bounded range"),
    ("not_readability", {"min": 60, "max": 90},
     "Flesch reading ease falls outside the bounded range"),
    ("syllable_count", {"min": 5, "max": 20},
     "the output has a bounded number of syllables"),
    ("not_syllable_count", {"min": 5, "max": 20},
     "the output has a number of syllables outside the bounded range"),
    ("type_token_ratio", {"min": 0.5, "max": 0.9},
     "type-token ratio falls in a bounded range"),
    ("not_type_token_ratio", {"min": 0.5, "max": 0.9},
     "type-token ratio falls outside the bounded range"),
    ("hapax_ratio", {"min": 0.5, "max": 0.9},
     "hapax ratio falls in a bounded range"),
    ("not_hapax_ratio", {"min": 0.5, "max": 0.9},
     "hapax ratio falls outside the bounded range"),
    ("stopword_ratio", {"min": 0.1, "max": 0.4},
     "stopword ratio falls in a bounded range"),
    ("not_stopword_ratio", {"min": 0.1, "max": 0.4},
     "stopword ratio falls outside the bounded range"),
    ("content_word_ratio", {"min": 0.6, "max": 0.9},
     "content word ratio falls in a bounded range"),
    ("not_content_word_ratio", {"min": 0.6, "max": 0.9},
     "content word ratio falls outside the bounded range"),
    ("contains_regex", {"pattern": r"^\d+$"},
     "the regex matches anywhere in the output"),
    ("not_contains_regex", {"pattern": r"^\d+$"},
     "the output contains no match for the regex"),
    ("json_schema", {"schema": {"name": "str", "age": "int"}},
     "output is valid JSON with the given shape"),
    ("json_not_schema", {"schema": {"error": "str"}},
     "output is valid JSON without the given shape"),
    ("json_path", {"path": "$.result.total", "expected": 42},
     "the value at the JSON path equals the expected value"),
    ("json_path_not_exact", {"path": "$.result.status", "expected": "failed"},
     "the value at the JSON path does not equal the expected value"),
    ("json_path_numeric", {"path": "$.result.score", "min": 80, "max": 100},
     "the number at the JSON path falls in a bounded range"),
    ("json_path_not_numeric", {"path": "$.result.score", "min": 80, "max": 100},
     "the number at the JSON path falls outside the bounded range"),
    ("json_path_count", {"path": "$.items", "min": 2, "max": 5},
     "the number of items at the JSON path falls in a bounded range"),
    ("json_path_not_count", {"path": "$.items", "min": 2, "max": 5},
     "the number of items at the JSON path falls outside the bounded range"),
    ("json_path_length", {"path": "$.message", "min": 5, "max": 50},
     "the length of the value at the JSON path falls in a bounded range"),
    ("json_path_not_length", {"path": "$.message", "min": 5, "max": 50},
     "the length of the value at the JSON path falls outside the bounded range"),
    ("json_path_exists", {"path": "$.result.id"},
     "the value at the JSON path exists"),
    ("json_path_not_exists", {"path": "$.result.error"},
     "the value at the JSON path does not exist"),
    ("json_path_type", {"path": "$.result.total", "expected_type": "int"},
     "the value at the JSON path has the expected type"),
    ("json_path_not_type", {"path": "$.result.total", "expected_type": "str"},
     "the value at the JSON path does not have the named type"),
    ("json_path_type_any", {"path": "$.result.total", "expected_types": ["int", "float"]},
     "the value at the JSON path has one of the listed types"),
    ("json_path_not_type_any", {"path": "$.result.total", "expected_types": ["str", "null"]},
     "the value at the JSON path has none of the listed types"),
    ("json_path_keys_all", {"path": "$.result", "keys": ["id", "status", "total"]},
     "the object at the JSON path has every listed key"),
    ("json_path_keys_any", {"path": "$.result", "keys": ["id", "uuid"]},
     "the object at the JSON path has at least one listed key"),
    ("json_path_not_keys_any", {"path": "$.result", "keys": ["password", "token"]},
     "the object at the JSON path has none of the listed keys"),
    ("json_path_regex", {"path": "$.result.id", "pattern": r"^USR-\d+$"},
     "the string at the JSON path matches the regex"),
    ("json_path_not_regex", {"path": "$.message", "patterns": [r"error", r"fail"]},
     "the string at the JSON path matches none of the listed regexes"),
    ("json_path_contains", {"path": "$.message", "substring": "hello"},
     "the string at the JSON path contains the substring"),
    ("json_path_not_contains", {"path": "$.message", "substrings": ["as an AI", "sorry"]},
     "the string at the JSON path contains none of the listed substrings"),
    ("json_path_regex_any", {"path": "$.message", "patterns": [r"^\d+$", "yes|no"]},
     "at least one of the listed regexes matches anywhere in the string at the JSON path"),
    ("json_path_regex_all", {"path": "$.message", "patterns": [r"^\d+$", "yes|no"]},
     "every listed regex matches anywhere in the string at the JSON path"),
    ("json_path_not_regex_all", {"path": "$.message", "patterns": [r"^\d+$", "yes|no"]},
     "not every listed regex matches anywhere in the string at the JSON path"),
    ("json_path_not_regex_any", {"path": "$.message", "patterns": [r"^\d+$", "yes|no"]},
     "none of the listed regexes matches anywhere in the string at the JSON path"),
    ("json_path_one_of", {"path": "$.result.status", "values": ["ok", "done", "pending"]},
     "the value at the JSON path equals one of the listed values"),
    ("json_path_not_one_of", {"path": "$.result.status", "values": ["failed", "error"]},
     "the value at the JSON path equals none of the listed values"),
    ("json_path_starts_with", {"path": "$.message", "prefix": "The answer is"},
     "the string at the JSON path starts with the prefix"),
    ("json_path_starts_with_any", {"path": "$.message", "prefixes": ["The answer is", "Answer:"]},
     "the string at the JSON path starts with at least one listed prefix"),
    ("json_path_ends_with", {"path": "$.message", "suffix": "is 42"},
     "the string at the JSON path ends with the suffix"),
    ("json_path_ends_with_any", {"path": "$.message", "suffixes": ["is 42", "Thank you"]},
     "the string at the JSON path ends with at least one listed suffix"),
    ("json_path_fuzzy", {"path": "$.message", "expected": "hello world", "threshold": 0.8},
     "the string at the JSON path is similar enough to the expected string"),
    ("json_path_levenshtein", {"path": "$.message", "expected": "hello world", "threshold": 0.8},
     "the string at the JSON path is close enough to the expected string by edit distance"),
    ("json_path_word_count", {"path": "$.summary", "min": 10, "max": 50},
     "the string at the JSON path has a bounded number of words"),
    ("json_path_not_word_count", {"path": "$.summary", "min": 10, "max": 50},
     "the string at the JSON path has a number of words outside the bounded range"),
    ("json_path_unique_words", {"path": "$.summary", "min": 5, "max": 20},
     "the string at the JSON path has a bounded number of distinct words"),
    ("json_path_not_unique_words", {"path": "$.summary", "min": 5, "max": 20},
     "the string at the JSON path has a number of distinct words outside the bounded range"),
    ("json_path_sentence_count", {"path": "$.summary", "min": 2, "max": 5},
     "the string at the JSON path has a bounded number of sentences"),
    ("json_path_not_sentence_count", {"path": "$.summary", "min": 2, "max": 5},
     "the string at the JSON path has a number of sentences outside the bounded range"),
    ("json_path_avg_sentence_length", {"path": "$.summary", "min": 8, "max": 25},
     "the average words per sentence of the string at the JSON path falls in a bounded range"),
    ("json_path_not_avg_sentence_length", {"path": "$.summary", "min": 8, "max": 25},
     "the average words per sentence of the string at the JSON path falls outside the bounded range"),
    ("json_path_sentence_length_variance", {"path": "$.summary", "min": 1, "max": 4},
     "the sentence-length variance of the string at the JSON path falls in a bounded range"),
    ("json_path_not_sentence_length_variance", {"path": "$.summary", "min": 1, "max": 4},
     "the sentence-length variance of the string at the JSON path falls outside the bounded range"),
    ("json_path_avg_word_length", {"path": "$.summary", "min": 4, "max": 8},
     "the average word length in characters of the string at the JSON path falls in a bounded range"),
    ("json_path_not_avg_word_length", {"path": "$.summary", "min": 4, "max": 8},
     "the average word length in characters of the string at the JSON path falls outside the bounded range"),
    ("json_path_word_length_variance", {"path": "$.summary", "min": 1, "max": 9},
     "the word-length variance of the string at the JSON path falls in a bounded range"),
    ("json_path_not_word_length_variance", {"path": "$.summary", "min": 1, "max": 9},
     "the word-length variance of the string at the JSON path falls outside the bounded range"),
    ("json_path_readability", {"path": "$.summary", "min": 60, "max": 90},
     "the Flesch reading ease of the string at the JSON path falls in a bounded range"),
    ("json_path_not_readability", {"path": "$.summary", "min": 60, "max": 90},
     "the Flesch reading ease of the string at the JSON path falls outside the bounded range"),
    ("json_path_syllable_count", {"path": "$.summary", "min": 5, "max": 20},
     "the string at the JSON path has a bounded number of syllables"),
    ("json_path_not_syllable_count", {"path": "$.summary", "min": 5, "max": 20},
     "the string at the JSON path has a number of syllables outside the bounded range"),
    ("json_path_type_token_ratio", {"path": "$.summary", "min": 0.5, "max": 0.9},
     "the type-token ratio of the string at the JSON path falls in a bounded range"),
    ("json_path_not_type_token_ratio", {"path": "$.summary", "min": 0.5, "max": 0.9},
     "the type-token ratio of the string at the JSON path falls outside the bounded range"),
    ("json_path_hapax_ratio", {"path": "$.summary", "min": 0.5, "max": 0.9},
     "the hapax ratio of the string at the JSON path falls in a bounded range"),
    ("json_path_not_hapax_ratio", {"path": "$.summary", "min": 0.5, "max": 0.9},
     "the hapax ratio of the string at the JSON path falls outside the bounded range"),
    ("json_path_stopword_ratio", {"path": "$.summary", "min": 0.1, "max": 0.4},
     "the stopword ratio of the string at the JSON path falls in a bounded range"),
    ("json_path_not_stopword_ratio", {"path": "$.summary", "min": 0.1, "max": 0.4},
     "the stopword ratio of the string at the JSON path falls outside the bounded range"),
    ("json_path_content_word_ratio", {"path": "$.summary", "min": 0.6, "max": 0.9},
     "the content word ratio of the string at the JSON path falls in a bounded range"),
    ("json_path_not_content_word_ratio", {"path": "$.summary", "min": 0.6, "max": 0.9},
     "the content word ratio of the string at the JSON path falls outside the bounded range"),
    ("json_path_keyword_density", {"path": "$.summary", "keywords": ["step", "verify"], "min": 0.02, "max": 0.10},
     "the keyword density of the string at the JSON path falls in a bounded range"),
    ("json_path_not_keyword_density", {"path": "$.summary", "keywords": ["step", "verify"], "min": 0.02, "max": 0.10},
     "the keyword density of the string at the JSON path falls outside the bounded range"),
    ("json_path_keyword_order", {"path": "$.summary", "keywords": ["step", "verify", "done"]},
     "the string at the JSON path contains the keywords in the given order"),
    ("json_path_not_keyword_order", {"path": "$.summary", "keywords": ["step", "verify", "done"]},
     "the string at the JSON path does not contain the keywords in the given order"),
    ("json_path_contains_all", {"path": "$.summary", "substrings": ["hello", "world"]},
     "the string at the JSON path contains every listed substring"),
    ("json_path_not_contains_all", {"path": "$.summary", "substrings": ["hello", "world"]},
     "the string at the JSON path is missing at least one listed substring"),
    ("json_path_contains_any", {"path": "$.summary", "substrings": ["hello", "hi"]},
     "the string at the JSON path contains at least one listed substring"),
    ("json_path_not_contains_any", {"path": "$.summary", "substrings": ["hello", "hi"]},
     "the string at the JSON path contains none of the listed substrings"),
    ("json_path_contains_regex", {"path": "$.message", "pattern": r"\d+"},
     "the string at the JSON path contains a match for the regex"),
    ("json_path_not_contains_regex", {"path": "$.message", "pattern": r"\d+"},
     "the string at the JSON path contains no match for the regex"),
    ("json_path_regex_count", {"path": "$.message", "pattern": r"\d+", "min": 2, "max": 3},
     "the regex matches a bounded number of times in the string at the JSON path"),
    ("json_path_not_regex_count", {"path": "$.message", "pattern": r"\d+", "min": 2, "max": 3},
     "the regex matches a number of times outside the bounded range in the string at the JSON path"),
    ("json_path_substring_count", {"path": "$.message", "substring": "step", "min": 2, "max": 3},
     "the literal substring occurs a bounded number of times in the string at the JSON path"),
    ("json_path_not_substring_count", {"path": "$.message", "substring": "step", "min": 2, "max": 3},
     "the literal substring occurs a number of times outside the bounded range in the string at the JSON path"),
    ("json_path_not_starts_with", {"path": "$.message", "prefix": "Sorry"},
     "the string at the JSON path does not start with the prefix"),
    ("json_path_not_starts_with_any", {"path": "$.message", "prefixes": ["Sorry", "As an AI"]},
     "the string at the JSON path starts with none of the listed prefixes"),
    ("json_path_not_ends_with", {"path": "$.message", "suffix": "etc."},
     "the string at the JSON path does not end with the suffix"),
    ("json_path_not_ends_with_any", {"path": "$.message", "suffixes": ["etc.", "and so on"]},
     "the string at the JSON path ends with none of the listed suffixes"),
    ("json_path_not_fuzzy", {"path": "$.message", "expected": "hello world", "threshold": 0.8},
     "the string at the JSON path is not similar to the expected string"),
    ("json_path_not_levenshtein", {"path": "$.message", "expected": "hello world", "threshold": 0.8},
     "the string at the JSON path is not close to the expected string by edit distance"),
    ("json_subset", {"expected": {"status": "ok", "total": 42}},
     "the output JSON contains every expected field with a matching value"),
    ("json_not_subset", {"expected": {"status": "failed"}},
     "the output JSON does not contain every expected field with a matching value"),
    ("json_equals", {"expected": {"status": "ok", "total": 42}},
     "the output JSON is deeply equal to the expected value"),
    ("json_not_equals", {"expected": {"status": "failed"}},
     "the output JSON is not deeply equal to the expected value"),
    ("fuzzy", {"expected": "hello world", "threshold": 0.8},
     "the output is similar enough to the expected string"),
    ("not_fuzzy", {"expected": "hello world", "threshold": 0.8},
     "the output is not similar to the expected string"),
    ("levenshtein", {"expected": "hello world", "threshold": 0.8},
     "the output is close enough to the expected string by edit distance"),
    ("not_levenshtein", {"expected": "hello world", "threshold": 0.8},
     "the output is not close to the expected string by edit distance"),
    ("starts_with", {"prefix": "The answer is"},
     "the output starts with the prefix"),
    ("not_starts_with", {"prefix": "Sorry"},
     "the output does not start with the prefix"),
    ("starts_with_any", {"prefixes": ["The answer is", "Answer:"]},
     "the output starts with at least one listed prefix"),
    ("not_starts_with_any", {"prefixes": ["Sorry", "As an AI"]},
     "the output starts with none of the listed prefixes"),
    ("ends_with", {"suffix": "is 42"},
     "the output ends with the suffix"),
    ("not_ends_with", {"suffix": "etc."},
     "the output does not end with the suffix"),
    ("ends_with_any", {"suffixes": ["is 42", "Thank you"]},
     "the output ends with at least one listed suffix"),
    ("not_ends_with_any", {"suffixes": ["etc.", "and so on"]},
     "the output ends with none of the listed suffixes"),
    ("one_of", {"values": ["yes", "no", "maybe"]},
     "the output equals one of the listed values"),
    ("not_one_of", {"values": ["failed", "error"]},
     "the output equals none of the listed values"),
    ("length", {"min_length": 10, "max_length": 100},
     "the output's length falls in the range"),
    ("not_length", {"min_length": 10, "max_length": 100},
     "the output's length falls outside the range"),
    ("range", {"min": 0, "max": 100},
     "the first number in the output falls in the range"),
    ("not_range", {"min": 0, "max": 100},
     "the first number in the output falls outside the range"),
    ("numeric", {"expected": 3.333, "tolerance": 0.001},
     "the first number in the output is within tolerance of expected"),
    ("not_numeric", {"expected": 0, "tolerance": 0.001},
     "the first number in the output is outside tolerance of expected"),
    ("judge", {"judge": "stub", "rubric": {"criteria": [
        {"name": "mentions hello", "must_mention": ["hello"]}]}},
     "a judge scores the output against a rubric"),
)


def format_scorer_list() -> str:
    """Render the scorer registry as plain text for ``--list-scorers``.

    One line per scorer — type, example spec, what it passes on — so
    someone writing a suite file can see every scorer and its shape
    without opening the README. The spec is rendered as compact JSON
    in the same key order as the registry entry.
    """
    lines = [f"Scorers ({len(SCORER_TYPES)}):"]
    width = max(len(kind) for kind, _, _ in SCORER_TYPES)
    for kind, spec, description in SCORER_TYPES:
        example = json.dumps({"type": kind, **spec})
        lines.append(f"  {kind:<{width}}  {example}  {description}")
    return "\n".join(lines)


def score_case(case: Case, output: str, judges: Optional[dict] = None) -> tuple:
    """Score one case's output. Returns (passed, detail, score) where
    ``score`` is in [0, 1]: 1.0 on a pass, 0.0 on a fail, or a fraction
    when the scorer gives partial credit (see ``score_contains_all``,
    ``score_keyword_order``, ``score_not_contains``, ``score_count``, ``score_regex_count``,
    ``score_word_count``, ``score_unique_words``,
    ``score_sentence_count``, ``score_avg_sentence_length``,
    ``score_sentence_length_variance``, ``score_avg_word_length``,
    ``score_word_length_variance``, ``score_readability``,
    ``score_syllable_count``, ``score_regex_all``, ``score_not_regex``,
    ``score_keyword_density``, ``score_type_token_ratio``,
    ``score_hapax_ratio``, ``score_stopword_ratio``,
    ``score_content_word_ratio``, ``score_fuzzy``, ``score_not_fuzzy``, ``score_levenshtein``, ``score_not_levenshtein``, ``score_starts_with``, ``score_not_starts_with``, ``score_starts_with_any``, ``score_not_starts_with_any``, ``score_ends_with``, ``score_not_ends_with``, ``score_ends_with_any``, ``score_not_ends_with_any``, ``score_length``, ``score_range``, ``score_json_path_numeric``, ``score_json_path_count``, ``score_json_path_length``, ``score_json_path_not_contains``, ``score_json_path_regex_all``, ``score_json_path_sentence_length_variance``, ``score_json_path_avg_word_length``, ``score_json_path_word_length_variance``, ``score_json_path_readability``, ``score_json_path_syllable_count``, ``score_json_path_type_token_ratio``, ``score_json_path_hapax_ratio``, ``score_json_path_stopword_ratio``, ``score_json_path_content_word_ratio``, ``score_json_path_keyword_density``, ``score_json_path_keyword_order``, ``score_json_path_not_keyword_order``, ``score_json_path_contains_all``, ``score_json_path_regex_count``, ``score_json_path_not_starts_with``, ``score_json_path_not_starts_with_any``, ``score_json_path_not_ends_with``, ``score_json_path_not_ends_with_any``, ``score_json_path_starts_with_any``, ``score_json_path_ends_with_any``, ``score_json_path_not_fuzzy``, ``score_json_path_not_levenshtein``, and ``score_judge``). ``judges`` is the registry of judge callables
    used by a ``judge`` scorer; None means the built-in registry.
    The string scorers (``contains``, ``contains_all``,
    ``contains_any``, ``keyword_order``, ``not_keyword_order``, ``not_contains``, ``not_contains_all``, ``not_contains_any``, ``count``, ``not_count``, ``starts_with``, ``not_starts_with``, ``starts_with_any``, ``not_starts_with_any``,
    ``ends_with``, ``not_ends_with``, ``ends_with_any``, ``not_ends_with_any``, ``one_of``, ``not_one_of``) and the ``exact``, ``not_exact``, ``fuzzy``,
    ``not_fuzzy``, ``levenshtein``, ``not_levenshtein``, ``regex``,
    ``contains_regex``, ``not_contains_regex``, ``regex_count``, ``not_regex_count``, ``regex_any``, ``regex_all``, ``not_regex``, ``not_regex_all``, ``not_regex_any``, ``json_path_regex``, ``json_path_not_regex``, ``json_path_contains``, ``json_path_not_contains``, ``json_path_regex_any``, ``json_path_regex_all``, ``json_path_not_regex_all``, ``json_path_not_regex_any``, ``json_path_keyword_order``, ``json_path_not_keyword_order``, ``json_path_contains_all``, ``json_path_not_contains_all``, ``json_path_contains_any``, ``json_path_not_contains_any``, ``json_path_contains_regex``, ``json_path_not_contains_regex``, ``json_path_regex_count``, ``json_path_not_regex_count``, ``json_path_substring_count``, ``json_path_not_substring_count``, ``json_path_not_starts_with``, ``json_path_not_starts_with_any``, ``json_path_not_ends_with``, ``json_path_not_ends_with_any``, ``json_path_not_fuzzy``, ``json_path_not_levenshtein``, ``json_path_starts_with_any``, ``json_path_ends_with_any``, ``unique_words``, ``not_unique_words``, and
    ``keyword_density``, ``not_keyword_density``, ``type_token_ratio``,
    ``not_type_token_ratio``, ``hapax_ratio``, ``not_hapax_ratio``, and
    ``stopword_ratio``, ``not_stopword_ratio``, ``content_word_ratio``, and
    ``not_content_word_ratio``
    scorers accept an optional
    ``"ignore_case": true`` in the spec:
    both the expected strings and the output are case-folded before
    comparing (``regex``, ``contains_regex``, ``not_contains_regex``, ``regex_count``,
    ``not_regex_count``, ``regex_any``, ``regex_all``, ``not_regex``, ``not_regex_all``, and ``not_regex_any`` match with
    ``re.IGNORECASE``), so
    ``"Hello"`` matches ``"hello"``; scores and partial credit are
    unchanged, and a non-boolean value is a scorer error."""
    spec = case.scorer
    kind = spec.get("type")
    if kind == "exact":
        return score_exact(
            output,
            str(spec["expected"]),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_exact":
        if "expected" not in spec:
            raise ValueError(
                "not_exact scorer requires an 'expected' value"
            )
        return score_not_exact(
            output,
            str(spec["expected"]),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "contains":
        return score_contains(
            output,
            str(spec["substring"]),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "contains_all":
        return score_contains_all(
            output,
            _as_substring_list(spec, kind),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "contains_any":
        return score_contains_any(
            output,
            _as_substring_list(spec, kind),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "keyword_order":
        return score_keyword_order(
            output,
            _as_substring_list(spec, kind, key="keywords"),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_keyword_order":
        keywords = spec.get("keywords")
        if not isinstance(keywords, list):
            raise ValueError(
                "not_keyword_order scorer requires a 'keywords' list"
            )
        return score_not_keyword_order(
            output,
            keywords,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_contains":
        return score_not_contains(
            output,
            _as_substring_list(spec, kind),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_contains_all":
        substrings = spec.get("substrings")
        if not isinstance(substrings, list):
            raise ValueError(
                "not_contains_all scorer requires a 'substrings' list"
            )
        return score_not_contains_all(
            output,
            substrings,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_contains_any":
        substrings = spec.get("substrings")
        if not isinstance(substrings, list):
            raise ValueError(
                "not_contains_any scorer requires a 'substrings' list"
            )
        return score_not_contains_any(
            output,
            substrings,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "count":
        if "substring" not in spec:
            raise ValueError("count scorer requires a 'substring' value")
        substring = spec["substring"]
        if not isinstance(substring, str) or not substring:
            raise ValueError(
                "count scorer requires a non-empty 'substring' string"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_count(
            output,
            substring,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_count":
        if "substring" not in spec:
            raise ValueError("not_count scorer requires a 'substring' value")
        substring = spec["substring"]
        if not isinstance(substring, str) or not substring:
            raise ValueError(
                "not_count scorer requires a non-empty 'substring' string"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_count(
            output,
            substring,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "regex":
        return score_regex(
            output,
            str(spec["pattern"]),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "contains_regex":
        if "pattern" not in spec:
            raise ValueError("contains_regex scorer requires a 'pattern' value")
        return score_contains_regex(
            output,
            spec["pattern"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_contains_regex":
        if "pattern" not in spec:
            raise ValueError(
                "not_contains_regex scorer requires a 'pattern' value"
            )
        return score_not_contains_regex(
            output,
            spec["pattern"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "regex_count":
        if "pattern" not in spec:
            raise ValueError("regex_count scorer requires a 'pattern' value")
        pattern = spec["pattern"]
        if not isinstance(pattern, str):
            raise ValueError(
                "regex_count scorer requires a string 'pattern', "
                f"got {type(pattern).__name__}"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "regex_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "regex_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_regex_count(
            output,
            pattern,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_regex_count":
        if "pattern" not in spec:
            raise ValueError("not_regex_count scorer requires a 'pattern' value")
        pattern = spec["pattern"]
        if not isinstance(pattern, str):
            raise ValueError(
                "not_regex_count scorer requires a string 'pattern', "
                f"got {type(pattern).__name__}"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_regex_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_regex_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_regex_count(
            output,
            pattern,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "regex_any":
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError("regex_any scorer requires a 'patterns' list")
        return score_regex_any(
            output,
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "regex_all":
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError("regex_all scorer requires a 'patterns' list")
        return score_regex_all(
            output,
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_regex":
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError("not_regex scorer requires a 'patterns' list")
        return score_not_regex(
            output,
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_regex_all":
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError(
                "not_regex_all scorer requires a 'patterns' list"
            )
        return score_not_regex_all(
            output,
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_regex_any":
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError(
                "not_regex_any scorer requires a 'patterns' list"
            )
        return score_not_regex_any(
            output,
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "word_count":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "word_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "word_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_word_count(output, minimum, maximum)
    if kind == "not_word_count":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_word_count scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_word_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_word_count(output, minimum, maximum)
    if kind == "unique_words":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "unique_words scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "unique_words scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_unique_words(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_unique_words":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_unique_words scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_unique_words scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_unique_words(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "sentence_count":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "sentence_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "sentence_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_sentence_count(output, minimum, maximum)
    if kind == "not_sentence_count":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_sentence_count scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_sentence_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_sentence_count(output, minimum, maximum)
    if kind == "avg_sentence_length":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "avg_sentence_length scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "avg_sentence_length scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_avg_sentence_length(output, minimum, maximum)
    if kind == "not_avg_sentence_length":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_avg_sentence_length scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_avg_sentence_length scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_avg_sentence_length(output, minimum, maximum)
    if kind == "sentence_length_variance":
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "sentence_length_variance scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "sentence_length_variance scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_sentence_length_variance(output, minimum, maximum)
    if kind == "not_sentence_length_variance":
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_sentence_length_variance scorer requires at least "
                "one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_sentence_length_variance scorer requires 'min' <= "
                f"'max', got {minimum} > {maximum}"
            )
        return score_not_sentence_length_variance(output, minimum, maximum)
    if kind == "avg_word_length":
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "avg_word_length scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "avg_word_length scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_avg_word_length(output, minimum, maximum)
    if kind == "not_avg_word_length":
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_avg_word_length scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_avg_word_length scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_avg_word_length(output, minimum, maximum)
    if kind == "word_length_variance":
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "word_length_variance scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "word_length_variance scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_word_length_variance(output, minimum, maximum)
    if kind == "not_word_length_variance":
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_word_length_variance scorer requires at least "
                "one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_word_length_variance scorer requires 'min' <= "
                f"'max', got {minimum} > {maximum}"
            )
        return score_not_word_length_variance(output, minimum, maximum)
    if kind == "readability":
        minimum = _as_range_bound(spec, "min", kind)
        maximum = _as_range_bound(spec, "max", kind)
        for bound, key in ((minimum, "min"), (maximum, "max")):
            if bound is not None and not math.isfinite(bound):
                raise ValueError(
                    f"readability scorer requires {key!r} to be a finite number"
                )
        if minimum is None and maximum is None:
            raise ValueError(
                "readability scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "readability scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_readability(output, minimum, maximum)
    if kind == "not_readability":
        minimum = _as_range_bound(spec, "min", kind)
        maximum = _as_range_bound(spec, "max", kind)
        for bound, key in ((minimum, "min"), (maximum, "max")):
            if bound is not None and not math.isfinite(bound):
                raise ValueError(
                    f"not_readability scorer requires {key!r} to be a "
                    "finite number"
                )
        if minimum is None and maximum is None:
            raise ValueError(
                "not_readability scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_readability scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_readability(output, minimum, maximum)
    if kind == "syllable_count":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "syllable_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "syllable_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_syllable_count(output, minimum, maximum)
    if kind == "not_syllable_count":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_syllable_count scorer requires at least one "
                "of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_syllable_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_syllable_count(output, minimum, maximum)
    if kind == "keyword_density":
        keywords = _as_keyword_list(spec, kind)
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "keyword_density scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "keyword_density scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_keyword_density(
            output,
            keywords,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_keyword_density":
        keywords = _as_keyword_list(spec, kind)
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_keyword_density scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_keyword_density scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_keyword_density(
            output,
            keywords,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "type_token_ratio":
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "type_token_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "type_token_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_type_token_ratio(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_type_token_ratio":
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_type_token_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_type_token_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_type_token_ratio(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "hapax_ratio":
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "hapax_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "hapax_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_hapax_ratio(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_hapax_ratio":
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_hapax_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_hapax_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_hapax_ratio(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "stopword_ratio":
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "stopword_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "stopword_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_stopword_ratio(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_stopword_ratio":
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_stopword_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_stopword_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_stopword_ratio(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "content_word_ratio":
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "content_word_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "content_word_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_content_word_ratio(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_content_word_ratio":
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "not_content_word_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "not_content_word_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_not_content_word_ratio(
            output,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_schema":
        return score_json_schema(output, spec["schema"])
    if kind == "json_not_schema":
        if "schema" not in spec:
            raise ValueError(
                "json_not_schema scorer requires a 'schema'"
            )
        return score_json_not_schema(output, spec["schema"])
    if kind == "json_path":
        if "expected" not in spec:
            raise ValueError("json_path scorer requires an 'expected' value")
        return score_json_path(
            output,
            str(spec["path"]),
            spec["expected"],
            float(spec.get("tolerance", 0.0)),
        )
    if kind == "json_path_not_exact":
        if "path" not in spec:
            raise ValueError("json_path_not_exact scorer requires a 'path'")
        if "expected" not in spec:
            raise ValueError(
                "json_path_not_exact scorer requires an 'expected' value"
            )
        return score_json_path_not_exact(
            output,
            str(spec["path"]),
            spec["expected"],
            spec.get("tolerance", 0.0),
        )
    if kind == "json_path_numeric":
        minimum = _as_range_bound(spec, "min", kind)
        maximum = _as_range_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_numeric scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_numeric scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_numeric(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            spec.get("tolerance", 0.0),
        )
    if kind == "json_path_not_numeric":
        if "path" not in spec:
            raise ValueError("json_path_not_numeric scorer requires a 'path'")
        minimum = _as_range_bound(spec, "min", kind)
        maximum = _as_range_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_numeric scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_numeric scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_numeric(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            spec.get("tolerance", 0.0),
        )
    if kind == "json_path_count":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_count(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_count":
        if "path" not in spec:
            raise ValueError("json_path_not_count scorer requires a 'path'")
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_count scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_count(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_length":
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_length scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_length scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_length(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_length":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_length scorer requires a 'path'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_length scorer requires at least one of "
                "'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_length scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_length(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_exists":
        if "path" not in spec:
            raise ValueError("json_path_exists scorer requires a 'path'")
        return score_json_path_exists(
            output,
            str(spec["path"]),
            _as_bool_option(spec, "non_null", kind),
        )
    if kind == "json_path_not_exists":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_exists scorer requires a 'path'"
            )
        return score_json_path_not_exists(
            output,
            str(spec["path"]),
        )
    if kind == "json_path_type":
        if "path" not in spec:
            raise ValueError("json_path_type scorer requires a 'path'")
        if "expected_type" not in spec:
            raise ValueError(
                "json_path_type scorer requires an 'expected_type'"
            )
        return score_json_path_type(
            output,
            str(spec["path"]),
            spec["expected_type"],
        )
    if kind == "json_path_not_type":
        if "path" not in spec:
            raise ValueError("json_path_not_type scorer requires a 'path'")
        if "expected_type" not in spec:
            raise ValueError(
                "json_path_not_type scorer requires an 'expected_type'"
            )
        return score_json_path_not_type(
            output,
            str(spec["path"]),
            spec["expected_type"],
        )
    if kind == "json_path_type_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_type_any scorer requires a 'path'"
            )
        expected_types = spec.get("expected_types")
        if not isinstance(expected_types, list):
            raise ValueError(
                "json_path_type_any scorer requires an "
                "'expected_types' list"
            )
        return score_json_path_type_any(
            output,
            str(spec["path"]),
            expected_types,
        )
    if kind == "json_path_not_type_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_type_any scorer requires a 'path'"
            )
        expected_types = spec.get("expected_types")
        if not isinstance(expected_types, list):
            raise ValueError(
                "json_path_not_type_any scorer requires an "
                "'expected_types' list"
            )
        return score_json_path_not_type_any(
            output,
            str(spec["path"]),
            expected_types,
        )
    if kind == "json_path_keys_all":
        if "path" not in spec:
            raise ValueError(
                "json_path_keys_all scorer requires a 'path'"
            )
        keys = spec.get("keys")
        if not isinstance(keys, list):
            raise ValueError(
                "json_path_keys_all scorer requires a 'keys' list"
            )
        return score_json_path_keys_all(
            output,
            str(spec["path"]),
            keys,
        )
    if kind == "json_path_keys_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_keys_any scorer requires a 'path'"
            )
        keys = spec.get("keys")
        if not isinstance(keys, list):
            raise ValueError(
                "json_path_keys_any scorer requires a 'keys' list"
            )
        return score_json_path_keys_any(
            output,
            str(spec["path"]),
            keys,
        )
    if kind == "json_path_not_keys_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_keys_any scorer requires a 'path'"
            )
        keys = spec.get("keys")
        if not isinstance(keys, list):
            raise ValueError(
                "json_path_not_keys_any scorer requires a 'keys' list"
            )
        return score_json_path_not_keys_any(
            output,
            str(spec["path"]),
            keys,
        )
    if kind == "json_path_regex":
        if "path" not in spec:
            raise ValueError("json_path_regex scorer requires a 'path'")
        if "pattern" not in spec:
            raise ValueError("json_path_regex scorer requires a 'pattern'")
        return score_json_path_regex(
            output,
            str(spec["path"]),
            spec["pattern"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_regex":
        if "path" not in spec:
            raise ValueError("json_path_not_regex scorer requires a 'path'")
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError(
                "json_path_not_regex scorer requires a 'patterns' list"
            )
        return score_json_path_not_regex(
            output,
            str(spec["path"]),
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_contains":
        if "path" not in spec:
            raise ValueError("json_path_contains scorer requires a 'path'")
        if "substring" not in spec:
            raise ValueError(
                "json_path_contains scorer requires a 'substring'"
            )
        return score_json_path_contains(
            output,
            str(spec["path"]),
            spec["substring"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_contains":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_contains scorer requires a 'path'"
            )
        substrings = spec.get("substrings")
        if not isinstance(substrings, list):
            raise ValueError(
                "json_path_not_contains scorer requires a 'substrings' list"
            )
        return score_json_path_not_contains(
            output,
            str(spec["path"]),
            substrings,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_regex_any":
        if "path" not in spec:
            raise ValueError("json_path_regex_any scorer requires a 'path'")
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError(
                "json_path_regex_any scorer requires a 'patterns' list"
            )
        return score_json_path_regex_any(
            output,
            str(spec["path"]),
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_regex_all":
        if "path" not in spec:
            raise ValueError("json_path_regex_all scorer requires a 'path'")
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError(
                "json_path_regex_all scorer requires a 'patterns' list"
            )
        return score_json_path_regex_all(
            output,
            str(spec["path"]),
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_regex_all":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_regex_all scorer requires a 'path'"
            )
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError(
                "json_path_not_regex_all scorer requires a "
                "'patterns' list"
            )
        return score_json_path_not_regex_all(
            output,
            str(spec["path"]),
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_regex_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_regex_any scorer requires a 'path'"
            )
        patterns = spec.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError(
                "json_path_not_regex_any scorer requires a "
                "'patterns' list"
            )
        return score_json_path_not_regex_any(
            output,
            str(spec["path"]),
            patterns,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_one_of":
        if "path" not in spec:
            raise ValueError("json_path_one_of scorer requires a 'path'")
        values = spec.get("values")
        if not isinstance(values, list):
            raise ValueError(
                "json_path_one_of scorer requires a 'values' list"
            )
        return score_json_path_one_of(
            output,
            str(spec["path"]),
            values,
            spec.get("tolerance", 0.0),
        )
    if kind == "json_path_not_one_of":
        if "path" not in spec:
            raise ValueError("json_path_not_one_of scorer requires a 'path'")
        values = spec.get("values")
        if not isinstance(values, list):
            raise ValueError(
                "json_path_not_one_of scorer requires a 'values' list"
            )
        return score_json_path_not_one_of(
            output,
            str(spec["path"]),
            values,
            spec.get("tolerance", 0.0),
        )
    if kind == "json_path_starts_with":
        if "path" not in spec:
            raise ValueError("json_path_starts_with scorer requires a 'path'")
        if "prefix" not in spec:
            raise ValueError(
                "json_path_starts_with scorer requires a 'prefix'"
            )
        return score_json_path_starts_with(
            output,
            str(spec["path"]),
            spec["prefix"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_starts_with_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_starts_with_any scorer requires a 'path'"
            )
        prefixes = spec.get("prefixes")
        if not isinstance(prefixes, list):
            raise ValueError(
                "json_path_starts_with_any scorer requires a "
                "'prefixes' list"
            )
        return score_json_path_starts_with_any(
            output,
            str(spec["path"]),
            prefixes,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_ends_with":
        if "path" not in spec:
            raise ValueError("json_path_ends_with scorer requires a 'path'")
        if "suffix" not in spec:
            raise ValueError(
                "json_path_ends_with scorer requires a 'suffix'"
            )
        return score_json_path_ends_with(
            output,
            str(spec["path"]),
            spec["suffix"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_ends_with_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_ends_with_any scorer requires a 'path'"
            )
        suffixes = spec.get("suffixes")
        if not isinstance(suffixes, list):
            raise ValueError(
                "json_path_ends_with_any scorer requires a "
                "'suffixes' list"
            )
        return score_json_path_ends_with_any(
            output,
            str(spec["path"]),
            suffixes,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_fuzzy":
        if "path" not in spec:
            raise ValueError("json_path_fuzzy scorer requires a 'path'")
        if "expected" not in spec:
            raise ValueError(
                "json_path_fuzzy scorer requires an 'expected' value"
            )
        return score_json_path_fuzzy(
            output,
            str(spec["path"]),
            spec["expected"],
            float(spec.get("threshold", 0.8)),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_levenshtein":
        if "path" not in spec:
            raise ValueError("json_path_levenshtein scorer requires a 'path'")
        if "expected" not in spec:
            raise ValueError(
                "json_path_levenshtein scorer requires an 'expected' value"
            )
        return score_json_path_levenshtein(
            output,
            str(spec["path"]),
            spec["expected"],
            float(spec.get("threshold", 0.8)),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_word_count":
        if "path" not in spec:
            raise ValueError("json_path_word_count scorer requires a 'path'")
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_word_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_word_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_word_count(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_word_count":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_word_count scorer requires a 'path'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_word_count scorer requires at least "
                "one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_word_count scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_word_count(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_unique_words":
        if "path" not in spec:
            raise ValueError("json_path_unique_words scorer requires a 'path'")
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_unique_words scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_unique_words scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_unique_words(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_unique_words":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_unique_words scorer requires a 'path'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_unique_words scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_unique_words scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_unique_words(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_sentence_count":
        if "path" not in spec:
            raise ValueError("json_path_sentence_count scorer requires a 'path'")
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_sentence_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_sentence_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_sentence_count(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_sentence_count":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_sentence_count scorer requires a 'path'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_sentence_count scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_sentence_count scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_sentence_count(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_avg_sentence_length":
        if "path" not in spec:
            raise ValueError("json_path_avg_sentence_length scorer requires a 'path'")
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_avg_sentence_length scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_avg_sentence_length scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_avg_sentence_length(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_avg_sentence_length":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_avg_sentence_length scorer requires a 'path'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_avg_sentence_length scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_avg_sentence_length scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_avg_sentence_length(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_sentence_length_variance":
        if "path" not in spec:
            raise ValueError("json_path_sentence_length_variance scorer requires a 'path'")
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_sentence_length_variance scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_sentence_length_variance scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_sentence_length_variance(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_sentence_length_variance":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_sentence_length_variance scorer requires a 'path'"
            )
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_sentence_length_variance scorer requires "
                "at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_sentence_length_variance scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_sentence_length_variance(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_avg_word_length":
        if "path" not in spec:
            raise ValueError("json_path_avg_word_length scorer requires a 'path'")
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_avg_word_length scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_avg_word_length scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_avg_word_length(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_avg_word_length":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_avg_word_length scorer requires a 'path'"
            )
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_avg_word_length scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_avg_word_length scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_avg_word_length(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_word_length_variance":
        if "path" not in spec:
            raise ValueError("json_path_word_length_variance scorer requires a 'path'")
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_word_length_variance scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_word_length_variance scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_word_length_variance(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_word_length_variance":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_word_length_variance scorer requires a 'path'"
            )
        minimum = _as_variance_bound(spec, "min", kind)
        maximum = _as_variance_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_word_length_variance scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_word_length_variance scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_word_length_variance(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_readability":
        if "path" not in spec:
            raise ValueError("json_path_readability scorer requires a 'path'")
        minimum = _as_range_bound(spec, "min", kind)
        maximum = _as_range_bound(spec, "max", kind)
        for bound, key in ((minimum, "min"), (maximum, "max")):
            if bound is not None and not math.isfinite(bound):
                raise ValueError(
                    f"json_path_readability scorer requires {key!r} to be a finite number"
                )
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_readability scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_readability scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_readability(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_readability":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_readability scorer requires a 'path'"
            )
        minimum = _as_range_bound(spec, "min", kind)
        maximum = _as_range_bound(spec, "max", kind)
        for bound, key in ((minimum, "min"), (maximum, "max")):
            if bound is not None and not math.isfinite(bound):
                raise ValueError(
                    f"json_path_not_readability scorer requires {key!r} "
                    "to be a finite number"
                )
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_readability scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_readability scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_readability(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_syllable_count":
        if "path" not in spec:
            raise ValueError("json_path_syllable_count scorer requires a 'path'")
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_syllable_count scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_syllable_count scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_syllable_count(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_not_syllable_count":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_syllable_count scorer requires a 'path'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_syllable_count scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_syllable_count scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_syllable_count(
            output,
            str(spec["path"]),
            minimum,
            maximum,
        )
    if kind == "json_path_type_token_ratio":
        if "path" not in spec:
            raise ValueError("json_path_type_token_ratio scorer requires a 'path'")
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_type_token_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_type_token_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_type_token_ratio(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_type_token_ratio":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_type_token_ratio scorer requires a 'path'"
            )
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_type_token_ratio scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_type_token_ratio scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_type_token_ratio(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_hapax_ratio":
        if "path" not in spec:
            raise ValueError("json_path_hapax_ratio scorer requires a 'path'")
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_hapax_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_hapax_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_hapax_ratio(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_hapax_ratio":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_hapax_ratio scorer requires a 'path'"
            )
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_hapax_ratio scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_hapax_ratio scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_hapax_ratio(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_stopword_ratio":
        if "path" not in spec:
            raise ValueError("json_path_stopword_ratio scorer requires a 'path'")
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_stopword_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_stopword_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_stopword_ratio(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_stopword_ratio":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_stopword_ratio scorer requires a 'path'"
            )
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_stopword_ratio scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_stopword_ratio scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_stopword_ratio(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_content_word_ratio":
        if "path" not in spec:
            raise ValueError("json_path_content_word_ratio scorer requires a 'path'")
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_content_word_ratio scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_content_word_ratio scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_content_word_ratio(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_content_word_ratio":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_content_word_ratio scorer requires a 'path'"
            )
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_content_word_ratio scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_content_word_ratio scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_content_word_ratio(
            output,
            str(spec["path"]),
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_keyword_density":
        if "path" not in spec:
            raise ValueError("json_path_keyword_density scorer requires a 'path'")
        keywords = _as_keyword_list(spec, kind)
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_keyword_density scorer requires at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_keyword_density scorer requires 'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_keyword_density(
            output,
            str(spec["path"]),
            keywords,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_keyword_density":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_keyword_density scorer requires a 'path'"
            )
        keywords = _as_keyword_list(spec, kind)
        minimum = _as_density_bound(spec, "min", kind)
        maximum = _as_density_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_keyword_density scorer requires at "
                "least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_keyword_density scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_keyword_density(
            output,
            str(spec["path"]),
            keywords,
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_keyword_order":
        if "path" not in spec:
            raise ValueError("json_path_keyword_order scorer requires a 'path'")
        return score_json_path_keyword_order(
            output,
            str(spec["path"]),
            _as_substring_list(spec, kind, key="keywords"),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_keyword_order":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_keyword_order scorer requires a 'path'"
            )
        keywords = spec.get("keywords")
        if not isinstance(keywords, list):
            raise ValueError(
                "json_path_not_keyword_order scorer requires a "
                "'keywords' list"
            )
        return score_json_path_not_keyword_order(
            output,
            str(spec["path"]),
            keywords,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_contains_all":
        if "path" not in spec:
            raise ValueError("json_path_contains_all scorer requires a 'path'")
        substrings = spec.get("substrings")
        if not isinstance(substrings, list):
            raise ValueError(
                "json_path_contains_all scorer requires a 'substrings' list"
            )
        return score_json_path_contains_all(
            output,
            str(spec["path"]),
            substrings,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_contains_all":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_contains_all scorer requires a 'path'"
            )
        substrings = spec.get("substrings")
        if not isinstance(substrings, list):
            raise ValueError(
                "json_path_not_contains_all scorer requires a "
                "'substrings' list"
            )
        return score_json_path_not_contains_all(
            output,
            str(spec["path"]),
            substrings,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_contains_any":
        if "path" not in spec:
            raise ValueError("json_path_contains_any scorer requires a 'path'")
        substrings = spec.get("substrings")
        if not isinstance(substrings, list):
            raise ValueError(
                "json_path_contains_any scorer requires a 'substrings' list"
            )
        return score_json_path_contains_any(
            output,
            str(spec["path"]),
            substrings,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_contains_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_contains_any scorer requires a 'path'"
            )
        substrings = spec.get("substrings")
        if not isinstance(substrings, list):
            raise ValueError(
                "json_path_not_contains_any scorer requires a "
                "'substrings' list"
            )
        return score_json_path_not_contains_any(
            output,
            str(spec["path"]),
            substrings,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_contains_regex":
        if "path" not in spec:
            raise ValueError(
                "json_path_contains_regex scorer requires a 'path'"
            )
        if "pattern" not in spec:
            raise ValueError(
                "json_path_contains_regex scorer requires a 'pattern'"
            )
        return score_json_path_contains_regex(
            output,
            str(spec["path"]),
            spec["pattern"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_contains_regex":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_contains_regex scorer requires a 'path'"
            )
        if "pattern" not in spec:
            raise ValueError(
                "json_path_not_contains_regex scorer requires a 'pattern'"
            )
        return score_json_path_not_contains_regex(
            output,
            str(spec["path"]),
            spec["pattern"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_regex_count":
        if "path" not in spec:
            raise ValueError(
                "json_path_regex_count scorer requires a 'path'"
            )
        if "pattern" not in spec:
            raise ValueError(
                "json_path_regex_count scorer requires a 'pattern'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_regex_count scorer requires at least "
                "one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_regex_count scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_regex_count(
            output,
            str(spec["path"]),
            spec["pattern"],
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_regex_count":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_regex_count scorer requires a 'path'"
            )
        if "pattern" not in spec:
            raise ValueError(
                "json_path_not_regex_count scorer requires a 'pattern'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_regex_count scorer requires at least "
                "one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_regex_count scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_regex_count(
            output,
            str(spec["path"]),
            spec["pattern"],
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_substring_count":
        if "path" not in spec:
            raise ValueError(
                "json_path_substring_count scorer requires a 'path'"
            )
        if "substring" not in spec:
            raise ValueError(
                "json_path_substring_count scorer requires a "
                "'substring'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_substring_count scorer requires at least "
                "one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_substring_count scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_substring_count(
            output,
            str(spec["path"]),
            spec["substring"],
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_substring_count":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_substring_count scorer requires "
                "a 'path'"
            )
        if "substring" not in spec:
            raise ValueError(
                "json_path_not_substring_count scorer requires "
                "a 'substring'"
            )
        minimum = _as_length_bound(spec, "min", kind)
        maximum = _as_length_bound(spec, "max", kind)
        if minimum is None and maximum is None:
            raise ValueError(
                "json_path_not_substring_count scorer requires "
                "at least one of 'min' or 'max'"
            )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError(
                "json_path_not_substring_count scorer requires "
                "'min' <= 'max', "
                f"got {minimum} > {maximum}"
            )
        return score_json_path_not_substring_count(
            output,
            str(spec["path"]),
            spec["substring"],
            minimum,
            maximum,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_starts_with":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_starts_with scorer requires a 'path'"
            )
        if "prefix" not in spec:
            raise ValueError(
                "json_path_not_starts_with scorer requires a 'prefix'"
            )
        return score_json_path_not_starts_with(
            output,
            str(spec["path"]),
            spec["prefix"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_starts_with_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_starts_with_any scorer requires "
                "a 'path'"
            )
        prefixes = spec.get("prefixes")
        if not isinstance(prefixes, list):
            raise ValueError(
                "json_path_not_starts_with_any scorer requires "
                "a 'prefixes' list"
            )
        return score_json_path_not_starts_with_any(
            output,
            str(spec["path"]),
            prefixes,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_ends_with":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_ends_with scorer requires a 'path'"
            )
        if "suffix" not in spec:
            raise ValueError(
                "json_path_not_ends_with scorer requires a 'suffix'"
            )
        return score_json_path_not_ends_with(
            output,
            str(spec["path"]),
            spec["suffix"],
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_ends_with_any":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_ends_with_any scorer requires "
                "a 'path'"
            )
        suffixes = spec.get("suffixes")
        if not isinstance(suffixes, list):
            raise ValueError(
                "json_path_not_ends_with_any scorer requires "
                "a 'suffixes' list"
            )
        return score_json_path_not_ends_with_any(
            output,
            str(spec["path"]),
            suffixes,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_fuzzy":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_fuzzy scorer requires a 'path'"
            )
        if "expected" not in spec:
            raise ValueError(
                "json_path_not_fuzzy scorer requires an "
                "'expected' value"
            )
        return score_json_path_not_fuzzy(
            output,
            str(spec["path"]),
            spec["expected"],
            float(spec.get("threshold", 0.8)),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_path_not_levenshtein":
        if "path" not in spec:
            raise ValueError(
                "json_path_not_levenshtein scorer requires a 'path'"
            )
        if "expected" not in spec:
            raise ValueError(
                "json_path_not_levenshtein scorer requires an "
                "'expected' value"
            )
        return score_json_path_not_levenshtein(
            output,
            str(spec["path"]),
            spec["expected"],
            float(spec.get("threshold", 0.8)),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "json_subset":
        if "expected" not in spec:
            raise ValueError("json_subset scorer requires an 'expected' object")
        return score_json_subset(
            output, spec["expected"], float(spec.get("tolerance", 0.0))
        )
    if kind == "json_not_subset":
        if "expected" not in spec:
            raise ValueError(
                "json_not_subset scorer requires an 'expected' object"
            )
        return score_json_not_subset(
            output, spec["expected"], spec.get("tolerance", 0.0)
        )
    if kind == "json_equals":
        if "expected" not in spec:
            raise ValueError("json_equals scorer requires an 'expected' value")
        return score_json_equals(
            output,
            spec["expected"],
            _as_bool_option(spec, "ignore_order", kind),
            spec.get("tolerance", 0.0),
        )
    if kind == "json_not_equals":
        if "expected" not in spec:
            raise ValueError(
                "json_not_equals scorer requires an 'expected' value"
            )
        return score_json_not_equals(
            output,
            spec["expected"],
            _as_bool_option(spec, "ignore_order", kind),
            spec.get("tolerance", 0.0),
        )
    if kind == "numeric":
        return score_numeric(
            output, float(spec["expected"]), float(spec.get("tolerance", 0.0))
        )
    if kind == "not_numeric":
        if "expected" not in spec:
            raise ValueError(
                "not_numeric scorer requires an 'expected' value"
            )
        return score_not_numeric(
            output, spec["expected"], spec.get("tolerance", 0.0)
        )
    if kind == "fuzzy":
        if "expected" not in spec:
            raise ValueError("fuzzy scorer requires an 'expected' value")
        return score_fuzzy(
            output,
            str(spec["expected"]),
            float(spec.get("threshold", 0.8)),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_fuzzy":
        if "expected" not in spec:
            raise ValueError("not_fuzzy scorer requires an 'expected' value")
        return score_not_fuzzy(
            output,
            str(spec["expected"]),
            float(spec.get("threshold", 0.8)),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "levenshtein":
        if "expected" not in spec:
            raise ValueError("levenshtein scorer requires an 'expected' value")
        return score_levenshtein(
            output,
            str(spec["expected"]),
            float(spec.get("threshold", 0.8)),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_levenshtein":
        if "expected" not in spec:
            raise ValueError(
                "not_levenshtein scorer requires an 'expected' value"
            )
        return score_not_levenshtein(
            output,
            str(spec["expected"]),
            float(spec.get("threshold", 0.8)),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "starts_with":
        if "prefix" not in spec:
            raise ValueError("starts_with scorer requires a 'prefix' value")
        return score_starts_with(
            output,
            str(spec["prefix"]),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_starts_with":
        if "prefix" not in spec:
            raise ValueError(
                "not_starts_with scorer requires a 'prefix' value"
            )
        return score_not_starts_with(
            output,
            str(spec["prefix"]),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "starts_with_any":
        prefixes = spec.get("prefixes")
        if not isinstance(prefixes, list):
            raise ValueError(
                "starts_with_any scorer requires a 'prefixes' list"
            )
        return score_starts_with_any(
            output,
            prefixes,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_starts_with_any":
        prefixes = spec.get("prefixes")
        if not isinstance(prefixes, list):
            raise ValueError(
                "not_starts_with_any scorer requires a "
                "'prefixes' list"
            )
        return score_not_starts_with_any(
            output,
            prefixes,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "ends_with":
        if "suffix" not in spec:
            raise ValueError("ends_with scorer requires a 'suffix' value")
        return score_ends_with(
            output,
            str(spec["suffix"]),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_ends_with":
        if "suffix" not in spec:
            raise ValueError(
                "not_ends_with scorer requires a 'suffix' value"
            )
        return score_not_ends_with(
            output,
            str(spec["suffix"]),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "ends_with_any":
        suffixes = spec.get("suffixes")
        if not isinstance(suffixes, list):
            raise ValueError(
                "ends_with_any scorer requires a 'suffixes' list"
            )
        return score_ends_with_any(
            output,
            suffixes,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_ends_with_any":
        suffixes = spec.get("suffixes")
        if not isinstance(suffixes, list):
            raise ValueError(
                "not_ends_with_any scorer requires a "
                "'suffixes' list"
            )
        return score_not_ends_with_any(
            output,
            suffixes,
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "one_of":
        return score_one_of(
            output,
            _as_value_list(spec, kind),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "not_one_of":
        return score_not_one_of(
            output,
            _as_value_list(spec, kind, allow_empty=True),
            _as_bool_option(spec, "ignore_case", kind),
        )
    if kind == "length":
        return score_length(
            output,
            _as_length_bound(spec, "min_length", kind),
            _as_length_bound(spec, "max_length", kind),
            spec.get("unit", "characters"),
        )
    if kind == "not_length":
        return score_not_length(
            output,
            _as_length_bound(spec, "min_length", kind),
            _as_length_bound(spec, "max_length", kind),
            spec.get("unit", "characters"),
        )
    if kind == "range":
        return score_range(
            output,
            _as_range_bound(spec, "min", kind),
            _as_range_bound(spec, "max", kind),
            spec.get("tolerance", 0.0),
        )
    if kind == "not_range":
        return score_not_range(
            output,
            _as_range_bound(spec, "min", kind),
            _as_range_bound(spec, "max", kind),
            spec.get("tolerance", 0.0),
        )
    if kind == "judge":
        return score_judge(output, case, judges)
    raise ValueError(f"unknown scorer type: {kind!r}")


def make_output_diff(
    expected: str,
    actual: str,
    max_lines: Optional[int] = None,
    fromfile: str = "expected",
    tofile: str = "actual",
) -> Optional[str]:
    """A unified diff of ``expected`` vs ``actual``, or None when they
    are identical.

    Line-based, so a one-word change in a multi-line answer shows just
    the changed lines instead of two full blobs. Only meaningful for
    scorers with a full expected output (today: ``exact``) — a
    ``contains`` case has no expected output to diff against, and a
    ``numeric``/``json_path`` case compares values, not text.
    ``max_lines`` caps the diff (the text summary uses it); the JSON
    report keeps the full diff. ``fromfile``/``tofile`` label the two
    sides in the diff header: the defaults name them ``expected`` and
    ``actual``, and a stability report passes ``first output`` and
    ``output N`` instead, so a diff of two answers reads as what it
    is.
    """
    lines = list(
        difflib.unified_diff(
            expected.splitlines(),
            actual.splitlines(),
            fromfile=fromfile,
            tofile=tofile,
            lineterm="",
        )
    )
    if not lines:
        return None
    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines] + [
            f"... ({len(lines) - max_lines} more diff lines)"
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Runner and report
# ---------------------------------------------------------------------------


@dataclass
class Result:
    """The outcome of running one case.

    ``score`` is the fraction of the case's weight earned: 1.0 on a
    pass, 0.0 on a fail, or a fraction when the scorer gives partial
    credit. ``weight`` is the case's weight (default 1.0).
    ``budget_violated`` is true when the case passed its checks but
    took longer than its ``max_latency_ms`` budget; such a case is not
    a pass (``passed`` is false, ``score`` is 0.0) and the latency and
    the budget are in the detail.
    ``cost_violated`` is true when the case passed its checks but the
    agent reported more tokens than the case's ``max_tokens`` budget;
    such a case is not a pass either (``passed`` is false, ``score``
    is 0.0) and the token count and the budget are in the detail. A
    case whose agent reported no token count can never be a cost
    violation. A case is never both a budget violation and a cost
    violation: the latency budget is checked first.
    ``case_fingerprint`` is the case's content hash (see
    :meth:`Case.fingerprint`): a run diff can compare it with the
    baseline's to tell whether the case itself changed between runs.
    ``diff`` is a unified diff of the expected output vs the actual
    output, present only when an ``exact`` case failed — a failing
    answer is visible at a glance instead of requiring the reader to
    compare two blobs by eye.
    ``tags`` is the case's tag list, carried into the report so a
    filtered run still says which cases it ran.
    ``threshold`` is the case's pass threshold (None when the case
    carries none): the score the case needed to pass, so a report
    says why a case that scored 0.75 counted as passed.
    """

    case_id: str
    passed: bool
    detail: str
    latency_ms: float
    tokens: Optional[int] = None
    output: str = ""
    timed_out: bool = False
    score: float = 0.0
    weight: float = 1.0
    max_latency_ms: Optional[float] = None
    budget_violated: bool = False
    max_tokens: Optional[int] = None
    cost_violated: bool = False
    case_fingerprint: Optional[str] = None
    diff: Optional[str] = None
    tags: list = field(default_factory=list)
    threshold: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "detail": self.detail,
            "latency_ms": round(self.latency_ms, 3),
            "tokens": self.tokens,
            "output": self.output,
            "timed_out": self.timed_out,
            "score": round(self.score, 4),
            "weight": self.weight,
            "max_latency_ms": self.max_latency_ms,
            "budget_violated": self.budget_violated,
            "max_tokens": self.max_tokens,
            "cost_violated": self.cost_violated,
            "case_fingerprint": self.case_fingerprint,
            "diff": self.diff,
            "tags": list(self.tags),
            "threshold": self.threshold,
        }


def _split_agent_result(raw: Any) -> tuple:
    """Normalise an agent's return value to (output, tokens)."""
    if isinstance(raw, str):
        return raw, None
    if isinstance(raw, tuple) and len(raw) == 2:
        output, tokens = raw
        return str(output), int(tokens)
    if isinstance(raw, dict) and "output" in raw:
        tokens = raw.get("tokens")
        return str(raw["output"]), (int(tokens) if tokens is not None else None)
    return str(raw), None


@dataclass
class RunReport:
    """Everything a run produced, serialisable to JSON.

    ``suite_version`` is the eval set's human version label (None when
    the suite carries none) and ``suite_fingerprint`` is the set's
    content hash (see :meth:`Suite.fingerprint`): together they say
    exactly which eval set a run was measured against, so a later
    diff can tell whether a score delta came from the agent or from
    the set changing underneath it.
    """

    suite: str
    started_at: str
    ended_at: str
    results: list = field(default_factory=list)
    suite_version: Optional[str] = None
    suite_fingerprint: Optional[str] = None

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total else 0.0

    @property
    def total_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self.results)

    @property
    def total_tokens(self) -> Optional[int]:
        tokens = [r.tokens for r in self.results if r.tokens is not None]
        return sum(tokens) if tokens else None

    @property
    def total_weight(self) -> float:
        return sum(r.weight for r in self.results)

    @property
    def earned_weight(self) -> float:
        return sum(r.score * r.weight for r in self.results)

    @property
    def weighted_score(self) -> float:
        return (self.earned_weight / self.total_weight) if self.total_weight else 0.0

    @property
    def budget_violations(self) -> int:
        return sum(1 for r in self.results if r.budget_violated)

    @property
    def cost_violations(self) -> int:
        return sum(1 for r in self.results if r.cost_violated)

    @property
    def tag_breakdown(self) -> dict:
        """Per-tag pass rates: tag -> ``{"cases", "passed",
        "pass_rate", "weighted_score"}``.

        A result carrying several tags counts under each of them, so
        a case tagged both ``"smoke"`` and ``"fast"`` counts toward
        both tags' pass rates; untagged results appear under no tag.
        ``weighted_score`` is the tag's earned weight over its total
        weight, so a heavy case counts more, the same as in the
        run-wide weighted score. An empty dict means no case in the
        run carried a tag.
        """
        stats: dict = {}
        for r in self.results:
            for tag in r.tags:
                entry = stats.setdefault(
                    tag,
                    {"cases": 0, "passed": 0, "earned": 0.0, "total": 0.0},
                )
                entry["cases"] += 1
                entry["passed"] += 1 if r.passed else 0
                entry["earned"] += r.score * r.weight
                entry["total"] += r.weight
        return {
            tag: {
                "cases": entry["cases"],
                "passed": entry["passed"],
                "pass_rate": (
                    entry["passed"] / entry["cases"] if entry["cases"] else 0.0
                ),
                "weighted_score": (
                    entry["earned"] / entry["total"] if entry["total"] else 0.0
                ),
            }
            for tag, entry in sorted(stats.items())
        }

    def to_dict(self) -> dict:
        return {
            "suite": self.suite,
            "suite_version": self.suite_version,
            "suite_fingerprint": self.suite_fingerprint,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "total": self.total,
            "passed": self.passed,
            "pass_rate": round(self.pass_rate, 4),
            "total_weight": self.total_weight,
            "earned_weight": round(self.earned_weight, 4),
            "weighted_score": round(self.weighted_score, 4),
            "budget_violations": self.budget_violations,
            "cost_violations": self.cost_violations,
            "tag_breakdown": {
                tag: {
                    "cases": entry["cases"],
                    "passed": entry["passed"],
                    "pass_rate": round(entry["pass_rate"], 4),
                    "weighted_score": round(entry["weighted_score"], 4),
                }
                for tag, entry in self.tag_breakdown.items()
            },
            "total_latency_ms": round(self.total_latency_ms, 3),
            "total_tokens": self.total_tokens,
            "results": [r.to_dict() for r in self.results],
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
            f.write("\n")

    def save_junit(self, path: str) -> None:
        """Write this report as JUnit XML (see :mod:`agent_evals.junit`),
        so CI systems can ingest eval results."""
        from .junit import to_junit_xml

        with open(path, "w", encoding="utf-8") as f:
            f.write(to_junit_xml(self))
            f.write("\n")


def load_report(path: str) -> dict:
    """Load a saved JSON report back as a dict."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _run_agent(
    agent: Callable[[str], Any], prompt: str, timeout: Optional[float]
) -> tuple:
    """Call the agent, enforcing ``timeout`` seconds when set.

    Returns ``(status, output, tokens, error)`` where status is ``"ok"``,
    ``"error"`` (the agent raised), or ``"timeout"``. With a timeout the
    agent runs on a daemon thread: on expiry the case is failed and the
    run moves on, and the abandoned thread cannot hang the process. A
    Python thread cannot be killed, so a hung agent keeps running in the
    background until it returns on its own.
    """
    if timeout is None:
        try:
            output, tokens = _split_agent_result(agent(prompt))
        except Exception as exc:  # noqa: BLE001 - a crashing agent fails the case
            return "error", "", None, exc
        return "ok", output, tokens, None
    results: queue.Queue = queue.Queue()

    def _target() -> None:
        try:
            output, tokens = _split_agent_result(agent(prompt))
        except Exception as exc:  # noqa: BLE001 - a crashing agent fails the case
            results.put(("error", "", None, exc))
        else:
            results.put(("ok", output, tokens, None))

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    try:
        return results.get(timeout=timeout)
    except queue.Empty:
        return "timeout", "", None, None


def _run_case(
    case: Case, agent: Callable[[str], Any], judges: Optional[dict] = None
) -> Result:
    """Run one case against the agent and return its Result.

    An agent that raises is recorded as a failed case with the exception
    in the detail. A case with a ``timeout`` that the agent exceeds is
    recorded as failed and timed out. A case carrying a ``threshold``
    passes when its scorer's score reaches it, and fails when it does
    not — a timeout, an agent error, or a scorer error still fails the
    case whatever the threshold is.
    """
    t0 = time.perf_counter()
    status, output, tokens, exc = _run_agent(agent, case.prompt, case.timeout)
    latency = (time.perf_counter() - t0) * 1000
    if status == "timeout":
        return Result(
            case_id=case.id,
            passed=False,
            detail=f"timed out after {case.timeout:g} s",
            latency_ms=latency,
            timed_out=True,
            score=0.0,
            weight=case.weight,
            case_fingerprint=case.fingerprint(),
            tags=list(case.tags),
            threshold=case.threshold,
        )
    if status == "error":
        return Result(
            case_id=case.id,
            passed=False,
            detail=f"agent error: {type(exc).__name__}: {exc}",
            latency_ms=latency,
            output="",
            score=0.0,
            weight=case.weight,
            case_fingerprint=case.fingerprint(),
            tags=list(case.tags),
            threshold=case.threshold,
        )
    try:
        passed, detail, score = score_case(case, output, judges)
        if case.threshold is not None:
            # The case passes when its score reaches its own
            # threshold, either way: a partial-credit fail can pass
            # on a good-enough score, and a scorer pass on a low
            # score can fail. A timeout, an agent error, or a scorer
            # error never reaches this line, so those still fail
            # whatever the threshold is. The case keeps the scorer's
            # score either way, so it earns its partial weight.
            if score >= case.threshold and not passed:
                passed = True
                detail = (
                    f"{detail}; score {score:.2f} meets threshold "
                    f"{case.threshold:g}"
                )
            elif score < case.threshold and passed:
                passed = False
                detail = (
                    f"{detail}; score {score:.2f} below threshold "
                    f"{case.threshold:g}"
                )
    except ValueError as exc:
        passed, detail, score = False, f"scorer error: {exc}", 0.0
    diff = None
    if not passed and case.scorer.get("type") == "exact":
        # The expected output is a full string, so a line diff shows
        # exactly what changed; other scorers have no expected text
        # to diff against.
        expected = case.scorer.get("expected")
        if isinstance(expected, str):
            diff = make_output_diff(expected, output)
    budget_violated = False
    if (
        passed
        and case.max_latency_ms is not None
        and latency > case.max_latency_ms
    ):
        # The answer was right but too slow: a budget violation, not a pass.
        budget_violated = True
        passed = False
        score = 0.0
        detail = (
            f"{detail}; exceeded latency budget "
            f"{latency:.1f} ms > {case.max_latency_ms:g} ms"
        )
    cost_violated = False
    if (
        passed
        and case.max_tokens is not None
        and tokens is not None
        and tokens > case.max_tokens
    ):
        # The answer was right but too expensive: a cost violation,
        # not a pass. An agent that reports no token count can never
        # trip this — there is nothing to compare against.
        cost_violated = True
        passed = False
        score = 0.0
        detail = (
            f"{detail}; exceeded token budget "
            f"{tokens} tokens > {case.max_tokens} tokens"
        )
    return Result(
        case_id=case.id,
        passed=passed,
        detail=detail,
        latency_ms=latency,
        tokens=tokens,
        output=output,
        score=score,
        weight=case.weight,
        max_latency_ms=case.max_latency_ms,
        budget_violated=budget_violated,
        max_tokens=case.max_tokens,
        cost_violated=cost_violated,
        case_fingerprint=case.fingerprint(),
        diff=diff,
        tags=list(case.tags),
        threshold=case.threshold,
    )


def run_suite(
    suite: Suite,
    agent: Callable[[str], Any],
    workers: int = 1,
    judges: Optional[dict] = None,
) -> RunReport:
    """Run every case in ``suite`` against ``agent`` and return a report.

    An agent that raises is recorded as a failed case with the exception
    in the detail; the run continues with the remaining cases. A case
    with a ``timeout`` that the agent exceeds is recorded as failed and
    timed out, and the run continues as well.

    ``workers`` is the size of the thread pool running cases: 1 runs
    them one at a time, in suite order. With more workers, cases run
    concurrently, so a slow agent finishes a suite in roughly the time
    of its slowest case instead of the sum of all of them. Results are
    always reported in suite order, whatever order the cases finished
    in, and per-case timeouts are still enforced per case. Parallel
    mode needs a thread-safe agent: a stateful agent whose cases
    depend on each other's order (for example a SET in one case and a
    GET in a later one) can give different verdicts when cases run at
    the same time, so leave ``workers`` at 1 for those suites.

    ``judges`` maps judge names to callables for ``judge`` scorers;
    None means the built-in registry (just the deterministic stub
    judge). A judge that calls a remote model must be thread-safe for
    ``workers`` greater than 1.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    started = datetime.now(timezone.utc).isoformat()
    if workers == 1:
        results = [_run_case(case, agent, judges) for case in suite.cases]
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=workers
        ) as executor:
            # map() yields results in suite order, not finish order.
            results = list(
                executor.map(
                    lambda case: _run_case(case, agent, judges), suite.cases
                )
            )
    ended = datetime.now(timezone.utc).isoformat()
    return RunReport(
        suite=suite.name,
        started_at=started,
        ended_at=ended,
        results=results,
        suite_version=suite.version,
        suite_fingerprint=suite.fingerprint(),
    )


def format_summary(report: RunReport) -> str:
    """Render a run report as a plain-text summary table."""
    lines = [
        f"Suite: {report.suite}",
        f"Passed: {report.passed}/{report.total} "
        f"({report.pass_rate * 100:.1f}%)  "
        f"total {report.total_latency_ms:.1f} ms"
        + (
            f"  tokens {report.total_tokens}"
            if report.total_tokens is not None
            else ""
        ),
        f"Weighted score: {report.earned_weight:.2f}/{report.total_weight:g} "
        f"({report.weighted_score * 100:.1f}%)",
    ]
    if report.budget_violations:
        lines.append(f"Budget violations: {report.budget_violations}")
    if report.cost_violations:
        lines.append(f"Cost violations: {report.cost_violations}")
    lines += [
        "",
        f"{'case':<22} {'pass':<7} {'score':>6} {'ms':>8} {'tokens':>7}  detail",
        "-" * 86,
    ]
    for r in report.results:
        if r.budget_violated:
            mark = "BUDGET"
        elif r.cost_violated:
            mark = "COST"
        elif r.timed_out:
            mark = "TIMEOUT"
        else:
            mark = "PASS" if r.passed else "FAIL"
        tokens = str(r.tokens) if r.tokens is not None else "-"
        detail = r.detail
        if r.tags:
            detail += f"  [{', '.join(r.tags)}]"
        lines.append(
            f"{r.case_id:<22} {mark:<7} {r.score:>6.2f} {r.latency_ms:>8.1f} "
            f"{tokens:>7}  {detail}"
        )
        if r.diff is not None:
            # The diff shows what changed; cap it so one huge answer
            # does not drown the table (the JSON report keeps it whole).
            for diff_line in r.diff.splitlines()[:30]:
                lines.append(f"    {diff_line}")
            if len(r.diff.splitlines()) > 30:
                lines.append(
                    f"    ... ({len(r.diff.splitlines()) - 30} more diff lines)"
                )
    breakdown = report.tag_breakdown
    if breakdown:
        # A tag that keeps failing is visible at a glance, without
        # digging through the per-case rows.
        lines.append("")
        lines.append("Per-tag pass rates:")
        width = max(len(tag) for tag in breakdown)
        for tag, stats in breakdown.items():
            lines.append(
                f"  {tag:<{width}}  {stats['passed']}/{stats['cases']} "
                f"({stats['pass_rate'] * 100:.1f}%)"
            )
    return "\n".join(lines)
