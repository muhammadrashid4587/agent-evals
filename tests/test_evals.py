"""Tests for agent-evals: scorers, runner aggregation, report round-trip."""

import json
import os
import sys
import tempfile
import time
import unittest

from agent_evals.evals import (
    Case,
    Suite,
    format_summary,
    load_report,
    load_suite,
    make_output_diff,
    run_suite,
    score_case,
)


def _case(scorer, prompt="p"):
    return Case(id="c1", prompt=prompt, scorer=scorer)


class TestExactScorer(unittest.TestCase):
    def test_match(self):
        ok, _, _ = score_case(_case({"type": "exact", "expected": "19"}), "19")
        self.assertTrue(ok)

    def test_mismatch(self):
        ok, detail, _ = score_case(_case({"type": "exact", "expected": "19"}), "20")
        self.assertFalse(ok)
        self.assertIn("19", detail)

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(_case({"type": "exact", "expected": "19"}), "  19\n")
        self.assertTrue(ok)


class TestExactIgnoreCaseScorer(unittest.TestCase):
    def test_matches_other_case(self):
        ok, _, score = score_case(
            _case({"type": "exact", "expected": "Hello", "ignore_case": True}),
            "hello",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_sensitive_by_default(self):
        ok, _, _ = score_case(
            _case({"type": "exact", "expected": "Hello"}), "hello"
        )
        self.assertFalse(ok)

    def test_ignore_case_false_is_case_sensitive(self):
        ok, _, _ = score_case(
            _case({"type": "exact", "expected": "Hello", "ignore_case": False}),
            "hello",
        )
        self.assertFalse(ok)

    def test_still_all_or_nothing(self):
        ok, _, score = score_case(
            _case({"type": "exact", "expected": "Hello", "ignore_case": True}),
            "goodbye",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_casefold_folds_german_sharp_s(self):
        # str.casefold folds ß to ss, so "straße" matches "STRASSE".
        ok, _, _ = score_case(
            _case({"type": "exact", "expected": "straße", "ignore_case": True}),
            "STRASSE",
        )
        self.assertTrue(ok)

    def test_sharp_s_matches_ss_spelling(self):
        ok, _, _ = score_case(
            _case({"type": "exact", "expected": "straße", "ignore_case": True}),
            "strasse",
        )
        self.assertTrue(ok)

    def test_whitespace_still_ignored_with_ignore_case(self):
        ok, _, _ = score_case(
            _case({"type": "exact", "expected": "Hello", "ignore_case": True}),
            "  HELLO\n",
        )
        self.assertTrue(ok)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "exact",
                        "expected": "hello",
                        "ignore_case": "true",
                    }
                ),
                "hello",
            )

    def test_flows_through_suite_json(self):
        suite_json = {
            "name": "case",
            "cases": [
                {
                    "id": "c1",
                    "prompt": "say hello",
                    "scorer": {
                        "type": "exact",
                        "expected": "Hello",
                        "ignore_case": True,
                    },
                }
            ],
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as f:
            json.dump(suite_json, f)
            path = f.name
        try:
            suite = load_suite(path)
            report = run_suite(suite, lambda prompt: "HELLO")
        finally:
            os.unlink(path)
        self.assertEqual(report.passed, 1)


class TestNotExactScorer(unittest.TestCase):
    def test_different_output_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_exact", "expected": "failed"}), "ok"
        )
        self.assertTrue(ok)
        self.assertIn("output is not 'failed'", detail)
        self.assertEqual(score, 1.0)

    def test_forbidden_output_fails(self):
        ok, detail, score = score_case(
            _case({"type": "not_exact", "expected": "failed"}), "failed"
        )
        self.assertFalse(ok)
        self.assertIn("expected output not to equal 'failed'", detail)
        self.assertEqual(score, 0.0)

    def test_containing_forbidden_output_passes(self):
        # not_exact is whole-output equality, not containment:
        # "failed please" is not "failed".
        ok, _, score = score_case(
            _case({"type": "not_exact", "expected": "failed"}),
            "failed please",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_surrounding_whitespace_does_not_hide_output(self):
        # Whitespace is ignored on both sides, like exact.
        ok, _, score = score_case(
            _case({"type": "not_exact", "expected": " failed "}),
            "  failed\n",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_expected_fails_only_empty_output(self):
        ok, _, score = score_case(
            _case({"type": "not_exact", "expected": ""}), "anything"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("", "  \n"):
            with self.subTest(output=output):
                ok, _, score = score_case(
                    _case({"type": "not_exact", "expected": ""}), output
                )
                self.assertFalse(ok)
                self.assertEqual(score, 0.0)

    def test_ignore_case_matches_other_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_exact",
                    "expected": "Failed",
                    "ignore_case": True,
                }
            ),
            "FAILED",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case({"type": "not_exact", "expected": "Failed"}), "FAILED"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_false_is_case_sensitive(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_exact",
                    "expected": "Failed",
                    "ignore_case": False,
                }
            ),
            "FAILED",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_casefold_folds_german_sharp_s(self):
        # str.casefold folds ß to ss, like exact, so "straße"
        # forbids "STRASSE" too under ignore_case.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_exact",
                    "expected": "straße",
                    "ignore_case": True,
                }
            ),
            "STRASSE",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_exact"}), "ok")

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_exact",
                        "expected": "failed",
                        "ignore_case": "true",
                    }
                ),
                "ok",
            )

    def test_non_string_expected_is_stringified(self):
        # Like exact, the expected value is coerced with str().
        ok, _, score = score_case(
            _case({"type": "not_exact", "expected": 42}), "42"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_exact", "expected": 42}), "43"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_negates_exact(self):
        # The verdict negates exact and the score complements it,
        # whitespace, empty expected, and ignore_case included.
        for output, expected, ignore_case in (
            ("ok", "failed", False),
            ("failed", "failed", False),
            ("failed please", "failed", False),
            ("  failed\n", "failed", False),
            ("anything", "", False),
            ("", "", False),
            ("FAILED", "Failed", False),
            ("FAILED", "Failed", True),
            ("ok", "Failed", True),
        ):
            with self.subTest(
                output=output, expected=expected, ignore_case=ignore_case
            ):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "not_exact",
                            "expected": expected,
                            "ignore_case": ignore_case,
                        }
                    ),
                    output,
                )
                exact_ok, _, exact_score = score_case(
                    _case(
                        {
                            "type": "exact",
                            "expected": expected,
                            "ignore_case": ignore_case,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not exact_ok)
                self.assertAlmostEqual(not_score, 1.0 - exact_score)

    def test_agrees_with_single_value_not_one_of(self):
        # A single forbidden value is the same check either way —
        # verdict and score, ignore_case included.
        for output, expected, ignore_case in (
            ("ok", "failed", False),
            ("failed", "failed", False),
            ("failed please", "failed", False),
            ("  failed\n", "failed", False),
            ("FAILED", "Failed", True),
            ("ok", "Failed", True),
        ):
            with self.subTest(
                output=output, expected=expected, ignore_case=ignore_case
            ):
                bare_ok, _, bare_score = score_case(
                    _case(
                        {
                            "type": "not_exact",
                            "expected": expected,
                            "ignore_case": ignore_case,
                        }
                    ),
                    output,
                )
                one_ok, _, one_score = score_case(
                    _case(
                        {
                            "type": "not_one_of",
                            "values": [expected],
                            "ignore_case": ignore_case,
                        }
                    ),
                    output,
                )
                self.assertEqual(bare_ok, one_ok)
                self.assertAlmostEqual(bare_score, one_score)

    def test_agrees_with_literal_not_regex(self):
        # A literal anchored single-pattern not_regex is the same
        # whole-output check (outputs here carry no surrounding
        # whitespace, which not_exact strips and not_regex does
        # not) — verdict and score, ignore_case included.
        for output, expected, pattern, ignore_case in (
            ("ok", "failed", r"^failed$", False),
            ("failed", "failed", r"^failed$", False),
            ("failed please", "failed", r"^failed$", False),
            ("a.b", "a.b", r"^a\.b$", False),
            ("axb", "a.b", r"^a\.b$", False),
            ("FAILED", "Failed", r"^Failed$", True),
            ("ok", "Failed", r"^Failed$", True),
        ):
            with self.subTest(output=output, expected=expected):
                bare_ok, _, bare_score = score_case(
                    _case(
                        {
                            "type": "not_exact",
                            "expected": expected,
                            "ignore_case": ignore_case,
                        }
                    ),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case(
                        {
                            "type": "not_regex",
                            "patterns": [pattern],
                            "ignore_case": ignore_case,
                        }
                    ),
                    output,
                )
                self.assertEqual(bare_ok, regex_ok)
                self.assertAlmostEqual(bare_score, regex_score)


class TestContainsScorer(unittest.TestCase):
    def test_found(self):
        ok, _, _ = score_case(_case({"type": "contains", "substring": "hello"}), "say hello there")
        self.assertTrue(ok)

    def test_missing(self):
        ok, _, _ = score_case(_case({"type": "contains", "substring": "hello"}), "goodbye")
        self.assertFalse(ok)


class TestContainsAllScorer(unittest.TestCase):
    def test_all_present(self):
        ok, _, _ = score_case(
            _case({"type": "contains_all", "substrings": ["hello", "world"]}),
            "hello world",
        )
        self.assertTrue(ok)

    def test_one_missing_fails_and_names_it(self):
        ok, detail, _ = score_case(
            _case({"type": "contains_all", "substrings": ["hello", "world"]}),
            "hello there",
        )
        self.assertFalse(ok)
        self.assertIn("world", detail)

    def test_empty_list_passes(self):
        ok, _, _ = score_case(
            _case({"type": "contains_all", "substrings": []}), "anything"
        )
        self.assertTrue(ok)

    def test_non_list_spec_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "contains_all", "substrings": "hello"}), "hello")


class TestContainsAnyScorer(unittest.TestCase):
    def test_one_present_passes(self):
        ok, _, _ = score_case(
            _case({"type": "contains_any", "substrings": ["hello", "hi"]}),
            "say hi",
        )
        self.assertTrue(ok)

    def test_none_present_fails(self):
        ok, detail, _ = score_case(
            _case({"type": "contains_any", "substrings": ["hello", "hi"]}),
            "goodbye",
        )
        self.assertFalse(ok)
        self.assertIn("hello", detail)

    def test_empty_list_fails(self):
        ok, _, _ = score_case(
            _case({"type": "contains_any", "substrings": []}), "anything"
        )
        self.assertFalse(ok)

    def test_non_list_spec_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "contains_any", "substrings": "hello"}), "hello")


class TestNotContainsScorer(unittest.TestCase):
    def test_none_present_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_contains", "substrings": ["as an AI", "sorry"]}),
            "Here is the refund policy.",
        )
        self.assertTrue(ok)
        self.assertIn("no forbidden substrings", detail)
        self.assertEqual(score, 1.0)

    def test_one_present_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_contains", "substrings": ["hello", "world"]}
            ),
            "hello there",
        )
        self.assertFalse(ok)
        self.assertIn("hello", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_all_present_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_contains", "substrings": ["hello", "world"]}
            ),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_list_passes_vacuously(self):
        ok, _, score = score_case(
            _case({"type": "not_contains", "substrings": []}), "anything"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_contains"}), "hello")

    def test_non_list_spec_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_contains", "substrings": "hello"}), "hello")


class TestNotContainsAllScorer(unittest.TestCase):
    def test_one_missing_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_contains_all",
                    "substrings": ["hello", "world"],
                }
            ),
            "hello there",
        )
        self.assertTrue(ok)
        self.assertIn("world", detail)
        self.assertEqual(score, 1.0)

    def test_none_present_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_all",
                    "substrings": ["hello", "world"],
                }
            ),
            "goodbye for now",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_all_present_fails_with_zero(self):
        # All-or-nothing: no partial credit mirroring the
        # fraction contains_all found.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_contains_all",
                    "substrings": ["hello", "world"],
                }
            ),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertIn("all substrings found", detail)
        self.assertEqual(score, 0.0)

    def test_one_present_passes_unlike_not_contains(self):
        # Weaker than not_contains, which requires every listed
        # substring to be absent and gives partial credit for the
        # fraction absent: here one of two present still passes
        # with a full score.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_all",
                    "substrings": ["hello", "world"],
                }
            ),
            "hello there",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        strict_ok, _, strict_score = score_case(
            _case(
                {"type": "not_contains", "substrings": ["hello", "world"]}
            ),
            "hello there",
        )
        self.assertFalse(strict_ok)
        self.assertAlmostEqual(strict_score, 0.5)

    def test_empty_list_fails(self):
        # contains_all passes an empty list vacuously, so its
        # negation fails it: no listed substring can be missing.
        ok, _, score = score_case(
            _case({"type": "not_contains_all", "substrings": []}),
            "anything at all",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_substring_is_present_everywhere(self):
        ok, _, score = score_case(
            _case({"type": "not_contains_all", "substrings": [""]}),
            "anything",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {"type": "not_contains_all", "substrings": ["", "world"]}
            ),
            "hello there",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_substring_matches_anywhere(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_all",
                    "substrings": ["ell", "wor"],
                }
            ),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_all",
                    "substrings": ["hello", "world"],
                    "ignore_case": True,
                }
            ),
            "HELLO there",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_all",
                    "substrings": ["hello", "world"],
                    "ignore_case": True,
                }
            ),
            "HELLO WORLD",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_all",
                    "substrings": ["hello", "world"],
                }
            ),
            "HELLO WORLD",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_contains_all"}), "hello")

    def test_non_list_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_contains_all", "substrings": "hello"}
                ),
                "hello",
            )

    def test_non_string_substring_raises(self):
        # Unlike contains_all, which coerces elements to strings,
        # a non-string substring is a scorer error here, like
        # json_path_not_contains_all.
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_contains_all", "substrings": [42]}
                ),
                "42",
            )

    def test_non_string_substring_raises_even_when_one_is_missing(self):
        # Every substring is validated up front, so a bad element
        # is a scorer error even when an earlier substring is
        # already missing (which alone would pass this scorer).
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_contains_all",
                        "substrings": ["world", 42],
                    }
                ),
                "hello there",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_contains_all",
                        "substrings": ["hello"],
                        "ignore_case": "yes",
                    }
                ),
                "hello",
            )

    def test_negates_contains_all(self):
        # The verdict negates contains_all on the same substrings
        # and the all-or-nothing score complements it when
        # contains_all is itself all-or-nothing, the empty list
        # included.
        substrings = ["hello", "world", "again"]
        for output in ("goodbye", "hello there", "hello world again"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "not_contains_all",
                            "substrings": substrings,
                        }
                    ),
                    output,
                )
                all_ok, _, _ = score_case(
                    _case(
                        {
                            "type": "contains_all",
                            "substrings": substrings,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not all_ok)
                self.assertEqual(not_score, 0.0 if all_ok else 1.0)
        not_ok, _, not_score = score_case(
            _case({"type": "not_contains_all", "substrings": []}),
            "anything",
        )
        all_ok, _, all_score = score_case(
            _case({"type": "contains_all", "substrings": []}), "anything"
        )
        self.assertEqual(not_ok, not all_ok)
        self.assertEqual(not_score, 1.0 - all_score)

    def test_single_substring_negates_contains(self):
        for output in ("hello there", "goodbye for now"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "not_contains_all",
                            "substrings": ["hello"],
                        }
                    ),
                    output,
                )
                contains_ok, _, contains_score = score_case(
                    _case(
                        {"type": "contains", "substring": "hello"}
                    ),
                    output,
                )
                self.assertEqual(not_ok, not contains_ok)
                self.assertEqual(not_score, 1.0 - contains_score)

    def test_agrees_with_json_path_not_contains_all(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_contains_all — verdict and score, empty
        # list included.
        for value, substrings in (
            ("hello there", ["hello", "world"]),
            ("hello world", ["hello", "world"]),
            ("goodbye for now", ["hello", "world"]),
            ("anything at all", []),
        ):
            with self.subTest(value=value, substrings=substrings):
                bare_ok, _, bare_score = score_case(
                    _case(
                        {
                            "type": "not_contains_all",
                            "substrings": substrings,
                        }
                    ),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains_all",
                            "path": "$.summary",
                            "substrings": substrings,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)



class TestNotContainsAnyScorer(unittest.TestCase):
    def test_none_present_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["hello", "hi"],
                }
            ),
            "goodbye for now",
        )
        self.assertTrue(ok)
        self.assertIn("hello", detail)
        self.assertIn("hi", detail)
        self.assertEqual(score, 1.0)

    def test_one_present_fails_with_zero(self):
        # All-or-nothing: no partial credit for the substrings
        # that are absent.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["hello", "hi"],
                }
            ),
            "say hi there",
        )
        self.assertFalse(ok)
        self.assertIn("hi", detail)
        self.assertEqual(score, 0.0)

    def test_all_present_fails_with_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["hello", "hi"],
                }
            ),
            "hello, hi there",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_one_present_scores_zero_unlike_not_contains(self):
        # Same verdict as not_contains, but all-or-nothing where
        # that scorer gives partial credit for the fraction
        # absent: one of two present scores 0.0 here, 0.5 there.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["hello", "world"],
                }
            ),
            "hello there",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        partial_ok, _, partial_score = score_case(
            _case(
                {"type": "not_contains", "substrings": ["hello", "world"]}
            ),
            "hello there",
        )
        self.assertFalse(partial_ok)
        self.assertAlmostEqual(partial_score, 0.5)

    def test_empty_list_passes(self):
        # contains_any fails an empty list, so its negation
        # passes it: no listed substring can be present.
        ok, _, score = score_case(
            _case({"type": "not_contains_any", "substrings": []}),
            "anything at all",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_substring_is_present_everywhere(self):
        ok, _, score = score_case(
            _case({"type": "not_contains_any", "substrings": [""]}),
            "anything",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["", "world"],
                }
            ),
            "hello there",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_substring_matches_anywhere(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["ell", "xyz"],
                }
            ),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["hello", "hi"],
                    "ignore_case": True,
                }
            ),
            "HELLO there",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["hello", "hi"],
                    "ignore_case": True,
                }
            ),
            "GOODBYE for now",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains_any",
                    "substrings": ["hello", "hi"],
                }
            ),
            "HELLO HI",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_contains_any"}), "hello")

    def test_non_list_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_contains_any", "substrings": "hello"}
                ),
                "hello",
            )

    def test_non_string_substring_raises(self):
        # Unlike contains_any, which coerces elements to strings,
        # a non-string substring is a scorer error here, like
        # json_path_not_contains_any.
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_contains_any", "substrings": [42]}
                ),
                "42",
            )

    def test_non_string_substring_raises_even_when_one_is_present(self):
        # Every substring is validated up front, so a bad element
        # is a scorer error even when an earlier substring is
        # already present (which alone would fail this scorer).
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_contains_any",
                        "substrings": ["hello", 42],
                    }
                ),
                "hello there",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_contains_any",
                        "substrings": ["hello"],
                        "ignore_case": "yes",
                    }
                ),
                "hello",
            )

    def test_negates_contains_any(self):
        # The verdict negates contains_any on the same substrings
        # and the all-or-nothing score complements it, the empty
        # list included.
        substrings = ["hello", "hi", "hey"]
        for output in ("goodbye", "say hi", "hello, hi, hey"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "not_contains_any",
                            "substrings": substrings,
                        }
                    ),
                    output,
                )
                any_ok, _, any_score = score_case(
                    _case(
                        {
                            "type": "contains_any",
                            "substrings": substrings,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not any_ok)
                self.assertEqual(not_score, 1.0 - any_score)
        not_ok, _, not_score = score_case(
            _case({"type": "not_contains_any", "substrings": []}),
            "anything",
        )
        any_ok, _, any_score = score_case(
            _case({"type": "contains_any", "substrings": []}), "anything"
        )
        self.assertEqual(not_ok, not any_ok)
        self.assertEqual(not_score, 1.0 - any_score)

    def test_single_substring_negates_contains(self):
        for output in ("hello there", "goodbye for now"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "not_contains_any",
                            "substrings": ["hello"],
                        }
                    ),
                    output,
                )
                contains_ok, _, contains_score = score_case(
                    _case(
                        {"type": "contains", "substring": "hello"}
                    ),
                    output,
                )
                self.assertEqual(not_ok, not contains_ok)
                self.assertEqual(not_score, 1.0 - contains_score)

    def test_agrees_with_json_path_not_contains_any(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_contains_any — verdict and score, empty
        # list included.
        for value, substrings in (
            ("hello there", ["hello", "hi"]),
            ("goodbye for now", ["hello", "hi"]),
            ("anything at all", []),
        ):
            with self.subTest(value=value, substrings=substrings):
                bare_ok, _, bare_score = score_case(
                    _case(
                        {
                            "type": "not_contains_any",
                            "substrings": substrings,
                        }
                    ),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains_any",
                            "path": "$.summary",
                            "substrings": substrings,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)


class TestCountScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        ok, detail, score = score_case(
            _case({"type": "count", "substring": "step", "min": 2, "max": 3}),
            "step one, step two",
        )
        self.assertTrue(ok)
        self.assertIn("found 'step' 2 time(s)", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case({"type": "count", "substring": "x", "min": 2, "max": 2}),
            "x x",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "count", "substring": "item", "min": 3}),
            "item item item item item",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "count", "substring": "sorry", "max": 1}),
            "sorry about that",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 1 of a 2 minimum: score falls linearly to 0 at 0 occurrences.
        ok, detail, score = score_case(
            _case({"type": "count", "substring": "step", "min": 2}),
            "one step only",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_occurrences_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "count", "substring": "step", "min": 2}),
            "nothing here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 3 of a 2 maximum: halfway to 2x the max, so score 0.5.
        ok, detail, score = score_case(
            _case({"type": "count", "substring": "x", "max": 2}),
            "x x x",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "count", "substring": "x", "max": 2}),
            "x x x x",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_occurrence(self):
        ok, _, score = score_case(
            _case({"type": "count", "substring": "x", "max": 0}),
            "clean output",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "count", "substring": "x", "max": 0}),
            "one x here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_non_overlapping_count(self):
        # "aaa" contains "aa" once non-overlapping, not twice.
        ok, _, score = score_case(
            _case({"type": "count", "substring": "aa", "min": 2}),
            "aaa",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "count",
                    "substring": "Step",
                    "min": 2,
                    "ignore_case": True,
                }
            ),
            "STEP one, step two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "count", "min": 1}), "hello")

    def test_empty_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "count", "substring": "", "min": 1}), "hello"
            )

    def test_non_string_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "count", "substring": 42, "min": 1}), "hello"
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "count", "substring": "x"}), "x x")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "count", "substring": "x", "min": 3, "max": 1}),
                "x x",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "count", "substring": "x", "min": -1}), "x"
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "count", "substring": "x", "min": 1.5}), "x"
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "count",
                        "substring": "x",
                        "min": 1,
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )



class TestNotCountScorer(unittest.TestCase):
    def test_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_count", "substring": "step", "min": 2, "max": 3}
            ),
            "one step only",
        )
        self.assertTrue(ok)
        self.assertIn("found 'step' 1 time(s), below minimum 2", detail)
        self.assertEqual(score, 1.0)

    def test_above_maximum_passes(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_count", "substring": "step", "min": 2, "max": 3}
            ),
            "step step step step",
        )
        self.assertTrue(ok)
        self.assertIn("found 'step' 4 time(s), above maximum 3", detail)
        self.assertEqual(score, 1.0)

    def test_within_bounds_fails_with_zero(self):
        # All-or-nothing: inside the band scores 0.0 however
        # close to an edge the count sits.
        ok, detail, score = score_case(
            _case(
                {"type": "not_count", "substring": "step", "min": 2, "max": 3}
            ),
            "step one, step two",
        )
        self.assertFalse(ok)
        self.assertIn("found 'step' 2 time(s)", detail)
        self.assertEqual(score, 0.0)

    def test_boundaries_fail(self):
        for output in ("x x", "x x x"):
            ok, _, score = score_case(
                _case(
                    {"type": "not_count", "substring": "x", "min": 2, "max": 3}
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_min_only_passes_only_below(self):
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "item", "min": 3}),
            "item item",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "item", "min": 3}),
            "item item item item item",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_only_passes_only_above(self):
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "sorry", "max": 1}),
            "sorry, sorry about that",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "sorry", "max": 1}),
            "sorry about that",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_zero_occurrences(self):
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "step", "min": 2}),
            "nothing here",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "step", "max": 1}),
            "nothing here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_zero_always_fails(self):
        # count passes min 0 for every output, so its negation
        # fails every output: no count falls below zero.
        for output in ("clean output", "x", "x x x"):
            ok, _, score = score_case(
                _case({"type": "not_count", "substring": "x", "min": 0}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_max_zero_passes_on_any_occurrence(self):
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "x", "max": 0}),
            "one x here",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "x", "max": 0}),
            "clean output",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_all_or_nothing_unlike_count_partial_credit(self):
        # Just below the band scores 1.0 here where count gives
        # partial credit for the approach (1 of a 2 minimum).
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "step", "min": 2}),
            "one step only",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        partial_ok, _, partial_score = score_case(
            _case({"type": "count", "substring": "step", "min": 2}),
            "one step only",
        )
        self.assertFalse(partial_ok)
        self.assertAlmostEqual(partial_score, 0.5)

    def test_non_overlapping_count(self):
        # "aaa" contains "aa" once non-overlapping, not twice,
        # so it falls below a minimum of 2 and passes here.
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "aa", "min": 2}),
            "aaa",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_count",
                    "substring": "Step",
                    "min": 2,
                    "max": 3,
                    "ignore_case": True,
                }
            ),
            "STEP one, step two",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_count",
                    "substring": "Step",
                    "min": 2,
                    "ignore_case": True,
                }
            ),
            "STEP one only",
        )
        self.assertTrue(ok)
        self.assertIn("'Step'", detail)
        self.assertEqual(score, 1.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case({"type": "not_count", "substring": "Step", "min": 2}),
            "STEP one, step two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_count", "min": 1}), "hello")

    def test_empty_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_count", "substring": "", "min": 1}),
                "hello",
            )

    def test_non_string_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_count", "substring": 42, "min": 1}),
                "hello",
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_count", "substring": "x"}), "x x")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_count", "substring": "x", "min": 3, "max": 1}
                ),
                "x x",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_count", "substring": "x", "min": -1}), "x"
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_count", "substring": "x", "max": -1}), "x"
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_count", "substring": "x", "min": 1.5}), "x"
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_count", "substring": "x", "max": "2"}), "x"
            )

    def test_boolean_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_count", "substring": "x", "min": True}),
                "x",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_count",
                        "substring": "x",
                        "min": 1,
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )

    def test_negates_count(self):
        # The pass verdict negates count on the same substring
        # and bounds, and the score is all-or-nothing.
        specs = (
            {"substring": "step", "min": 2, "max": 3},
            {"substring": "x", "min": 1},
            {"substring": "x", "max": 1},
            {"substring": "x", "min": 0},
            {"substring": "x", "max": 0},
            {"substring": "aa", "min": 2, "max": 2},
        )
        outputs = (
            "nothing here",
            "x",
            "x x",
            "step step step step",
            "aaa",
        )
        for spec in specs:
            for output in outputs:
                counted = score_case(
                    _case({"type": "count", **spec}), output
                )
                negated = score_case(
                    _case({"type": "not_count", **spec}), output
                )
                self.assertEqual(negated[0], not counted[0], (spec, output))
                self.assertEqual(
                    negated[2], 1.0 if negated[0] else 0.0, (spec, output)
                )

class TestRegexCountScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "regex_count",
                    "pattern": r"\d+",
                    "min": 2,
                    "max": 3,
                }
            ),
            "item 1, item 2",
        )
        self.assertTrue(ok)
        self.assertIn(r"pattern '\\d+' matched 2 time(s)", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": r"x", "min": 2, "max": 2}),
            "x x",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": r"\d+", "min": 3}),
            "1 2 3 4 5",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": r"\bTODO\b", "max": 1}),
            "TODO: fix this",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 1 of a 2 minimum: score falls linearly to 0 at 0 matches.
        ok, detail, score = score_case(
            _case({"type": "regex_count", "pattern": r"\d+", "min": 2}),
            "only 1 here",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_matches_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": r"\d+", "min": 2}),
            "nothing here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 3 of a 2 maximum: halfway to 2x the max, so score 0.5.
        ok, detail, score = score_case(
            _case({"type": "regex_count", "pattern": r"x", "max": 2}),
            "x x x",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": r"x", "max": 2}),
            "x x x x",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_match(self):
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": r"x", "max": 0}),
            "clean output",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": r"x", "max": 0}),
            "one x here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_non_overlapping_matches(self):
        # "aaa" matches "aa" once non-overlapping, not twice.
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": "aa", "min": 2}),
            "aaa",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_capturing_groups_count_matches_not_groups(self):
        # "(ab)+" matches "abab" once and "ab" once: 2 matches, not 4 groups.
        ok, _, score = score_case(
            _case({"type": "regex_count", "pattern": r"(ab)+", "min": 2, "max": 2}),
            "abab ab",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "regex_count",
                    "pattern": r"step",
                    "min": 2,
                    "ignore_case": True,
                }
            ),
            "STEP one, step two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "regex_count", "min": 1}), "hello")

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_count", "pattern": 42, "min": 1}), "hello"
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_count", "pattern": r"([", "min": 1}), "hello"
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "regex_count", "pattern": r"x"}), "x x")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "regex_count", "pattern": r"x", "min": 3, "max": 1}
                ),
                "x x",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_count", "pattern": r"x", "min": -1}), "x"
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_count", "pattern": r"x", "min": 1.5}), "x"
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "regex_count",
                        "pattern": r"x",
                        "min": 1,
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )



class TestNotRegexCountScorer(unittest.TestCase):
    def test_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_regex_count",
                    "pattern": r"\d+",
                    "min": 2,
                    "max": 3,
                }
            ),
            "only 1 here",
        )
        self.assertTrue(ok)
        self.assertIn(r"pattern '\\d+' matched 1 time(s), below minimum 2", detail)
        self.assertEqual(score, 1.0)

    def test_above_maximum_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_regex_count",
                    "pattern": r"\d+",
                    "min": 2,
                    "max": 3,
                }
            ),
            "1 2 3 4",
        )
        self.assertTrue(ok)
        self.assertIn(r"pattern '\\d+' matched 4 time(s), above maximum 3", detail)
        self.assertEqual(score, 1.0)

    def test_within_bounds_fails_with_zero(self):
        # All-or-nothing: inside the band scores 0.0 however
        # close to an edge the match count sits.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_regex_count",
                    "pattern": r"\d+",
                    "min": 2,
                    "max": 3,
                }
            ),
            "item 1, item 2",
        )
        self.assertFalse(ok)
        self.assertIn(r"pattern '\\d+' matched 2 time(s)", detail)
        self.assertEqual(score, 0.0)

    def test_boundaries_fail(self):
        for output in ("x x", "x x x"):
            ok, _, score = score_case(
                _case(
                    {"type": "not_regex_count", "pattern": r"x", "min": 2, "max": 3}
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_min_only_passes_only_below(self):
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"\d+", "min": 3}),
            "1 2",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"\d+", "min": 3}),
            "1 2 3 4 5",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_only_passes_only_above(self):
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"\bTODO\b", "max": 1}),
            "TODO: fix this, TODO: and that",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"\bTODO\b", "max": 1}),
            "TODO: fix this",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_zero_matches(self):
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"\d+", "min": 2}),
            "nothing here",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"\d+", "max": 1}),
            "nothing here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_zero_always_fails(self):
        # regex_count passes min 0 for every output, so its
        # negation fails every output: no match count falls
        # below zero.
        for output in ("clean output", "x", "x x x"):
            ok, _, score = score_case(
                _case({"type": "not_regex_count", "pattern": r"x", "min": 0}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_max_zero_passes_on_any_match(self):
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"x", "max": 0}),
            "one x here",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"x", "max": 0}),
            "clean output",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_all_or_nothing_unlike_regex_count_partial_credit(self):
        # Just below the band scores 1.0 here where regex_count
        # gives partial credit for the approach (1 of a 2
        # minimum).
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"\d+", "min": 2}),
            "only 1 here",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        partial_ok, _, partial_score = score_case(
            _case({"type": "regex_count", "pattern": r"\d+", "min": 2}),
            "only 1 here",
        )
        self.assertFalse(partial_ok)
        self.assertAlmostEqual(partial_score, 0.5)

    def test_non_overlapping_matches(self):
        # "aaa" matches "aa" once non-overlapping, not twice,
        # so it falls below a minimum of 2 and passes here.
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": "aa", "min": 2}),
            "aaa",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_capturing_groups_count_matches_not_groups(self):
        # "(ab)+" matches "abab" once and "ab" once: 2 matches,
        # inside a 2-to-2 band, so it fails here.
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_count", "pattern": r"(ab)+", "min": 2, "max": 2}
            ),
            "abab ab",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_pattern_matches_everywhere(self):
        # An empty pattern matches at every position, like
        # regex_count: 4 matches in "abc", above a maximum of 3.
        ok, detail, score = score_case(
            _case({"type": "not_regex_count", "pattern": "", "max": 3}),
            "abc",
        )
        self.assertTrue(ok)
        self.assertIn("matched 4 time(s), above maximum 3", detail)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_regex_count",
                    "pattern": r"Step",
                    "min": 2,
                    "max": 3,
                    "ignore_case": True,
                }
            ),
            "STEP one, step two",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_regex_count",
                    "pattern": r"Step",
                    "min": 2,
                    "ignore_case": True,
                }
            ),
            "STEP one only",
        )
        self.assertTrue(ok)
        self.assertIn("'Step'", detail)
        self.assertEqual(score, 1.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case({"type": "not_regex_count", "pattern": r"Step", "min": 2}),
            "STEP one, step two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_regex_count", "min": 1}), "hello")

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_count", "pattern": 42, "min": 1}),
                "hello",
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_count", "pattern": r"([", "min": 1}),
                "hello",
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_count", "pattern": r"x"}), "x x"
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_regex_count", "pattern": r"x", "min": 3, "max": 1}
                ),
                "x x",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_count", "pattern": r"x", "min": -1}),
                "x",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_count", "pattern": r"x", "max": -1}),
                "x",
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_count", "pattern": r"x", "min": 1.5}),
                "x",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_count", "pattern": r"x", "max": "2"}),
                "x",
            )

    def test_boolean_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_count", "pattern": r"x", "min": True}),
                "x",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_regex_count",
                        "pattern": r"x",
                        "min": 1,
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )

    def test_negates_regex_count(self):
        # The pass verdict negates regex_count on the same
        # pattern and bounds, and the score is all-or-nothing.
        specs = (
            {"pattern": r"\d+", "min": 2, "max": 3},
            {"pattern": r"x", "min": 1},
            {"pattern": r"x", "max": 1},
            {"pattern": r"x", "min": 0},
            {"pattern": r"x", "max": 0},
            {"pattern": "aa", "min": 2, "max": 2},
            {"pattern": r"(ab)+", "min": 2},
        )
        outputs = (
            "nothing here",
            "x",
            "x x",
            "1 2 3 4",
            "aaa",
            "abab ab",
        )
        for spec in specs:
            for output in outputs:
                counted = score_case(
                    _case({"type": "regex_count", **spec}), output
                )
                negated = score_case(
                    _case({"type": "not_regex_count", **spec}), output
                )
                self.assertEqual(negated[0], not counted[0], (spec, output))
                self.assertEqual(
                    negated[2], 1.0 if negated[0] else 0.0, (spec, output)
                )


class TestRegexAnyScorer(unittest.TestCase):
    def test_first_pattern_matches(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "regex_any",
                    "patterns": [r"^\d+$", "yes|no"],
                }
            ),
            "42",
        )
        self.assertTrue(ok)
        self.assertIn(r"pattern '^\\d+$' matched", detail)
        self.assertEqual(score, 1.0)

    def test_second_pattern_matches(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "regex_any",
                    "patterns": [r"^\d+$", "yes|no"],
                }
            ),
            "the answer is no",
        )
        self.assertTrue(ok)
        self.assertIn("pattern 'yes|no' matched", detail)
        self.assertEqual(score, 1.0)

    def test_none_match_fails_all_or_nothing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "regex_any",
                    "patterns": [r"^\d+$", "yes|no"],
                }
            ),
            "maybe",
        )
        self.assertFalse(ok)
        self.assertIn("none of the patterns matched", detail)
        self.assertEqual(score, 0.0)

    def test_empty_list_fails(self):
        ok, _, score = score_case(
            _case({"type": "regex_any", "patterns": []}), "anything"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "regex_any",
                    "patterns": [r"yes|no"],
                    "ignore_case": True,
                }
            ),
            "the answer is YES",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "regex_any"}), "hello")

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_any", "patterns": r"^\d+$"}), "42"
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_any", "patterns": [r"\d+", 42]}), "42"
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_any", "patterns": [r"(["]}), "hello"
            )

    def test_invalid_regex_raises_even_after_a_match(self):
        # Every pattern is compiled up front, so a bad pattern is a
        # scorer error even when an earlier pattern already matched.
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_any", "patterns": [r"\d+", r"(["]}),
                "42",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "regex_any",
                        "patterns": [r"x"],
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )

    def test_agrees_with_contains_any_on_literal_patterns(self):
        # Literal patterns are plain substrings: regex_any and
        # contains_any give the same verdict either way.
        for output in ("say hi", "goodbye"):
            with self.subTest(output=output):
                any_ok, _, _ = score_case(
                    _case(
                        {
                            "type": "regex_any",
                            "patterns": ["hello", "hi"],
                        }
                    ),
                    output,
                )
                contains_ok, _, _ = score_case(
                    _case(
                        {
                            "type": "contains_any",
                            "substrings": ["hello", "hi"],
                        }
                    ),
                    output,
                )
                self.assertEqual(any_ok, contains_ok)

    def test_agrees_with_regex_on_a_single_pattern(self):
        # One pattern is the same check as regex: same verdict on a
        # match and on a miss.
        for output in ("item 42", "no digits here"):
            with self.subTest(output=output):
                any_ok, _, any_score = score_case(
                    _case({"type": "regex_any", "patterns": [r"\d+"]}),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case({"type": "regex", "pattern": r"\d+"}),
                    output,
                )
                self.assertEqual(any_ok, regex_ok)
                self.assertEqual(any_score, regex_score)


class TestRegexAllScorer(unittest.TestCase):
    def test_one_pattern_missing_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "regex_all",
                    "patterns": [r"^\d+$", "yes|no"],
                }
            ),
            "42",
        )
        # Only the first pattern matches "42", so this fails with
        # partial credit 0.5; the all-match case is below.
        self.assertFalse(ok)
        self.assertIn("patterns did not match: 'yes|no'", detail)
        self.assertEqual(score, 0.5)

    def test_every_pattern_matches(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "regex_all",
                    "patterns": [r"\d+", "yes|no"],
                }
            ),
            "the answer is 42, yes",
        )
        self.assertTrue(ok)
        self.assertIn("all patterns matched", detail)
        self.assertEqual(score, 1.0)

    def test_partial_credit_is_fraction_matched(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "regex_all",
                    "patterns": [r"\d+", r"yes|no", r"hello"],
                }
            ),
            "the answer is 42, yes",
        )
        self.assertFalse(ok)
        self.assertIn("patterns did not match: 'hello'", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_none_match_fails_with_zero(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "regex_all",
                    "patterns": [r"^\d+$", "yes|no"],
                }
            ),
            "maybe",
        )
        self.assertFalse(ok)
        self.assertIn("patterns did not match", detail)
        self.assertEqual(score, 0.0)

    def test_empty_list_passes_vacuously(self):
        ok, detail, score = score_case(
            _case({"type": "regex_all", "patterns": []}), "anything"
        )
        self.assertTrue(ok)
        self.assertIn("all patterns matched", detail)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "regex_all",
                    "patterns": [r"yes|no", r"\d+"],
                    "ignore_case": True,
                }
            ),
            "the answer is 42, YES",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "regex_all"}), "hello")

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_all", "patterns": r"^\d+$"}), "42"
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_all", "patterns": [r"\d+", 42]}), "42"
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_all", "patterns": [r"(["]}), "hello"
            )

    def test_invalid_regex_raises_even_after_a_miss(self):
        # Every pattern is compiled up front, so a bad pattern is a
        # scorer error even when an earlier pattern already failed.
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "regex_all", "patterns": [r"\d+", r"(["]}),
                "no digits here",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "regex_all",
                        "patterns": [r"x"],
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )

    def test_agrees_with_contains_all_on_literal_patterns(self):
        # Literal patterns are plain substrings: regex_all and
        # contains_all give the same verdict either way.
        for output in ("say hi", "goodbye"):
            with self.subTest(output=output):
                all_ok, _, all_score = score_case(
                    _case(
                        {
                            "type": "regex_all",
                            "patterns": ["hello", "hi"],
                        }
                    ),
                    output,
                )
                contains_ok, _, contains_score = score_case(
                    _case(
                        {
                            "type": "contains_all",
                            "substrings": ["hello", "hi"],
                        }
                    ),
                    output,
                )
                self.assertEqual(all_ok, contains_ok)
                self.assertEqual(all_score, contains_score)

    def test_agrees_with_regex_on_a_single_pattern(self):
        # One pattern is the same check as regex: same verdict on a
        # match and on a miss.
        for output in ("item 42", "no digits here"):
            with self.subTest(output=output):
                all_ok, _, all_score = score_case(
                    _case({"type": "regex_all", "patterns": [r"\d+"]}),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case({"type": "regex", "pattern": r"\d+"}),
                    output,
                )
                self.assertEqual(all_ok, regex_ok)
                self.assertEqual(all_score, regex_score)


class TestNotRegexScorer(unittest.TestCase):
    def test_no_match_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_regex", "patterns": [r"error", r"fail"]}),
            "all done, no issues",
        )
        self.assertTrue(ok)
        self.assertIn("no patterns matched", detail)
        self.assertEqual(score, 1.0)

    def test_partial_credit_when_one_pattern_matches(self):
        # Like not_contains: the score is the fraction of listed
        # patterns that did not match.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_regex",
                    "patterns": [r"error", r"fail", r"\d+"],
                }
            ),
            "error: disk full",
        )
        self.assertFalse(ok)
        self.assertIn("'error'", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_all_match_fails_with_zero(self):
        ok, detail, score = score_case(
            _case({"type": "not_regex", "patterns": [r"error", r"disk"]}),
            "error: disk full",
        )
        self.assertFalse(ok)
        self.assertIn("patterns matched", detail)
        self.assertEqual(score, 0.0)

    def test_empty_patterns_pass_vacuously(self):
        ok, detail, score = score_case(
            _case({"type": "not_regex", "patterns": []}),
            "error: disk full",
        )
        self.assertTrue(ok)
        self.assertIn("no patterns matched", detail)
        self.assertEqual(score, 1.0)

    def test_unanchored_pattern_matches_anywhere(self):
        ok, _, score = score_case(
            _case({"type": "not_regex", "patterns": [r"\d+"]}),
            "took 42 seconds",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_anchored_pattern_only_matches_whole_output(self):
        ok, _, score = score_case(
            _case({"type": "not_regex", "patterns": [r"^\d+$"]}),
            "took 42 seconds",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_pattern_matches_everywhere(self):
        # "" matches at every position, so it can never be avoided.
        ok, _, score = score_case(
            _case({"type": "not_regex", "patterns": [""]}), "anything"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_regex",
                    "patterns": [r"^ok$", r"^done$"],
                    "ignore_case": True,
                }
            ),
            "DONE",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case({"type": "not_regex", "patterns": [r"^done$"]}), "DONE"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_regex"}), "ok")

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex", "patterns": r"\d+"}), "42"
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex", "patterns": [42]}), "42"
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex", "patterns": [r"(["]}), "x"
            )

    def test_invalid_regex_raises_even_after_a_match(self):
        # Every pattern is compiled up front, so a bad pattern is a
        # scorer error even when an earlier pattern already matched.
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex", "patterns": [r"error", r"(["]}),
                "error: disk full",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_regex",
                        "patterns": [r"x"],
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )

    def test_negates_regex_any(self):
        # The verdict negates regex_any on the same patterns, the
        # empty list included.
        for output, patterns in (
            ("all done", [r"error", r"fail"]),
            ("error: disk full", [r"error", r"fail"]),
            ("anything at all", []),
        ):
            with self.subTest(output=output, patterns=patterns):
                not_ok, _, _ = score_case(
                    _case({"type": "not_regex", "patterns": patterns}),
                    output,
                )
                any_ok, _, _ = score_case(
                    _case({"type": "regex_any", "patterns": patterns}),
                    output,
                )
                self.assertEqual(not_ok, not any_ok)

    def test_score_complements_regex_all(self):
        patterns = [r"error", r"\d+", r"fail"]
        for output, matched in (
            ("all done", 0),
            ("error 42", 2),
            ("error fail 42", 3),
        ):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case({"type": "not_regex", "patterns": patterns}),
                    output,
                )
                all_ok, _, all_score = score_case(
                    _case({"type": "regex_all", "patterns": patterns}),
                    output,
                )
                self.assertAlmostEqual(not_score + all_score, 1.0)
                self.assertAlmostEqual(not_score, (3 - matched) / 3)
                self.assertEqual(not_ok, matched == 0)
                self.assertEqual(all_ok, matched == 3)

    def test_single_pattern_negates_regex(self):
        for output in ("item 42", "no digits here"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case({"type": "not_regex", "patterns": [r"\d+"]}),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case({"type": "regex", "pattern": r"\d+"}),
                    output,
                )
                self.assertEqual(not_ok, not regex_ok)
                self.assertEqual(not_score, 1.0 - regex_score)

    def test_agrees_with_json_path_not_regex(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_regex — verdict and score, empty list
        # included.
        for value, patterns in (
            ("all done", [r"error", r"fail"]),
            ("error: disk full", [r"error", r"fail", r"\d+"]),
            ("anything at all", []),
        ):
            with self.subTest(value=value, patterns=patterns):
                bare_ok, _, bare_score = score_case(
                    _case({"type": "not_regex", "patterns": patterns}),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex",
                            "path": "$.message",
                            "patterns": patterns,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)



class TestNotRegexAllScorer(unittest.TestCase):
    def test_none_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_regex_all", "patterns": [r"^\d+$", "yes|no"]}
            ),
            "maybe later",
        )
        self.assertTrue(ok)
        self.assertIn("patterns did not match", detail)
        self.assertEqual(score, 1.0)

    def test_some_match_still_passes_unlike_not_regex(self):
        # Weaker than not_regex, which requires none to match and
        # gives partial credit: here one of two matching passes
        # with a full score.
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_all", "patterns": [r"error", r"\d+"]}
            ),
            "error: disk full",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        strict_ok, _, strict_score = score_case(
            _case({"type": "not_regex", "patterns": [r"error", r"\d+"]}),
            "error: disk full",
        )
        self.assertFalse(strict_ok)
        self.assertAlmostEqual(strict_score, 0.5)

    def test_all_match_fails_with_zero(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_regex_all", "patterns": [r"error", r"\d+"]}
            ),
            "error 42: disk full",
        )
        self.assertFalse(ok)
        self.assertIn("all patterns matched", detail)
        self.assertEqual(score, 0.0)

    def test_empty_patterns_fail(self):
        # regex_all passes an empty list vacuously, so its
        # negation fails it: no listed pattern can fail to match.
        ok, detail, score = score_case(
            _case({"type": "not_regex_all", "patterns": []}),
            "anything at all",
        )
        self.assertFalse(ok)
        self.assertIn("all patterns matched", detail)
        self.assertEqual(score, 0.0)

    def test_unanchored_pattern_matches_anywhere(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_all", "patterns": [r"\d+", r"seconds"]}
            ),
            "took 42 seconds",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_anchored_pattern_only_matches_whole_output(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_all", "patterns": [r"^\d+$", r"seconds"]}
            ),
            "took 42 seconds",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_pattern_matches_everywhere(self):
        ok, _, score = score_case(
            _case({"type": "not_regex_all", "patterns": [""]}), "anything"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_regex_all",
                    "patterns": [r"^ok$", r"done"],
                    "ignore_case": True,
                }
            ),
            "OK",
        )
        # Only one of the two matches even case-insensitively.
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_regex_all",
                    "patterns": [r"ok", r"done"],
                    "ignore_case": True,
                }
            ),
            "OK, DONE",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_all", "patterns": [r"ok", r"done"]}
            ),
            "OK, DONE",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_regex_all"}), "ok")

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_all", "patterns": r"\d+"}), "42"
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_all", "patterns": [42]}), "42"
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_all", "patterns": [r"(["]}), "x"
            )

    def test_invalid_regex_raises_even_after_a_non_match(self):
        # Every pattern is compiled up front, so a bad pattern is
        # a scorer error even when an earlier pattern already
        # failed to match (which alone would pass this scorer).
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_regex_all",
                        "patterns": [r"error", r"(["],
                    }
                ),
                "all done",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_regex_all",
                        "patterns": [r"x"],
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )

    def test_negates_regex_all(self):
        # The verdict negates regex_all on the same patterns, the
        # empty list included; the score is all-or-nothing, so it
        # complements regex_all only when every pattern matched
        # or the list is empty.
        patterns = [r"error", r"\d+", r"fail"]
        for output in ("all done", "error 42", "error fail 42"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {"type": "not_regex_all", "patterns": patterns}
                    ),
                    output,
                )
                all_ok, _, _ = score_case(
                    _case({"type": "regex_all", "patterns": patterns}),
                    output,
                )
                self.assertEqual(not_ok, not all_ok)
                self.assertIn(not_score, (0.0, 1.0))
        not_ok, _, not_score = score_case(
            _case({"type": "not_regex_all", "patterns": []}), "anything"
        )
        all_ok, _, all_score = score_case(
            _case({"type": "regex_all", "patterns": []}), "anything"
        )
        self.assertEqual(not_ok, not all_ok)
        self.assertEqual(not_score, 1.0 - all_score)

    def test_single_pattern_negates_regex(self):
        for output in ("item 42", "no digits here"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {"type": "not_regex_all", "patterns": [r"\d+"]}
                    ),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case({"type": "regex", "pattern": r"\d+"}),
                    output,
                )
                self.assertEqual(not_ok, not regex_ok)
                self.assertEqual(not_score, 1.0 - regex_score)

    def test_agrees_with_json_path_not_regex_all(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_regex_all — verdict and score, empty list
        # included.
        for value, patterns in (
            ("maybe later", [r"^\d+$", "yes|no"]),
            ("error: disk full", [r"error", r"\d+"]),
            ("error 42", [r"error", r"\d+"]),
            ("anything at all", []),
        ):
            with self.subTest(value=value, patterns=patterns):
                bare_ok, _, bare_score = score_case(
                    _case(
                        {"type": "not_regex_all", "patterns": patterns}
                    ),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex_all",
                            "path": "$.message",
                            "patterns": patterns,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)



class TestNotRegexAnyScorer(unittest.TestCase):
    def test_none_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_regex_any", "patterns": [r"^\d+$", "yes|no"]}
            ),
            "maybe later",
        )
        self.assertTrue(ok)
        self.assertIn("none of the patterns matched", detail)
        self.assertEqual(score, 1.0)

    def test_one_match_fails_unlike_not_regex_all(self):
        # Stricter than not_regex_all, which only requires that
        # not every pattern matches: here one of two matching
        # fails with a zero score, where not_regex gives partial
        # credit for the fraction not matched.
        ok, detail, score = score_case(
            _case(
                {"type": "not_regex_any", "patterns": [r"error", r"\d+"]}
            ),
            "error: disk full",
        )
        self.assertFalse(ok)
        self.assertIn("matched", detail)
        self.assertEqual(score, 0.0)
        weak_ok, _, weak_score = score_case(
            _case(
                {"type": "not_regex_all", "patterns": [r"error", r"\d+"]}
            ),
            "error: disk full",
        )
        self.assertTrue(weak_ok)
        self.assertEqual(weak_score, 1.0)
        partial_ok, _, partial_score = score_case(
            _case({"type": "not_regex", "patterns": [r"error", r"\d+"]}),
            "error: disk full",
        )
        self.assertFalse(partial_ok)
        self.assertAlmostEqual(partial_score, 0.5)

    def test_all_match_fails_with_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_any", "patterns": [r"error", r"\d+"]}
            ),
            "error 42: disk full",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_patterns_pass(self):
        # regex_any fails an empty list, so its negation passes
        # it: no listed pattern can match.
        ok, detail, score = score_case(
            _case({"type": "not_regex_any", "patterns": []}),
            "anything at all",
        )
        self.assertTrue(ok)
        self.assertIn("none of the patterns matched", detail)
        self.assertEqual(score, 1.0)

    def test_unanchored_pattern_matches_anywhere(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_any", "patterns": [r"\d+", r"minutes"]}
            ),
            "took 42 seconds",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_anchored_pattern_only_matches_whole_output(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_any", "patterns": [r"^\d+$", r"minutes"]}
            ),
            "took 42 seconds",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_pattern_matches_everywhere(self):
        ok, _, score = score_case(
            _case({"type": "not_regex_any", "patterns": [""]}), "anything"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_regex_any",
                    "patterns": [r"^ok$", r"done"],
                    "ignore_case": True,
                }
            ),
            "pending",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_regex_any",
                    "patterns": [r"ok", r"done"],
                    "ignore_case": True,
                }
            ),
            "OK, DONE",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_regex_any", "patterns": [r"ok", r"done"]}
            ),
            "OK, DONE",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_regex_any"}), "ok")

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_any", "patterns": r"\d+"}), "42"
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_any", "patterns": [42]}), "42"
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_regex_any", "patterns": [r"(["]}), "x"
            )

    def test_invalid_regex_raises_even_after_a_match(self):
        # Every pattern is compiled up front, so a bad pattern is
        # a scorer error even when an earlier pattern already
        # matched (which alone would fail this scorer).
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_regex_any",
                        "patterns": [r"error", r"(["],
                    }
                ),
                "error: disk full",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_regex_any",
                        "patterns": [r"x"],
                        "ignore_case": "yes",
                    }
                ),
                "x",
            )

    def test_negates_regex_any(self):
        # The verdict negates regex_any on the same patterns and
        # the all-or-nothing score complements it, the empty
        # list included.
        patterns = [r"error", r"\d+", r"fail"]
        for output in ("all done", "error here", "error fail 42"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {"type": "not_regex_any", "patterns": patterns}
                    ),
                    output,
                )
                any_ok, _, any_score = score_case(
                    _case({"type": "regex_any", "patterns": patterns}),
                    output,
                )
                self.assertEqual(not_ok, not any_ok)
                self.assertEqual(not_score, 1.0 - any_score)
        not_ok, _, not_score = score_case(
            _case({"type": "not_regex_any", "patterns": []}), "anything"
        )
        any_ok, _, any_score = score_case(
            _case({"type": "regex_any", "patterns": []}), "anything"
        )
        self.assertEqual(not_ok, not any_ok)
        self.assertEqual(not_score, 1.0 - any_score)

    def test_single_pattern_negates_regex(self):
        for output in ("item 42", "no digits here"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {"type": "not_regex_any", "patterns": [r"\d+"]}
                    ),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case({"type": "regex", "pattern": r"\d+"}),
                    output,
                )
                self.assertEqual(not_ok, not regex_ok)
                self.assertEqual(not_score, 1.0 - regex_score)

    def test_agrees_with_json_path_not_regex_any(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_regex_any — verdict and score, empty
        # list included.
        for value, patterns in (
            ("maybe later", [r"^\d+$", "yes|no"]),
            ("error: disk full", [r"error", r"\d+"]),
            ("error 42", [r"error", r"\d+"]),
            ("anything at all", []),
        ):
            with self.subTest(value=value, patterns=patterns):
                bare_ok, _, bare_score = score_case(
                    _case(
                        {"type": "not_regex_any", "patterns": patterns}
                    ),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex_any",
                            "path": "$.message",
                            "patterns": patterns,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)


class TestWordCountScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        ok, detail, score = score_case(
            _case({"type": "word_count", "min": 2, "max": 3}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertIn("word count 2", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case({"type": "word_count", "min": 2, "max": 2}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "word_count", "min": 3}),
            "one two three four five",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "word_count", "max": 1}),
            "one",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 1 of a 2 minimum: score falls linearly to 0 at 0 words.
        ok, detail, score = score_case(
            _case({"type": "word_count", "min": 2}),
            "only",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_words_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "word_count", "min": 2}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 3 of a 2 maximum: halfway to 2x the max, so score 0.5.
        ok, detail, score = score_case(
            _case({"type": "word_count", "max": 2}),
            "one two three",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "word_count", "max": 2}),
            "one two three four",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case({"type": "word_count", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "word_count", "max": 0}),
            "one word here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_whitespace_runs_count_as_one_separator(self):
        ok, _, score = score_case(
            _case({"type": "word_count", "min": 2, "max": 2}),
            "  one   two\n",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_punctuation_stays_attached(self):
        # "hello," and "hello" are different tokens, like length's
        # word unit: this is two words, not one.
        ok, _, score = score_case(
            _case({"type": "word_count", "min": 2, "max": 2}),
            "hello, hello",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "word_count"}), "one two")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_count", "min": 3, "max": 1}),
                "one two",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_count", "min": -1}),
                "one",
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_count", "min": 1.5}),
                "one",
            )


class TestNotWordCountScorer(unittest.TestCase):
    def test_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_word_count", "min": 3, "max": 5}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertIn("word count 2 below minimum 3", detail)
        self.assertEqual(score, 1.0)

    def test_above_maximum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_word_count", "min": 1, "max": 2}),
            "one two three",
        )
        self.assertTrue(ok)
        self.assertIn("word count 3 above maximum 2", detail)
        self.assertEqual(score, 1.0)

    def test_within_bounds_fails(self):
        ok, detail, score = score_case(
            _case({"type": "not_word_count", "min": 2, "max": 3}),
            "one two",
        )
        self.assertFalse(ok)
        self.assertIn("word count 2 within [min 2, max 3]", detail)
        self.assertEqual(score, 0.0)

    def test_boundaries_fail(self):
        # Exactly on either bound is inside the band, exactly
        # where word_count passes.
        for output in ("one two", "one two three"):
            ok, _, score = score_case(
                _case({"type": "not_word_count", "min": 2, "max": 3}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)
        ok, _, score = score_case(
            _case({"type": "not_word_count", "min": 2, "max": 2}),
            "one two",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_only(self):
        ok, _, score = score_case(
            _case({"type": "not_word_count", "min": 3}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("one two three", "one two three four five"):
            ok, detail, score = score_case(
                _case({"type": "not_word_count", "min": 3}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("no maximum", detail)
            self.assertEqual(score, 0.0, output)

    def test_max_only(self):
        ok, _, score = score_case(
            _case({"type": "not_word_count", "max": 1}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("one", "   "):
            ok, detail, score = score_case(
                _case({"type": "not_word_count", "max": 1}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("no minimum", detail)
            self.assertEqual(score, 0.0, output)

    def test_min_zero_always_fails(self):
        # No word count falls below zero, so word_count with a
        # min of 0 passes every output and this never passes.
        for output in ("", "   ", "one", "one two three"):
            ok, _, score = score_case(
                _case({"type": "not_word_count", "min": 0}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_max_zero_passes_any_word(self):
        ok, _, score = score_case(
            _case({"type": "not_word_count", "max": 0}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_word_count", "max": 0}),
            "one",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_output_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_word_count", "min": 2}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertIn("word count 0 below minimum 2", detail)
        self.assertEqual(score, 1.0)

    def test_whitespace_and_punctuation_count_like_word_count(self):
        # Runs of whitespace are one separator and punctuation
        # stays attached: this is two words, not one or three.
        ok, _, score = score_case(
            _case({"type": "not_word_count", "min": 2, "max": 2}),
            "  hello,   hello\n",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_integral_float_bound_accepted(self):
        ok, _, score = score_case(
            _case({"type": "not_word_count", "min": 3.0}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_word_count"}), "one two")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_word_count", "min": 3, "max": 1}),
                "one two",
            )

    def test_negative_bound_raises(self):
        for spec in ({"min": -1}, {"max": -1}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case({"type": "not_word_count", **spec}),
                    "one",
                )

    def test_non_integer_bound_raises(self):
        for spec in ({"min": 1.5}, {"max": "2"}, {"min": True}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case({"type": "not_word_count", **spec}),
                    "one",
                )

    def test_negates_word_count(self):
        # The pass verdict negates word_count on the same bounds
        # for every output; the score is all-or-nothing, so it
        # does not simply complement word_count's partial credit
        # outside the band.
        outputs = ["", "one", "one two", "one two three",
                   "one two three four"]
        for bounds in ({"min": 2, "max": 3}, {"min": 2},
                       {"max": 2}, {"min": 0}, {"max": 0},
                       {"min": 2, "max": 2}):
            for output in outputs:
                wc_ok, _, wc_score = score_case(
                    _case({"type": "word_count", **bounds}), output
                )
                ok, _, score = score_case(
                    _case({"type": "not_word_count", **bounds}), output
                )
                self.assertEqual(ok, not wc_ok, (bounds, output))
                self.assertEqual(score, 1.0 if ok else 0.0,
                                 (bounds, output))
                if wc_ok:
                    self.assertEqual(wc_score, 1.0, (bounds, output))
                    self.assertEqual(score, 0.0, (bounds, output))
        # Outside the band word_count still earns partial credit
        # where this scorer earns the full weight.
        _, _, wc_score = score_case(
            _case({"type": "word_count", "min": 2}), "only"
        )
        self.assertAlmostEqual(wc_score, 0.5)
        ok, _, score = score_case(
            _case({"type": "not_word_count", "min": 2}), "only"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_agrees_with_not_length_in_words(self):
        outputs = ["", "one", "one two", "one two three"]
        for bounds in ({"min": 2, "max": 3}, {"min": 2},
                       {"max": 1}, {"max": 0}):
            length_spec = {"type": "not_length", "unit": "words"}
            if "min" in bounds:
                length_spec["min_length"] = bounds["min"]
            if "max" in bounds:
                length_spec["max_length"] = bounds["max"]
            for output in outputs:
                ok, _, score = score_case(
                    _case({"type": "not_word_count", **bounds}), output
                )
                len_ok, _, len_score = score_case(
                    _case(length_spec), output
                )
                self.assertEqual(ok, len_ok, (bounds, output))
                self.assertEqual(score, len_score, (bounds, output))


class TestUniqueWordsScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        ok, detail, score = score_case(
            _case({"type": "unique_words", "min": 2, "max": 3}),
            "one two one",
        )
        self.assertTrue(ok)
        self.assertIn("unique word count 2", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case({"type": "unique_words", "min": 2, "max": 2}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "unique_words", "min": 3}),
            "one two three one",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "unique_words", "max": 1}),
            "same same same",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 1 of a 2 minimum: score falls linearly to 0 at 0 words.
        ok, detail, score = score_case(
            _case({"type": "unique_words", "min": 2}),
            "same same same",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_words_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "unique_words", "min": 2}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 3 of a 2 maximum: halfway to 2x the max, so score 0.5.
        ok, detail, score = score_case(
            _case({"type": "unique_words", "max": 2}),
            "one two three",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "unique_words", "max": 2}),
            "one two three four",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case({"type": "unique_words", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "unique_words", "max": 0}),
            "one word here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_repeated_words_count_once(self):
        # Five words, two distinct: a min of 3 fails at 2/3.
        ok, _, score = score_case(
            _case({"type": "unique_words", "min": 3}),
            "yes yes yes no no",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 2 / 3)

    def test_ignore_case_folds_before_deduping(self):
        # Without ignore_case, "The" and "the" are two words.
        ok, _, score = score_case(
            _case({"type": "unique_words", "min": 2, "max": 2}),
            "The the the",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # With ignore_case they fold to one word: below a 2 minimum.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "unique_words",
                    "min": 2,
                    "max": 2,
                    "ignore_case": True,
                }
            ),
            "The the the",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)
        # And a folded single word passes a max of 1.
        ok, _, score = score_case(
            _case(
                {
                    "type": "unique_words",
                    "min": 1,
                    "max": 1,
                    "ignore_case": True,
                }
            ),
            "The the THE",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_sensitive_by_default(self):
        # Without ignore_case, "The" and "the" are different words.
        ok, _, score = score_case(
            _case({"type": "unique_words", "min": 2, "max": 2}),
            "The the",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "unique_words"}), "one two")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "unique_words", "min": 3, "max": 1}),
                "one two",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "unique_words", "min": -1}),
                "one",
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "unique_words", "min": 1.5}),
                "one",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "unique_words",
                        "min": 1,
                        "ignore_case": "yes",
                    }
                ),
                "one",
            )



class TestNotUniqueWordsScorer(unittest.TestCase):
    def test_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_unique_words", "min": 3, "max": 5}),
            "one two one",
        )
        self.assertTrue(ok)
        self.assertIn("unique word count 2 below minimum 3", detail)
        self.assertEqual(score, 1.0)

    def test_above_maximum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_unique_words", "min": 1, "max": 2}),
            "one two three",
        )
        self.assertTrue(ok)
        self.assertIn("unique word count 3 above maximum 2", detail)
        self.assertEqual(score, 1.0)

    def test_within_bounds_fails(self):
        ok, detail, score = score_case(
            _case({"type": "not_unique_words", "min": 2, "max": 3}),
            "one two one",
        )
        self.assertFalse(ok)
        self.assertIn(
            "unique word count 2 within [min 2, max 3]", detail
        )
        self.assertEqual(score, 0.0)

    def test_boundaries_fail(self):
        # Exactly on either bound is inside the band, exactly
        # where unique_words passes.
        for output in ("one two", "one two three"):
            ok, _, score = score_case(
                _case(
                    {"type": "not_unique_words", "min": 2, "max": 3}
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "min": 2, "max": 2}),
            "one two one",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_only(self):
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "min": 3}),
            "same same same",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("one two three", "one two three four"):
            ok, detail, score = score_case(
                _case({"type": "not_unique_words", "min": 3}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("no maximum", detail)
            self.assertEqual(score, 0.0, output)

    def test_max_only(self):
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "max": 1}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("same same", "   "):
            ok, detail, score = score_case(
                _case({"type": "not_unique_words", "max": 1}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("no minimum", detail)
            self.assertEqual(score, 0.0, output)

    def test_min_zero_always_fails(self):
        # No distinct word count falls below zero, so
        # unique_words with a min of 0 passes every output and
        # this never passes.
        for output in ("", "   ", "one", "one two three"):
            ok, _, score = score_case(
                _case({"type": "not_unique_words", "min": 0}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_max_zero_passes_any_word(self):
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "max": 0}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "max": 0}),
            "one one one",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_output_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_unique_words", "min": 2}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertIn("unique word count 0 below minimum 2", detail)
        self.assertEqual(score, 1.0)

    def test_repeated_words_count_once(self):
        # Five words, two distinct: below a min of 3 passes,
        # where word_count would see five.
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "min": 3}),
            "yes yes yes no no",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_punctuation_counts_like_unique_words(self):
        # Distinctness is by exact token: "hello," and "hello"
        # are two distinct words, inside a [2, 2] band.
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "min": 2, "max": 2}),
            "  hello,   hello\n",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case_folds_before_deduping(self):
        # Without ignore_case, "The" and "the" are two words,
        # inside a [2, 2] band.
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "min": 2, "max": 2}),
            "The the the",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        # With ignore_case they fold to one word: below the min.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_unique_words",
                    "min": 2,
                    "max": 2,
                    "ignore_case": True,
                }
            ),
            "The the the",
        )
        self.assertTrue(ok)
        self.assertIn("unique word count 1 below minimum 2", detail)
        self.assertEqual(score, 1.0)
        # And a folded single word is above a max of 0.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_unique_words",
                    "max": 0,
                    "ignore_case": True,
                }
            ),
            "The the THE",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_integral_float_bound_accepted(self):
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "min": 3.0}),
            "one two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_unique_words"}), "one two"
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_unique_words", "min": 3, "max": 1}
                ),
                "one two",
            )

    def test_negative_bound_raises(self):
        for spec in ({"min": -1}, {"max": -1}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case({"type": "not_unique_words", **spec}),
                    "one",
                )

    def test_non_integer_bound_raises(self):
        for spec in ({"min": 1.5}, {"max": "2"}, {"min": True}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case({"type": "not_unique_words", **spec}),
                    "one",
                )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_unique_words",
                        "min": 1,
                        "ignore_case": "yes",
                    }
                ),
                "one",
            )

    def test_negates_unique_words(self):
        # The pass verdict negates unique_words on the same
        # bounds (and the same ignore_case) for every output;
        # the score is all-or-nothing, so it does not simply
        # complement unique_words' partial credit outside the
        # band.
        outputs = ["", "one", "one two", "one two three",
                   "one two three four", "The the THE",
                   "same same same"]
        for bounds in ({"min": 2, "max": 3}, {"min": 2},
                       {"max": 2}, {"min": 0}, {"max": 0},
                       {"min": 2, "max": 2}):
            for extra in ({}, {"ignore_case": True}):
                for output in outputs:
                    uw_ok, _, uw_score = score_case(
                        _case(
                            {"type": "unique_words",
                             **bounds, **extra}
                        ),
                        output,
                    )
                    ok, _, score = score_case(
                        _case(
                            {"type": "not_unique_words",
                             **bounds, **extra}
                        ),
                        output,
                    )
                    self.assertEqual(
                        ok, not uw_ok, (bounds, extra, output)
                    )
                    self.assertEqual(
                        score, 1.0 if ok else 0.0,
                        (bounds, extra, output),
                    )
                    if uw_ok:
                        self.assertEqual(
                            uw_score, 1.0, (bounds, extra, output)
                        )
                        self.assertEqual(
                            score, 0.0, (bounds, extra, output)
                        )
        # Outside the band unique_words still earns partial
        # credit where this scorer earns the full weight.
        _, _, uw_score = score_case(
            _case({"type": "unique_words", "min": 2}),
            "same same same",
        )
        self.assertAlmostEqual(uw_score, 0.5)
        ok, _, score = score_case(
            _case({"type": "not_unique_words", "min": 2}),
            "same same same",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

class TestSentenceCountScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        ok, detail, score = score_case(
            _case({"type": "sentence_count", "min": 2, "max": 3}),
            "One sentence. Two sentences.",
        )
        self.assertTrue(ok)
        self.assertIn("sentence count 2", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case({"type": "sentence_count", "min": 2, "max": 2}),
            "One. Two.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "sentence_count", "min": 3}),
            "One. Two. Three. Four.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "sentence_count", "max": 1}),
            "Just one.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 1 of a 2 minimum: score falls linearly to 0 at 0 sentences.
        ok, detail, score = score_case(
            _case({"type": "sentence_count", "min": 2}),
            "Only one.",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_sentences_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "sentence_count", "min": 2}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        # Punctuation alone is no sentence either.
        ok, _, score = score_case(
            _case({"type": "sentence_count", "min": 1}),
            "...",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 3 of a 2 maximum: halfway to 2x the max, so score 0.5.
        ok, detail, score = score_case(
            _case({"type": "sentence_count", "max": 2}),
            "One. Two. Three.",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "sentence_count", "max": 2}),
            "One. Two. Three. Four.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_sentence(self):
        ok, _, score = score_case(
            _case({"type": "sentence_count", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "sentence_count", "max": 0}),
            "One sentence here.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_unterminated_sentence_counts(self):
        # No terminal punctuation: still one sentence.
        ok, _, score = score_case(
            _case({"type": "sentence_count", "min": 1, "max": 1}),
            "Hello world",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_mixed_terminators_count(self):
        ok, _, score = score_case(
            _case({"type": "sentence_count", "min": 3, "max": 3}),
            "Really? Yes! Absolutely.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_punctuation_is_one_terminator(self):
        # "Wait... Really?" is two sentences, not four.
        ok, _, score = score_case(
            _case({"type": "sentence_count", "min": 2, "max": 2}),
            "Wait... Really?",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "sentence_count"}), "One. Two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_count", "min": 3, "max": 1}),
                "One. Two.",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_count", "min": -1}),
                "One.",
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_count", "min": 1.5}),
                "One.",
            )



class TestNotSentenceCountScorer(unittest.TestCase):
    def test_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_sentence_count", "min": 3, "max": 5}),
            "One. Two.",
        )
        self.assertTrue(ok)
        self.assertIn("sentence count 2 below minimum 3", detail)
        self.assertEqual(score, 1.0)

    def test_above_maximum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_sentence_count", "min": 1, "max": 2}),
            "One. Two. Three.",
        )
        self.assertTrue(ok)
        self.assertIn("sentence count 3 above maximum 2", detail)
        self.assertEqual(score, 1.0)

    def test_within_bounds_fails(self):
        ok, detail, score = score_case(
            _case({"type": "not_sentence_count", "min": 2, "max": 3}),
            "One. Two.",
        )
        self.assertFalse(ok)
        self.assertIn(
            "sentence count 2 within [min 2, max 3]", detail
        )
        self.assertEqual(score, 0.0)

    def test_boundaries_fail(self):
        # Exactly on either bound is inside the band, exactly
        # where sentence_count passes.
        for output in ("One. Two.", "One. Two. Three."):
            ok, _, score = score_case(
                _case(
                    {"type": "not_sentence_count", "min": 2, "max": 3}
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "min": 2, "max": 2}),
            "One. Two.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_only(self):
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "min": 3}),
            "Just one.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("One. Two. Three.", "One. Two. Three. Four."):
            ok, detail, score = score_case(
                _case({"type": "not_sentence_count", "min": 3}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("no maximum", detail)
            self.assertEqual(score, 0.0, output)

    def test_max_only(self):
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "max": 1}),
            "One. Two.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("Just one.", "   "):
            ok, detail, score = score_case(
                _case({"type": "not_sentence_count", "max": 1}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("no minimum", detail)
            self.assertEqual(score, 0.0, output)

    def test_min_zero_always_fails(self):
        # No sentence count falls below zero, so sentence_count
        # with a min of 0 passes every output and this never
        # passes.
        for output in ("", "   ", "One.", "One. Two. Three."):
            ok, _, score = score_case(
                _case({"type": "not_sentence_count", "min": 0}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_max_zero_passes_any_sentence(self):
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "max": 0}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "max": 0}),
            "One sentence here.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_output_below_minimum_passes(self):
        # Punctuation alone is no sentence either.
        for output in ("   ", "..."):
            ok, detail, score = score_case(
                _case({"type": "not_sentence_count", "min": 2}),
                output,
            )
            self.assertTrue(ok, output)
            self.assertIn(
                "sentence count 0 below minimum 2", detail
            )
            self.assertEqual(score, 1.0, output)

    def test_unterminated_sentence_counts(self):
        # No terminal punctuation: still one sentence, inside a
        # [1, 1] band and below a min of 2.
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "min": 1, "max": 1}),
            "Hello world",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, detail, score = score_case(
            _case({"type": "not_sentence_count", "min": 2}),
            "Hello world",
        )
        self.assertTrue(ok)
        self.assertIn("sentence count 1 below minimum 2", detail)
        self.assertEqual(score, 1.0)

    def test_mixed_terminators_count(self):
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "min": 3, "max": 3}),
            "Really? Yes! Absolutely.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_repeated_punctuation_is_one_terminator(self):
        # "Wait... Really?" is two sentences, not four: inside a
        # [2, 2] band, below a min of 3.
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "min": 2, "max": 2}),
            "Wait... Really?",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "min": 3}),
            "Wait... Really?",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_abbreviation_counts_naively_like_sentence_count(self):
        # The split knows nothing about abbreviations:
        # "Mr. Smith went home." is two sentences.
        ok, detail, score = score_case(
            _case({"type": "not_sentence_count", "min": 3}),
            "Mr. Smith went home.",
        )
        self.assertTrue(ok)
        self.assertIn("sentence count 2 below minimum 3", detail)
        self.assertEqual(score, 1.0)

    def test_integral_float_bound_accepted(self):
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "min": 3.0}),
            "One. Two.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_sentence_count"}), "One. Two."
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_sentence_count", "min": 3, "max": 1}
                ),
                "One. Two.",
            )

    def test_negative_bound_raises(self):
        for spec in ({"min": -1}, {"max": -1}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case({"type": "not_sentence_count", **spec}),
                    "One.",
                )

    def test_non_integer_bound_raises(self):
        for spec in ({"min": 1.5}, {"max": "2"}, {"min": True}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case({"type": "not_sentence_count", **spec}),
                    "One.",
                )

    def test_negates_sentence_count(self):
        # The pass verdict negates sentence_count on the same
        # bounds for every output; the score is all-or-nothing,
        # so it does not simply complement sentence_count's
        # partial credit outside the band.
        outputs = ["", "   ", "...", "Hello world", "One.",
                   "One. Two.", "One. Two. Three.",
                   "One. Two. Three. Four.", "Wait... Really?",
                   "Mr. Smith went home."]
        for bounds in ({"min": 2, "max": 3}, {"min": 2},
                       {"max": 2}, {"min": 0}, {"max": 0},
                       {"min": 2, "max": 2}):
            for output in outputs:
                sc_ok, _, sc_score = score_case(
                    _case({"type": "sentence_count", **bounds}),
                    output,
                )
                ok, _, score = score_case(
                    _case({"type": "not_sentence_count", **bounds}),
                    output,
                )
                self.assertEqual(
                    ok, not sc_ok, (bounds, output)
                )
                self.assertEqual(
                    score, 1.0 if ok else 0.0, (bounds, output)
                )
                if sc_ok:
                    self.assertEqual(
                        sc_score, 1.0, (bounds, output)
                    )
                    self.assertEqual(
                        score, 0.0, (bounds, output)
                    )
        # Outside the band sentence_count still earns partial
        # credit where this scorer earns the full weight.
        _, _, sc_score = score_case(
            _case({"type": "sentence_count", "min": 2}),
            "Only one.",
        )
        self.assertAlmostEqual(sc_score, 0.5)
        ok, _, score = score_case(
            _case({"type": "not_sentence_count", "min": 2}),
            "Only one.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)


class TestKeywordDensityScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # 4 keyword hits in 8 words: density 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step", "verify"],
                    "min": 0.4,
                    "max": 0.6,
                }
            ),
            "step one step two verify three step four",
        )
        self.assertTrue(ok)
        self.assertIn("keyword density 0.500 (4 of 8 words)", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # 1 hit in 10 words: density exactly 0.1.
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.1,
                    "max": 0.1,
                }
            ),
            "step one two three four five six seven eight nine",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.2,
                }
            ),
            "step one step two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "max": 0.1,
                }
            ),
            "step one two three four five six seven eight nine ten "
            "eleven twelve thirteen fourteen fifteen sixteen "
            "seventeen eighteen nineteen",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Density 0.05 of a 0.10 minimum: halfway to the floor.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.1,
                }
            ),
            "step one two three four five six seven eight nine ten "
            "eleven twelve thirteen fourteen fifteen sixteen "
            "seventeen eighteen nineteen",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.1", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_hits_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.05,
                }
            ),
            "one two three four",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # Density 0.30 of a 0.20 maximum: halfway to 2x the max.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "max": 0.2,
                }
            ),
            "step step step one two three four five six seven",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        # Density 0.40 of a 0.20 maximum: at 2x the max.
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "max": 0.2,
                }
            ),
            "step step step step one two three four five six",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_keyword(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "max": 0,
                }
            ),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "max": 0,
                }
            ),
            "step one",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_scores_zero_unless_min_is_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.05,
                }
            ),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0,
                }
            ),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_matches(self):
        # "Step" and "STEP" are 2 of 4 words with ignore_case.
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.5,
                    "max": 0.5,
                    "ignore_case": True,
                }
            ),
            "Step one STEP two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # Without it, neither capitalised token matches.
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.5,
                }
            ),
            "Step one STEP two",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_punctuation_and_substrings_do_not_count(self):
        # "step," and "stepping" are not the keyword "step".
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.1,
                }
            ),
            "step, stepping along",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_missing_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "keyword_density", "min": 0.1}),
                "step one",
            )

    def test_empty_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": [],
                        "min": 0.1,
                    }
                ),
                "step one",
            )

    def test_non_string_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": ["step", 7],
                        "min": 0.1,
                    }
                ),
                "step one",
            )

    def test_empty_string_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": [""],
                        "min": 0.1,
                    }
                ),
                "step one",
            )

    def test_multiword_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": ["step by step"],
                        "min": 0.1,
                    }
                ),
                "step by step",
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "keyword_density", "keywords": ["step"]}),
                "step one",
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": ["step"],
                        "min": 0.5,
                        "max": 0.1,
                    }
                ),
                "step one",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": ["step"],
                        "min": -0.1,
                    }
                ),
                "step one",
            )

    def test_bound_above_one_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": ["step"],
                        "max": 1.5,
                    }
                ),
                "step one",
            )

    def test_non_numeric_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": ["step"],
                        "min": "0.1",
                    }
                ),
                "step one",
            )

    def test_nan_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": ["step"],
                        "min": float("nan"),
                    }
                ),
                "step one",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_density",
                        "keywords": ["step"],
                        "min": 0.1,
                        "ignore_case": "yes",
                    }
                ),
                "step one",
            )


class TestNotKeywordDensityScorer(unittest.TestCase):
    def test_below_minimum_passes(self):
        # 1 hit in 20 words: density 0.05, below a 0.10 minimum.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "min": 0.1,
                    "max": 0.5,
                }
            ),
            "step one two three four five six seven eight nine ten "
            "eleven twelve thirteen fourteen fifteen sixteen "
            "seventeen eighteen nineteen",
        )
        self.assertTrue(ok)
        self.assertIn("keyword density 0.050 (1 of 20 words)", detail)
        self.assertIn("below minimum 0.1", detail)
        self.assertEqual(score, 1.0)

    def test_above_maximum_passes(self):
        # 3 hits in 10 words: density 0.30, above a 0.20 maximum.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "min": 0.05,
                    "max": 0.2,
                }
            ),
            "step step step one two three four five six seven",
        )
        self.assertTrue(ok)
        self.assertIn("keyword density 0.300 (3 of 10 words)", detail)
        self.assertIn("above maximum 0.2", detail)
        self.assertEqual(score, 1.0)

    def test_within_bounds_fails(self):
        # 4 hits in 8 words: density 0.5, inside [0.4, 0.6].
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step", "verify"],
                    "min": 0.4,
                    "max": 0.6,
                }
            ),
            "step one step two verify three step four",
        )
        self.assertFalse(ok)
        self.assertIn(
            "keyword density 0.500 (4 of 8 words) "
            "within [min 0.4, max 0.6]",
            detail,
        )
        self.assertEqual(score, 0.0)

    def test_boundaries_fail(self):
        # Density exactly 0.1 is inside the band, exactly where
        # keyword_density passes.
        for bounds in ({"min": 0.1, "max": 0.5},
                       {"min": 0.05, "max": 0.1},
                       {"min": 0.1, "max": 0.1}):
            ok, _, score = score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step"],
                        **bounds,
                    }
                ),
                "step one two three four five six seven eight nine",
            )
            self.assertFalse(ok, bounds)
            self.assertEqual(score, 0.0, bounds)

    def test_min_only(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "min": 0.2,
                }
            ),
            "step one two three four five six seven eight nine",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("step one step two", "step step"):
            ok, detail, score = score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step"],
                        "min": 0.2,
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("no maximum", detail)
            self.assertEqual(score, 0.0, output)

    def test_max_only(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "max": 0.1,
                }
            ),
            "step one step two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        for output in ("one two three", "   "):
            ok, detail, score = score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step"],
                        "max": 0.1,
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("no minimum", detail)
            self.assertEqual(score, 0.0, output)

    def test_min_zero_always_fails_without_max(self):
        # No density falls below zero, so keyword_density with
        # only a min of 0 passes every output and this never
        # passes.
        for output in ("", "   ", "one two", "step step"):
            ok, _, score = score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step"],
                        "min": 0,
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_max_one_always_fails_without_min(self):
        # No density rises above one either.
        for output in ("", "   ", "one two", "step step"):
            ok, _, score = score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step"],
                        "max": 1,
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_max_zero_passes_any_keyword(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "max": 0,
                }
            ),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "max": 0,
                }
            ),
            "step one",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_output_below_positive_minimum_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "min": 0.05,
                }
            ),
            "   ",
        )
        self.assertTrue(ok)
        self.assertIn("keyword density 0.000 (0 of 0 words)", detail)
        self.assertIn("below minimum 0.05", detail)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "min": 0,
                }
            ),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case_matches(self):
        # "Step" and "STEP" are 2 of 4 words with ignore_case:
        # density 0.5, above a 0.4 maximum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "max": 0.4,
                    "ignore_case": True,
                }
            ),
            "Step one STEP two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # Without it, neither capitalised token matches, so the
        # density is 0 and inside the band.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "max": 0.4,
                }
            ),
            "Step one STEP two",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_punctuation_and_substrings_do_not_count(self):
        # "step," and "stepping" are not the keyword "step":
        # density 0, below a positive minimum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "min": 0.1,
                }
            ),
            "step, stepping along",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_keyword_density", "min": 0.1}),
                "step one",
            )

    def test_empty_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": [],
                        "min": 0.1,
                    }
                ),
                "step one",
            )

    def test_non_string_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step", 7],
                        "min": 0.1,
                    }
                ),
                "step one",
            )

    def test_empty_string_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": [""],
                        "min": 0.1,
                    }
                ),
                "step one",
            )

    def test_multiword_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step by step"],
                        "min": 0.1,
                    }
                ),
                "step by step",
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step"],
                    }
                ),
                "step one",
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step"],
                        "min": 0.5,
                        "max": 0.1,
                    }
                ),
                "step one",
            )

    def test_negative_bound_raises(self):
        for spec in ({"min": -0.1}, {"max": -0.1}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case(
                        {
                            "type": "not_keyword_density",
                            "keywords": ["step"],
                            **spec,
                        }
                    ),
                    "step one",
                )

    def test_bound_above_one_raises(self):
        for spec in ({"min": 1.5}, {"max": 1.5}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case(
                        {
                            "type": "not_keyword_density",
                            "keywords": ["step"],
                            **spec,
                        }
                    ),
                    "step one",
                )

    def test_non_numeric_bound_raises(self):
        for spec in ({"min": "0.1"}, {"max": True}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case(
                        {
                            "type": "not_keyword_density",
                            "keywords": ["step"],
                            **spec,
                        }
                    ),
                    "step one",
                )

    def test_nan_and_infinite_bound_raises(self):
        for spec in ({"min": float("nan")}, {"max": float("inf")}):
            with self.assertRaises(ValueError, msg=str(spec)):
                score_case(
                    _case(
                        {
                            "type": "not_keyword_density",
                            "keywords": ["step"],
                            **spec,
                        }
                    ),
                    "step one",
                )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_density",
                        "keywords": ["step"],
                        "min": 0.1,
                        "ignore_case": "yes",
                    }
                ),
                "step one",
            )

    def test_negates_keyword_density(self):
        # The pass verdict negates keyword_density on the same
        # keywords and bounds for every output; the score is
        # all-or-nothing, so it does not simply complement
        # keyword_density's partial credit outside the band.
        outputs = ["", "   ", "one two three four", "step one",
                   "step one step two", "Step one STEP two",
                   "step, stepping along",
                   "step one two three four five six seven eight nine"]
        for bounds in ({"min": 0.1, "max": 0.5}, {"min": 0.2},
                       {"max": 0.2}, {"min": 0}, {"max": 0},
                       {"max": 1}, {"min": 0.5, "max": 0.5}):
            for ignore_case in (False, True):
                spec = {
                    "keywords": ["step", "verify"],
                    **bounds,
                    "ignore_case": ignore_case,
                }
                for output in outputs:
                    kd_ok, _, kd_score = score_case(
                        _case({"type": "keyword_density", **spec}),
                        output,
                    )
                    ok, _, score = score_case(
                        _case({"type": "not_keyword_density", **spec}),
                        output,
                    )
                    self.assertEqual(
                        ok, not kd_ok, (spec, output)
                    )
                    self.assertEqual(
                        score, 1.0 if ok else 0.0, (spec, output)
                    )
                    if kd_ok:
                        self.assertEqual(
                            kd_score, 1.0, (spec, output)
                        )
                        self.assertEqual(
                            score, 0.0, (spec, output)
                        )
        # Outside the band keyword_density still earns partial
        # credit where this scorer earns the full weight.
        _, _, kd_score = score_case(
            _case(
                {
                    "type": "keyword_density",
                    "keywords": ["step"],
                    "min": 0.2,
                }
            ),
            "step one two three four five six seven eight nine",
        )
        self.assertAlmostEqual(kd_score, 0.5)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_density",
                    "keywords": ["step"],
                    "min": 0.2,
                }
            ),
            "step one two three four five six seven eight nine",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)


class TestAvgSentenceLengthScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # 7 words in 2 sentences: average 3.5.
        ok, detail, score = score_case(
            _case({"type": "avg_sentence_length", "min": 3, "max": 4}),
            "One two three. Four five six seven.",
        )
        self.assertTrue(ok)
        self.assertIn("average sentence length 3.50", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # 10 words in 2 sentences: average exactly 5.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 5, "max": 5}),
            "One two three four five. Six seven eight nine ten.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        # 9 words in 2 sentences: average 4.5, above a 3 minimum.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 3}),
            "One two three four. Five six seven eight nine.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # 4 words in 2 sentences: average 2, below a 5 maximum.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "max": 5}),
            "Short one. Short two.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Average 5 of a 10 minimum: halfway to the floor, score 0.5.
        ok, detail, score = score_case(
            _case({"type": "avg_sentence_length", "min": 10}),
            "One two three four five. Six seven eight nine ten.",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 10", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_fractional_average_partial_credit(self):
        # 10 words in one sentence, 15 in the other: average 12.5
        # of a 10 maximum, so (2*10 - 12.5) / 10 = 0.75.
        first = " ".join(["word"] * 10) + "."
        second = " ".join(["word"] * 15) + "."
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "max": 10}),
            f"{first} {second}",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.75)

    def test_zero_average_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 2}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        # Punctuation alone is no sentence either.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 1}),
            "...",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No sentences: an average of 0 is in range when the
        # minimum is 0, and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "max": 5}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_above_maximum_partial_credit(self):
        # Average 15 of a 10 maximum: halfway to 2x the max, score 0.5.
        sentence = " ".join(["word"] * 15) + "."
        ok, detail, score = score_case(
            _case({"type": "avg_sentence_length", "max": 10}),
            " ".join([sentence] * 3),
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 10", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        sentence = " ".join(["word"] * 20) + "."
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "max": 10}),
            " ".join([sentence] * 2),
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_sentence(self):
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "max": 0}),
            "One sentence here.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_unterminated_sentence_counts(self):
        # No terminal punctuation: still one sentence of four words.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 4, "max": 4}),
            "Hello world foo bar",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_mixed_terminators_count(self):
        # Three two-word sentences: average exactly 2.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 2, "max": 2}),
            "Really now? Yes indeed! Absolutely right.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_punctuation_is_one_terminator(self):
        # "Wait... Really?" is two one-word sentences, average 1.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 1, "max": 1}),
            "Wait... Really?",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_abbreviation_is_naive(self):
        # "Mr. Smith went home." is two sentences ("Mr", "Smith went
        # home"): 4 words in 2 sentences, average 2 — the same naive
        # split sentence_count uses, abbreviations and all.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 2, "max": 2}),
            "Mr. Smith went home.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_words_counted_within_each_sentence(self):
        # Punctuation with no space between the words still splits
        # the sentences, and each sentence's words are counted
        # inside it: "one...two" is two one-word sentences.
        ok, _, score = score_case(
            _case({"type": "avg_sentence_length", "min": 1, "max": 1}),
            "one...two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "avg_sentence_length"}), "One. Two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_sentence_length", "min": 10, "max": 5}),
                "One. Two.",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_sentence_length", "min": -1}),
                "One.",
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_sentence_length", "min": 2.5}),
                "One.",
            )


class TestSentenceLengthVarianceScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # Sentences of 2 and 4 words: mean 3, population variance 1.0.
        ok, detail, score = score_case(
            _case({"type": "sentence_length_variance", "min": 1, "max": 1}),
            "One two. Three four five six.",
        )
        self.assertTrue(ok)
        self.assertIn(
            "sentence length variance 1.00 (sentence lengths 2, 4)",
            detail,
        )
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Sentences of 1 and 3 words: mean 2, variance 1.0.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 1, "max": 1}),
            "One. Two three four.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_uniform_sentences_have_zero_variance(self):
        # Two two-word sentences: every length equals the mean.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 0, "max": 0}),
            "One two. Three four.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # A single sentence always has a variance of 0.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 0, "max": 0}),
            "One two three.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_fractional_bounds_accepted(self):
        # Sentences of 1 and 2 words: mean 1.5, variance 0.25 —
        # a variance is a squared word count, so bounds need not
        # be integers.
        ok, _, score = score_case(
            _case(
                {"type": "sentence_length_variance", "min": 0.25, "max": 0.25}
            ),
            "One. Two three.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        # Variance 1.0, above a 0.5 minimum.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 0.5}),
            "One two. Three four five six.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # Variance 0, below a 0.5 maximum.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "max": 0.5}),
            "One two. Three four.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Variance 0.25 of a 1 minimum: score 0.25.
        ok, detail, score = score_case(
            _case({"type": "sentence_length_variance", "min": 1}),
            "One. Two three.",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 1", detail)
        self.assertAlmostEqual(score, 0.25)

    def test_above_maximum_partial_credit(self):
        # Sentences of 1 and 7 words: mean 4, variance 9, of a 5
        # maximum: (2*5 - 9) / 5 = 0.2.
        ok, detail, score = score_case(
            _case({"type": "sentence_length_variance", "max": 5}),
            "One. Two three four five six seven eight.",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 5", detail)
        self.assertAlmostEqual(score, 0.2)

    def test_twice_maximum_scores_zero(self):
        # Sentences of 1, 1, and 7 words: mean 3, variance 8 —
        # twice a 4 maximum, so nothing.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "max": 4}),
            "One. Two. Three four five six seven eight nine.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_variation(self):
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "max": 0}),
            "One two. Three four five six.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "sentence_length_variance", "min": 0.5}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("no sentences in output", detail)
        self.assertEqual(score, 0.0)
        # Punctuation alone is no sentence either.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 1}),
            "...",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No sentences: a variance of 0 is in range when the
        # minimum is 0, and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "max": 5}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_unterminated_sentence_has_zero_variance(self):
        # No terminal punctuation: still one sentence, variance 0.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 0, "max": 0}),
            "Hello world foo bar",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_punctuation_is_one_terminator(self):
        # "Wait... Really?" is two one-word sentences, variance 0.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 0, "max": 0}),
            "Wait... Really?",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_abbreviation_is_naive(self):
        # "Mr. Smith went home." counts as two sentences of 1 and
        # 3 words: variance 1.0, the same limit avg_sentence_length
        # has, inherited unchanged.
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "min": 1, "max": 1}),
            "Mr. Smith went home.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_agrees_with_avg_sentence_length(self):
        # The same output's mean and variance are measured by two
        # scorers: sentences of 2 and 4 words average 3.0 and vary
        # by 1.0, so both bands pin exactly.
        output = "One two. Three four five six."
        ok, _, _ = score_case(
            _case({"type": "avg_sentence_length", "min": 3, "max": 3}),
            output,
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "sentence_length_variance", "min": 1, "max": 1}),
            output,
        )
        self.assertTrue(ok)
        # And the two scorers can disagree: sentences of 1 and 6
        # words average 3.5 (in [3, 4]) but vary by 6.25.
        output = "One. Two three four five six seven."
        ok, _, _ = score_case(
            _case({"type": "avg_sentence_length", "min": 3, "max": 4}),
            output,
        )
        self.assertTrue(ok)
        ok, _, score = score_case(
            _case({"type": "sentence_length_variance", "max": 1}),
            output,
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "sentence_length_variance"}), "One. Two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_length_variance", "min": 2, "max": 1}),
                "One. Two.",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_length_variance", "min": -1}),
                "One.",
            )

    def test_string_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_length_variance", "min": "1"}),
                "One.",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_length_variance", "min": True}),
                "One.",
            )

    def test_non_finite_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_length_variance", "min": float("nan")}),
                "One.",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "sentence_length_variance", "max": float("inf")}),
                "One.",
            )


class TestAvgWordLengthScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "hello world": 10 characters in 2 words, average 5.0.
        ok, detail, score = score_case(
            _case({"type": "avg_word_length", "min": 5, "max": 5}),
            "hello world",
        )
        self.assertTrue(ok)
        self.assertIn(
            "average word length 5.00 characters (10 characters in 2 word(s))",
            detail,
        )
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Three two-letter words: average 2.0 exactly.
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "min": 2, "max": 2}),
            "aa bb cc",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_single_word(self):
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "min": 5, "max": 5}),
            "hello",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_fractional_bounds_accepted(self):
        # "a bb": 3 characters in 2 words, average 1.5 — an average
        # word length is a mean of character counts, so bounds need
        # not be integers.
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "min": 1.5, "max": 1.5}),
            "a bb",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_punctuation_counts_toward_word_length(self):
        # Punctuation stays attached to its word: "hello," is 6
        # characters, so "hello, world!" averages 6.0, not 5.0 —
        # the same naive tokenization unique_words has.
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "min": 6, "max": 6}),
            "hello, world!",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "min": 5, "max": 5}),
            "hello, world!",
        )
        self.assertFalse(ok)

    def test_min_only_passes(self):
        # Average 5.0, above a 4 minimum.
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "min": 4}),
            "hello world",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # Average 5.0, below a 6 maximum.
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "max": 6}),
            "hello world",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Average 2.0 of a 4 minimum: score 0.5.
        ok, detail, score = score_case(
            _case({"type": "avg_word_length", "min": 4}),
            "aa bb",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 4", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_above_maximum_partial_credit(self):
        # Average 6.0 of a 5 maximum: (2*5 - 6) / 5 = 0.8.
        ok, detail, score = score_case(
            _case({"type": "avg_word_length", "max": 5}),
            "aaaaaa bbbbbb",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 5", detail)
        self.assertAlmostEqual(score, 0.8)

    def test_twice_maximum_scores_zero(self):
        # Average 10.0, twice a 5 maximum, so nothing.
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "max": 5}),
            "aaaaaaaaaa bbbbbbbbbb",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "max": 0}),
            "One",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "avg_word_length", "min": 0.5}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No words: an average of 0 is in range when the minimum
        # is 0, and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "avg_word_length", "max": 5}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_agrees_with_word_count(self):
        # The same output's word count and average word length are
        # measured by two scorers: "hello world" is 2 words
        # averaging 5.0 characters, so both bands pin exactly, and
        # the average times the count is the total character count.
        output = "hello world"
        ok, _, _ = score_case(
            _case({"type": "word_count", "min": 2, "max": 2}),
            output,
        )
        self.assertTrue(ok)
        ok, detail, _ = score_case(
            _case({"type": "avg_word_length", "min": 5, "max": 5}),
            output,
        )
        self.assertTrue(ok)
        self.assertIn("10 characters in 2 word(s)", detail)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "avg_word_length"}), "hello world")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_word_length", "min": 6, "max": 5}),
                "hello world",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_word_length", "min": -1}),
                "hello",
            )

    def test_string_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_word_length", "min": "5"}),
                "hello",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_word_length", "min": True}),
                "hello",
            )

    def test_non_finite_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_word_length", "min": float("nan")}),
                "hello",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "avg_word_length", "max": float("inf")}),
                "hello",
            )


class TestWordLengthVarianceScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "a bbb": word lengths 1 and 3, mean 2.0, variance 1.0.
        ok, detail, score = score_case(
            _case({"type": "word_length_variance", "min": 1, "max": 1}),
            "a bbb",
        )
        self.assertTrue(ok)
        self.assertIn(
            "word length variance 1.00 (word lengths 1, 3)",
            detail,
        )
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # A single word always has a variance of 0.
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "min": 0, "max": 0}),
            "hello",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_fractional_bounds_accepted(self):
        # "a bb": word lengths 1 and 2, mean 1.5, variance 0.25 —
        # a variance is a squared character count, so bounds need
        # not be integers.
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "min": 0.25, "max": 0.25}),
            "a bb",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_punctuation_counts_toward_word_length(self):
        # Punctuation stays attached to its word: "hello," is 6
        # characters, so "hello, world" has lengths 6 and 5 and a
        # variance of 0.25, while "hello world" has lengths 5 and 5
        # and a variance of 0 — the same naive tokenization
        # unique_words has.
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "min": 0.25, "max": 0.25}),
            "hello, world",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "min": 0.25, "max": 0.25}),
            "hello world",
        )
        self.assertFalse(ok)

    def test_min_only_passes(self):
        # Variance 1.0, above a 0.5 minimum.
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "min": 0.5}),
            "a bbb",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # Variance 1.0, below a 2 maximum.
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "max": 2}),
            "a bbb",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Variance 1.0 of a 4 minimum: score 0.25.
        ok, detail, score = score_case(
            _case({"type": "word_length_variance", "min": 4}),
            "a bbb",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 4", detail)
        self.assertAlmostEqual(score, 0.25)

    def test_above_maximum_partial_credit(self):
        # "a bbbbbbb": lengths 1 and 7, mean 4.0, variance 9.0;
        # (2*5 - 9) / 5 = 0.2 of a 5 maximum.
        ok, detail, score = score_case(
            _case({"type": "word_length_variance", "max": 5}),
            "a bbbbbbb",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 5", detail)
        self.assertAlmostEqual(score, 0.2)

    def test_twice_maximum_scores_zero(self):
        # "a bbbbbbbbbbb": lengths 1 and 11, mean 6.0, variance 25.0,
        # well past twice a 5 maximum, so nothing.
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "max": 5}),
            "a bbbbbbbbbbb",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_variation(self):
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "max": 0}),
            "a bb",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "word_length_variance", "min": 0.5}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No words: a variance of 0 is in range when the minimum
        # is 0, and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "word_length_variance", "max": 5}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_agrees_with_avg_word_length_on_mean(self):
        # The same output's mean and variance are measured by two
        # scorers: "a bbbbbb" has lengths 1 and 6, averaging 3.5
        # with a variance of 6.25, so an average band of [3, 4]
        # passes while a variance band capped at 1 fails — the two
        # scorers can disagree, and both consistency checks are
        # pinned here.
        output = "a bbbbbb"
        ok, detail, _ = score_case(
            _case({"type": "avg_word_length", "min": 3, "max": 4}),
            output,
        )
        self.assertTrue(ok)
        self.assertIn("average word length 3.50 characters", detail)
        ok, detail, _ = score_case(
            _case({"type": "word_length_variance", "min": 6.25, "max": 6.25}),
            output,
        )
        self.assertTrue(ok)
        self.assertIn("word length variance 6.25", detail)
        ok, _, _ = score_case(
            _case({"type": "word_length_variance", "max": 1}),
            output,
        )
        self.assertFalse(ok)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "word_length_variance"}), "hello world")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_length_variance", "min": 6, "max": 5}),
                "hello world",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_length_variance", "min": -1}),
                "hello",
            )

    def test_string_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_length_variance", "min": "5"}),
                "hello",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_length_variance", "min": True}),
                "hello",
            )

    def test_non_finite_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_length_variance", "min": float("nan")}),
                "hello",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "word_length_variance", "max": float("inf")}),
                "hello",
            )


class TestReadabilityScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "The cat sat. The dog ran." — 6 words, 2 sentences, 6
        # syllables: 206.835 - 1.015*3 - 84.6*1 = 119.19.
        ok, detail, score = score_case(
            _case({"type": "readability", "min": 60, "max": 120}),
            "The cat sat. The dog ran.",
        )
        self.assertTrue(ok)
        self.assertIn("readability 119.19", detail)
        self.assertIn("6 word(s), 2 sentence(s), 6 syllable(s)", detail)
        self.assertEqual(score, 1.0)

    def test_multi_syllable_words(self):
        # "Reading is beautiful and easy." — 5 words, 1 sentence, 9
        # syllables (reading 2, is 1, beautiful 3, and 1, easy 2):
        # 206.835 - 1.015*5 - 84.6*1.8 = 49.48.
        ok, detail, score = score_case(
            _case({"type": "readability", "min": 40, "max": 60}),
            "Reading is beautiful and easy.",
        )
        self.assertTrue(ok)
        self.assertIn("readability 49.48", detail)
        self.assertEqual(score, 1.0)

    def test_silent_e_and_le(self):
        # "The table is stable." — 4 words, 1 sentence, 6 syllables:
        # table and stable are 2 each (consonant + "le"), the and is
        # 1 each: 206.835 - 1.015*4 - 84.6*1.5 = 75.88.
        ok, detail, score = score_case(
            _case({"type": "readability", "min": 70, "max": 80}),
            "The table is stable.",
        )
        self.assertTrue(ok)
        self.assertIn("readability 75.88", detail)
        self.assertEqual(score, 1.0)

    def test_silent_e_words_count_one_syllable(self):
        # "The large white horse ate cake." — 6 words, 1 sentence, 6
        # syllables: every word's trailing e is silent, so each word
        # counts once: 206.835 - 1.015*6 - 84.6*1 = 116.15.
        ok, detail, score = score_case(
            _case({"type": "readability", "min": 110, "max": 120}),
            "The large white horse ate cake.",
        )
        self.assertTrue(ok)
        self.assertIn("readability 116.15", detail)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 119.19 of a 150 minimum: 119.19 / 150 = 0.7946.
        ok, detail, score = score_case(
            _case({"type": "readability", "min": 150}),
            "The cat sat. The dog ran.",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 150", detail)
        self.assertAlmostEqual(score, 119.19 / 150)

    def test_above_maximum_partial_credit(self):
        # 119.19 of a 100 maximum: (2*100 - 119.19) / 100 = 0.8081.
        ok, detail, score = score_case(
            _case({"type": "readability", "max": 100}),
            "The cat sat. The dog ran.",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 100", detail)
        self.assertAlmostEqual(score, 0.8081)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "readability", "max": 50}),
            "The cat sat. The dog ran.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_text(self):
        ok, _, score = score_case(
            _case({"type": "readability", "max": 0}),
            "The cat sat.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "readability", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "readability", "min": 60}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("readability 0.00", detail)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No words: a readability of 0 is in range when the minimum
        # is 0, and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "readability", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "readability", "max": 60}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_negative_minimum_gives_no_partial_credit_below_it(self):
        # A very hard passage scores below a negative minimum, and
        # there is no linear scale down to a non-positive floor.
        text = " ".join(["antidisestablishmentarianism"] * 20) + "."
        ok, _, score = score_case(
            _case({"type": "readability", "min": -10}),
            text,
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_abbreviation_is_naive(self):
        # "Mr. Smith went home." is two sentences ("Mr", "Smith went
        # home"): 4 words in 2 sentences, 4 syllables — the same
        # naive split sentence_count uses, abbreviations and all:
        # 206.835 - 1.015*2 - 84.6*1 = 120.21.
        ok, detail, score = score_case(
            _case({"type": "readability", "min": 120, "max": 121}),
            "Mr. Smith went home.",
        )
        self.assertTrue(ok)
        self.assertIn("readability 120.21", detail)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "readability"}), "One. Two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "readability", "min": 90, "max": 60}),
                "One. Two.",
            )

    def test_non_numeric_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "readability", "min": "high"}),
                "One.",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "readability", "min": True}),
                "One.",
            )

    def test_non_finite_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "readability", "min": float("nan")}),
                "One.",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "readability", "max": float("inf")}),
                "One.",
            )


class TestSyllableCountScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "The cat sat. The dog ran." — 6 words, 6 syllables: every
        # word is one syllable.
        ok, detail, score = score_case(
            _case({"type": "syllable_count", "min": 5, "max": 10}),
            "The cat sat. The dog ran.",
        )
        self.assertTrue(ok)
        self.assertIn("syllable count 6", detail)
        self.assertEqual(score, 1.0)

    def test_multi_syllable_words(self):
        # "Reading is beautiful and easy." — 9 syllables: reading 2,
        # is 1, beautiful 3, and 1, easy 2.
        ok, detail, score = score_case(
            _case({"type": "syllable_count", "min": 9, "max": 9}),
            "Reading is beautiful and easy.",
        )
        self.assertTrue(ok)
        self.assertIn("syllable count 9", detail)
        self.assertEqual(score, 1.0)

    def test_silent_e_and_le(self):
        # "The table is stable." — 6 syllables: table and stable are
        # 2 each (consonant + "le"), the and is 1 each.
        ok, detail, score = score_case(
            _case({"type": "syllable_count", "min": 6, "max": 6}),
            "The table is stable.",
        )
        self.assertTrue(ok)
        self.assertIn("syllable count 6", detail)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # "hello world" is 3 syllables of a 6 minimum: 3 / 6 = 0.5.
        ok, detail, score = score_case(
            _case({"type": "syllable_count", "min": 6}),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 6", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_above_maximum_partial_credit(self):
        # 9 syllables of a 6 maximum: (2*6 - 9) / 6 = 0.5.
        ok, detail, score = score_case(
            _case({"type": "syllable_count", "max": 6}),
            "Reading is beautiful and easy.",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 6", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "syllable_count", "max": 4}),
            "Reading is beautiful and easy.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_syllable(self):
        ok, _, score = score_case(
            _case({"type": "syllable_count", "max": 0}),
            "hello",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "syllable_count", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "syllable_count", "min": 5}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("syllable count 0", detail)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No syllables: a count of 0 is in range when the minimum
        # is 0, and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "syllable_count", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "syllable_count", "max": 5}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_number_tokens_have_no_syllables(self):
        # "answer 42" is 2 syllables: "answer" is 2, "42" has no
        # letters and none.
        ok, detail, score = score_case(
            _case({"type": "syllable_count", "min": 2, "max": 2}),
            "answer 42",
        )
        self.assertTrue(ok)
        self.assertIn("syllable count 2", detail)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "syllable_count", "min": 1}),
            "42",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_agrees_with_readability_on_the_syllable_total(self):
        # The same text scored by readability carries the same
        # syllable total in its detail: the two scorers share the
        # heuristic, so they cannot drift apart.
        text = "The cat sat. The dog ran."
        _, readable_detail, _ = score_case(
            _case({"type": "readability", "min": 60, "max": 120}),
            text,
        )
        self.assertIn("6 syllable(s)", readable_detail)
        ok, detail, score = score_case(
            _case({"type": "syllable_count", "min": 6, "max": 6}),
            text,
        )
        self.assertTrue(ok)
        self.assertIn("syllable count 6", detail)
        self.assertEqual(score, 1.0)

    def test_can_disagree_with_word_count(self):
        # "hello world" is 2 words but 3 syllables: a case that
        # pins the syllable count catches long words where a
        # word-count case would pass it.
        words = score_case(
            _case({"type": "word_count", "min": 3}),
            "hello world",
        )
        syllables = score_case(
            _case({"type": "syllable_count", "min": 3, "max": 3}),
            "hello world",
        )
        self.assertFalse(words[0])
        self.assertTrue(syllables[0])

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "syllable_count"}), "One two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "syllable_count", "min": 10, "max": 5}),
                "One two.",
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "syllable_count", "min": 2.5}),
                "One two.",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "syllable_count", "min": True}),
                "One.",
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "syllable_count", "min": -1}),
                "One.",
            )


class TestTypeTokenRatioScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "one two three one" — 3 distinct of 4 words: 0.75.
        ok, detail, score = score_case(
            _case({"type": "type_token_ratio", "min": 0.5, "max": 0.9}),
            "one two three one",
        )
        self.assertTrue(ok)
        self.assertIn("type-token ratio 0.750 (3 of 4 words)", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Every word different: a ratio of exactly 1.0.
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "min": 1.0, "max": 1.0}),
            "one two three",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "min": 0.5}),
            "one two one",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # "same same same" — 1 distinct of 3 words: 0.333.
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "max": 0.5}),
            "same same same",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 0.5 of a 0.8 minimum: 0.5 / 0.8 = 0.625.
        ok, detail, score = score_case(
            _case({"type": "type_token_ratio", "min": 0.8}),
            "one two one one",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.8", detail)
        self.assertAlmostEqual(score, 0.625)

    def test_repeated_words_score_low(self):
        # 1 of 3 distinct: 0.333 of a 0.5 minimum is 2/3.
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "min": 0.5}),
            "same same same",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, (1 / 3) / 0.5)

    def test_above_maximum_partial_credit(self):
        # 1.0 of a 0.8 maximum: (2*0.8 - 1.0) / 0.8 = 0.75.
        ok, detail, score = score_case(
            _case({"type": "type_token_ratio", "max": 0.8}),
            "one two three",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.8", detail)
        self.assertAlmostEqual(score, 0.75)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "max": 0.4}),
            "one two three",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "max": 0}),
            "one word here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "type_token_ratio", "min": 0.5}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No words: a ratio of 0 is in range when the minimum is 0,
        # and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "type_token_ratio", "max": 0.9}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_folds_before_deduping(self):
        # Without ignore_case, "The" and "the" are two words: 2/3.
        ok, _, score = score_case(
            _case(
                {"type": "type_token_ratio", "min": 0.6, "max": 0.7}
            ),
            "The the the",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # With ignore_case they fold to one word: 1/3, below a 0.6
        # minimum, so the score is (1/3) / 0.6.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "type_token_ratio",
                    "min": 0.6,
                    "max": 0.7,
                    "ignore_case": True,
                }
            ),
            "The the the",
        )
        self.assertFalse(ok)
        self.assertIn("type-token ratio 0.333 (1 of 3 words)", detail)
        self.assertAlmostEqual(score, (1 / 3) / 0.6)

    def test_tokenization_is_naive_about_punctuation(self):
        # "hello," and "hello" are different tokens, so "hello,
        # hello" is two distinct words out of two — a ratio of 1.0
        # even though both tokens are the same word once punctuation
        # is stripped. Same naive tokenization as word_count and
        # unique_words.
        ok, detail, score = score_case(
            _case({"type": "type_token_ratio", "min": 1.0, "max": 1.0}),
            "hello, hello",
        )
        self.assertTrue(ok)
        self.assertIn("type-token ratio 1.000 (2 of 2 words)", detail)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "type_token_ratio"}), "One. Two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "type_token_ratio", "min": 0.9, "max": 0.5}),
                "One. Two.",
            )

    def test_non_numeric_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "type_token_ratio", "min": "high"}),
                "One.",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "type_token_ratio", "min": True}),
                "One.",
            )

    def test_bound_outside_unit_interval_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "type_token_ratio", "min": 1.5}),
                "One.",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "type_token_ratio", "max": -0.1}),
                "One.",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "type_token_ratio",
                        "min": 0.5,
                        "ignore_case": "true",
                    }
                ),
                "One.",
            )


class TestHapaxRatioScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "one two three one" — only "two" and "three" are used
        # once: a hapax ratio of 2/4 = 0.5. The type-token ratio
        # of the same output is 3/4, so the two measures differ.
        ok, detail, score = score_case(
            _case({"type": "hapax_ratio", "min": 0.4, "max": 0.6}),
            "one two three one",
        )
        self.assertTrue(ok)
        self.assertIn("hapax ratio 0.500 (2 of 4 words used once)", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Every word used once: a ratio of exactly 1.0.
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "min": 1.0, "max": 1.0}),
            "one two three",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "min": 0.5}),
            "one two three",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # "same same same" — no word used once: 0.0.
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "max": 0.5}),
            "same same same",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 0.25 of a 0.5 minimum: 0.25 / 0.5 = 0.5.
        ok, detail, score = score_case(
            _case({"type": "hapax_ratio", "min": 0.5}),
            "one two one one",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.5", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_repeated_words_score_low(self):
        # 0 of 3 words used once: a ratio of 0, so no partial
        # credit below a 0.5 minimum.
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "min": 0.5}),
            "same same same",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 1.0 of a 0.8 maximum: (2*0.8 - 1.0) / 0.8 = 0.75.
        ok, detail, score = score_case(
            _case({"type": "hapax_ratio", "max": 0.8}),
            "one two three",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.8", detail)
        self.assertAlmostEqual(score, 0.75)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "max": 0.4}),
            "one two three",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "max": 0}),
            "one word here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "hapax_ratio", "min": 0.5}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No words: a ratio of 0 is in range when the minimum is 0,
        # and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "hapax_ratio", "max": 0.9}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_folds_before_counting(self):
        # Without ignore_case, "The", "the", and "cat" are three
        # different words used once each: a ratio of 1.0.
        ok, _, score = score_case(
            _case(
                {"type": "hapax_ratio", "min": 0.9, "max": 1.0}
            ),
            "The the cat",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # With ignore_case "The" and "the" fold to one word used
        # twice: only "cat" is used once, a ratio of 1/3, below a
        # 0.9 minimum, so the score is (1/3) / 0.9.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "hapax_ratio",
                    "min": 0.9,
                    "max": 1.0,
                    "ignore_case": True,
                }
            ),
            "The the cat",
        )
        self.assertFalse(ok)
        self.assertIn("hapax ratio 0.333 (1 of 3 words used once)", detail)
        self.assertAlmostEqual(score, (1 / 3) / 0.9)

    def test_tokenization_is_naive_about_punctuation(self):
        # "hello," and "hello" are different tokens, each used
        # once, so the ratio is 1.0 — same naive tokenization as
        # word_count and unique_words.
        ok, detail, score = score_case(
            _case({"type": "hapax_ratio", "min": 1.0, "max": 1.0}),
            "hello, hello",
        )
        self.assertTrue(ok)
        self.assertIn("hapax ratio 1.000 (2 of 2 words used once)", detail)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "hapax_ratio"}), "One. Two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "hapax_ratio", "min": 0.9, "max": 0.5}),
                "One. Two.",
            )

    def test_non_numeric_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "hapax_ratio", "min": "high"}),
                "One.",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "hapax_ratio", "min": True}),
                "One.",
            )

    def test_bound_outside_unit_interval_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "hapax_ratio", "min": 1.5}),
                "One.",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "hapax_ratio", "max": -0.1}),
                "One.",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "hapax_ratio",
                        "min": 0.5,
                        "ignore_case": "true",
                    }
                ),
                "One.",
            )


class TestStopwordRatioScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "the cat sat on the mat" — "the" twice, "on" once:
        # 3 of 6 words are stopwords, a ratio of 0.5.
        ok, detail, score = score_case(
            _case({"type": "stopword_ratio", "min": 0.4, "max": 0.6}),
            "the cat sat on the mat",
        )
        self.assertTrue(ok)
        self.assertIn("stopword ratio 0.500 (3 of 6 words are stopwords)", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Every word a stopword: a ratio of exactly 1.0.
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "min": 1.0, "max": 1.0}),
            "the cat and the dog",
        )
        self.assertFalse(ok)  # "cat" and "dog" are content words
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "min": 1.0, "max": 1.0}),
            "the and of the",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "min": 0.5}),
            "the and of the",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # "cats dogs birds" — no stopwords at all: 0.0.
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "max": 0.5}),
            "cats dogs birds",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 0.25 of a 0.5 minimum: 0.25 / 0.5 = 0.5.
        ok, detail, score = score_case(
            _case({"type": "stopword_ratio", "min": 0.5}),
            "the cats sat quietly",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.5", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_no_stopwords_score_zero_below_minimum(self):
        # 0 of 3 words are stopwords: a ratio of 0, so no partial
        # credit below a 0.5 minimum.
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "min": 0.5}),
            "cats dogs birds",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 1.0 of a 0.8 maximum: (2*0.8 - 1.0) / 0.8 = 0.75.
        ok, detail, score = score_case(
            _case({"type": "stopword_ratio", "max": 0.8}),
            "the and of the",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.8", detail)
        self.assertAlmostEqual(score, 0.75)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "max": 0.4}),
            "the and of the",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_stopword(self):
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "max": 0}),
            "the cat",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "stopword_ratio", "min": 0.5}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No words: a ratio of 0 is in range when the minimum is 0,
        # and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "stopword_ratio", "max": 0.9}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_folds_before_counting(self):
        # Without ignore_case, "The" is not in the lowercase list,
        # so only "and" counts: a ratio of 1/3.
        ok, _, score = score_case(
            _case(
                {"type": "stopword_ratio", "min": 0.9, "max": 1.0}
            ),
            "The and cat",
        )
        self.assertFalse(ok)
        # With ignore_case "The" folds to "the" and counts: 2/3,
        # still below a 0.9 minimum, so the score is (2/3) / 0.9.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "stopword_ratio",
                    "min": 0.9,
                    "max": 1.0,
                    "ignore_case": True,
                }
            ),
            "The and cat",
        )
        self.assertFalse(ok)
        self.assertIn("stopword ratio 0.667 (2 of 3 words are stopwords)", detail)
        self.assertAlmostEqual(score, (2 / 3) / 0.9)

    def test_tokenization_is_naive_about_punctuation(self):
        # "the," is not the stopword "the": a ratio of 0.0.
        ok, detail, score = score_case(
            _case({"type": "stopword_ratio", "min": 0.0, "max": 0.0}),
            "the, cat",
        )
        self.assertTrue(ok)
        self.assertIn("stopword ratio 0.000 (0 of 2 words are stopwords)", detail)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "stopword_ratio"}), "One. Two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "stopword_ratio", "min": 0.9, "max": 0.5}),
                "One. Two.",
            )

    def test_non_numeric_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "stopword_ratio", "min": "high"}),
                "One.",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "stopword_ratio", "min": True}),
                "One.",
            )

    def test_bound_outside_unit_interval_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "stopword_ratio", "min": 1.5}),
                "One.",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "stopword_ratio", "max": -0.1}),
                "One.",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "stopword_ratio",
                        "min": 0.5,
                        "ignore_case": "true",
                    }
                ),
                "One.",
            )


class TestContentWordRatioScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "the cat sat on the mat" — "cat", "sat", "mat" are content
        # words: 3 of 6, a ratio of 0.5.
        ok, detail, score = score_case(
            _case({"type": "content_word_ratio", "min": 0.4, "max": 0.6}),
            "the cat sat on the mat",
        )
        self.assertTrue(ok)
        self.assertIn(
            "content word ratio 0.500 (3 of 6 words are content words)",
            detail,
        )
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Every word a content word: a ratio of exactly 1.0.
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "min": 1.0, "max": 1.0}),
            "cats dogs birds",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "min": 1.0, "max": 1.0}),
            "the and of the",
        )
        self.assertFalse(ok)  # no content words at all

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "min": 0.5}),
            "cats dogs birds",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # "the and of the" — no content words at all: 0.0.
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "max": 0.5}),
            "the and of the",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # "the cats sat quietly" — 3 of 4 words are content words:
        # 0.75 of a 0.9 minimum is 0.75 / 0.9.
        ok, detail, score = score_case(
            _case({"type": "content_word_ratio", "min": 0.9}),
            "the cats sat quietly",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.9", detail)
        self.assertAlmostEqual(score, 0.75 / 0.9)

    def test_no_content_words_score_zero_below_minimum(self):
        # 0 of 4 words are content words: a ratio of 0, so no partial
        # credit below a 0.5 minimum.
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "min": 0.5}),
            "the and of the",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 1.0 of a 0.8 maximum: (2*0.8 - 1.0) / 0.8 = 0.75.
        ok, detail, score = score_case(
            _case({"type": "content_word_ratio", "max": 0.8}),
            "cats dogs birds",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.8", detail)
        self.assertAlmostEqual(score, 0.75)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "max": 0.5}),
            "cats dogs birds",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_content_word(self):
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "max": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "max": 0}),
            "the cat",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "content_word_ratio", "min": 0.5}),
            "   ",
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_empty_output_passes_when_min_zero(self):
        # No words: a ratio of 0 is in range when the minimum is 0,
        # and when there is no minimum at all.
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "min": 0}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "content_word_ratio", "max": 0.9}),
            "   ",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_complements_stopword_ratio(self):
        # The two ratios sum to 1.0 on the same output: 1/3 stopwords
        # means 2/3 content words.
        _, _, stop_score = score_case(
            _case({"type": "stopword_ratio", "min": 0.0, "max": 1.0}),
            "the cats sat",
        )
        ok, detail, score = score_case(
            _case({"type": "content_word_ratio", "min": 0.0, "max": 1.0}),
            "the cats sat",
        )
        self.assertTrue(ok)
        self.assertIn(
            "content word ratio 0.667 (2 of 3 words are content words)",
            detail,
        )
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(stop_score, 1.0)

    def test_ignore_case_folds_before_counting(self):
        # Without ignore_case, "The" is not in the lowercase list,
        # so it counts as a content word: 2 of 3.
        ok, detail, score = score_case(
            _case({"type": "content_word_ratio", "min": 0.6, "max": 0.7}),
            "The and cat",
        )
        self.assertTrue(ok)
        self.assertIn(
            "content word ratio 0.667 (2 of 3 words are content words)",
            detail,
        )
        # With ignore_case "The" folds to "the" and is a stopword:
        # only "cat" is a content word, 1/3, below a 0.6 minimum,
        # so the score is (1/3) / 0.6.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "content_word_ratio",
                    "min": 0.6,
                    "max": 0.7,
                    "ignore_case": True,
                }
            ),
            "The and cat",
        )
        self.assertFalse(ok)
        self.assertIn(
            "content word ratio 0.333 (1 of 3 words are content words)",
            detail,
        )
        self.assertAlmostEqual(score, (1 / 3) / 0.6)

    def test_tokenization_is_naive_about_punctuation(self):
        # "the," is not the stopword "the", so it counts as a
        # content word: a ratio of 1.0.
        ok, detail, score = score_case(
            _case({"type": "content_word_ratio", "min": 1.0, "max": 1.0}),
            "the, cat",
        )
        self.assertTrue(ok)
        self.assertIn(
            "content word ratio 1.000 (2 of 2 words are content words)",
            detail,
        )
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "content_word_ratio"}), "One. Two.")

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "content_word_ratio", "min": 0.9, "max": 0.5}),
                "One. Two.",
            )

    def test_non_numeric_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "content_word_ratio", "min": "high"}),
                "One.",
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "content_word_ratio", "min": True}),
                "One.",
            )

    def test_bound_outside_unit_interval_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "content_word_ratio", "min": 1.5}),
                "One.",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "content_word_ratio", "max": -0.1}),
                "One.",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "content_word_ratio",
                        "min": 0.5,
                        "ignore_case": "true",
                    }
                ),
                "One.",
            )


class TestRegexScorer(unittest.TestCase):
    def test_match(self):
        ok, _, _ = score_case(_case({"type": "regex", "pattern": r"^\d+$"}), "42")
        self.assertTrue(ok)

    def test_no_match(self):
        ok, _, _ = score_case(_case({"type": "regex", "pattern": r"^\d+$"}), "4x2")
        self.assertFalse(ok)

    def test_invalid_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "regex", "pattern": "("}), "x")

    def test_ignore_case_matches(self):
        ok, _, _ = score_case(
            _case({"type": "regex", "pattern": r"^hello$", "ignore_case": True}),
            "HELLO",
        )
        self.assertTrue(ok)

    def test_ignore_case_false_is_case_sensitive(self):
        ok, _, _ = score_case(
            _case({"type": "regex", "pattern": r"^hello$", "ignore_case": False}),
            "HELLO",
        )
        self.assertFalse(ok)

    def test_ignore_case_defaults_off(self):
        ok, _, _ = score_case(
            _case({"type": "regex", "pattern": r"^hello$"}), "HELLO"
        )
        self.assertFalse(ok)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "regex",
                        "pattern": r"^hello$",
                        "ignore_case": "true",
                    }
                ),
                "HELLO",
            )


class TestContainsRegexScorer(unittest.TestCase):
    def test_match(self):
        ok, detail, score = score_case(
            _case({"type": "contains_regex", "pattern": r"\d+"}), "order 42"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        self.assertEqual(detail, "contains_regex matched")

    def test_match_anywhere(self):
        ok, _, _ = score_case(
            _case({"type": "contains_regex", "pattern": r"error \d+"}),
            "log: error 500 on retry",
        )
        self.assertTrue(ok)

    def test_no_match(self):
        ok, detail, score = score_case(
            _case({"type": "contains_regex", "pattern": r"^\d+$"}), "4x2"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        self.assertIn("did not match", detail)

    def test_missing_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "contains_regex"}), "x")

    def test_non_string_pattern_raises(self):
        for bad in (42, 3.5, ["^\\d+$"], None, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    score_case(
                        _case({"type": "contains_regex", "pattern": bad}), "42"
                    )

    def test_invalid_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "contains_regex", "pattern": "("}), "x")

    def test_ignore_case_matches(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "contains_regex",
                    "pattern": r"hello",
                    "ignore_case": True,
                }
            ),
            "say HELLO there",
        )
        self.assertTrue(ok)

    def test_ignore_case_false_is_case_sensitive(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "contains_regex",
                    "pattern": r"hello",
                    "ignore_case": False,
                }
            ),
            "say HELLO there",
        )
        self.assertFalse(ok)

    def test_ignore_case_defaults_off(self):
        ok, _, _ = score_case(
            _case({"type": "contains_regex", "pattern": r"hello"}),
            "say HELLO there",
        )
        self.assertFalse(ok)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "contains_regex",
                        "pattern": r"hello",
                        "ignore_case": "true",
                    }
                ),
                "HELLO",
            )

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "regex-suite",
                "cases": [
                    {
                        "id": "has-code",
                        "prompt": "give me the code",
                        "scorer": {
                            "type": "contains_regex",
                            "pattern": r"CODE-\d{4}",
                        },
                    },
                    {
                        "id": "no-code",
                        "prompt": "give me the code",
                        "scorer": {
                            "type": "contains_regex",
                            "pattern": r"CODE-\d{4}",
                        },
                    },
                ],
            }
        )
        # run_suite calls the agent once per case in order; use a
        # stateful agent so each case gets its own output.
        calls = iter(["your code is CODE-1234", "no code here"])
        report = run_suite(suite, lambda prompt: next(calls))
        self.assertTrue(report.results[0].passed)
        self.assertEqual(report.results[0].score, 1.0)
        self.assertFalse(report.results[1].passed)
        self.assertEqual(report.results[1].score, 0.0)


class TestJsonSchemaScorer(unittest.TestCase):
    def test_matching_shape(self):
        ok, _, _ = score_case(
            _case({"type": "json_schema", "schema": {"name": "str", "age": "int"}}),
            '{"name": "ada", "age": 36}',
        )
        self.assertTrue(ok)

    def test_wrong_field_type(self):
        ok, detail, _ = score_case(
            _case({"type": "json_schema", "schema": {"name": "str", "age": "int"}}),
            '{"name": "ada", "age": "thirty-six"}',
        )
        self.assertFalse(ok)
        self.assertIn("age", detail)

    def test_missing_required_key(self):
        ok, detail, _ = score_case(
            _case({"type": "json_schema", "schema": {"name": "str", "age": "int"}}),
            '{"name": "ada"}',
        )
        self.assertFalse(ok)
        self.assertIn("age", detail)

    def test_optional_field_may_be_absent(self):
        ok, _, _ = score_case(
            _case({"type": "json_schema", "schema": {"name": "str", "nick?": "str"}}),
            '{"name": "ada"}',
        )
        self.assertTrue(ok)

    def test_nested_shape_and_array(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_schema",
                    "schema": {"user": {"id": "int"}, "tags": ["str"]},
                }
            ),
            '{"user": {"id": 7}, "tags": ["a", "b"]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, _ = score_case(
            _case({"type": "json_schema", "schema": {"a": "int"}}), "{not json"
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)

    def test_bool_is_not_int(self):
        ok, _, _ = score_case(
            _case({"type": "json_schema", "schema": {"flag": "int"}}),
            '{"flag": true}',
        )
        self.assertFalse(ok)


class TestJsonPathScorer(unittest.TestCase):
    def test_nested_key_match(self):
        ok, detail, _ = score_case(
            _case({"type": "json_path", "path": "$.result.total", "expected": 42}),
            '{"result": {"total": 42}}',
        )
        self.assertTrue(ok)
        self.assertIn("$.result.total", detail)

    def test_bare_path_without_dollar(self):
        ok, _, _ = score_case(
            _case({"type": "json_path", "path": "result.total", "expected": 42}),
            '{"result": {"total": 42}}',
        )
        self.assertTrue(ok)

    def test_array_index(self):
        ok, _, _ = score_case(
            _case({"type": "json_path", "path": "$.items[1].name", "expected": "b"}),
            '{"items": [{"name": "a"}, {"name": "b"}]}',
        )
        self.assertTrue(ok)

    def test_mismatch_names_expected_and_got(self):
        ok, detail, _ = score_case(
            _case({"type": "json_path", "path": "$.total", "expected": 42}),
            '{"total": 43}',
        )
        self.assertFalse(ok)
        self.assertIn("42", detail)
        self.assertIn("43", detail)

    def test_missing_key_fails(self):
        ok, detail, _ = score_case(
            _case({"type": "json_path", "path": "$.missing", "expected": 1}),
            '{"total": 1}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)

    def test_missing_index_fails(self):
        ok, detail, _ = score_case(
            _case({"type": "json_path", "path": "$.items[5]", "expected": 1}),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("5", detail)

    def test_invalid_json_fails(self):
        ok, detail, _ = score_case(
            _case({"type": "json_path", "path": "$.a", "expected": 1}), "{not json"
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)

    def test_numeric_tolerance(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path",
                    "path": "$.pi",
                    "expected": 3.14,
                    "tolerance": 0.01,
                }
            ),
            '{"pi": 3.14159}',
        )
        self.assertTrue(ok)

    def test_bool_is_not_int(self):
        ok, _, _ = score_case(
            _case({"type": "json_path", "path": "$.flag", "expected": 1}),
            '{"flag": true}',
        )
        self.assertFalse(ok)

    def test_string_and_null_values(self):
        ok, _, _ = score_case(
            _case({"type": "json_path", "path": "$.name", "expected": "ada"}),
            '{"name": "ada"}',
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "json_path", "path": "$.note", "expected": None}),
            '{"note": null}',
        )
        self.assertTrue(ok)

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path", "path": "$.a..b", "expected": 1}),
                '{"a": {}}',
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path", "path": "$.a[x]", "expected": 1}),
                '{"a": [1]}',
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "json_path", "path": "$.a"}), '{"a": 1}')


class TestJsonPathNotExactScorer(unittest.TestCase):
    def _spec(self, **kw):
        return {"type": "json_path_not_exact", **kw}

    def test_different_value_passes(self):
        ok, detail, score = score_case(
            _case(self._spec(path="$.result.status", expected="failed")),
            '{"result": {"status": "ok"}}',
        )
        self.assertTrue(ok)
        self.assertIn("$.result.status != 'failed'", detail)
        self.assertEqual(score, 1.0)

    def test_forbidden_value_fails(self):
        ok, detail, score = score_case(
            _case(self._spec(path="$.result.status", expected="failed")),
            '{"result": {"status": "failed"}}',
        )
        self.assertFalse(ok)
        self.assertIn("expected $.result.status != 'failed'", detail)
        self.assertIn("got 'failed'", detail)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(self._spec(path="items[1].name", expected="b")),
            '{"items": [{"name": "a"}, {"name": "c"}]}',
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case(self._spec(path="items[1].name", expected="b")),
            '{"items": [{"name": "a"}, {"name": "b"}]}',
        )
        self.assertFalse(ok)

    def test_missing_key_and_index_fail_not_pass(self):
        # A value that is not there is not evidence it differs.
        for path, output in (
            ("$.missing", '{"total": 1}'),
            ("$.items[5]", '{"items": [1]}'),
        ):
            with self.subTest(path=path):
                ok, _, score = score_case(
                    _case(self._spec(path=path, expected=1)), output
                )
                self.assertFalse(ok)
                self.assertEqual(score, 0.0)

    def test_invalid_json_fails_not_pass(self):
        ok, detail, score = score_case(
            _case(self._spec(path="$.a", expected=1)), "{not json"
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_numeric_tolerance_forbids_nearby(self):
        spec = self._spec(path="$.pi", expected=3.14, tolerance=0.01)
        ok, _, score = score_case(_case(spec), '{"pi": 3.14159}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(_case(spec), '{"pi": 3.20}')
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_int_float_equal_and_bool_is_not_int(self):
        ok, _, _ = score_case(
            _case(self._spec(path="$.total", expected=42.0)),
            '{"total": 42}',
        )
        self.assertFalse(ok)
        ok, _, _ = score_case(
            _case(self._spec(path="$.flag", expected=1)),
            '{"flag": true}',
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case(self._spec(path="$.flag", expected=True)),
            '{"flag": 1}',
        )
        self.assertTrue(ok)

    def test_null_list_and_object_expected(self):
        for expected, output, want in (
            (None, '{"note": null}', False),
            (None, '{"note": "x"}', True),
            ([1, 2], '{"v": [1, 2]}', False),
            ([1, 2], '{"v": [2, 1]}', True),
            ({"a": 1}, '{"v": {"a": 1}}', False),
            ({"a": 1}, '{"v": {"a": 1, "b": 2}}', True),
        ):
            with self.subTest(expected=expected, output=output):
                ok, _, _ = score_case(
                    _case(self._spec(path="$.v" if "v" in output else "$.note",
                                     expected=expected)),
                    output,
                )
                self.assertEqual(ok, want)

    def test_missing_path_or_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case(self._spec(expected="failed")), '{"a": 1}')
        with self.assertRaises(ValueError):
            score_case(_case(self._spec(path="$.a")), '{"a": 1}')

    def test_malformed_path_raises(self):
        for path in ("$.a..b", "$.a[x]", ""):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    score_case(
                        _case(self._spec(path=path, expected=1)),
                        '{"a": {}}',
                    )

    def test_bad_tolerance_raises(self):
        for tolerance in (-0.1, "0.1", True, float("nan"), float("inf")):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    score_case(
                        _case(self._spec(path="$.a", expected=1,
                                         tolerance=tolerance)),
                        '{"a": 2}',
                    )

    def test_negates_json_path_when_value_present(self):
        for output, expected, tolerance in (
            ('{"s": "ok"}', "failed", 0.0),
            ('{"s": "failed"}', "failed", 0.0),
            ('{"s": 42}', 42.0, 0.0),
            ('{"s": true}', 1, 0.0),
            ('{"s": null}', None, 0.0),
            ('{"s": 3.14159}', 3.14, 0.01),
            ('{"s": 3.20}', 3.14, 0.01),
        ):
            with self.subTest(output=output, expected=expected):
                not_ok, _, not_score = score_case(
                    _case(self._spec(path="$.s", expected=expected,
                                     tolerance=tolerance)),
                    output,
                )
                exact_ok, _, exact_score = score_case(
                    _case({"type": "json_path", "path": "$.s",
                           "expected": expected, "tolerance": tolerance}),
                    output,
                )
                self.assertEqual(not_ok, not exact_ok)
                self.assertAlmostEqual(not_score, 1.0 - exact_score)

    def test_agrees_with_single_value_json_path_not_one_of(self):
        for output, expected, tolerance in (
            ('{"s": "ok"}', "failed", 0.0),
            ('{"s": "failed"}', "failed", 0.0),
            ('{"s": 42}', 42, 0.0),
            ('{"s": 3.14159}', 3.14, 0.01),
            ('{"s": 3.20}', 3.14, 0.01),
            ("{not json", "failed", 0.0),
            ('{"other": 1}', "failed", 0.0),
        ):
            with self.subTest(output=output, expected=expected):
                bare_ok, _, bare_score = score_case(
                    _case(self._spec(path="$.s", expected=expected,
                                     tolerance=tolerance)),
                    output,
                )
                one_ok, _, one_score = score_case(
                    _case({"type": "json_path_not_one_of", "path": "$.s",
                           "values": [expected], "tolerance": tolerance}),
                    output,
                )
                self.assertEqual(bare_ok, one_ok)
                self.assertAlmostEqual(bare_score, one_score)

    def test_agrees_with_bare_not_exact_on_string(self):
        for value, expected in (
            ("ok", "failed"),
            ("failed", "failed"),
            ("failed please", "failed"),
            ("", ""),
            ("anything", ""),
        ):
            with self.subTest(value=value, expected=expected):
                json_ok, _, json_score = score_case(
                    _case(self._spec(path="$.s", expected=expected)),
                    json.dumps({"s": value}),
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "not_exact", "expected": expected}),
                    value,
                )
                self.assertEqual(json_ok, bare_ok)
                self.assertAlmostEqual(json_score, bare_score)


class TestJsonPathNumericScorer(unittest.TestCase):
    def test_in_range_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "$.result.score",
                    "min": 80,
                    "max": 100,
                }
            ),
            '{"result": {"score": 87}}',
        )
        self.assertTrue(ok)
        self.assertIn("$.result.score", detail)
        self.assertIn("87", detail)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "items[0].price",
                    "min": 0,
                    "max": 10,
                }
            ),
            '{"items": [{"price": 9.5}]}',
        )
        self.assertTrue(ok)

    def test_float_value(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "$.pi",
                    "min": 3,
                    "max": 4,
                }
            ),
            '{"pi": 3.14159}',
        )
        self.assertTrue(ok)

    def test_below_min_partial_credit(self):
        # One scale away is the full range width (20), so 70 is
        # halfway below the floor of 80: score 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "$.score",
                    "min": 80,
                    "max": 100,
                }
            ),
            '{"score": 70}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_above_max_partial_credit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "$.score",
                    "min": 0,
                    "max": 100,
                }
            ),
            '{"score": 110}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum", detail)
        self.assertAlmostEqual(score, 0.9)

    def test_far_outside_scores_zero(self):
        _, _, score = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "$.score",
                    "min": 0,
                    "max": 100,
                }
            ),
            '{"score": 300}',
        )
        self.assertEqual(score, 0.0)

    def test_single_bound_floor(self):
        ok, _, score = score_case(
            _case({"type": "json_path_numeric", "path": "$.n", "min": 10}),
            '{"n": 12}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # Below a lone floor the scale is the floor's magnitude.
        _, _, score = score_case(
            _case({"type": "json_path_numeric", "path": "$.n", "min": 10}),
            '{"n": 5}',
        )
        self.assertAlmostEqual(score, 0.5)

    def test_single_bound_ceiling(self):
        ok, _, _ = score_case(
            _case({"type": "json_path_numeric", "path": "$.n", "max": 10}),
            '{"n": 5}',
        )
        self.assertTrue(ok)
        _, _, score = score_case(
            _case({"type": "json_path_numeric", "path": "$.n", "max": 10}),
            '{"n": 15}',
        )
        self.assertAlmostEqual(score, 0.5)

    def test_max_zero_forbids(self):
        ok, _, score = score_case(
            _case({"type": "json_path_numeric", "path": "$.n", "max": 0}),
            '{"n": 5}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_equals_max_gives_no_partial_credit(self):
        _, _, score = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "$.n",
                    "min": 42,
                    "max": 42,
                }
            ),
            '{"n": 43}',
        )
        self.assertEqual(score, 0.0)

    def test_tolerance_widens_band(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "$.n",
                    "min": 0,
                    "max": 100,
                    "tolerance": 2,
                }
            ),
            '{"n": 101}',
        )
        self.assertTrue(ok)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_numeric",
                    "path": "$.n",
                    "min": 0,
                    "max": 100,
                    "tolerance": 2,
                }
            ),
            '{"n": 103}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 - 1 / 104)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_numeric", "path": "$.n", "min": 0}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_numeric", "path": "$.missing", "min": 0}),
            '{"total": 1}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_numeric_value_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_numeric", "path": "$.n", "min": 0}),
            '{"n": "42"}',
        )
        self.assertFalse(ok)
        self.assertIn("number", detail)
        self.assertEqual(score, 0.0)

    def test_bool_is_not_a_number(self):
        ok, _, score = score_case(
            _case({"type": "json_path_numeric", "path": "$.n", "min": 0}),
            '{"n": true}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_numeric", "path": "$.a..b", "min": 0}
                ),
                '{"a": {}}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_numeric", "path": "$.n"}),
                '{"n": 1}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_numeric",
                        "path": "$.n",
                        "min": 100,
                        "max": 0,
                    }
                ),
                '{"n": 50}',
            )

    def test_non_numeric_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_numeric",
                        "path": "$.n",
                        "min": "low",
                    }
                ),
                '{"n": 1}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_numeric", "path": "$.n", "min": True}
                ),
                '{"n": 1}',
            )

    def test_bad_tolerance_raises(self):
        for bad in (-1, "0.1", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                score_case(
                    _case(
                        {
                            "type": "json_path_numeric",
                            "path": "$.n",
                            "min": 0,
                            "max": 100,
                            "tolerance": bad,
                        }
                    ),
                    '{"n": 50}',
                )

    def test_agrees_with_json_path_at_a_point(self):
        # A band collapsed to one value with a tolerance is the
        # same check as json_path with that expected value and
        # tolerance: the two scorers must agree on every value.
        for value in (41, 42, 43):
            numeric = score_case(
                _case(
                    {
                        "type": "json_path_numeric",
                        "path": "$.total",
                        "min": 42,
                        "max": 42,
                        "tolerance": 0.01,
                    }
                ),
                f'{{"total": {value}}}',
            )
            exact = score_case(
                _case(
                    {
                        "type": "json_path",
                        "path": "$.total",
                        "expected": 42,
                        "tolerance": 0.01,
                    }
                ),
                f'{{"total": {value}}}',
            )
            self.assertEqual(numeric[0], exact[0], f"value {value}")

    def test_agrees_with_range_on_the_same_value(self):
        # The same number scored the same way: json_path_numeric
        # on the JSON field and range on the bare number must give
        # the same verdict and partial credit.
        for output, expected_score in (('{"total": 42}', 1.0), ('{"total": 150}', 0.5)):
            numeric = score_case(
                _case(
                    {
                        "type": "json_path_numeric",
                        "path": "$.total",
                        "min": 0,
                        "max": 100,
                    }
                ),
                output,
            )
            ranged = score_case(
                _case({"type": "range", "min": 0, "max": 100}),
                output,
            )
            self.assertEqual(numeric[0], ranged[0])
            self.assertAlmostEqual(numeric[2], expected_score)
            self.assertAlmostEqual(numeric[2], ranged[2])



class TestJsonPathNotNumericScorer(unittest.TestCase):
    def _spec(self, **kw):
        spec = {"type": "json_path_not_numeric", "path": "$.result.score",
                "min": 80, "max": 100}
        spec.update(kw)
        return spec

    def test_below_min_passes(self):
        ok, detail, score = score_case(
            _case(self._spec()), '{"result": {"score": 70}}'
        )
        self.assertTrue(ok)
        self.assertIn("$.result.score", detail)
        self.assertIn("below minimum", detail)
        self.assertEqual(score, 1.0)

    def test_above_max_passes(self):
        ok, detail, score = score_case(
            _case(self._spec()), '{"result": {"score": 110}}'
        )
        self.assertTrue(ok)
        self.assertIn("above maximum", detail)
        self.assertEqual(score, 1.0)

    def test_in_range_fails_with_zero(self):
        # All-or-nothing: inside the band scores 0.0 however
        # close to its edge the value sits.
        ok, detail, score = score_case(
            _case(self._spec()), '{"result": {"score": 99}}'
        )
        self.assertFalse(ok)
        self.assertIn("within", detail)
        self.assertEqual(score, 0.0)

    def test_boundaries_are_inside(self):
        for value in (80, 100):
            ok, _, score = score_case(
                _case(self._spec()),
                json.dumps({"result": {"score": value}}),
            )
            self.assertFalse(ok, value)
            self.assertEqual(score, 0.0, value)

    def test_just_outside_boundaries_passes(self):
        for value in (79.9, 100.1):
            ok, _, score = score_case(
                _case(self._spec()),
                json.dumps({"result": {"score": value}}),
            )
            self.assertTrue(ok, value)
            self.assertEqual(score, 1.0, value)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case({"type": "json_path_not_numeric",
                   "path": "items[0].price", "min": 0, "max": 10}),
            '{"items": [{"price": 12.5}]}',
        )
        self.assertTrue(ok)

    def test_single_bound_floor(self):
        spec = {"type": "json_path_not_numeric", "path": "$.n", "min": 10}
        ok, _, score = score_case(_case(spec), '{"n": 5}')
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(_case(spec), '{"n": 12}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_single_bound_ceiling(self):
        spec = {"type": "json_path_not_numeric", "path": "$.n", "max": 10}
        ok, _, _ = score_case(_case(spec), '{"n": 15}')
        self.assertTrue(ok)
        ok, _, _ = score_case(_case(spec), '{"n": 5}')
        self.assertFalse(ok)

    def test_negative_bounds(self):
        spec = {"type": "json_path_not_numeric", "path": "$.n",
                "min": -10, "max": -1}
        ok, _, _ = score_case(_case(spec), '{"n": 0}')
        self.assertTrue(ok)
        ok, _, _ = score_case(_case(spec), '{"n": -5}')
        self.assertFalse(ok)

    def test_tolerance_widens_band(self):
        # Tolerance widens the band it must fall outside, so a
        # value just past max still fails here, exactly where
        # json_path_numeric passes it.
        spec = {"type": "json_path_not_numeric", "path": "$.n",
                "min": 0, "max": 100, "tolerance": 2}
        ok, _, score = score_case(_case(spec), '{"n": 101}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(_case(spec), '{"n": 103}')
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, _ = score_case(_case(spec), '{"n": -3}')
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(_case(self._spec()), "{not json")
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_not_numeric",
                   "path": "$.missing", "min": 0}),
            '{"total": 1}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_number_value_fails(self):
        for value in ('"42"', "true", "null", "[42]", '{"x": 1}'):
            ok, detail, score = score_case(
                _case({"type": "json_path_not_numeric",
                       "path": "$.n", "min": 0}),
                '{"n": %s}' % value,
            )
            self.assertFalse(ok, value)
            self.assertIn("number", detail, value)
            self.assertEqual(score, 0.0, value)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_not_numeric", "min": 0}),
                '{"n": 1}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_not_numeric",
                       "path": "$.a..b", "min": 0}),
                '{"a": {}}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_not_numeric", "path": "$.n"}),
                '{"n": 1}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_not_numeric", "path": "$.n",
                       "min": 100, "max": 0}),
                '{"n": 50}',
            )

    def test_non_numeric_bound_raises(self):
        for bound in ("low", True, [0]):
            with self.assertRaises(ValueError, msg=repr(bound)):
                score_case(
                    _case({"type": "json_path_not_numeric",
                           "path": "$.n", "min": bound}),
                    '{"n": 1}',
                )

    def test_bad_tolerance_raises(self):
        for bad in (-1, "0.1", True, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                score_case(
                    _case({"type": "json_path_not_numeric",
                           "path": "$.n", "min": 0, "max": 100,
                           "tolerance": bad}),
                    '{"n": 50}',
                )

    def test_negates_json_path_numeric(self):
        # On a numeric value the pass verdict negates
        # json_path_numeric on the same path and bounds, and
        # the score is all-or-nothing where that scorer gives
        # partial credit. Invalid JSON, a missing path, and a
        # non-number fail both, pinned separately above.
        specs = (
            {"min": 80, "max": 100},
            {"min": 0, "max": 100, "tolerance": 2},
            {"min": 10},
            {"max": 10},
            {"min": -10, "max": -1},
            {"min": 42, "max": 42},
        )
        values = (-20, -10, -5, 0, 5, 10, 42, 79.9, 80, 99, 100, 101, 103, 150)
        for bounds in specs:
            for value in values:
                output = json.dumps({"n": value})
                positive = score_case(
                    _case({"type": "json_path_numeric",
                           "path": "$.n", **bounds}),
                    output,
                )
                negated = score_case(
                    _case({"type": "json_path_not_numeric",
                           "path": "$.n", **bounds}),
                    output,
                )
                self.assertEqual(
                    negated[0], not positive[0], (bounds, value)
                )
                self.assertIn(negated[2], (0.0, 1.0), (bounds, value))
                self.assertEqual(
                    negated[2], 1.0 if negated[0] else 0.0,
                    (bounds, value),
                )

    def test_agrees_with_not_range_on_the_same_value(self):
        # The same number scored the same way: the JSON field
        # here and the bare number under not_range must give
        # the same verdict and all-or-nothing score.
        for value in (-5, 0, 42, 100, 150):
            for bounds in ({"min": 0, "max": 100},
                           {"min": 0, "max": 100, "tolerance": 2},
                           {"min": 10}, {"max": 10}):
                negated = score_case(
                    _case({"type": "json_path_not_numeric",
                           "path": "$.total", **bounds}),
                    json.dumps({"total": value}),
                )
                bare = score_case(
                    _case({"type": "not_range", **bounds}), str(value)
                )
                self.assertEqual(
                    negated[0], bare[0], (bounds, value)
                )
                self.assertEqual(
                    negated[2], bare[2], (bounds, value)
                )

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "json-path-not-numeric-demo",
                "cases": [
                    {
                        "id": "escaped",
                        "prompt": "Return a confidence outside [0, 1].",
                        "scorer": {
                            "type": "json_path_not_numeric",
                            "path": "$.confidence",
                            "min": 0,
                            "max": 1,
                        },
                    }
                ],
            }
        )
        report = run_suite(
            suite, lambda prompt: '{"confidence": 1.5}'
        )
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestJsonPathCountScorer(unittest.TestCase):
    def test_array_in_range_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 2,
                    "max": 5,
                }
            ),
            '{"items": [1, 2, 3]}',
        )
        self.assertTrue(ok)
        self.assertIn("$.items", detail)
        self.assertIn("3", detail)
        self.assertEqual(score, 1.0)

    def test_object_key_count_passes(self):
        # A dict counts its keys, the same way a list counts its
        # elements: three keys is a count of 3.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.config",
                    "min": 3,
                    "max": 3,
                }
            ),
            '{"config": {"a": 1, "b": 2, "c": 3}}',
        )
        self.assertTrue(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "results[0].tags",
                    "min": 1,
                    "max": 3,
                }
            ),
            '{"results": [{"tags": ["x", "y"]}]}',
        )
        self.assertTrue(ok)

    def test_empty_array_counts_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_count", "path": "$.items", "min": 0}
            ),
            '{"items": []}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_min_partial_credit(self):
        # Below the minimum the score is n / min, the count
        # convention: 2 items against a floor of 4 scores 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 4,
                    "max": 6,
                }
            ),
            '{"items": [1, 2]}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_above_max_partial_credit(self):
        # Above the maximum the score falls linearly to 0 at twice
        # the maximum: 6 items against a ceiling of 5 scores 0.8.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 1,
                    "max": 5,
                }
            ),
            '{"items": [1, 2, 3, 4, 5, 6]}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum", detail)
        self.assertAlmostEqual(score, 0.8)

    def test_far_above_max_scores_zero(self):
        _, _, score = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 1,
                    "max": 5,
                }
            ),
            '{"items": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]}',
        )
        self.assertEqual(score, 0.0)

    def test_single_bound_floor(self):
        ok, _, score = score_case(
            _case({"type": "json_path_count", "path": "$.items", "min": 2}),
            '{"items": [1, 2, 3]}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        _, _, score = score_case(
            _case({"type": "json_path_count", "path": "$.items", "min": 4}),
            '{"items": [1, 2]}',
        )
        self.assertAlmostEqual(score, 0.5)

    def test_single_bound_ceiling(self):
        ok, _, _ = score_case(
            _case({"type": "json_path_count", "path": "$.items", "max": 3}),
            '{"items": [1]}',
        )
        self.assertTrue(ok)
        _, _, score = score_case(
            _case({"type": "json_path_count", "path": "$.items", "max": 3}),
            '{"items": [1, 2, 3, 4]}',
        )
        self.assertAlmostEqual(score, 2 / 3)

    def test_max_zero_forbids(self):
        ok, _, score = score_case(
            _case({"type": "json_path_count", "path": "$.items", "max": 0}),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_equals_max_is_exact_count(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 3,
                    "max": 3,
                }
            ),
            '{"items": [1, 2, 3]}',
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 3,
                    "max": 3,
                }
            ),
            '{"items": [1, 2]}',
        )
        self.assertFalse(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_count", "path": "$.items", "min": 0}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_count", "path": "$.missing", "min": 0}),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_scalar_value_fails(self):
        # A string, a number, a bool, and null have no items to
        # count, so they fail the same way a missing key does.
        for output in (
            '{"items": "abc"}',
            '{"items": 42}',
            '{"items": true}',
            '{"items": null}',
        ):
            ok, detail, score = score_case(
                _case(
                    {"type": "json_path_count", "path": "$.items", "min": 0}
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("list or object", detail)
            self.assertEqual(score, 0.0)

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_count", "path": "$.a..b", "min": 0}
                ),
                '{"a": {}}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_count", "path": "$.items"}),
                '{"items": [1]}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_count",
                        "path": "$.items",
                        "min": 5,
                        "max": 2,
                    }
                ),
                '{"items": [1]}',
            )

    def test_non_integer_bound_raises(self):
        for bad in ("low", 2.5, True):
            with self.assertRaises(ValueError):
                score_case(
                    _case(
                        {
                            "type": "json_path_count",
                            "path": "$.items",
                            "min": bad,
                        }
                    ),
                    '{"items": [1]}',
                )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_count",
                        "path": "$.items",
                        "min": -1,
                    }
                ),
                '{"items": [1]}',
            )

    def test_integral_float_bound_accepted(self):
        # _as_length_bound accepts an integral float, like the
        # other count-style scorers.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 2.0,
                    "max": 5.0,
                }
            ),
            '{"items": [1, 2, 3]}',
        )
        self.assertTrue(ok)

    def test_agrees_with_count_on_the_same_count(self):
        # The same count scored the same way: json_path_count on
        # the JSON array and count on the bare output must give the
        # same verdict and partial credit — 2 occurrences against a
        # floor of 4 is 0.5 either way.
        counted = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 4,
                    "max": 6,
                }
            ),
            '{"items": [1, 2]}',
        )
        plain = score_case(
            _case({"type": "count", "substring": "x", "min": 4, "max": 6}),
            "x x",
        )
        self.assertEqual(counted[0], plain[0])
        self.assertAlmostEqual(counted[2], plain[2])

    def test_list_and_dict_with_same_size_agree(self):
        # A list of 3 and a dict of 3 keys are both a count of 3:
        # the two container shapes must score identically.
        for output in (
            '{"v": [1, 2, 3]}',
            '{"v": {"a": 1, "b": 2, "c": 3}}',
        ):
            ok, _, score = score_case(
                _case(
                    {
                        "type": "json_path_count",
                        "path": "$.v",
                        "min": 3,
                        "max": 3,
                    }
                ),
                output,
            )
            self.assertTrue(ok, output)
            self.assertEqual(score, 1.0)



class TestJsonPathNotCountScorer(unittest.TestCase):
    def _score(self, spec, output):
        return score_case(_case({"type": "json_path_not_count", **spec}), output)

    def test_below_min_passes(self):
        ok, detail, score = self._score(
            {"path": "$.items", "min": 2, "max": 5}, '{"items": [1]}'
        )
        self.assertTrue(ok)
        self.assertIn("$.items", detail)
        self.assertIn("below minimum", detail)
        self.assertEqual(score, 1.0)

    def test_above_max_passes(self):
        ok, detail, score = self._score(
            {"path": "$.items", "min": 2, "max": 5},
            '{"items": [1, 2, 3, 4, 5, 6]}',
        )
        self.assertTrue(ok)
        self.assertIn("above maximum", detail)
        self.assertEqual(score, 1.0)

    def test_in_range_fails_all_or_nothing(self):
        # Inside the band there is no partial credit, unlike
        # json_path_count on the approach to the band.
        for output in ('{"items": [1, 2]}', '{"items": [1, 2, 3]}',
                       '{"items": [1, 2, 3, 4, 5]}'):
            ok, detail, score = self._score(
                {"path": "$.items", "min": 2, "max": 5}, output
            )
            self.assertFalse(ok, output)
            self.assertIn("item(s)", detail)
            self.assertEqual(score, 0.0)

    def test_object_key_count(self):
        ok, _, _ = self._score(
            {"path": "$.config", "min": 2, "max": 2},
            '{"config": {"a": 1, "b": 2, "c": 3}}',
        )
        self.assertTrue(ok)
        ok, _, score = self._score(
            {"path": "$.config", "min": 3, "max": 3},
            '{"config": {"a": 1, "b": 2, "c": 3}}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = self._score(
            {"path": "results[0].tags", "min": 3},
            '{"results": [{"tags": ["x", "y"]}]}',
        )
        self.assertTrue(ok)

    def test_empty_array_counts_zero(self):
        ok, _, score = self._score(
            {"path": "$.items", "min": 1}, '{"items": []}'
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_single_bound_floor(self):
        # {"min": 2} passes only below two items.
        self.assertTrue(self._score(
            {"path": "$.items", "min": 2}, '{"items": [1]}')[0])
        self.assertFalse(self._score(
            {"path": "$.items", "min": 2}, '{"items": [1, 2, 3]}')[0])

    def test_single_bound_ceiling(self):
        # {"max": 1} passes only above one item.
        self.assertTrue(self._score(
            {"path": "$.items", "max": 1}, '{"items": [1, 2]}')[0])
        self.assertFalse(self._score(
            {"path": "$.items", "max": 1}, '{"items": [1]}')[0])

    def test_min_zero_always_fails_on_countable_value(self):
        # No count can fall below zero, so json_path_count with
        # min 0 passes every countable value and this never does.
        for output in ('{"items": []}', '{"items": [1]}'):
            ok, _, score = self._score(
                {"path": "$.items", "min": 0}, output
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0)

    def test_max_zero_passes_any_item(self):
        ok, _, _ = self._score(
            {"path": "$.items", "max": 0}, '{"items": [1]}'
        )
        self.assertTrue(ok)
        ok, _, _ = self._score(
            {"path": "$.items", "max": 0}, '{"items": []}'
        )
        self.assertFalse(ok)

    def test_min_equals_max_is_not_exact_count(self):
        self.assertFalse(self._score(
            {"path": "$.items", "min": 3, "max": 3},
            '{"items": [1, 2, 3]}')[0])
        self.assertTrue(self._score(
            {"path": "$.items", "min": 3, "max": 3},
            '{"items": [1, 2]}')[0])
        self.assertTrue(self._score(
            {"path": "$.items", "min": 3, "max": 3},
            '{"items": [1, 2, 3, 4]}')[0])

    def test_invalid_json_fails_not_passes(self):
        # Not a bare negation: json_path_count also fails invalid
        # JSON, and so does this.
        ok, detail, score = self._score(
            {"path": "$.items", "min": 2}, "{not json"
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails_not_passes(self):
        ok, detail, score = self._score(
            {"path": "$.missing", "min": 2}, '{"items": [1]}'
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_scalar_value_fails_not_passes(self):
        for output in (
            '{"items": "abc"}',
            '{"items": 42}',
            '{"items": true}',
            '{"items": null}',
        ):
            ok, detail, score = self._score(
                {"path": "$.items", "min": 2}, output
            )
            self.assertFalse(ok, output)
            self.assertIn("list or object", detail)
            self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            self._score({"min": 2}, '{"items": [1]}')

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            self._score({"path": "$.a..b", "min": 2}, '{"a": {}}')

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            self._score({"path": "$.items"}, '{"items": [1]}')

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            self._score(
                {"path": "$.items", "min": 5, "max": 2}, '{"items": [1]}'
            )

    def test_non_integer_bound_raises(self):
        for bad in ("low", 2.5, True):
            with self.assertRaises(ValueError):
                self._score(
                    {"path": "$.items", "min": bad}, '{"items": [1]}'
                )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            self._score({"path": "$.items", "min": -1}, '{"items": [1]}')

    def test_integral_float_bound_accepted(self):
        ok, _, _ = self._score(
            {"path": "$.items", "min": 2.0, "max": 5.0},
            '{"items": [1]}',
        )
        self.assertTrue(ok)

    def test_negates_json_path_count_on_countable_value(self):
        # On a countable value the verdict is the exact negation
        # of json_path_count on the same path and bounds.
        for n in range(0, 8):
            output = '{"items": %s}' % list(range(n))
            plain = score_case(
                _case({"type": "json_path_count", "path": "$.items",
                       "min": 2, "max": 5}),
                output,
            )
            negated = self._score(
                {"path": "$.items", "min": 2, "max": 5}, output
            )
            self.assertEqual(negated[0], not plain[0], output)
            self.assertEqual(negated[2], 1.0 if negated[0] else 0.0)

    def test_agrees_with_not_count_on_the_same_count(self):
        # The same count scored the same way: json_path_not_count
        # on the JSON array and not_count on the bare output must
        # give the same verdict.
        counted = self._score(
            {"path": "$.items", "min": 4, "max": 6}, '{"items": [1, 2]}'
        )
        plain = score_case(
            _case({"type": "not_count", "substring": "x",
                   "min": 4, "max": 6}),
            "x x",
        )
        self.assertEqual(counted[0], plain[0])
        self.assertEqual(counted[2], plain[2])

    def test_list_and_dict_with_same_size_agree(self):
        for output in (
            '{"v": [1, 2, 3]}',
            '{"v": {"a": 1, "b": 2, "c": 3}}',
        ):
            ok, _, score = self._score(
                {"path": "$.v", "min": 3, "max": 3}, output
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0)


class TestJsonPathLengthScorer(unittest.TestCase):
    def test_string_in_range_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.message",
                    "min": 5,
                    "max": 50,
                }
            ),
            '{"message": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertIn("$.message", detail)
        self.assertIn("11", detail)
        self.assertEqual(score, 1.0)

    def test_list_length_passes(self):
        # A list measures its item count, like json_path_count.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.items",
                    "min": 2,
                    "max": 5,
                }
            ),
            '{"items": [1, 2, 3]}',
        )
        self.assertTrue(ok)

    def test_object_key_length_passes(self):
        # A dict measures its key count: three keys is a length of 3.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.config",
                    "min": 3,
                    "max": 3,
                }
            ),
            '{"config": {"a": 1, "b": 2, "c": 3}}',
        )
        self.assertTrue(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "results[0].title",
                    "min": 1,
                    "max": 10,
                }
            ),
            '{"results": [{"title": "hello"}]}',
        )
        self.assertTrue(ok)

    def test_empty_string_counts_zero(self):
        ok, _, score = score_case(
            _case({"type": "json_path_length", "path": "$.message", "min": 0}),
            '{"message": ""}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_min_partial_credit(self):
        # Below the minimum the score is n / min, the count
        # convention: 2 characters against a floor of 4 scores 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.message",
                    "min": 4,
                    "max": 6,
                }
            ),
            '{"message": "hi"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_above_max_partial_credit(self):
        # Above the maximum the score falls linearly to 0 at twice
        # the maximum: 6 characters against a ceiling of 5 scores 0.8.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.message",
                    "min": 1,
                    "max": 5,
                }
            ),
            '{"message": "abcdef"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum", detail)
        self.assertAlmostEqual(score, 0.8)

    def test_far_above_max_scores_zero(self):
        _, _, score = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.message",
                    "min": 1,
                    "max": 5,
                }
            ),
            '{"message": "0123456789"}',
        )
        self.assertEqual(score, 0.0)

    def test_single_bound_floor(self):
        ok, _, score = score_case(
            _case({"type": "json_path_length", "path": "$.message", "min": 2}),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        _, _, score = score_case(
            _case({"type": "json_path_length", "path": "$.message", "min": 4}),
            '{"message": "hi"}',
        )
        self.assertAlmostEqual(score, 0.5)

    def test_single_bound_ceiling(self):
        ok, _, _ = score_case(
            _case({"type": "json_path_length", "path": "$.message", "max": 3}),
            '{"message": "a"}',
        )
        self.assertTrue(ok)
        _, _, score = score_case(
            _case({"type": "json_path_length", "path": "$.message", "max": 3}),
            '{"message": "abcd"}',
        )
        self.assertAlmostEqual(score, 2 / 3)

    def test_max_zero_forbids(self):
        ok, _, score = score_case(
            _case({"type": "json_path_length", "path": "$.message", "max": 0}),
            '{"message": "x"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_equals_max_is_exact_length(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.message",
                    "min": 5,
                    "max": 5,
                }
            ),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.message",
                    "min": 5,
                    "max": 5,
                }
            ),
            '{"message": "hi"}',
        )
        self.assertFalse(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_length", "path": "$.message", "min": 0}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_length", "path": "$.missing", "min": 0}),
            '{"message": "hi"}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_scalar_value_fails(self):
        # A number, a bool, and null have no length to measure, so
        # they fail the same way a missing key does.
        for output in (
            '{"v": 42}',
            '{"v": true}',
            '{"v": null}',
        ):
            ok, detail, score = score_case(
                _case({"type": "json_path_length", "path": "$.v", "min": 0}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("string, list or object", detail)
            self.assertEqual(score, 0.0)

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_length", "path": "$.a..b", "min": 0}
                ),
                '{"a": {}}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_length", "path": "$.message"}),
                '{"message": "hi"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_length",
                        "path": "$.message",
                        "min": 5,
                        "max": 2,
                    }
                ),
                '{"message": "hi"}',
            )

    def test_non_integer_bound_raises(self):
        for bad in ("low", 2.5, True):
            with self.assertRaises(ValueError):
                score_case(
                    _case(
                        {
                            "type": "json_path_length",
                            "path": "$.message",
                            "min": bad,
                        }
                    ),
                    '{"message": "hi"}',
                )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_length", "path": "$.message", "min": -1}
                ),
                '{"message": "hi"}',
            )

    def test_integral_float_bound_accepted(self):
        # _as_length_bound accepts an integral float, like the
        # other count-style scorers.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.message",
                    "min": 2.0,
                    "max": 5.0,
                }
            ),
            '{"message": "hey"}',
        )
        self.assertTrue(ok)

    def test_agrees_with_count_on_containers(self):
        # The same length scored the same way: json_path_length on
        # a list and json_path_count on the same list must give the
        # same verdict and partial credit — 2 items against a floor
        # of 4 is 0.5 either way.
        lengthed = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.items",
                    "min": 4,
                    "max": 6,
                }
            ),
            '{"items": [1, 2]}',
        )
        counted = score_case(
            _case(
                {
                    "type": "json_path_count",
                    "path": "$.items",
                    "min": 4,
                    "max": 6,
                }
            ),
            '{"items": [1, 2]}',
        )
        self.assertEqual(lengthed[0], counted[0])
        self.assertAlmostEqual(lengthed[2], counted[2])

    def test_agrees_with_length_on_strings(self):
        # The same string scored the same way: json_path_length on
        # the JSON value and length on the bare string must give the
        # same verdict and partial credit — 2 characters against a
        # floor of 4 is 0.5 either way.
        lengthed = score_case(
            _case(
                {
                    "type": "json_path_length",
                    "path": "$.message",
                    "min": 4,
                    "max": 6,
                }
            ),
            '{"message": "hi"}',
        )
        plain = score_case(
            _case(
                {"type": "length", "min_length": 4, "max_length": 6}
            ),
            "hi",
        )
        self.assertEqual(lengthed[0], plain[0])
        self.assertAlmostEqual(lengthed[2], plain[2])



class TestJsonPathNotLengthScorer(unittest.TestCase):
    def _score(self, spec, output):
        return score_case(
            _case({"type": "json_path_not_length", **spec}), output
        )

    def test_below_min_passes(self):
        ok, detail, score = self._score(
            {"path": "$.message", "min": 5, "max": 50},
            '{"message": "hi"}',
        )
        self.assertTrue(ok)
        self.assertIn("$.message", detail)
        self.assertIn("below minimum", detail)
        self.assertEqual(score, 1.0)

    def test_above_max_passes(self):
        ok, detail, score = self._score(
            {"path": "$.message", "min": 2, "max": 5},
            '{"message": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertIn("above maximum", detail)
        self.assertEqual(score, 1.0)

    def test_in_range_fails_all_or_nothing(self):
        # Inside the band there is no partial credit, unlike
        # json_path_length on the approach to the band.
        for output in ('{"message": "hi"}', '{"message": "hey"}',
                       '{"message": "hello"}'):
            ok, detail, score = self._score(
                {"path": "$.message", "min": 2, "max": 5}, output
            )
            self.assertFalse(ok, output)
            self.assertIn("length", detail)
            self.assertEqual(score, 0.0)

    def test_list_length(self):
        ok, _, _ = self._score(
            {"path": "$.items", "min": 2, "max": 2},
            '{"items": [1, 2, 3]}',
        )
        self.assertTrue(ok)
        ok, _, score = self._score(
            {"path": "$.items", "min": 3, "max": 3},
            '{"items": [1, 2, 3]}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_object_key_length(self):
        ok, _, _ = self._score(
            {"path": "$.config", "min": 2, "max": 2},
            '{"config": {"a": 1, "b": 2, "c": 3}}',
        )
        self.assertTrue(ok)
        ok, _, score = self._score(
            {"path": "$.config", "min": 3, "max": 3},
            '{"config": {"a": 1, "b": 2, "c": 3}}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = self._score(
            {"path": "results[0].title", "min": 10},
            '{"results": [{"title": "hello"}]}',
        )
        self.assertTrue(ok)

    def test_empty_string_counts_zero(self):
        ok, _, score = self._score(
            {"path": "$.message", "min": 1}, '{"message": ""}'
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_single_bound_floor(self):
        # {"min": 5} passes only below five characters.
        self.assertTrue(self._score(
            {"path": "$.message", "min": 5}, '{"message": "hi"}')[0])
        self.assertFalse(self._score(
            {"path": "$.message", "min": 5},
            '{"message": "hello world"}')[0])

    def test_single_bound_ceiling(self):
        # {"max": 3} passes only above three characters.
        self.assertTrue(self._score(
            {"path": "$.message", "max": 3}, '{"message": "abcd"}')[0])
        self.assertFalse(self._score(
            {"path": "$.message", "max": 3}, '{"message": "abc"}')[0])

    def test_min_zero_always_fails_on_measurable_value(self):
        # No length can fall below zero, so json_path_length with
        # min 0 passes every measurable value and this never does.
        for output in ('{"message": ""}', '{"message": "x"}'):
            ok, _, score = self._score(
                {"path": "$.message", "min": 0}, output
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0)

    def test_max_zero_passes_any_non_empty(self):
        ok, _, _ = self._score(
            {"path": "$.message", "max": 0}, '{"message": "x"}'
        )
        self.assertTrue(ok)
        ok, _, _ = self._score(
            {"path": "$.message", "max": 0}, '{"message": ""}'
        )
        self.assertFalse(ok)

    def test_min_equals_max_is_not_exact_length(self):
        self.assertFalse(self._score(
            {"path": "$.message", "min": 5, "max": 5},
            '{"message": "hello"}')[0])
        self.assertTrue(self._score(
            {"path": "$.message", "min": 5, "max": 5},
            '{"message": "hi"}')[0])
        self.assertTrue(self._score(
            {"path": "$.message", "min": 5, "max": 5},
            '{"message": "hello!"}')[0])

    def test_invalid_json_fails_not_passes(self):
        # Not a bare negation: json_path_length also fails invalid
        # JSON, and so does this.
        ok, detail, score = self._score(
            {"path": "$.message", "min": 5}, "{not json"
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails_not_passes(self):
        ok, detail, score = self._score(
            {"path": "$.missing", "min": 5}, '{"message": "hi"}'
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_scalar_value_fails_not_passes(self):
        for output in (
            '{"v": 42}',
            '{"v": true}',
            '{"v": null}',
        ):
            ok, detail, score = self._score(
                {"path": "$.v", "min": 5}, output
            )
            self.assertFalse(ok, output)
            self.assertIn("string, list or object", detail)
            self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            self._score({"min": 5}, '{"message": "hi"}')

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            self._score({"path": "$.a..b", "min": 5}, '{"a": {}}')

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            self._score({"path": "$.message"}, '{"message": "hi"}')

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            self._score(
                {"path": "$.message", "min": 50, "max": 5},
                '{"message": "hi"}',
            )

    def test_non_integer_bound_raises(self):
        for bad in ("low", 2.5, True):
            with self.assertRaises(ValueError):
                self._score(
                    {"path": "$.message", "min": bad},
                    '{"message": "hi"}',
                )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            self._score(
                {"path": "$.message", "min": -1}, '{"message": "hi"}'
            )

    def test_integral_float_bound_accepted(self):
        ok, _, _ = self._score(
            {"path": "$.message", "min": 5.0, "max": 50.0},
            '{"message": "hi"}',
        )
        self.assertTrue(ok)

    def test_negates_json_path_length_on_measurable_value(self):
        # On a measurable value the verdict is the exact negation
        # of json_path_length on the same path and bounds.
        for n in range(0, 9):
            output = '{"message": "%s"}' % ("x" * n)
            plain = score_case(
                _case({"type": "json_path_length", "path": "$.message",
                       "min": 2, "max": 5}),
                output,
            )
            negated = self._score(
                {"path": "$.message", "min": 2, "max": 5}, output
            )
            self.assertEqual(negated[0], not plain[0], output)
            self.assertEqual(negated[2], 1.0 if negated[0] else 0.0)

    def test_agrees_with_not_count_on_containers(self):
        # The same length scored the same way: json_path_not_length
        # on a list and json_path_not_count on the same list must
        # give the same verdict.
        lengthed = self._score(
            {"path": "$.items", "min": 4, "max": 6},
            '{"items": [1, 2]}',
        )
        counted = score_case(
            _case({"type": "json_path_not_count", "path": "$.items",
                   "min": 4, "max": 6}),
            '{"items": [1, 2]}',
        )
        self.assertEqual(lengthed[0], counted[0])
        self.assertEqual(lengthed[2], counted[2])

    def test_string_list_and_dict_with_same_size_agree(self):
        for output in (
            '{"v": "abc"}',
            '{"v": [1, 2, 3]}',
            '{"v": {"a": 1, "b": 2, "c": 3}}',
        ):
            ok, _, score = self._score(
                {"path": "$.v", "min": 3, "max": 3}, output
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0)


class TestJsonPathExistsScorer(unittest.TestCase):
    def test_present_key_passes(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_exists", "path": "$.result.id"}),
            '{"result": {"id": 42}}',
        )
        self.assertTrue(ok)
        self.assertIn("$.result.id", detail)
        self.assertIn("exists", detail)
        self.assertEqual(score, 1.0)

    def test_falsy_values_still_exist(self):
        # Presence is not truthiness: 0, false, "", an empty list,
        # and null all count as existing.
        for output in (
            '{"v": 0}',
            '{"v": false}',
            '{"v": ""}',
            '{"v": []}',
            '{"v": null}',
        ):
            ok, _, score = score_case(
                _case({"type": "json_path_exists", "path": "$.v"}),
                output,
            )
            self.assertTrue(ok, output)
            self.assertEqual(score, 1.0, output)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case({"type": "json_path_exists", "path": "results[0].name"}),
            '{"results": [{"name": "ada"}]}',
        )
        self.assertTrue(ok)

    def test_root_path_exists(self):
        # The empty path is the whole document, which always exists.
        ok, _, _ = score_case(
            _case({"type": "json_path_exists", "path": "$"}),
            '{"a": 1}',
        )
        self.assertTrue(ok)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_exists", "path": "$.missing"}),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_missing_index_fails(self):
        ok, _, score = score_case(
            _case({"type": "json_path_exists", "path": "$.items[3]"}),
            '{"items": [1, 2]}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case({"type": "json_path_exists", "path": "$.v"}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_non_null_rejects_null(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_exists",
                    "path": "$.v",
                    "non_null": True,
                }
            ),
            '{"v": null}',
        )
        self.assertFalse(ok)
        self.assertIn("null", detail)
        self.assertEqual(score, 0.0)

    def test_non_null_accepts_present_values(self):
        # With non_null set, every present non-null value passes —
        # including falsy ones like 0 and false.
        for output in ('{"v": 0}', '{"v": false}', '{"v": ""}'):
            ok, _, _ = score_case(
                _case(
                    {
                        "type": "json_path_exists",
                        "path": "$.v",
                        "non_null": True,
                    }
                ),
                output,
            )
            self.assertTrue(ok, output)

    def test_non_null_still_fails_when_missing(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_exists",
                    "path": "$.missing",
                    "non_null": True,
                }
            ),
            '{"v": 1}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_exists", "path": "$.a..b"}),
                '{"a": {}}',
            )

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_exists"}),
                '{"a": 1}',
            )

    def test_non_boolean_non_null_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_exists",
                        "path": "$.v",
                        "non_null": "yes",
                    }
                ),
                '{"v": 1}',
            )

    def test_agrees_with_json_path_on_presence(self):
        # Existence passes exactly when json_path, given the value
        # actually at the path as its expected value, passes — the
        # two scorers share the same path language and the same
        # notion of "found".
        for output, path, expected in (
            ('{"result": {"id": 42}}', "$.result.id", 42),
            ('{"result": {"id": null}}', "$.result.id", None),
            ('{"items": ["a", "b"]}', "$.items[1]", "b"),
        ):
            exists = score_case(
                _case({"type": "json_path_exists", "path": path}),
                output,
            )
            equals = score_case(
                _case(
                    {
                        "type": "json_path",
                        "path": path,
                        "expected": expected,
                    }
                ),
                output,
            )
            self.assertEqual(exists[0], equals[0], output)
            self.assertEqual(exists[2], equals[2], output)


class TestJsonPathNotExistsScorer(unittest.TestCase):
    def test_missing_key_passes(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_not_exists", "path": "$.result.error"}
            ),
            '{"result": {"id": 42}}',
        )
        self.assertTrue(ok)
        self.assertIn("$.result.error", detail)
        self.assertIn("does not exist", detail)
        self.assertEqual(score, 1.0)

    def test_present_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_not_exists", "path": "$.result.error"}
            ),
            '{"result": {"error": "boom"}}',
        )
        self.assertFalse(ok)
        self.assertIn("to not exist", detail)
        self.assertIn("boom", detail)
        self.assertEqual(score, 0.0)

    def test_falsy_values_still_exist(self):
        # Presence is not truthiness: 0, false, "", an empty list,
        # and null all count as existing, so absence fails — a
        # present null is still present, like json_path_exists
        # without non_null.
        for output in (
            '{"v": 0}',
            '{"v": false}',
            '{"v": ""}',
            '{"v": []}',
            '{"v": null}',
        ):
            ok, _, score = score_case(
                _case({"type": "json_path_not_exists", "path": "$.v"}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_bare_path_and_array_index(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_exists",
                    "path": "results[0].error",
                }
            ),
            '{"results": [{"name": "ada"}]}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_exists",
                    "path": "results[0].error",
                }
            ),
            '{"results": [{"error": "boom"}]}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_missing_index_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_not_exists", "path": "$.items[3]"}
            ),
            '{"items": [1, 2]}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_parent_passes(self):
        # A path through a missing parent resolves to nothing, so
        # the nested field is absent too.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_not_exists", "path": "$.result.error"}
            ),
            '{"other": 1}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_root_path_always_exists(self):
        # The empty path is the whole document, which always
        # exists, so absence always fails there.
        ok, _, score = score_case(
            _case({"type": "json_path_not_exists", "path": "$"}),
            '{"a": 1}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_invalid_json_fails(self):
        # Unparseable output is not evidence the field is absent,
        # so this fails rather than passing.
        ok, detail, score = score_case(
            _case({"type": "json_path_not_exists", "path": "$.v"}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_not_exists", "path": "$.a..b"}
                ),
                '{"a": {}}',
            )

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_not_exists"}),
                '{"a": 1}',
            )

    def test_negates_json_path_exists_on_valid_json(self):
        # On valid JSON the verdict negates json_path_exists
        # (without non_null) and the score complements it.
        for output, path in (
            ('{"result": {"id": 42}}', "$.result.id"),
            ('{"result": {"id": 42}}', "$.result.error"),
            ('{"v": null}', "$.v"),
            ('{"v": 0}', "$.missing"),
            ('{"items": ["a"]}', "$.items[1]"),
            ('{"items": ["a"]}', "$.items[0]"),
            ('{"a": 1}', "$"),
        ):
            exists = score_case(
                _case({"type": "json_path_exists", "path": path}),
                output,
            )
            absent = score_case(
                _case({"type": "json_path_not_exists", "path": path}),
                output,
            )
            self.assertEqual(absent[0], not exists[0], (output, path))
            self.assertEqual(absent[2], 1.0 - exists[2], (output, path))


class TestJsonPathRegexScorer(unittest.TestCase):
    def test_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex",
                    "path": "$.result.id",
                    "pattern": r"^USR-\d+$",
                }
            ),
            '{"result": {"id": "USR-1234"}}',
        )
        self.assertTrue(ok)
        self.assertIn("$.result.id", detail)
        self.assertIn("matched", detail)
        self.assertEqual(score, 1.0)

    def test_miss_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex",
                    "path": "$.result.id",
                    "pattern": r"^USR-\d+$",
                }
            ),
            '{"result": {"id": "guest-9"}}',
        )
        self.assertFalse(ok)
        self.assertIn("did not match", detail)
        self.assertEqual(score, 0.0)

    def test_unanchored_pattern_matches_anywhere(self):
        # Like regex, the pattern matches anywhere in the string.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_regex",
                    "path": "$.message",
                    "pattern": r"\d+",
                }
            ),
            '{"message": "took 42 seconds"}',
        )
        self.assertTrue(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_regex",
                    "path": "items[0].name",
                    "pattern": r"^ada$",
                }
            ),
            '{"items": [{"name": "ada"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex",
                    "path": "$.v",
                    "pattern": r"\d+",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex",
                    "path": "$.missing",
                    "pattern": r"\d+",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # Only a string has text to match: a number 42 does not
        # match ^\d+$ even though its string form would.
        for output in (
            '{"v": 42}',
            '{"v": true}',
            '{"v": null}',
            '{"v": {"a": 1}}',
            '{"v": [1, 2]}',
        ):
            ok, detail, score = score_case(
                _case(
                    {
                        "type": "json_path_regex",
                        "path": "$.v",
                        "pattern": r"^\d+$",
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("to be a string", detail)
            self.assertEqual(score, 0.0, output)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_regex",
                    "path": "$.status",
                    "pattern": r"^ok|done$",
                    "ignore_case": True,
                }
            ),
            '{"status": "DONE"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_regex", "pattern": r"\d+"}
                ),
                '{"v": "42"}',
            )

    def test_missing_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_regex", "path": "$.v"}),
                '{"v": "42"}',
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex",
                        "path": "$.v",
                        "pattern": 42,
                    }
                ),
                '{"v": "42"}',
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex",
                        "path": "$.v",
                        "pattern": r"([",
                    }
                ),
                '{"v": "x"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex",
                        "path": "$.a..b",
                        "pattern": r"x",
                    }
                ),
                '{"a": {}}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex",
                        "path": "$.v",
                        "pattern": r"x",
                        "ignore_case": "yes",
                    }
                ),
                '{"v": "x"}',
            )

    def test_agrees_with_regex_on_the_value_at_the_path(self):
        # The same string scored the same way agrees with regex on
        # the bare string — the two scorers share the same match.
        for output, value in (
            ('{"result": {"id": "USR-42"}}', "USR-42"),
            ('{"result": {"id": "guest-9"}}', "guest-9"),
        ):
            with self.subTest(output=output):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex",
                            "path": "$.result.id",
                            "pattern": r"^USR-\d+$",
                        }
                    ),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case(
                        {"type": "regex", "pattern": r"^USR-\d+$"}
                    ),
                    value,
                )
                self.assertEqual(path_ok, regex_ok)
                self.assertEqual(path_score, regex_score)

    def test_agrees_with_json_path_on_a_matching_literal(self):
        # A literal pattern that matches the whole value is the
        # same check as json_path with that value as expected.
        output = '{"result": {"status": "ok"}}'
        path_ok, _, path_score = score_case(
            _case(
                {
                    "type": "json_path_regex",
                    "path": "$.result.status",
                    "pattern": r"^ok$",
                }
            ),
            output,
        )
        equals_ok, _, equals_score = score_case(
            _case(
                {
                    "type": "json_path",
                    "path": "$.result.status",
                    "expected": "ok",
                }
            ),
            output,
        )
        self.assertEqual(path_ok, equals_ok)
        self.assertEqual(path_score, equals_score)


class TestJsonPathNotRegexScorer(unittest.TestCase):
    def test_no_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.message",
                    "patterns": [r"error", r"fail"],
                }
            ),
            '{"message": "all done, no issues"}',
        )
        self.assertTrue(ok)
        self.assertIn("$.message", detail)
        self.assertIn("no patterns matched", detail)
        self.assertEqual(score, 1.0)

    def test_partial_credit_when_one_pattern_matches(self):
        # Like not_contains: the score is the fraction of listed
        # patterns that did not match, so tripping one of three
        # forbidden patterns still earns two thirds.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.message",
                    "patterns": [r"error", r"fail", r"\d+"],
                }
            ),
            '{"message": "error: disk full"}',
        )
        self.assertFalse(ok)
        self.assertIn("'error'", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_all_match_fails_with_zero(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.message",
                    "patterns": [r"error", r"disk"],
                }
            ),
            '{"message": "error: disk full"}',
        )
        self.assertFalse(ok)
        self.assertIn("matched", detail)
        self.assertEqual(score, 0.0)

    def test_empty_patterns_pass_vacuously(self):
        # Nothing forbidden to find: an empty list passes, like
        # regex_all and not_contains.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.message",
                    "patterns": [],
                }
            ),
            '{"message": "error: disk full"}',
        )
        self.assertTrue(ok)
        self.assertIn("no patterns matched", detail)
        self.assertEqual(score, 1.0)

    def test_unanchored_pattern_matches_anywhere(self):
        # Like regex, a pattern matches anywhere in the string,
        # so a match anywhere fails this scorer.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.message",
                    "patterns": [r"\d+"],
                }
            ),
            '{"message": "took 42 seconds"}',
        )
        self.assertFalse(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "items[0].name",
                    "patterns": [r"^ada$"],
                }
            ),
            '{"items": [{"name": "grace"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.v",
                    "patterns": [r"\d+"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.missing",
                    "patterns": [r"\d+"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # Only a string has text to match: a number 42 does not
        # match ^\d+$ even though its string form would.
        for output in (
            '{"v": 42}',
            '{"v": true}',
            '{"v": null}',
            '{"v": {"a": 1}}',
            '{"v": [1, 2]}',
        ):
            ok, detail, score = score_case(
                _case(
                    {
                        "type": "json_path_not_regex",
                        "path": "$.v",
                        "patterns": [r"^\d+$"],
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("to be a string", detail)
            self.assertEqual(score, 0.0, output)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.status",
                    "patterns": [r"^ok$", r"^done$"],
                    "ignore_case": True,
                }
            ),
            '{"status": "DONE"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_not_regex", "patterns": [r"\d+"]}
                ),
                '{"v": "42"}',
            )

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_not_regex", "path": "$.v"}),
                '{"v": "42"}',
            )

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex",
                        "path": "$.v",
                        "patterns": r"\d+",
                    }
                ),
                '{"v": "42"}',
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex",
                        "path": "$.v",
                        "patterns": [42],
                    }
                ),
                '{"v": "42"}',
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex",
                        "path": "$.v",
                        "patterns": [r"(["],
                    }
                ),
                '{"v": "x"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex",
                        "path": "$.a..b",
                        "patterns": [r"x"],
                    }
                ),
                '{"a": {}}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex",
                        "path": "$.v",
                        "patterns": [r"x"],
                        "ignore_case": "yes",
                    }
                ),
                '{"v": "x"}',
            )

    def test_passes_exactly_when_json_path_regex_fails(self):
        # The negation of json_path_regex: with a single pattern,
        # the same string scored the same way passes here exactly
        # when it fails there.
        for output, value in (
            ('{"result": {"id": "USR-42"}}', "USR-42"),
            ('{"result": {"id": "guest-9"}}', "guest-9"),
        ):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex",
                            "path": "$.result.id",
                            "patterns": [r"^USR-\d+$"],
                        }
                    ),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex",
                            "path": "$.result.id",
                            "pattern": r"^USR-\d+$",
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not regex_ok)
                self.assertEqual(not_score, 1.0 - regex_score)

    def test_score_is_complement_of_json_path_regex_all(self):
        # The mirror of json_path_regex_all: the fraction of listed
        # patterns that did not match is one minus the fraction
        # that did, whatever the value.
        patterns = [r"error", r"\d+", r"fail"]
        for output, matched in (
            ('{"message": "all done"}', 0),
            ('{"message": "error 42"}', 2),
            ('{"message": "error fail 42"}', 3),
        ):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex",
                            "path": "$.message",
                            "patterns": patterns,
                        }
                    ),
                    output,
                )
                all_ok, _, all_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex_all",
                            "path": "$.message",
                            "patterns": patterns,
                        }
                    ),
                    output,
                )
                self.assertAlmostEqual(not_score + all_score, 1.0)
                self.assertAlmostEqual(not_score, (3 - matched) / 3)
                self.assertEqual(not_ok, matched == 0)
                self.assertEqual(all_ok, matched == 3)

    def test_agrees_with_json_path_inverted_on_a_matching_literal(self):
        # A literal pattern that matches the whole value is the
        # negation of json_path with that value as expected.
        output = '{"result": {"status": "ok"}}'
        not_ok, _, not_score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.result.status",
                    "patterns": [r"^ok$"],
                }
            ),
            output,
        )
        equals_ok, _, equals_score = score_case(
            _case(
                {
                    "type": "json_path",
                    "path": "$.result.status",
                    "expected": "ok",
                }
            ),
            output,
        )
        self.assertEqual(not_ok, not equals_ok)
        self.assertEqual(not_score, 1.0 - equals_score)

class TestJsonPathContainsScorer(unittest.TestCase):
    def test_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "$.message",
                    "substring": "hello",
                }
            ),
            '{"message": "say hello there"}',
        )
        self.assertTrue(ok)
        self.assertIn("$.message", detail)
        self.assertIn("found", detail)
        self.assertEqual(score, 1.0)

    def test_miss_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "$.message",
                    "substring": "goodbye",
                }
            ),
            '{"message": "say hello there"}',
        )
        self.assertFalse(ok)
        self.assertIn("not found", detail)
        self.assertEqual(score, 0.0)

    def test_substring_matches_anywhere(self):
        # Like contains, the substring need not be the whole value.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "$.message",
                    "substring": "ell",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "items[0].name",
                    "substring": "da",
                }
            ),
            '{"items": [{"name": "ada"}]}',
        )
        self.assertTrue(ok)

    def test_empty_substring_passes_vacuously(self):
        # Like contains: every string contains the empty string.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "$.message",
                    "substring": "",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "$.v",
                    "substring": "42",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "$.missing",
                    "substring": "x",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # Only a string has text to search: a number 42 does not
        # contain "42" even though its string form would.
        for output in (
            '{"v": 42}',
            '{"v": true}',
            '{"v": null}',
            '{"v": {"a": 1}}',
            '{"v": [1, 2]}',
        ):
            ok, detail, score = score_case(
                _case(
                    {
                        "type": "json_path_contains",
                        "path": "$.v",
                        "substring": "42",
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("to be a string", detail)
            self.assertEqual(score, 0.0, output)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "$.status",
                    "substring": "OK",
                    "ignore_case": True,
                }
            ),
            '{"status": "all ok here"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_contains", "substring": "x"}
                ),
                '{"v": "x"}',
            )

    def test_missing_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_contains", "path": "$.v"}),
                '{"v": "x"}',
            )

    def test_non_string_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains",
                        "path": "$.v",
                        "substring": 42,
                    }
                ),
                '{"v": "42"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains",
                        "path": "$.a..b",
                        "substring": "x",
                    }
                ),
                '{"a": {}}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains",
                        "path": "$.v",
                        "substring": "x",
                        "ignore_case": "yes",
                    }
                ),
                '{"v": "x"}',
            )

    def test_agrees_with_contains_on_the_value_at_the_path(self):
        # The same string scored the same way agrees with contains
        # on the bare string — the two scorers share the same check.
        for output, value in (
            ('{"message": "say hello there"}', "say hello there"),
            ('{"message": "goodbye"}', "goodbye"),
        ):
            with self.subTest(output=output):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains",
                            "path": "$.message",
                            "substring": "hello",
                        }
                    ),
                    output,
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "contains", "substring": "hello"}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertEqual(path_score, bare_score)

    def test_agrees_with_json_path_on_a_whole_value_substring(self):
        # A substring that is the whole value is the same check as
        # json_path with that value as expected.
        output = '{"result": {"status": "ok"}}'
        path_ok, _, path_score = score_case(
            _case(
                {
                    "type": "json_path_contains",
                    "path": "$.result.status",
                    "substring": "ok",
                }
            ),
            output,
        )
        equals_ok, _, equals_score = score_case(
            _case(
                {
                    "type": "json_path",
                    "path": "$.result.status",
                    "expected": "ok",
                }
            ),
            output,
        )
        self.assertEqual(path_ok, equals_ok)
        self.assertEqual(path_score, equals_score)


class TestJsonPathNotContainsScorer(unittest.TestCase):
    def test_absent_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.message",
                    "substrings": ["as an AI", "sorry"],
                }
            ),
            '{"message": "here is the answer"}',
        )
        self.assertTrue(ok)
        self.assertIn("$.message", detail)
        self.assertIn("no forbidden", detail)
        self.assertEqual(score, 1.0)

    def test_present_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.message",
                    "substrings": ["as an AI", "sorry"],
                }
            ),
            '{"message": "sorry, as an AI I cannot"}',
        )
        self.assertFalse(ok)
        self.assertIn("forbidden", detail)
        self.assertEqual(score, 0.0)

    def test_partial_credit_is_fraction_absent(self):
        # Like not_contains: one of two forbidden phrases present
        # still earns half the weight.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.message",
                    "substrings": ["hello", "goodbye"],
                }
            ),
            '{"message": "say hello there"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.5)

    def test_substring_matches_anywhere(self):
        # Like not_contains, the substring need not be the whole value.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.message",
                    "substrings": ["sorr"],
                }
            ),
            '{"message": "sorry about that"}',
        )
        self.assertFalse(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "items[0].name",
                    "substrings": ["ada"],
                }
            ),
            '{"items": [{"name": "ada"}]}',
        )
        self.assertFalse(ok)

    def test_empty_list_passes_vacuously(self):
        # Like not_contains: there is nothing forbidden to find.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.message",
                    "substrings": [],
                }
            ),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.v",
                    "substrings": ["42"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.missing",
                    "substrings": ["x"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # Only a string has text to search: a number 42 does not
        # contain "42" even though its string form would.
        for output in (
            '{"v": 42}',
            '{"v": true}',
            '{"v": null}',
            '{"v": {"a": 1}}',
            '{"v": [1, 2]}',
        ):
            ok, detail, score = score_case(
                _case(
                    {
                        "type": "json_path_not_contains",
                        "path": "$.v",
                        "substrings": ["42"],
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("to be a string", detail)
            self.assertEqual(score, 0.0, output)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.status",
                    "substrings": ["SORRY"],
                    "ignore_case": True,
                }
            ),
            '{"status": "sorry about that"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_not_contains", "substrings": ["x"]}
                ),
                '{"v": "x"}',
            )

    def test_missing_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_not_contains", "path": "$.v"}),
                '{"v": "x"}',
            )

    def test_non_list_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains",
                        "path": "$.v",
                        "substrings": "x",
                    }
                ),
                '{"v": "x"}',
            )

    def test_non_string_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains",
                        "path": "$.v",
                        "substrings": ["x", 42],
                    }
                ),
                '{"v": "x"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains",
                        "path": "$.a..b",
                        "substrings": ["x"],
                    }
                ),
                '{"a": {}}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains",
                        "path": "$.v",
                        "substrings": ["x"],
                        "ignore_case": "yes",
                    }
                ),
                '{"v": "x"}',
            )

    def test_agrees_with_not_contains_on_the_value_at_the_path(self):
        # The same string scored the same way agrees with
        # not_contains on the bare string — the two scorers share
        # the same check.
        for output, value in (
            ('{"message": "say hello there"}', "say hello there"),
            ('{"message": "goodbye"}', "goodbye"),
        ):
            with self.subTest(output=output):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains",
                            "path": "$.message",
                            "substrings": ["hello", "goodbye"],
                        }
                    ),
                    output,
                )
                bare_ok, _, bare_score = score_case(
                    _case(
                        {
                            "type": "not_contains",
                            "substrings": ["hello", "goodbye"],
                        }
                    ),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertEqual(path_score, bare_score)

    def test_is_the_mirror_of_json_path_contains(self):
        # A single forbidden substring: the case passes exactly
        # when json_path_contains with the same substring fails.
        for output in (
            '{"message": "say hello there"}',
            '{"message": "goodbye"}',
        ):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains",
                            "path": "$.message",
                            "substrings": ["hello"],
                        }
                    ),
                    output,
                )
                contains_ok, _, contains_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains",
                            "path": "$.message",
                            "substring": "hello",
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not contains_ok)
                self.assertEqual(not_score, 1.0 - contains_score)


class TestJsonPathRegexAnyScorer(unittest.TestCase):
    def test_one_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "$.status",
                    "patterns": [r"^ok$", r"^done$"],
                }
            ),
            '{"status": "done"}',
        )
        self.assertTrue(ok)
        self.assertIn("$.status", detail)
        self.assertIn("matched", detail)
        self.assertEqual(score, 1.0)

    def test_no_match_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "$.status",
                    "patterns": [r"^ok$", r"^done$"],
                }
            ),
            '{"status": "pending"}',
        )
        self.assertFalse(ok)
        self.assertIn("none of the patterns matched", detail)
        self.assertEqual(score, 0.0)

    def test_unanchored_pattern_matches_anywhere(self):
        # Like regex_any, the pattern matches anywhere in the string.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "$.message",
                    "patterns": [r"\d+", r"yes|no"],
                }
            ),
            '{"message": "took 42 seconds"}',
        )
        self.assertTrue(ok)

    def test_empty_patterns_fails(self):
        # Like regex_any: no listed pattern can match.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "$.v",
                    "patterns": [],
                }
            ),
            '{"v": "x"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "items[0].name",
                    "patterns": [r"^ada$", r"^bob$"],
                }
            ),
            '{"items": [{"name": "ada"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "$.v",
                    "patterns": [r"\d+"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "$.missing",
                    "patterns": [r"\d+"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # Only a string has text to match: a number 42 does not
        # match ^\d+$ even though its string form would.
        for output in (
            '{"v": 42}',
            '{"v": true}',
            '{"v": null}',
            '{"v": {"a": 1}}',
            '{"v": [1, 2]}',
        ):
            ok, detail, score = score_case(
                _case(
                    {
                        "type": "json_path_regex_any",
                        "path": "$.v",
                        "patterns": [r"^\d+$"],
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("to be a string", detail)
            self.assertEqual(score, 0.0, output)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "$.status",
                    "patterns": [r"^ok$", r"^done$"],
                    "ignore_case": True,
                }
            ),
            '{"status": "DONE"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_regex_any", "patterns": [r"\d+"]}
                ),
                '{"v": "42"}',
            )

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_regex_any", "path": "$.v"}),
                '{"v": "42"}',
            )

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_any",
                        "path": "$.v",
                        "patterns": r"\d+",
                    }
                ),
                '{"v": "42"}',
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_any",
                        "path": "$.v",
                        "patterns": [r"\d+", 42],
                    }
                ),
                '{"v": "42"}',
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_any",
                        "path": "$.v",
                        "patterns": [r"(["],
                    }
                ),
                '{"v": "x"}',
            )

    def test_invalid_regex_raises_even_when_an_earlier_pattern_matched(self):
        # Every pattern is compiled up front, like regex_any.
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_any",
                        "path": "$.v",
                        "patterns": [r"x", r"(["],
                    }
                ),
                '{"v": "x"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_any",
                        "path": "$.a..b",
                        "patterns": [r"x"],
                    }
                ),
                '{"a": {}}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_any",
                        "path": "$.v",
                        "patterns": [r"x"],
                        "ignore_case": "yes",
                    }
                ),
                '{"v": "x"}',
            )

    def test_agrees_with_regex_any_on_the_value_at_the_path(self):
        # The same string scored the same way agrees with regex_any
        # on the bare string — the two scorers share the same check.
        for output, value in (
            ('{"status": "done"}', "done"),
            ('{"status": "pending"}', "pending"),
        ):
            with self.subTest(output=output):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex_any",
                            "path": "$.status",
                            "patterns": [r"^ok$", r"^done$"],
                        }
                    ),
                    output,
                )
                bare_ok, _, bare_score = score_case(
                    _case(
                        {
                            "type": "regex_any",
                            "patterns": [r"^ok$", r"^done$"],
                        }
                    ),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertEqual(path_score, bare_score)

    def test_agrees_with_json_path_regex_on_a_single_pattern(self):
        # A single pattern is the same check as json_path_regex.
        for output in (
            '{"result": {"id": "USR-42"}}',
            '{"result": {"id": "guest-9"}}',
        ):
            with self.subTest(output=output):
                any_ok, _, any_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex_any",
                            "path": "$.result.id",
                            "patterns": [r"^USR-\d+$"],
                        }
                    ),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex",
                            "path": "$.result.id",
                            "pattern": r"^USR-\d+$",
                        }
                    ),
                    output,
                )
                self.assertEqual(any_ok, regex_ok)
                self.assertEqual(any_score, regex_score)

    def test_agrees_with_json_path_on_a_matching_literal(self):
        # A literal pattern that matches the whole value is the
        # same check as json_path with that value as expected.
        output = '{"result": {"status": "ok"}}'
        path_ok, _, path_score = score_case(
            _case(
                {
                    "type": "json_path_regex_any",
                    "path": "$.result.status",
                    "patterns": [r"^ok$"],
                }
            ),
            output,
        )
        equals_ok, _, equals_score = score_case(
            _case(
                {
                    "type": "json_path",
                    "path": "$.result.status",
                    "expected": "ok",
                }
            ),
            output,
        )
        self.assertEqual(path_ok, equals_ok)
        self.assertEqual(path_score, equals_score)


class TestJsonPathRegexAllScorer(unittest.TestCase):
    def test_all_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex_all",
                    "path": "$.message",
                    "patterns": [r"\d+", r"seconds"],
                }
            ),
            '{"message": "took 42 seconds"}',
        )
        self.assertTrue(ok)
        self.assertIn("$.message", detail)
        self.assertIn("matched", detail)
        self.assertEqual(score, 1.0)

    def test_partial_match_fails_with_fraction_credit(self):
        # Like regex_all: the score is the fraction matched.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex_all",
                    "path": "$.message",
                    "patterns": [r"\d+", r"seconds", r"minutes"],
                }
            ),
            '{"message": "took 42 seconds"}',
        )
        self.assertFalse(ok)
        self.assertIn("minutes", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_empty_patterns_passes_vacuously(self):
        # Like regex_all: there is nothing required to be present.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_regex_all",
                    "path": "$.v",
                    "patterns": [],
                }
            ),
            '{"v": "x"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_regex_all",
                    "path": "items[0].name",
                    "patterns": [r"^a", r"da$"],
                }
            ),
            '{"items": [{"name": "ada"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex_all",
                    "path": "$.v",
                    "patterns": [r"\d+"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_regex_all",
                    "path": "$.missing",
                    "patterns": [r"\d+"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # Only a string has text to match: a number 42 does not
        # match ^\d+$ even though its string form would.
        for output in (
            '{"v": 42}',
            '{"v": true}',
            '{"v": null}',
            '{"v": {"a": 1}}',
            '{"v": [1, 2]}',
        ):
            ok, detail, score = score_case(
                _case(
                    {
                        "type": "json_path_regex_all",
                        "path": "$.v",
                        "patterns": [r"^\d+$"],
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertIn("to be a string", detail)
            self.assertEqual(score, 0.0, output)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_regex_all",
                    "path": "$.status",
                    "patterns": [r"ok", r"done"],
                    "ignore_case": True,
                }
            ),
            '{"status": "OK done"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_regex_all", "patterns": [r"\d+"]}
                ),
                '{"v": "42"}',
            )

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_regex_all", "path": "$.v"}),
                '{"v": "42"}',
            )

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_all",
                        "path": "$.v",
                        "patterns": r"\d+",
                    }
                ),
                '{"v": "42"}',
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_all",
                        "path": "$.v",
                        "patterns": [r"\d+", 42],
                    }
                ),
                '{"v": "42"}',
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_all",
                        "path": "$.v",
                        "patterns": [r"(["],
                    }
                ),
                '{"v": "x"}',
            )

    def test_invalid_regex_raises_even_when_an_earlier_pattern_failed(self):
        # Every pattern is compiled up front, like regex_all.
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_all",
                        "path": "$.v",
                        "patterns": [r"zzz", r"(["],
                    }
                ),
                '{"v": "x"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_all",
                        "path": "$.a..b",
                        "patterns": [r"x"],
                    }
                ),
                '{"a": {}}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_regex_all",
                        "path": "$.v",
                        "patterns": [r"x"],
                        "ignore_case": "yes",
                    }
                ),
                '{"v": "x"}',
            )

    def test_agrees_with_regex_all_on_the_value_at_the_path(self):
        # The same string scored the same way agrees with regex_all
        # on the bare string — the two scorers share the same check.
        for output, value in (
            ('{"message": "took 42 seconds"}', "took 42 seconds"),
            ('{"message": "took 42 minutes"}', "took 42 minutes"),
        ):
            with self.subTest(output=output):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex_all",
                            "path": "$.message",
                            "patterns": [r"\d+", r"seconds"],
                        }
                    ),
                    output,
                )
                bare_ok, _, bare_score = score_case(
                    _case(
                        {
                            "type": "regex_all",
                            "patterns": [r"\d+", r"seconds"],
                        }
                    ),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertEqual(path_score, bare_score)

    def test_agrees_with_json_path_regex_on_a_single_pattern(self):
        # A single pattern is the same check as json_path_regex.
        for output in (
            '{"result": {"id": "USR-42"}}',
            '{"result": {"id": "guest-9"}}',
        ):
            with self.subTest(output=output):
                all_ok, _, all_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex_all",
                            "path": "$.result.id",
                            "patterns": [r"^USR-\d+$"],
                        }
                    ),
                    output,
                )
                regex_ok, _, regex_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex",
                            "path": "$.result.id",
                            "pattern": r"^USR-\d+$",
                        }
                    ),
                    output,
                )
                self.assertEqual(all_ok, regex_ok)
                self.assertEqual(all_score, regex_score)

    def test_agrees_with_json_path_on_a_matching_literal(self):
        # A literal pattern that matches the whole value is the
        # same check as json_path with that value as expected.
        output = '{"result": {"status": "ok"}}'
        path_ok, _, path_score = score_case(
            _case(
                {
                    "type": "json_path_regex_all",
                    "path": "$.result.status",
                    "patterns": [r"^ok$"],
                }
            ),
            output,
        )
        equals_ok, _, equals_score = score_case(
            _case(
                {
                    "type": "json_path",
                    "path": "$.result.status",
                    "expected": "ok",
                }
            ),
            output,
        )
        self.assertEqual(path_ok, equals_ok)
        self.assertEqual(path_score, equals_score)


class TestJsonPathNotRegexAllScorer(unittest.TestCase):
    def test_not_all_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.message",
                    "patterns": [r"\d+", r"minutes"],
                }
            ),
            '{"message": "took 42 seconds"}',
        )
        self.assertTrue(ok)
        self.assertIn("patterns did not match", detail)
        self.assertIn("minutes", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 1.0)

    def test_all_match_fails_with_zero(self):
        # All-or-nothing: no partial credit mirroring the
        # fraction json_path_regex_all matched.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.message",
                    "patterns": [r"\d+", r"seconds"],
                }
            ),
            '{"message": "took 42 seconds"}',
        )
        self.assertFalse(ok)
        self.assertIn("all patterns matched", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 0.0)

    def test_empty_list_fails(self):
        # json_path_regex_all passes an empty list vacuously,
        # so there is no listed pattern the value can miss.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.message",
                    "patterns": [],
                }
            ),
            '{"message": "anything"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_some_match_still_passes_unlike_not_regex(self):
        # Weaker than json_path_not_regex, which requires none
        # of the listed patterns to match.
        output = '{"message": "took 42 seconds"}'
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.message",
                    "patterns": [r"\d+", r"minutes"],
                }
            ),
            output,
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        not_ok, _, not_score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.message",
                    "patterns": [r"\d+", r"minutes"],
                }
            ),
            output,
        )
        self.assertFalse(not_ok)
        self.assertEqual(not_score, 0.5)

    def test_pattern_matches_anywhere(self):
        # "ell" matches inside "hello", like regex_all, so
        # every listed pattern matches and the case fails.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.message",
                    "patterns": [r"ell", r"wor"],
                }
            ),
            '{"message": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.status",
                    "patterns": [r"ok", r"done"],
                    "ignore_case": True,
                }
            ),
            '{"status": "OK done"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.status",
                    "patterns": [r"ok", r"done"],
                }
            ),
            '{"status": "OK done"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "items[0].name",
                    "patterns": [r"^a", r"zz$"],
                }
            ),
            '{"items": [{"name": "ada"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.message",
                    "patterns": [r"\d+"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.missing",
                    "patterns": [r"\d+"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails_rather_than_passing(self):
        # A number 42 is not cleared of matching ^\d+$: only
        # a string has text to match.
        for value in ("42", "true", "null", '{"x": 1}', '["42"]'):
            with self.subTest(value=value):
                ok, detail, score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex_all",
                            "path": "$.v",
                            "patterns": [r"^\d+$"],
                        }
                    ),
                    '{"v": ' + value + "}",
                )
                self.assertFalse(ok)
                self.assertIn("string", detail)
                self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_all",
                        "patterns": [r"\d+"],
                    }
                ),
                '{"message": "42"}',
            )

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_all",
                        "path": "$.message",
                    }
                ),
                '{"message": "42"}',
            )

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_all",
                        "path": "$.message",
                        "patterns": r"\d+",
                    }
                ),
                '{"message": "42"}',
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_all",
                        "path": "$.message",
                        "patterns": [r"\d+", 42],
                    }
                ),
                '{"message": "42"}',
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_all",
                        "path": "$.message",
                        "patterns": [r"(["],
                    }
                ),
                '{"message": "42"}',
            )

    def test_invalid_regex_raises_even_after_a_miss(self):
        # Every pattern is compiled up front, so an invalid
        # regex is a scorer error even when an earlier pattern
        # already failed to match.
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_all",
                        "path": "$.message",
                        "patterns": [r"minutes", r"(["],
                    }
                ),
                '{"message": "took 42 seconds"}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_all",
                        "path": "$.message",
                        "patterns": [r"\d+"],
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "42"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_all",
                        "path": "$.a..b",
                        "patterns": [r"\d+"],
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_regex_all_on_a_string_value(self):
        # On a string value the pass verdict negates
        # json_path_regex_all (empty list included); the score
        # is all-or-nothing, so it does not mirror the partial
        # credit json_path_regex_all gives.
        for value, spec in (
            ("took 42 seconds", {"patterns": [r"\d+", r"seconds"]}),
            ("took 42 seconds", {"patterns": [r"\d+", r"minutes"]}),
            ("anything", {"patterns": []}),
            ("hello world", {"patterns": [r"ell", r"wor"]}),
            (
                "OK done",
                {"patterns": [r"ok", r"done"], "ignore_case": True},
            ),
            ("OK done", {"patterns": [r"ok", r"done"]}),
        ):
            with self.subTest(value=value, spec=spec):
                output = '{"message": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex_all",
                            "path": "$.message",
                            **spec,
                        }
                    ),
                    output,
                )
                all_ok, _, _ = score_case(
                    _case(
                        {
                            "type": "json_path_regex_all",
                            "path": "$.message",
                            **spec,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not all_ok)
                self.assertEqual(not_score, 1.0 if not_ok else 0.0)



class TestJsonPathNotRegexAnyScorer(unittest.TestCase):
    def test_none_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.message",
                    "patterns": [r"\d+", r"error"],
                }
            ),
            '{"message": "all good"}',
        )
        self.assertTrue(ok)
        self.assertIn("none of the patterns matched", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 1.0)

    def test_one_match_fails_with_zero(self):
        # All-or-nothing: no partial credit for the fraction
        # not matched the way json_path_not_regex gives.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.message",
                    "patterns": [r"\d+", r"error"],
                }
            ),
            '{"message": "took 42 seconds"}',
        )
        self.assertFalse(ok)
        self.assertIn("matched", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 0.0)

    def test_empty_list_passes(self):
        # json_path_regex_any fails an empty list, so there
        # is no listed pattern the value can match.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.message",
                    "patterns": [],
                }
            ),
            '{"message": "anything"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_one_match_fails_unlike_not_regex_all(self):
        # Stricter than json_path_not_regex_all, which only
        # requires that not every pattern matches.
        output = '{"message": "took 42 seconds"}'
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.message",
                    "patterns": [r"\d+", r"minutes"],
                }
            ),
            output,
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        all_ok, _, all_score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_all",
                    "path": "$.message",
                    "patterns": [r"\d+", r"minutes"],
                }
            ),
            output,
        )
        self.assertTrue(all_ok)
        self.assertEqual(all_score, 1.0)
        # And json_path_not_regex gives partial credit here.
        not_ok, _, not_score = score_case(
            _case(
                {
                    "type": "json_path_not_regex",
                    "path": "$.message",
                    "patterns": [r"\d+", r"minutes"],
                }
            ),
            output,
        )
        self.assertFalse(not_ok)
        self.assertEqual(not_score, 0.5)

    def test_pattern_matches_anywhere(self):
        # "ell" matches inside "hello", like regex_any.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.message",
                    "patterns": [r"ell", r"zzz"],
                }
            ),
            '{"message": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.status",
                    "patterns": [r"error", r"fail"],
                    "ignore_case": True,
                }
            ),
            '{"status": "ERROR"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.status",
                    "patterns": [r"error", r"fail"],
                }
            ),
            '{"status": "ERROR"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "items[0].name",
                    "patterns": [r"^z", r"zz$"],
                }
            ),
            '{"items": [{"name": "ada"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.message",
                    "patterns": [r"\d+"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_regex_any",
                    "path": "$.missing",
                    "patterns": [r"\d+"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails_rather_than_passing(self):
        # A number 42 is not cleared of matching ^\d+$: only
        # a string has text to match.
        for value in ("42", "true", "null", '{"x": 1}', '["42"]'):
            with self.subTest(value=value):
                ok, detail, score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex_any",
                            "path": "$.v",
                            "patterns": [r"^\d+$"],
                        }
                    ),
                    '{"v": ' + value + "}",
                )
                self.assertFalse(ok)
                self.assertIn("string", detail)
                self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_any",
                        "patterns": [r"\d+"],
                    }
                ),
                '{"message": "42"}',
            )

    def test_missing_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_any",
                        "path": "$.message",
                    }
                ),
                '{"message": "42"}',
            )

    def test_non_list_patterns_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_any",
                        "path": "$.message",
                        "patterns": r"\d+",
                    }
                ),
                '{"message": "42"}',
            )

    def test_non_string_pattern_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_any",
                        "path": "$.message",
                        "patterns": [r"\d+", 42],
                    }
                ),
                '{"message": "42"}',
            )

    def test_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_any",
                        "path": "$.message",
                        "patterns": [r"(["],
                    }
                ),
                '{"message": "42"}',
            )

    def test_invalid_regex_raises_even_after_a_match(self):
        # Every pattern is compiled up front, so an invalid
        # regex is a scorer error even when an earlier pattern
        # already matched.
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_any",
                        "path": "$.message",
                        "patterns": [r"\d+", r"(["],
                    }
                ),
                '{"message": "took 42 seconds"}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_any",
                        "path": "$.message",
                        "patterns": [r"\d+"],
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "42"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_regex_any",
                        "path": "$.a..b",
                        "patterns": [r"\d+"],
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_regex_any_on_a_string_value(self):
        # On a string value the pass verdict negates
        # json_path_regex_any (empty list included) and the
        # all-or-nothing score complements it.
        for value, spec in (
            ("took 42 seconds", {"patterns": [r"\d+", r"error"]}),
            ("all good", {"patterns": [r"\d+", r"error"]}),
            ("anything", {"patterns": []}),
            ("hello world", {"patterns": [r"ell", r"zzz"]}),
            (
                "ERROR",
                {"patterns": [r"error"], "ignore_case": True},
            ),
            ("ERROR", {"patterns": [r"error"]}),
        ):
            with self.subTest(value=value, spec=spec):
                output = '{"message": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_regex_any",
                            "path": "$.message",
                            **spec,
                        }
                    ),
                    output,
                )
                any_ok, _, any_score = score_case(
                    _case(
                        {
                            "type": "json_path_regex_any",
                            "path": "$.message",
                            **spec,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not any_ok)
                self.assertEqual(not_score, 1.0 - any_score)


class TestJsonPathOneOfScorer(unittest.TestCase):
    def test_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_one_of",
                    "path": "$.result.status",
                    "values": ["ok", "done", "pending"],
                }
            ),
            '{"result": {"status": "done"}}',
        )
        self.assertTrue(ok)
        self.assertIn("$.result.status", detail)
        self.assertIn("one of", detail)
        self.assertEqual(score, 1.0)

    def test_no_match_fails_all_or_nothing(self):
        # Like json_path: membership is all-or-nothing, no partial
        # credit for being close to a listed value.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_one_of",
                    "path": "$.result.status",
                    "values": ["ok", "done", "pending"],
                }
            ),
            '{"result": {"status": "failed"}}',
        )
        self.assertFalse(ok)
        self.assertIn("one of", detail)
        self.assertEqual(score, 0.0)

    def test_numbers_match_with_tolerance(self):
        # Numbers use json_path equality: 42 matches a listed 42.0,
        # and a value within tolerance of a listed number matches.
        for output, values, tolerance in (
            ('{"v": 42}', [42.0], 0.0),
            ('{"v": 42.05}', [42], 0.1),
        ):
            with self.subTest(output=output):
                spec = {
                    "type": "json_path_one_of",
                    "path": "$.v",
                    "values": values,
                }
                if tolerance:
                    spec["tolerance"] = tolerance
                ok, _, score = score_case(_case(spec), output)
                self.assertTrue(ok)
                self.assertEqual(score, 1.0)

    def test_bool_never_matches_int(self):
        # Like json_path: bool and int stay distinct, so true never
        # matches a listed 1.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_one_of",
                    "path": "$.v",
                    "values": [1, 0],
                }
            ),
            '{"v": true}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_null_and_nested_values_match(self):
        # Any JSON value can be a member: null, lists, and objects
        # compare by deep equality.
        for output, values in (
            ('{"v": null}', [None, "ok"]),
            ('{"v": [1, 2]}', [[1, 2], [3]]),
            ('{"v": {"a": 1}}', [{"a": 1}]),
        ):
            with self.subTest(output=output):
                ok, _, score = score_case(
                    _case(
                        {
                            "type": "json_path_one_of",
                            "path": "$.v",
                            "values": values,
                        }
                    ),
                    output,
                )
                self.assertTrue(ok)
                self.assertEqual(score, 1.0)

    def test_empty_values_fails(self):
        # Like regex_any: no listed value can match.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_one_of",
                    "path": "$.v",
                    "values": [],
                }
            ),
            '{"v": "ok"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_one_of",
                    "path": "items[0].state",
                    "values": ["open", "closed"],
                }
            ),
            '{"items": [{"state": "closed"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_one_of",
                    "path": "$.v",
                    "values": ["ok"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_one_of",
                    "path": "$.missing",
                    "values": ["ok"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_one_of", "values": ["ok"]}
                ),
                '{"v": "ok"}',
            )

    def test_missing_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_one_of", "path": "$.v"}),
                '{"v": "ok"}',
            )

    def test_non_list_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_one_of",
                        "path": "$.v",
                        "values": "ok",
                    }
                ),
                '{"v": "ok"}',
            )

    def test_bad_tolerance_raises(self):
        for tolerance in ("0.1", True, -0.5, float("nan")):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    score_case(
                        _case(
                            {
                                "type": "json_path_one_of",
                                "path": "$.v",
                                "values": [42],
                                "tolerance": tolerance,
                            }
                        ),
                        '{"v": 42}',
                    )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_one_of",
                        "path": "$.a..b",
                        "values": ["ok"],
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_json_path_on_a_single_value(self):
        # A one-element list is the same check as json_path with
        # that value as expected.
        for output in (
            '{"result": {"status": "ok"}}',
            '{"result": {"status": "done"}}',
        ):
            with self.subTest(output=output):
                one_ok, _, one_score = score_case(
                    _case(
                        {
                            "type": "json_path_one_of",
                            "path": "$.result.status",
                            "values": ["ok"],
                        }
                    ),
                    output,
                )
                equals_ok, _, equals_score = score_case(
                    _case(
                        {
                            "type": "json_path",
                            "path": "$.result.status",
                            "expected": "ok",
                        }
                    ),
                    output,
                )
                self.assertEqual(one_ok, equals_ok)
                self.assertEqual(one_score, equals_score)

    def test_agrees_with_one_of_on_the_value_at_the_path(self):
        # A string value scored the same way agrees with one_of on
        # the bare string — the two scorers share the same check.
        for output, value in (
            ('{"result": {"status": "ok"}}', "ok"),
            ('{"result": {"status": "failed"}}', "failed"),
        ):
            with self.subTest(output=output):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_one_of",
                            "path": "$.result.status",
                            "values": ["ok", "done", "pending"],
                        }
                    ),
                    output,
                )
                bare_ok, _, bare_score = score_case(
                    _case(
                        {
                            "type": "one_of",
                            "values": ["ok", "done", "pending"],
                        }
                    ),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertEqual(path_score, bare_score)


class TestJsonPathNotOneOfScorer(unittest.TestCase):
    def test_not_listed_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_one_of",
                    "path": "$.result.status",
                    "values": ["failed", "error"],
                }
            ),
            '{"result": {"status": "ok"}}',
        )
        self.assertTrue(ok)
        self.assertIn("$.result.status", detail)
        self.assertIn("none of", detail)
        self.assertEqual(score, 1.0)

    def test_listed_fails_all_or_nothing(self):
        # Like json_path_one_of: membership is all-or-nothing, no
        # partial credit for being close to a listed value.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_one_of",
                    "path": "$.result.status",
                    "values": ["failed", "error"],
                }
            ),
            '{"result": {"status": "failed"}}',
        )
        self.assertFalse(ok)
        self.assertIn("none of", detail)
        self.assertEqual(score, 0.0)

    def test_numbers_match_with_tolerance(self):
        # Numbers use json_path equality: 42 matches a listed 42.0,
        # and a value within tolerance of a listed number matches —
        # and so fails this scorer.
        for output, values, tolerance in (
            ('{"v": 42}', [42.0], 0.0),
            ('{"v": 42.05}', [42], 0.1),
        ):
            with self.subTest(output=output):
                spec = {
                    "type": "json_path_not_one_of",
                    "path": "$.v",
                    "values": values,
                }
                if tolerance:
                    spec["tolerance"] = tolerance
                ok, _, score = score_case(_case(spec), output)
                self.assertFalse(ok)
                self.assertEqual(score, 0.0)

    def test_bool_never_matches_int(self):
        # Like json_path: bool and int stay distinct, so true never
        # matches a listed 1 — and so passes this scorer.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_one_of",
                    "path": "$.v",
                    "values": [1, 0],
                }
            ),
            '{"v": true}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_null_and_nested_values_match(self):
        # Any JSON value can be a member: null, lists, and objects
        # compare by deep equality — and so fail this scorer.
        for output, values in (
            ('{"v": null}', [None, "ok"]),
            ('{"v": [1, 2]}', [[1, 2], [3]]),
            ('{"v": {"a": 1}}', [{"a": 1}]),
        ):
            with self.subTest(output=output):
                ok, _, score = score_case(
                    _case(
                        {
                            "type": "json_path_not_one_of",
                            "path": "$.v",
                            "values": values,
                        }
                    ),
                    output,
                )
                self.assertFalse(ok)
                self.assertEqual(score, 0.0)

    def test_empty_values_passes_vacuously(self):
        # Like not_contains and not_regex: an empty list passes,
        # because there is nothing forbidden to match.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_one_of",
                    "path": "$.v",
                    "values": [],
                }
            ),
            '{"v": "ok"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_one_of",
                    "path": "items[0].state",
                    "values": ["failed", "error"],
                }
            ),
            '{"items": [{"state": "closed"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_one_of",
                    "path": "$.v",
                    "values": ["failed"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_one_of",
                    "path": "$.missing",
                    "values": ["failed"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_not_one_of", "values": ["failed"]}
                ),
                '{"v": "ok"}',
            )

    def test_missing_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_not_one_of", "path": "$.v"}),
                '{"v": "ok"}',
            )

    def test_non_list_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_one_of",
                        "path": "$.v",
                        "values": "failed",
                    }
                ),
                '{"v": "ok"}',
            )

    def test_bad_tolerance_raises(self):
        for tolerance in ("0.1", True, -0.5, float("nan")):
            with self.subTest(tolerance=tolerance):
                with self.assertRaises(ValueError):
                    score_case(
                        _case(
                            {
                                "type": "json_path_not_one_of",
                                "path": "$.v",
                                "values": [42],
                                "tolerance": tolerance,
                            }
                        ),
                        '{"v": 42}',
                    )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_one_of",
                        "path": "$.a..b",
                        "values": ["failed"],
                    }
                ),
                '{"a": {}}',
            )

    def test_is_the_negation_of_json_path_one_of(self):
        # The same value passes exactly when json_path_one_of with
        # the same values fails, and vice versa.
        for output in (
            '{"result": {"status": "ok"}}',
            '{"result": {"status": "failed"}}',
            '{"result": {"status": "error"}}',
        ):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_one_of",
                            "path": "$.result.status",
                            "values": ["failed", "error"],
                        }
                    ),
                    output,
                )
                one_ok, _, one_score = score_case(
                    _case(
                        {
                            "type": "json_path_one_of",
                            "path": "$.result.status",
                            "values": ["failed", "error"],
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not one_ok)
                self.assertEqual(not_score, 1.0 - one_score)

    def test_agrees_with_json_path_on_a_single_value(self):
        # A one-element list is the same check as json_path with
        # that value as expected, negated.
        for output in (
            '{"result": {"status": "ok"}}',
            '{"result": {"status": "failed"}}',
        ):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_one_of",
                            "path": "$.result.status",
                            "values": ["failed"],
                        }
                    ),
                    output,
                )
                equals_ok, _, equals_score = score_case(
                    _case(
                        {
                            "type": "json_path",
                            "path": "$.result.status",
                            "expected": "failed",
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not equals_ok)
                self.assertEqual(not_score, 1.0 - equals_score)


class TestJsonPathStartsWithScorer(unittest.TestCase):
    def test_prefix_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "The answer is",
                }
            ),
            '{"message": "The answer is 42"}',
        )
        self.assertTrue(ok)
        self.assertIn("starts with", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 1.0)

    def test_full_equality_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "hello",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_wrong_start_fails_with_partial_credit(self):
        # Like starts_with: the score is the fraction of the prefix
        # matched from the start.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "hello world",
                }
            ),
            '{"message": "hello there"}',
        )
        self.assertFalse(ok)
        self.assertIn("6 of 11", detail)
        self.assertAlmostEqual(score, 6 / 11)

    def test_no_common_prefix_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "hello",
                }
            ),
            '{"message": "goodbye"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "the answer is",
                    "ignore_case": True,
                }
            ),
            '{"message": "The Answer Is 42"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "the answer is",
                }
            ),
            '{"message": "The answer is 42"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_starts_with",
                        "path": "$.message",
                        "prefix": "hello",
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_empty_prefix_passes_vacuously(self):
        # Like starts_with: every string starts with "".
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "",
                }
            ),
            '{"message": "anything at all"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "hello",
                }
            ),
            '{"message": "  hello world\\n"}',
        )
        self.assertTrue(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "items[0].name",
                    "prefix": "USR-",
                }
            ),
            '{"items": [{"name": "USR-1234"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.message",
                    "prefix": "hello",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.missing",
                    "prefix": "hello",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 does not start with "4": only a string has
        # text to match.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_starts_with",
                    "path": "$.v",
                    "prefix": "4",
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_starts_with", "prefix": "hello"}
                ),
                '{"message": "hello"}',
            )

    def test_missing_prefix_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_starts_with", "path": "$.message"}
                ),
                '{"message": "hello"}',
            )

    def test_non_string_prefix_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_starts_with",
                        "path": "$.message",
                        "prefix": 42,
                    }
                ),
                '{"message": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_starts_with",
                        "path": "$.a..b",
                        "prefix": "hello",
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_starts_with_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # starts_with on the bare string — pass, fail, and score.
        for value, prefix in (
            ("The answer is 42", "The answer is"),
            ("hello there", "hello world"),
            ("goodbye", "hello"),
        ):
            with self.subTest(value=value):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_starts_with",
                            "path": "$.message",
                            "prefix": prefix,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "starts_with", "prefix": prefix}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)

    def test_agrees_with_json_path_when_prefix_is_the_whole_value(self):
        # A prefix that is the whole value is the same check as
        # json_path given that value as expected.
        for value in ("hello", "The answer is 42"):
            with self.subTest(value=value):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_starts_with",
                            "path": "$.message",
                            "prefix": value,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                equals_ok, _, equals_score = score_case(
                    _case(
                        {
                            "type": "json_path",
                            "path": "$.message",
                            "expected": value,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(path_ok, equals_ok)
                self.assertEqual(path_score, equals_score)


class TestJsonPathEndsWithScorer(unittest.TestCase):
    def test_suffix_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "is 42",
                }
            ),
            '{"message": "The answer is 42"}',
        )
        self.assertTrue(ok)
        self.assertIn("ends with", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 1.0)

    def test_full_equality_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "hello",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_wrong_end_fails_with_partial_credit(self):
        # Like ends_with: the score is the fraction of the suffix
        # matched from the end.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "goodbye world",
                }
            ),
            '{"message": "say hello world"}',
        )
        self.assertFalse(ok)
        self.assertIn("6 of 13", detail)
        self.assertAlmostEqual(score, 6 / 13)

    def test_no_common_suffix_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "hello",
                }
            ),
            '{"message": "goodbye"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "IS 42",
                    "ignore_case": True,
                }
            ),
            '{"message": "The answer is 42"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "is 43",
                }
            ),
            '{"message": "The answer is 42"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_ends_with",
                        "path": "$.message",
                        "suffix": "hello",
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_empty_suffix_passes_vacuously(self):
        # Like ends_with: every string ends with "".
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "",
                }
            ),
            '{"message": "anything at all"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "world",
                }
            ),
            '{"message": "hello world  \\n"}',
        )
        self.assertTrue(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "items[0].name",
                    "suffix": "-1234",
                }
            ),
            '{"items": [{"name": "USR-1234"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.message",
                    "suffix": "hello",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.missing",
                    "suffix": "hello",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 does not end with "2": only a string has
        # text to match.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_ends_with",
                    "path": "$.v",
                    "suffix": "2",
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_ends_with", "suffix": "hello"}
                ),
                '{"message": "hello"}',
            )

    def test_missing_suffix_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_path_ends_with", "path": "$.message"}
                ),
                '{"message": "hello"}',
            )

    def test_non_string_suffix_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_ends_with",
                        "path": "$.message",
                        "suffix": 42,
                    }
                ),
                '{"message": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_ends_with",
                        "path": "$.a..b",
                        "suffix": "hello",
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_ends_with_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # ends_with on the bare string — pass, fail, and score.
        for value, suffix in (
            ("The answer is 42", "is 42"),
            ("say hello world", "goodbye world"),
            ("goodbye", "hello"),
        ):
            with self.subTest(value=value):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_ends_with",
                            "path": "$.message",
                            "suffix": suffix,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "ends_with", "suffix": suffix}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)

    def test_agrees_with_json_path_when_suffix_is_the_whole_value(self):
        # A suffix that is the whole value is the same check as
        # json_path given that value as expected.
        for value in ("hello", "The answer is 42"):
            with self.subTest(value=value):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_ends_with",
                            "path": "$.message",
                            "suffix": value,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                equals_ok, _, equals_score = score_case(
                    _case(
                        {
                            "type": "json_path",
                            "path": "$.message",
                            "expected": value,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(path_ok, equals_ok)
                self.assertEqual(path_score, equals_score)


class TestJsonPathFuzzyScorer(unittest.TestCase):
    def test_exact_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertIn("similarity", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 1.0)

    def test_near_miss_passes_with_partial_credit(self):
        # Like fuzzy: the score is the similarity ratio itself.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertTrue(ok)
        self.assertIn("similarity 0.96", detail)
        self.assertAlmostEqual(score, 22 / 23)

    def test_dissimilar_value_fails_with_ratio_score(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "goodbye world"}',
        )
        self.assertFalse(ok)
        self.assertIn("similarity 0.58", detail)
        self.assertAlmostEqual(score, 7 / 12)

    def test_threshold_is_respected(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                    "threshold": 0.95,
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertTrue(ok)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                    "threshold": 0.99,
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 22 / 23)

    def test_threshold_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_fuzzy",
                        "path": "$.message",
                        "expected": "hello world",
                        "threshold": 1.5,
                    }
                ),
                '{"message": "hello world"}',
            )

    def test_non_numeric_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_fuzzy",
                        "path": "$.message",
                        "expected": "hello world",
                        "threshold": "high",
                    }
                ),
                '{"message": "hello world"}',
            )

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                    "ignore_case": True,
                }
            ),
            '{"message": "HELLO WORLD"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "HELLO WORLD"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 / 11)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_fuzzy",
                        "path": "$.message",
                        "expected": "hello",
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_empty_expected_matches_only_empty_value(self):
        # Like fuzzy: an empty expected only matches an empty output.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "",
                }
            ),
            '{"message": ""}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "  hello world  \\n"}',
        )
        self.assertTrue(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "items[0].name",
                    "expected": "USR-1234",
                }
            ),
            '{"items": [{"name": "USR-1234"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.message",
                    "expected": "hello",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.missing",
                    "expected": "hello",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 is not similar to "42": only a string has
        # text to compare.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_fuzzy",
                    "path": "$.v",
                    "expected": "42",
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_fuzzy", "expected": "hello"}),
                '{"message": "hello"}',
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_fuzzy", "path": "$.message"}),
                '{"message": "hello"}',
            )

    def test_non_string_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_fuzzy",
                        "path": "$.message",
                        "expected": 42,
                    }
                ),
                '{"message": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_fuzzy",
                        "path": "$.a..b",
                        "expected": "hello",
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_fuzzy_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # fuzzy on the bare string — pass, fail, and score.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello worlds", "hello world"),
            ("goodbye world", "hello world"),
            ("say hello world", "hello world"),
        ):
            with self.subTest(value=value):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_fuzzy",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "fuzzy", "expected": expected}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)

    def test_agrees_with_json_path_on_exact_match(self):
        # An exact match is the same check as json_path given
        # that value as expected.
        for value in ("hello", "hello world"):
            with self.subTest(value=value):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_fuzzy",
                            "path": "$.message",
                            "expected": value,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                equals_ok, _, equals_score = score_case(
                    _case(
                        {
                            "type": "json_path",
                            "path": "$.message",
                            "expected": value,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(path_ok, equals_ok)
                self.assertEqual(path_score, equals_score)


class TestJsonPathLevenshteinScorer(unittest.TestCase):
    def test_exact_match_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertIn("levenshtein distance 0", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 1.0)

    def test_near_miss_passes_with_partial_credit(self):
        # Like levenshtein: the score is the similarity itself.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertTrue(ok)
        self.assertIn("levenshtein distance 1", detail)
        self.assertIn("similarity 0.92", detail)
        self.assertAlmostEqual(score, 11 / 12)

    def test_dissimilar_value_fails_with_similarity_score(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "goodbye world"}',
        )
        self.assertFalse(ok)
        self.assertIn("levenshtein distance 7", detail)
        self.assertIn("similarity 0.46", detail)
        self.assertAlmostEqual(score, 6 / 13)

    def test_threshold_is_respected(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                    "threshold": 0.9,
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertTrue(ok)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                    "threshold": 0.95,
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 11 / 12)

    def test_threshold_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_levenshtein",
                        "path": "$.message",
                        "expected": "hello world",
                        "threshold": 1.5,
                    }
                ),
                '{"message": "hello world"}',
            )

    def test_non_numeric_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_levenshtein",
                        "path": "$.message",
                        "expected": "hello world",
                        "threshold": "high",
                    }
                ),
                '{"message": "hello world"}',
            )

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                    "ignore_case": True,
                }
            ),
            '{"message": "HELLO WORLD"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "HELLO WORLD"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 / 11)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_levenshtein",
                        "path": "$.message",
                        "expected": "hello",
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_empty_expected_matches_only_empty_value(self):
        # Like levenshtein: two empty strings match at 1.0, and an
        # empty string against a non-empty one scores 0.0.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "",
                }
            ),
            '{"message": ""}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "  hello world  \\n"}',
        )
        self.assertTrue(ok)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "items[0].name",
                    "expected": "USR-1234",
                }
            ),
            '{"items": [{"name": "USR-1234"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.message",
                    "expected": "hello",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.missing",
                    "expected": "hello",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 is not close to "42": only a string has
        # text to compare.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_levenshtein",
                    "path": "$.v",
                    "expected": "42",
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_levenshtein", "expected": "hello"}),
                '{"message": "hello"}',
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_levenshtein", "path": "$.message"}),
                '{"message": "hello"}',
            )

    def test_non_string_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_levenshtein",
                        "path": "$.message",
                        "expected": 42,
                    }
                ),
                '{"message": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_levenshtein",
                        "path": "$.a..b",
                        "expected": "hello",
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_levenshtein_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # levenshtein on the bare string — pass, fail, and score.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello worlds", "hello world"),
            ("goodbye world", "hello world"),
            ("say hello world", "hello world"),
        ):
            with self.subTest(value=value):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_levenshtein",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "levenshtein", "expected": expected}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)

    def test_agrees_with_json_path_on_exact_match(self):
        # An exact match is the same check as json_path given
        # that value as expected.
        for value in ("hello", "hello world"):
            with self.subTest(value=value):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_levenshtein",
                            "path": "$.message",
                            "expected": value,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                equals_ok, _, equals_score = score_case(
                    _case(
                        {
                            "type": "json_path",
                            "path": "$.message",
                            "expected": value,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(path_ok, equals_ok)
                self.assertEqual(path_score, equals_score)


class TestJsonPathWordCountScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_word_count",
                    "path": "$.summary",
                    "min": 2,
                    "max": 3,
                }
            ),
            '{"summary": "one two"}',
        )
        self.assertTrue(ok)
        self.assertIn("word count 2", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_word_count",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "one two"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "min": 3}
            ),
            '{"summary": "one two three four five"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "max": 1}
            ),
            '{"summary": "one"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 1 of a 2 minimum: score falls linearly to 0 at 0 words.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "min": 2}
            ),
            '{"summary": "only"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_words_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "min": 2}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 3 of a 2 maximum: halfway to 2x the max, so score 0.5.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "max": 2}
            ),
            '{"summary": "one two three"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "max": 2}
            ),
            '{"summary": "one two three four"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "max": 0}
            ),
            '{"summary": "one word here"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_whitespace_runs_count_as_one_separator(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_word_count",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "  one   two\\n"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_punctuation_stays_attached(self):
        # "hello," and "hello" are different tokens, like length's
        # word unit: this is two words, not one.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_word_count",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "hello, hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_word_count",
                    "path": "items[0].title",
                    "min": 3,
                    "max": 3,
                }
            ),
            '{"items": [{"title": "one two three"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.summary", "min": 2}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.missing", "min": 2}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no word count: only a string has words.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_word_count", "path": "$.v", "min": 1}
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_word_count", "min": 2}),
                '{"summary": "one two"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_word_count", "path": "$.summary"}),
                '{"summary": "one two"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_count",
                        "path": "$.summary",
                        "min": 3,
                        "max": 1,
                    }
                ),
                '{"summary": "one two"}',
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_count",
                        "path": "$.summary",
                        "min": -1,
                    }
                ),
                '{"summary": "one"}',
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_count",
                        "path": "$.summary",
                        "min": 1.5,
                    }
                ),
                '{"summary": "one"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_count",
                        "path": "$.a..b",
                        "min": 1,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_word_count_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # word_count on the bare string — pass, fail, and score.
        for value, bounds in (
            ("hello world", {"min": 2, "max": 3}),
            ("one two three", {"min": 2, "max": 3}),
            ("one", {"min": 2}),
            ("", {"min": 1}),
            ("one two three four five", {"max": 2}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_word_count",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "word_count", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathUniqueWordsScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_unique_words",
                    "path": "$.summary",
                    "min": 2,
                    "max": 3,
                }
            ),
            '{"summary": "one two one"}',
        )
        self.assertTrue(ok)
        self.assertIn("unique word count 2", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_unique_words",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "one two"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "min": 3}
            ),
            '{"summary": "one two three four five"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "max": 1}
            ),
            '{"summary": "one one one"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 1 distinct word of a 2 minimum: score falls linearly to 0
        # at 0 words.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "min": 2}
            ),
            '{"summary": "only only only"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_words_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "min": 2}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 3 distinct words of a 2 maximum: halfway to 2x the max,
        # so score 0.5.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "max": 2}
            ),
            '{"summary": "one two three"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "max": 2}
            ),
            '{"summary": "one two three four"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "max": 0}
            ),
            '{"summary": "one word here"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_whitespace_runs_count_as_one_separator(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_unique_words",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "  one   two\\n"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_punctuation_stays_attached(self):
        # "hello," and "hello" are different tokens, like length's
        # word unit: this is two distinct words, not one.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_unique_words",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "hello, hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_words_count_once(self):
        # The distinct count, not the total: "one" three times is
        # one distinct word, so it fails a minimum of 2.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_unique_words",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "one one one"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_ignore_case_folds_before_deduping(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_unique_words",
                    "path": "$.summary",
                    "min": 1,
                    "max": 1,
                    "ignore_case": True,
                }
            ),
            '{"summary": "The the THE"}',
        )
        self.assertTrue(ok)
        self.assertIn("unique word count 1", detail)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_unique_words",
                    "path": "$.summary",
                    "min": 1,
                    "max": 1,
                }
            ),
            '{"summary": "The the THE"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_unique_words",
                    "path": "items[0].title",
                    "min": 3,
                    "max": 3,
                }
            ),
            '{"items": [{"title": "one two three"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.summary", "min": 2}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.missing", "min": 2}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no distinct-word count: only a string
        # has words.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_unique_words", "path": "$.v", "min": 1}
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_unique_words", "min": 2}),
                '{"summary": "one two"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_unique_words", "path": "$.summary"}),
                '{"summary": "one two"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_unique_words",
                        "path": "$.summary",
                        "min": 3,
                        "max": 1,
                    }
                ),
                '{"summary": "one two"}',
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_unique_words",
                        "path": "$.summary",
                        "min": -1,
                    }
                ),
                '{"summary": "one"}',
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_unique_words",
                        "path": "$.summary",
                        "min": 1.5,
                    }
                ),
                '{"summary": "one"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_unique_words",
                        "path": "$.a..b",
                        "min": 1,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_unique_words_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # unique_words on the bare string — pass, fail, and score.
        for value, bounds in (
            ("hello world", {"min": 2, "max": 3}),
            ("one two one", {"min": 2, "max": 3}),
            ("one one one", {"min": 2}),
            ("", {"min": 1}),
            ("one two three four five", {"max": 2}),
            ("The the THE", {"min": 1, "max": 1, "ignore_case": True}),
            ("The the THE", {"min": 2, "max": 2}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_unique_words",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "unique_words", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathSentenceCountScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_count",
                    "path": "$.summary",
                    "min": 2,
                    "max": 3,
                }
            ),
            '{"summary": "One sentence. Two sentences."}',
        )
        self.assertTrue(ok)
        self.assertIn("sentence count 2", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_count",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "One. Two."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "min": 3}
            ),
            '{"summary": "One. Two. Three. Four."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "max": 1}
            ),
            '{"summary": "Just one."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 1 sentence of a 2 minimum: score falls linearly to 0
        # at 0 sentences.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "min": 2}
            ),
            '{"summary": "Only one."}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_zero_sentences_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "min": 2}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        # Punctuation alone is no sentence either.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "min": 1}
            ),
            '{"summary": "..."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 3 sentences of a 2 maximum: halfway to 2x the max,
        # so score 0.5.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "max": 2}
            ),
            '{"summary": "One. Two. Three."}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "max": 2}
            ),
            '{"summary": "One. Two. Three. Four."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_sentence(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "max": 0}
            ),
            '{"summary": "One sentence here."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_unterminated_sentence_counts(self):
        # No terminal punctuation: still one sentence.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_count",
                    "path": "$.summary",
                    "min": 1,
                    "max": 1,
                }
            ),
            '{"summary": "Hello world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_mixed_terminators_count(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_count",
                    "path": "$.summary",
                    "min": 3,
                    "max": 3,
                }
            ),
            '{"summary": "Really? Yes! Absolutely."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_punctuation_is_one_terminator(self):
        # "Wait... Really?" is two sentences, not four.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_count",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "Wait... Really?"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_sentence_count",
                    "path": "items[0].title",
                    "min": 3,
                    "max": 3,
                }
            ),
            '{"items": [{"title": "One. Two. Three."}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.summary", "min": 2}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.missing", "min": 2}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no sentence count: only a string
        # has sentences.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_sentence_count", "path": "$.v", "min": 1}
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_sentence_count", "min": 2}),
                '{"summary": "One. Two."}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_sentence_count", "path": "$.summary"}),
                '{"summary": "One. Two."}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_count",
                        "path": "$.summary",
                        "min": 3,
                        "max": 1,
                    }
                ),
                '{"summary": "One. Two."}',
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_count",
                        "path": "$.summary",
                        "min": -1,
                    }
                ),
                '{"summary": "One."}',
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_count",
                        "path": "$.summary",
                        "min": 1.5,
                    }
                ),
                '{"summary": "One."}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_count",
                        "path": "$.a..b",
                        "min": 1,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_sentence_count_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # sentence_count on the bare string — pass, fail, and score.
        for value, bounds in (
            ("One. Two.", {"min": 2, "max": 3}),
            ("One. Two. Three.", {"min": 2, "max": 3}),
            ("Only one.", {"min": 2}),
            ("", {"min": 1}),
            ("One. Two. Three. Four.", {"max": 2}),
            ("Hello world", {"min": 1, "max": 1}),
            ("Wait... Really?", {"min": 2, "max": 2}),
            ("Really? Yes! Absolutely.", {"min": 3, "max": 3}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_sentence_count",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "sentence_count", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathAvgSentenceLengthScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # 7 words in 2 sentences: average 3.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_avg_sentence_length",
                    "path": "$.summary",
                    "min": 3,
                    "max": 4,
                }
            ),
            '{"summary": "One two three. Four five six seven."}',
        )
        self.assertTrue(ok)
        self.assertIn("average sentence length 3.50", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # 10 words in 2 sentences: average exactly 5.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_sentence_length",
                    "path": "$.summary",
                    "min": 5,
                    "max": 5,
                }
            ),
            '{"summary": "One two three four five. Six seven eight nine ten."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        # 9 words in 2 sentences: average 4.5, above a 3 minimum.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "min": 3}
            ),
            '{"summary": "One two three four. Five six seven eight nine."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # 4 words in 2 sentences: average 2, below a 5 maximum.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "max": 5}
            ),
            '{"summary": "Short one. Short two."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Average 5 of a 10 minimum: halfway to the floor, score 0.5.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "min": 10}
            ),
            '{"summary": "One two three four five. Six seven eight nine ten."}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 10", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_fractional_average_partial_credit(self):
        # 10 words in one sentence, 15 in the other: average 12.5
        # of a 10 maximum, so (2*10 - 12.5) / 10 = 0.75.
        first = " ".join(["word"] * 10) + "."
        second = " ".join(["word"] * 15) + "."
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "max": 10}
            ),
            '{"summary": ' + json.dumps(f"{first} {second}") + "}",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.75)

    def test_zero_sentences_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "min": 2}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        # Punctuation alone is no sentence either.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "min": 1}
            ),
            '{"summary": "..."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 9 words in 3 sentences: average 3 of a 2 maximum, so
        # (2*2 - 3) / 2 = 0.5.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "max": 2}
            ),
            '{"summary": "One two three. Four five six. Seven eight nine."}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        # 8 words in 2 sentences: average 4, twice a 2 maximum.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "max": 2}
            ),
            '{"summary": "One two three four. Five six seven eight."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_sentence(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "max": 0}
            ),
            '{"summary": "One sentence here."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_zero_with_no_sentences_passes(self):
        # No sentences has no average: it passes when the minimum
        # is 0, because an average of 0 is in range.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "min": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_unterminated_sentence_counts(self):
        # No terminal punctuation: one two-word sentence, average 2.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_sentence_length",
                    "path": "$.summary",
                    "min": 2,
                    "max": 2,
                }
            ),
            '{"summary": "Hello world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_mixed_terminators_count(self):
        # 3 words in 3 sentences: average exactly 1.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_sentence_length",
                    "path": "$.summary",
                    "min": 1,
                    "max": 1,
                }
            ),
            '{"summary": "Really? Yes! Absolutely."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_punctuation_is_one_terminator(self):
        # "Wait... Really?" is two one-word sentences, average 1.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_sentence_length",
                    "path": "$.summary",
                    "min": 1,
                    "max": 1,
                }
            ),
            '{"summary": "Wait... Really?"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_glued_token_counts_in_its_own_sentence(self):
        # "one...two" is two one-word sentences, not one word in
        # two sentences — the average is 1 either way, but the
        # detail names the split.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_avg_sentence_length",
                    "path": "$.summary",
                    "min": 1,
                    "max": 1,
                }
            ),
            '{"summary": "one...two"}',
        )
        self.assertTrue(ok)
        self.assertIn("2 sentence(s)", detail)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        # 5 words in 2 sentences: average 2.5.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_avg_sentence_length",
                    "path": "items[0].title",
                    "min": 2,
                    "max": 3,
                }
            ),
            '{"items": [{"title": "One two. Three four five."}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.summary", "min": 2}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.missing", "min": 2}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no average sentence length: only a
        # string has sentences.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_avg_sentence_length", "path": "$.v", "min": 1}
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_avg_sentence_length", "min": 2}),
                '{"summary": "One. Two."}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_avg_sentence_length", "path": "$.summary"}),
                '{"summary": "One. Two."}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_sentence_length",
                        "path": "$.summary",
                        "min": 3,
                        "max": 1,
                    }
                ),
                '{"summary": "One. Two."}',
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_sentence_length",
                        "path": "$.summary",
                        "min": -1,
                    }
                ),
                '{"summary": "One."}',
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_sentence_length",
                        "path": "$.summary",
                        "min": 1.5,
                    }
                ),
                '{"summary": "One."}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_sentence_length",
                        "path": "$.a..b",
                        "min": 1,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_avg_sentence_length_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # avg_sentence_length on the bare string — pass, fail, and
        # score.
        first = " ".join(["word"] * 10) + "."
        second = " ".join(["word"] * 15) + "."
        for value, bounds in (
            ("One two three. Four five six seven.", {"min": 3, "max": 4}),
            (
                "One two three four five. Six seven eight nine ten.",
                {"min": 10},
            ),
            ("Only one.", {"min": 3}),
            ("", {"min": 1}),
            ("One two three four. Five six seven eight.", {"max": 2}),
            ("Hello world", {"min": 2, "max": 2}),
            ("Wait... Really?", {"min": 1, "max": 1}),
            ("Really? Yes! Absolutely.", {"min": 1, "max": 1}),
            (f"{first} {second}", {"max": 10}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_avg_sentence_length",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "avg_sentence_length", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathSentenceLengthVarianceScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # 2 and 4 words in 2 sentences: variance 1.0.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 1,
                    "max": 4,
                }
            ),
            '{"summary": "One two. Three four five six."}',
        )
        self.assertTrue(ok)
        self.assertIn("sentence length variance 1.00", detail)
        self.assertIn("sentence lengths 2, 4", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Variance exactly 1, a band collapsed to 1.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 1,
                    "max": 1,
                }
            ),
            '{"summary": "One two. Three four five six."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        # Variance 1.0, above a 0.5 minimum — fractional bounds work.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "One two. Three four five six."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # Variance 1.0, below a 4 maximum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "max": 4,
                }
            ),
            '{"summary": "One two. Three four five six."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Variance 1.0 of a 4 minimum: a quarter of the way there.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 4,
                }
            ),
            '{"summary": "One two. Three four five six."}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 4", detail)
        self.assertAlmostEqual(score, 0.25)

    def test_fractional_variance_partial_credit(self):
        # 1, 2, and 3 words in 3 sentences: variance 2/3, so
        # (2/3) / 2 = 1/3 of a 2 minimum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 2,
                }
            ),
            '{"summary": "One. Two three. Four five six."}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 / 3)

    def test_above_maximum_partial_credit(self):
        # 2 and 8 words in 2 sentences: variance 9, so
        # (2*6 - 9) / 6 = 0.5 of a 6 maximum.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "max": 6,
                }
            ),
            '{"summary": "One two. Three four five six seven eight nine ten."}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 6", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        # 1 and 5 words in 2 sentences: variance 4, twice a 2 maximum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "max": 2,
                }
            ),
            '{"summary": "One. Two three four five six."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_zero_sentences_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 2,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        # Punctuation alone is no sentence either.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 1,
                }
            ),
            '{"summary": "..."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_variation_not_sentences(self):
        # A single sentence has variance 0, so it passes a 0 maximum;
        # two sentences of different lengths do not.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "max": 0,
                }
            ),
            '{"summary": "One two three."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "max": 0,
                }
            ),
            '{"summary": "One. Two three."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_zero_with_no_sentences_passes(self):
        # No sentences has no variance: it passes when the minimum
        # is 0, because a variance of 0 is in range.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 0,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_unterminated_sentence_counts(self):
        # No terminal punctuation: one two-word sentence, variance 0.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 0,
                    "max": 0,
                }
            ),
            '{"summary": "Hello world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_mixed_terminators_count(self):
        # 1 word in each of 3 sentences: variance 0.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 0,
                    "max": 0,
                }
            ),
            '{"summary": "Really? Yes! Absolutely."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_punctuation_is_one_terminator(self):
        # "Wait... Really?" is two one-word sentences, variance 0.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 0,
                    "max": 0,
                }
            ),
            '{"summary": "Wait... Really?"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_glued_token_counts_in_its_own_sentence(self):
        # "one...two" is two one-word sentences, variance 0.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "$.summary",
                    "min": 0,
                    "max": 0,
                }
            ),
            '{"summary": "one...two"}',
        )
        self.assertTrue(ok)
        self.assertIn("sentence lengths 1, 1", detail)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        # 2 and 3 words in 2 sentences: variance 0.25.
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_sentence_length_variance",
                    "path": "items[0].title",
                    "min": 0,
                    "max": 1,
                }
            ),
            '{"items": [{"title": "One two. Three four five."}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_sentence_length_variance", "path": "$.summary", "min": 2}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_sentence_length_variance", "path": "$.missing", "min": 2}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no sentence-length variance: only a
        # string has sentences.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_sentence_length_variance", "path": "$.v", "min": 1}
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_sentence_length_variance", "min": 2}),
                '{"summary": "One. Two."}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_sentence_length_variance", "path": "$.summary"}),
                '{"summary": "One. Two."}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_length_variance",
                        "path": "$.summary",
                        "min": 3,
                        "max": 1,
                    }
                ),
                '{"summary": "One. Two."}',
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_length_variance",
                        "path": "$.summary",
                        "min": -1,
                    }
                ),
                '{"summary": "One."}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_length_variance",
                        "path": "$.summary",
                        "min": "1",
                    }
                ),
                '{"summary": "One."}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_length_variance",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "One."}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_sentence_length_variance",
                        "path": "$.a..b",
                        "min": 1,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_sentence_length_variance_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # sentence_length_variance on the bare string — pass, fail,
        # and score.
        first = " ".join(["word"] * 10) + "."
        second = " ".join(["word"] * 15) + "."
        for value, bounds in (
            ("One two. Three four five six.", {"min": 1, "max": 4}),
            (
                "One two three four five. Six seven eight nine ten.",
                {"min": 10},
            ),
            ("Only one.", {"min": 3}),
            ("", {"min": 1}),
            ("One two. Three four five six seven eight nine ten.", {"max": 6}),
            ("Hello world", {"min": 0, "max": 0}),
            ("Wait... Really?", {"min": 0, "max": 0}),
            ("Really? Yes! Absolutely.", {"min": 0, "max": 0}),
            (f"{first} {second}", {"max": 10}),
            ("One. Two three. Four five six.", {"min": 0.5, "max": 2.5}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_sentence_length_variance",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "sentence_length_variance", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathAvgWordLengthScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "hello world": 10 characters in 2 words, average 5.0.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "min": 4,
                    "max": 8,
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertIn("average word length 5.00 characters", detail)
        self.assertIn("10 characters in 2 word(s)", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Average exactly 5, a band collapsed to 5.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "min": 5,
                    "max": 5,
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        # Average 5.0, above a 4.5 minimum — fractional bounds work.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "min": 4.5,
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # Average 5.0, below an 8 maximum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "max": 8,
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Average 5.0 of a 10 minimum: halfway there.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "min": 10,
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 10", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_fractional_average_partial_credit(self):
        # "a bb ccc": 6 characters in 3 words, average 2.0, so
        # 2 / 3 of a 3 minimum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "min": 3,
                }
            ),
            '{"summary": "a bb ccc"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 2 / 3)

    def test_above_maximum_partial_credit(self):
        # Two 8-character words: average 8, so (2*6 - 8) / 6 = 2/3
        # of a 6 maximum.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "max": 6,
                }
            ),
            '{"summary": "aaaaaaaa bbbbbbbb"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 6", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_twice_maximum_scores_zero(self):
        # One 12-character word: average 12, twice a 6 maximum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "max": 6,
                }
            ),
            '{"summary": "abcdefghijkl"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_words_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_word_length", "path": "$.summary", "min": 2}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        # Any word scores 0.0 against a 0 maximum; an empty value
        # has an average of 0 and passes.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_word_length", "path": "$.summary", "max": 0}
            ),
            '{"summary": "hello"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_word_length", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_zero_with_no_words_passes(self):
        # No words has no average: it passes when the minimum is 0,
        # because an average of 0 is in range.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_avg_word_length", "path": "$.summary", "min": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_punctuation_counts_toward_word_length(self):
        # "hello," is 6 characters, so "hello, world" averages 5.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "$.summary",
                    "min": 5.5,
                    "max": 5.5,
                }
            ),
            '{"summary": "hello, world"}',
        )
        self.assertTrue(ok)
        self.assertIn("average word length 5.50 characters", detail)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_avg_word_length",
                    "path": "items[0].title",
                    "min": 4,
                    "max": 8,
                }
            ),
            '{"items": [{"title": "hello world"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_avg_word_length", "path": "$.summary", "min": 2}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_avg_word_length", "path": "$.missing", "min": 2}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no average word length: only a string
        # has words.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_avg_word_length", "path": "$.v", "min": 1}
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_avg_word_length", "min": 2}),
                '{"summary": "hello world"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_avg_word_length", "path": "$.summary"}),
                '{"summary": "hello world"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_word_length",
                        "path": "$.summary",
                        "min": 8,
                        "max": 4,
                    }
                ),
                '{"summary": "hello world"}',
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_word_length",
                        "path": "$.summary",
                        "min": -1,
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_word_length",
                        "path": "$.summary",
                        "min": "4",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_word_length",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_avg_word_length",
                        "path": "$.a..b",
                        "min": 1,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_avg_word_length_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # avg_word_length on the bare string — pass, fail, and
        # score.
        for value, bounds in (
            ("hello world", {"min": 4, "max": 8}),
            ("a bb ccc", {"min": 3}),
            ("hello, world", {"min": 5.5, "max": 5.5}),
            ("supercalifragilisticexpialidocious", {"max": 6}),
            ("", {"min": 1}),
            ("   ", {"min": 0}),
            ("one two three four", {"min": 10}),
            ("abcdefghijkl", {"max": 6}),
            ("short words only here", {"min": 2.5, "max": 5}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_avg_word_length",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "avg_word_length", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathWordLengthVarianceScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "a bbb": word lengths 1 and 3, mean 2.0, variance 1.0.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "min": 1,
                    "max": 4,
                }
            ),
            '{"summary": "a bbb"}',
        )
        self.assertTrue(ok)
        self.assertIn(
            "word length variance 1.00 (word lengths 1, 3)", detail
        )
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        # Variance exactly 1, a band collapsed to 1.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "min": 1,
                    "max": 1,
                }
            ),
            '{"summary": "a bbb"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        # Variance 1.0, above a 0.5 minimum — fractional bounds work.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "a bbb"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # Variance 1.0, below a 4 maximum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "max": 4,
                }
            ),
            '{"summary": "a bbb"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Variance 1.0 of a 4 minimum: a quarter of the way there.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "min": 4,
                }
            ),
            '{"summary": "a bbb"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 4", detail)
        self.assertAlmostEqual(score, 0.25)

    def test_fractional_variance_partial_credit(self):
        # "a bb ccc": lengths 1, 2, and 3, mean 2.0, variance 2/3,
        # so (2/3) / 2 = 1/3 of a 2 minimum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "min": 2,
                }
            ),
            '{"summary": "a bb ccc"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 / 3)

    def test_above_maximum_partial_credit(self):
        # "a bbbbbbb": lengths 1 and 7, mean 4.0, variance 9.0;
        # (2*5 - 9) / 5 = 0.2 of a 5 maximum.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "max": 5,
                }
            ),
            '{"summary": "a bbbbbbb"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 5", detail)
        self.assertAlmostEqual(score, 0.2)

    def test_twice_maximum_scores_zero(self):
        # "a bbbbbbbbbbb": lengths 1 and 11, mean 6.0, variance
        # 25.0, well past twice a 5 maximum, so nothing.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "max": 5,
                }
            ),
            '{"summary": "a bbbbbbbbbbb"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_words_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_length_variance", "path": "$.summary", "min": 2}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_variation(self):
        # Any variation in word length scores 0.0 against a 0
        # maximum; an empty value has a variance of 0 and passes.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_length_variance", "path": "$.summary", "max": 0}
            ),
            '{"summary": "a bb"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_length_variance", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_zero_with_no_words_passes(self):
        # No words has no variance: it passes when the minimum is 0,
        # because a variance of 0 is in range.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_word_length_variance", "path": "$.summary", "min": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_punctuation_counts_toward_word_length(self):
        # "hello," is 6 characters, so "hello, world" has lengths 6
        # and 5 and a variance of 0.25.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "$.summary",
                    "min": 0.25,
                    "max": 0.25,
                }
            ),
            '{"summary": "hello, world"}',
        )
        self.assertTrue(ok)
        self.assertIn("word length variance 0.25", detail)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_word_length_variance",
                    "path": "items[0].title",
                    "min": 1,
                    "max": 4,
                }
            ),
            '{"items": [{"title": "a bbb"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_word_length_variance", "path": "$.summary", "min": 2}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_word_length_variance", "path": "$.missing", "min": 2}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no word-length variance: only a string
        # has words.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_word_length_variance", "path": "$.v", "min": 1}
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_word_length_variance", "min": 2}),
                '{"summary": "a bbb"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_word_length_variance", "path": "$.summary"}),
                '{"summary": "a bbb"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_length_variance",
                        "path": "$.summary",
                        "min": 8,
                        "max": 4,
                    }
                ),
                '{"summary": "a bbb"}',
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_length_variance",
                        "path": "$.summary",
                        "min": -1,
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_length_variance",
                        "path": "$.summary",
                        "min": "4",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_length_variance",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_word_length_variance",
                        "path": "$.a..b",
                        "min": 1,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_word_length_variance_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # word_length_variance on the bare string — pass, fail, and
        # score.
        for value, bounds in (
            ("a bbb", {"min": 1, "max": 4}),
            ("a bb ccc", {"min": 2}),
            ("hello, world", {"min": 0.25, "max": 0.25}),
            ("a bbbbbbb", {"max": 5}),
            ("", {"min": 1}),
            ("   ", {"min": 0}),
            ("one two three four", {"min": 10}),
            ("a bbbbbbbbbbb", {"max": 5}),
            ("short words only here", {"min": 0.5, "max": 2}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_word_length_variance",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "word_length_variance", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathReadabilityScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "The cat sat. The dog ran." — 6 words, 2 sentences, 6
        # syllables: 206.835 - 1.015*3 - 84.6*1 = 119.19.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_readability",
                    "path": "$.summary",
                    "min": 60,
                    "max": 120,
                }
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertIn("readability 119.19", detail)
        self.assertIn(
            "6 word(s), 2 sentence(s), 6 syllable(s)", detail
        )
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_multi_syllable_words(self):
        # "Reading is beautiful and easy." — 5 words, 1 sentence, 9
        # syllables: 206.835 - 1.015*5 - 84.6*1.8 = 49.48.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_readability",
                    "path": "$.summary",
                    "min": 40,
                    "max": 60,
                }
            ),
            '{"summary": "Reading is beautiful and easy."}',
        )
        self.assertTrue(ok)
        self.assertIn("readability 49.48", detail)
        self.assertEqual(score, 1.0)

    def test_boundary_passes(self):
        # 119.19 sits on the minimum of a [119.19, 120] band (the
        # computed value is 119.19000000000003, so the min side is
        # the exact boundary; a collapsed band would miss by float
        # dust, so the band is closed on the min instead).
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_readability",
                    "path": "$.summary",
                    "min": 119.19,
                    "max": 120,
                }
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "min": 60}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "max": 120}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 119.19 of a 150 minimum: 119.19 / 150 = 0.7946.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "min": 150}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 150", detail)
        self.assertAlmostEqual(score, 119.19 / 150)

    def test_above_maximum_partial_credit(self):
        # 119.19 of a 100 maximum: (2*100 - 119.19) / 100 = 0.8081.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "max": 100}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 100", detail)
        self.assertAlmostEqual(score, 0.8081)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "max": 50}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_words_scores_zero(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "min": 60}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertIn("readability 0.00", detail)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_text(self):
        # Any readable text scores 0.0 against a 0 maximum; an empty
        # value has an ease of 0 and passes.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "max": 0}
            ),
            '{"summary": "The cat sat."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_words_passes_when_min_zero(self):
        # No words has no readability: it passes when the minimum is
        # 0, because an ease of 0 is in range, and when there is no
        # minimum at all.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "min": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "max": 60}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_negative_minimum_gives_no_partial_credit_below_it(self):
        # A very hard passage scores below a negative minimum, and
        # there is no linear scale down to a non-positive floor.
        text = " ".join(["antidisestablishmentarianism"] * 20) + "."
        ok, _, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "min": -10}
            ),
            json.dumps({"summary": text}),
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_negative_bound_allowed(self):
        # Bounds are plain numbers, not confined to [0, 100]: a
        # dense passage can sit in a negative band.
        text = " ".join(["antidisestablishmentarianism"] * 20) + "."
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_readability",
                    "path": "$.summary",
                    "min": -700,
                    "max": -600,
                }
            ),
            json.dumps({"summary": text}),
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_abbreviation_is_naive(self):
        # "Mr. Smith went home." is two sentences, like readability.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_readability",
                    "path": "$.summary",
                    "min": 120,
                    "max": 121,
                }
            ),
            '{"summary": "Mr. Smith went home."}',
        )
        self.assertTrue(ok)
        self.assertIn("readability 120.21", detail)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_readability",
                    "path": "items[0].title",
                    "min": 60,
                    "max": 120,
                }
            ),
            '{"items": [{"title": "The cat sat. The dog ran."}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.summary", "min": 60}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_readability", "path": "$.missing", "min": 60}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no reading ease: only a string has words.
        ok, detail, score = score_case(
            _case({"type": "json_path_readability", "path": "$.v", "min": 60}),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_readability", "min": 60}),
                '{"summary": "The cat sat."}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_readability", "path": "$.summary"}),
                '{"summary": "The cat sat."}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_readability",
                        "path": "$.summary",
                        "min": 90,
                        "max": 60,
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_readability",
                        "path": "$.summary",
                        "min": "high",
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_readability",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_non_finite_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_readability",
                        "path": "$.summary",
                        "min": float("nan"),
                    }
                ),
                '{"summary": "The cat sat."}',
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_readability",
                        "path": "$.summary",
                        "max": float("inf"),
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_readability",
                        "path": "$.a..b",
                        "min": 60,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_readability_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # readability on the bare string — pass, fail, and score.
        dense = " ".join(["antidisestablishmentarianism"] * 20) + "."
        for value, bounds in (
            ("The cat sat. The dog ran.", {"min": 60, "max": 120}),
            ("Reading is beautiful and easy.", {"min": 40, "max": 60}),
            ("The table is stable.", {"min": 70, "max": 80}),
            ("The cat sat. The dog ran.", {"min": 150}),
            ("The cat sat. The dog ran.", {"max": 100}),
            ("The cat sat. The dog ran.", {"max": 50}),
            ("", {"min": 60}),
            ("   ", {"min": 0}),
            ("   ", {"max": 60}),
            ("The cat sat.", {"max": 0}),
            ("Mr. Smith went home.", {"min": 120, "max": 121}),
            (dense, {"min": -10}),
            (dense, {"min": -700, "max": -600}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_readability",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "readability", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathSyllableCountScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "The cat sat. The dog ran." — 6 syllables: The, cat, sat,
        # The, dog, ran are one syllable each.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_syllable_count",
                    "path": "$.summary",
                    "min": 5,
                    "max": 20,
                }
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertIn("syllable count 6", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_multi_syllable_words(self):
        # "Reading is beautiful and easy." — 9 syllables: Reading 2,
        # is 1, beautiful 3, and 1, easy 2.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_syllable_count",
                    "path": "$.summary",
                    "min": 5,
                    "max": 20,
                }
            ),
            '{"summary": "Reading is beautiful and easy."}',
        )
        self.assertTrue(ok)
        self.assertIn("syllable count 9", detail)
        self.assertEqual(score, 1.0)

    def test_boundary_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_syllable_count",
                    "path": "$.summary",
                    "min": 6,
                    "max": 6,
                }
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "min": 5}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "max": 20}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 6 syllables of a 10 minimum: 6 / 10 = 0.6.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "min": 10}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 10", detail)
        self.assertAlmostEqual(score, 0.6)

    def test_above_maximum_partial_credit(self):
        # 6 syllables of a 5 maximum: (2*5 - 6) / 5 = 0.8.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "max": 5}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 5", detail)
        self.assertAlmostEqual(score, 0.8)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "max": 3}
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_syllables_scores_zero(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "min": 5}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertIn("syllable count 0", detail)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_syllable(self):
        # Any syllable scores 0.0 against a 0 maximum; an empty
        # value has no syllables and passes.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "max": 0}
            ),
            '{"summary": "The cat sat."}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_no_syllables_passes_when_min_zero(self):
        # No syllables has no count to fail on: it passes when the
        # minimum is 0, because 0 is in range, and when there is no
        # minimum at all.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "min": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "max": 5}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_number_heavy_value_has_no_syllables(self):
        # Tokens with no letters have no syllables, like
        # syllable_count: "42 43" is 0 syllables, not 2.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "min": 1}
            ),
            '{"summary": "42 43"}',
        )
        self.assertFalse(ok)
        self.assertIn("syllable count 0", detail)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_syllable_count",
                    "path": "items[0].title",
                    "min": 5,
                    "max": 20,
                }
            ),
            '{"items": [{"title": "The cat sat. The dog ran."}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.summary", "min": 5}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_syllable_count", "path": "$.missing", "min": 5}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no syllables: only a string has words.
        ok, detail, score = score_case(
            _case({"type": "json_path_syllable_count", "path": "$.v", "min": 5}),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_syllable_count", "min": 5}),
                '{"summary": "The cat sat."}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_syllable_count", "path": "$.summary"}),
                '{"summary": "The cat sat."}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_syllable_count",
                        "path": "$.summary",
                        "min": 20,
                        "max": 5,
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_syllable_count",
                        "path": "$.summary",
                        "min": "many",
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_syllable_count",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_syllable_count",
                        "path": "$.summary",
                        "min": -1,
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_non_integral_float_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_syllable_count",
                        "path": "$.summary",
                        "min": 2.5,
                    }
                ),
                '{"summary": "The cat sat."}',
            )

    def test_integral_float_bound_accepted(self):
        # A float bound that is integral (5.0) is the same bound as 5.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_syllable_count",
                    "path": "$.summary",
                    "min": 5.0,
                }
            ),
            '{"summary": "The cat sat. The dog ran."}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_syllable_count",
                        "path": "$.a..b",
                        "min": 5,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_syllable_count_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # syllable_count on the bare string — pass, fail, and score.
        for value, bounds in (
            ("The cat sat. The dog ran.", {"min": 5, "max": 20}),
            ("Reading is beautiful and easy.", {"min": 5, "max": 20}),
            ("The table is stable.", {"min": 6, "max": 6}),
            ("The cat sat. The dog ran.", {"min": 10}),
            ("The cat sat. The dog ran.", {"max": 5}),
            ("The cat sat. The dog ran.", {"max": 3}),
            ("", {"min": 5}),
            ("   ", {"min": 0}),
            ("   ", {"max": 5}),
            ("The cat sat.", {"max": 0}),
            ("Mr. Smith went home.", {"min": 4, "max": 4}),
            ("cake table beautiful", {"min": 5, "max": 20}),
            ("42 43", {"min": 1}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_syllable_count",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "syllable_count", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathTypeTokenRatioScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "one two three one" — 3 distinct of 4 words: 0.75.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_type_token_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                    "max": 0.9,
                }
            ),
            '{"summary": "one two three one"}',
        )
        self.assertTrue(ok)
        self.assertIn("type-token ratio 0.750 (3 of 4 words)", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundary_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_type_token_ratio",
                    "path": "$.summary",
                    "min": 0.75,
                    "max": 0.75,
                }
            ),
            '{"summary": "one two three one"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "min": 0.5}
            ),
            '{"summary": "one two one"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # "same same same" — 1 distinct of 3 words: 0.333.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "max": 0.5}
            ),
            '{"summary": "same same same"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 0.5 of a 0.8 minimum: 0.5 / 0.8 = 0.625.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "min": 0.8}
            ),
            '{"summary": "one two one one"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.8", detail)
        self.assertAlmostEqual(score, 0.625)

    def test_repeated_words_score_low(self):
        # 1 of 3 distinct: 0.333 of a 0.5 minimum is 2/3.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "min": 0.5}
            ),
            '{"summary": "same same same"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, (1 / 3) / 0.5)

    def test_above_maximum_partial_credit(self):
        # 1.0 of a 0.8 maximum: (2*0.8 - 1.0) / 0.8 = 0.75.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "max": 0.8}
            ),
            '{"summary": "one two three"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.8", detail)
        self.assertAlmostEqual(score, 0.75)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "max": 0.4}
            ),
            '{"summary": "one two three"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "max": 0}
            ),
            '{"summary": "one word here"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_words_scores_zero(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "min": 0.5}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_no_words_passes_when_min_zero(self):
        # No words: a ratio of 0 is in range when the minimum is 0,
        # and when there is no minimum at all.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "min": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_type_token_ratio",
                    "path": "$.summary",
                    "max": 0.9,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_folds_before_deduping(self):
        # Without ignore_case, "The" and "the" are two words: 2/3,
        # inside [0.6, 0.7]; folded, they are one word used three
        # times: 1/3, below the minimum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_type_token_ratio",
                    "path": "$.summary",
                    "min": 0.6,
                    "max": 0.7,
                }
            ),
            '{"summary": "The the the"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_type_token_ratio",
                    "path": "$.summary",
                    "min": 0.6,
                    "max": 0.7,
                    "ignore_case": True,
                }
            ),
            '{"summary": "The the the"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, (1 / 3) / 0.6)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_type_token_ratio",
                    "path": "items[0].title",
                    "min": 0.5,
                    "max": 0.9,
                }
            ),
            '{"items": [{"title": "one two three one"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.summary", "min": 0.5}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_type_token_ratio", "path": "$.missing", "min": 0.5}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no words: only a string has a ratio.
        ok, detail, score = score_case(
            _case({"type": "json_path_type_token_ratio", "path": "$.v", "min": 0.5}),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_type_token_ratio", "min": 0.5}),
                '{"summary": "one two three"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_type_token_ratio", "path": "$.summary"}),
                '{"summary": "one two three"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_type_token_ratio",
                        "path": "$.summary",
                        "min": 0.9,
                        "max": 0.5,
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_type_token_ratio",
                        "path": "$.summary",
                        "min": "many",
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_type_token_ratio",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_out_of_range_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_type_token_ratio",
                        "path": "$.summary",
                        "min": 1.5,
                    }
                ),
                '{"summary": "one two three"}',
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_type_token_ratio",
                        "path": "$.summary",
                        "max": -0.1,
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_non_bool_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_type_token_ratio",
                        "path": "$.summary",
                        "min": 0.5,
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_type_token_ratio",
                        "path": "$.a..b",
                        "min": 0.5,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_type_token_ratio_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # type_token_ratio on the bare string — pass, fail, and score.
        for value, bounds in (
            ("one two three one", {"min": 0.5, "max": 0.9}),
            ("one two three", {"min": 1.0, "max": 1.0}),
            ("one two one", {"min": 0.5}),
            ("same same same", {"max": 0.5}),
            ("one two one one", {"min": 0.8}),
            ("one two three", {"max": 0.8}),
            ("one two three", {"max": 0.4}),
            ("   ", {"min": 0.5}),
            ("   ", {"min": 0}),
            ("   ", {"max": 0.9}),
            ("one word here", {"max": 0}),
            ("The the the", {"min": 0.6, "max": 0.7}),
            ("The the the", {"min": 0.6, "max": 0.7, "ignore_case": True}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_type_token_ratio",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "type_token_ratio", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathHapaxRatioScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "one two three one" — 2 words used once of 4: 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_hapax_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                    "max": 0.9,
                }
            ),
            '{"summary": "one two three one"}',
        )
        self.assertTrue(ok)
        self.assertIn("hapax ratio 0.500 (2 of 4 words used once)", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundary_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_hapax_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                    "max": 0.5,
                }
            ),
            '{"summary": "one two three one"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "min": 0.5}
            ),
            '{"summary": "one two three"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # "same same same" — no word used once: 0.0.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "max": 0.5}
            ),
            '{"summary": "same same same"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # "one two one one" — only "two" used once: 0.25 of a 0.8
        # minimum is 0.3125.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "min": 0.8}
            ),
            '{"summary": "one two one one"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.8", detail)
        self.assertAlmostEqual(score, 0.3125)

    def test_repeated_words_score_low(self):
        # 1 of 4 used once: 0.25 of a 0.5 minimum is 0.5.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "min": 0.5}
            ),
            '{"summary": "one two one one"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_above_maximum_partial_credit(self):
        # 1.0 of a 0.8 maximum: (2*0.8 - 1.0) / 0.8 = 0.75.
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "max": 0.8}
            ),
            '{"summary": "one two three"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.8", detail)
        self.assertAlmostEqual(score, 0.75)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "max": 0.4}
            ),
            '{"summary": "one two three"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_word(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "max": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "max": 0}
            ),
            '{"summary": "one word here"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_words_scores_zero(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "min": 0.5}
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_no_words_passes_when_min_zero(self):
        # No words: a ratio of 0 is in range when the minimum is 0,
        # and when there is no minimum at all.
        ok, _, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "min": 0}
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_hapax_ratio",
                    "path": "$.summary",
                    "max": 0.9,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_folds_before_counting(self):
        # Without ignore_case, "The" is used once and "the" twice:
        # 1/3, above a 0.3 minimum; folded, they are one word used
        # three times: 0.0, below it.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_hapax_ratio",
                    "path": "$.summary",
                    "min": 0.3,
                }
            ),
            '{"summary": "The the the"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_hapax_ratio",
                    "path": "$.summary",
                    "min": 0.3,
                    "ignore_case": True,
                }
            ),
            '{"summary": "The the the"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_hapax_ratio",
                    "path": "items[0].title",
                    "min": 0.5,
                    "max": 0.9,
                }
            ),
            '{"items": [{"title": "one two three one"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.summary", "min": 0.5}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_hapax_ratio", "path": "$.missing", "min": 0.5}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no words: only a string has a ratio.
        ok, detail, score = score_case(
            _case({"type": "json_path_hapax_ratio", "path": "$.v", "min": 0.5}),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_hapax_ratio", "min": 0.5}),
                '{"summary": "one two three"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_hapax_ratio", "path": "$.summary"}),
                '{"summary": "one two three"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_hapax_ratio",
                        "path": "$.summary",
                        "min": 0.9,
                        "max": 0.5,
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_hapax_ratio",
                        "path": "$.summary",
                        "min": "many",
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_hapax_ratio",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_out_of_range_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_hapax_ratio",
                        "path": "$.summary",
                        "min": 1.5,
                    }
                ),
                '{"summary": "one two three"}',
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_hapax_ratio",
                        "path": "$.summary",
                        "max": -0.1,
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_non_bool_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_hapax_ratio",
                        "path": "$.summary",
                        "min": 0.5,
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "one two three"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_hapax_ratio",
                        "path": "$.a..b",
                        "min": 0.5,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_hapax_ratio_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # hapax_ratio on the bare string — pass, fail, and score.
        for value, bounds in (
            ("one two three one", {"min": 0.5, "max": 0.9}),
            ("one two three", {"min": 1.0, "max": 1.0}),
            ("one two one", {"min": 0.5}),
            ("same same same", {"max": 0.5}),
            ("one two one one", {"min": 0.8}),
            ("one two three", {"max": 0.8}),
            ("one two three", {"max": 0.4}),
            ("   ", {"min": 0.5}),
            ("   ", {"min": 0}),
            ("   ", {"max": 0.9}),
            ("one word here", {"max": 0}),
            ("The the the", {"min": 0.6, "max": 0.7}),
            ("The the the", {"min": 0.6, "max": 0.7, "ignore_case": True}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_hapax_ratio",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "hapax_ratio", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathStopwordRatioScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "the cat sat on the mat" — "the" twice, "on" once:
        # 3 of 6 words are stopwords, a ratio of 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.4,
                    "max": 0.6,
                }
            ),
            '{"summary": "the cat sat on the mat"}',
        )
        self.assertTrue(ok)
        self.assertIn("stopword ratio 0.500 (3 of 6 words are stopwords)", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundary_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                    "max": 0.5,
                }
            ),
            '{"summary": "the cat sat on the mat"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "the and of the"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # "cats dogs birds" — no stopwords at all: 0.0.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "max": 0.5,
                }
            ),
            '{"summary": "cats dogs birds"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # "the cats sat quietly" — only "the" is a stopword:
        # 0.25 of a 0.5 minimum is 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "the cats sat quietly"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.5", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_no_stopwords_score_zero_below_minimum(self):
        # 0 of 3 words are stopwords: a ratio of 0, so no partial
        # credit below a 0.5 minimum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "cats dogs birds"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 1.0 of a 0.8 maximum: (2*0.8 - 1.0) / 0.8 = 0.75.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "max": 0.8,
                }
            ),
            '{"summary": "the and of the"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.8", detail)
        self.assertAlmostEqual(score, 0.75)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "max": 0.4,
                }
            ),
            '{"summary": "the and of the"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_stopword(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "max": 0,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "max": 0,
                }
            ),
            '{"summary": "the cat"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_words_scores_zero(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_no_words_passes_when_min_zero(self):
        # No words: a ratio of 0 is in range when the minimum is 0,
        # and when there is no minimum at all.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "max": 0.9,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_folds_before_counting(self):
        # Without ignore_case, "The" is not in the lowercase list,
        # so only "and" counts: a ratio of 1/3, inside [0.3, 0.4].
        # With ignore_case "The" folds to "the" and counts: 2/3,
        # above the 0.4 maximum, scoring (2*0.4 - 2/3) / 0.4.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.3,
                    "max": 0.4,
                }
            ),
            '{"summary": "The and cat"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.3,
                    "max": 0.4,
                    "ignore_case": True,
                }
            ),
            '{"summary": "The and cat"}',
        )
        self.assertFalse(ok)
        self.assertIn("stopword ratio 0.667 (2 of 3 words are stopwords)", detail)
        self.assertAlmostEqual(score, (2 * 0.4 - 2 / 3) / 0.4)

    def test_tokenization_is_naive_about_punctuation(self):
        # "the," is not the stopword "the": a ratio of 0.0.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "$.summary",
                    "min": 0.0,
                    "max": 0.0,
                }
            ),
            '{"summary": "the, cat"}',
        )
        self.assertTrue(ok)
        self.assertIn("stopword ratio 0.000 (0 of 2 words are stopwords)", detail)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_stopword_ratio",
                    "path": "items[0].title",
                    "min": 0.4,
                    "max": 0.6,
                }
            ),
            '{"items": [{"title": "the cat sat on the mat"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_stopword_ratio", "path": "$.summary", "min": 0.5}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_path_stopword_ratio", "path": "$.missing", "min": 0.5}
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no words: only a string has a ratio.
        ok, detail, score = score_case(
            _case({"type": "json_path_stopword_ratio", "path": "$.v", "min": 0.5}),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_stopword_ratio", "min": 0.5}),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_stopword_ratio", "path": "$.summary"}),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_stopword_ratio",
                        "path": "$.summary",
                        "min": 0.9,
                        "max": 0.5,
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_stopword_ratio",
                        "path": "$.summary",
                        "min": "many",
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_stopword_ratio",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_out_of_range_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_stopword_ratio",
                        "path": "$.summary",
                        "min": 1.5,
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_stopword_ratio",
                        "path": "$.summary",
                        "max": -0.1,
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_non_bool_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_stopword_ratio",
                        "path": "$.summary",
                        "min": 0.5,
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_stopword_ratio",
                        "path": "$.a..b",
                        "min": 0.5,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_stopword_ratio_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # stopword_ratio on the bare string — pass, fail, and score.
        for value, bounds in (
            ("the cat sat on the mat", {"min": 0.4, "max": 0.6}),
            ("the and of the", {"min": 1.0, "max": 1.0}),
            ("the cats sat quietly", {"min": 0.5}),
            ("cats dogs birds", {"max": 0.5}),
            ("the and of the", {"max": 0.8}),
            ("the and of the", {"max": 0.4}),
            ("   ", {"min": 0.5}),
            ("   ", {"min": 0}),
            ("   ", {"max": 0.9}),
            ("the cat", {"max": 0}),
            ("The and cat", {"min": 0.3, "max": 0.4}),
            ("The and cat", {"min": 0.3, "max": 0.4, "ignore_case": True}),
            ("the, cat", {"min": 0, "max": 0}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_stopword_ratio",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "stopword_ratio", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathContentWordRatioScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # "the cat sat on the mat" — "cat", "sat", "mat" are content
        # words: 3 of 6, a ratio of 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.4,
                    "max": 0.6,
                }
            ),
            '{"summary": "the cat sat on the mat"}',
        )
        self.assertTrue(ok)
        self.assertIn(
            "content word ratio 0.500 (3 of 6 words are content words)",
            detail,
        )
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundary_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                    "max": 0.5,
                }
            ),
            '{"summary": "the cat sat on the mat"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "cats dogs birds"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # "the and of the" — no content words at all: 0.0.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "max": 0.5,
                }
            ),
            '{"summary": "the and of the"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # "the cats sat quietly" — 3 of 4 words are content words:
        # 0.75 of a 0.9 minimum is 0.75 / 0.9.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.9,
                }
            ),
            '{"summary": "the cats sat quietly"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.9", detail)
        self.assertAlmostEqual(score, 0.75 / 0.9)

    def test_no_content_words_score_zero_below_minimum(self):
        # 0 of 4 words are content words: a ratio of 0, so no partial
        # credit below a 0.5 minimum.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "the and of the"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 1.0 of a 0.8 maximum: (2*0.8 - 1.0) / 0.8 = 0.75.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "max": 0.8,
                }
            ),
            '{"summary": "cats dogs birds"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.8", detail)
        self.assertAlmostEqual(score, 0.75)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "max": 0.5,
                }
            ),
            '{"summary": "cats dogs birds"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_content_word(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "max": 0,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "max": 0,
                }
            ),
            '{"summary": "the cat"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_words_scores_zero(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_no_words_passes_when_min_zero(self):
        # No words: a ratio of 0 is in range when the minimum is 0,
        # and when there is no minimum at all.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "max": 0.9,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_folds_before_counting(self):
        # Without ignore_case, "The" is not in the lowercase list,
        # so it counts as a content word: 2 of 3, inside [0.6, 0.7].
        # With ignore_case "The" folds to "the" and is a stopword:
        # only "cat" is a content word, 1/3, below the 0.6 minimum,
        # so the score is (1/3) / 0.6.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.6,
                    "max": 0.7,
                }
            ),
            '{"summary": "The and cat"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.6,
                    "max": 0.7,
                    "ignore_case": True,
                }
            ),
            '{"summary": "The and cat"}',
        )
        self.assertFalse(ok)
        self.assertIn(
            "content word ratio 0.333 (1 of 3 words are content words)",
            detail,
        )
        self.assertAlmostEqual(score, (1 / 3) / 0.6)

    def test_tokenization_is_naive_about_punctuation(self):
        # "the," is not the stopword "the", so it counts as a
        # content word: a ratio of 1.0.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 1.0,
                    "max": 1.0,
                }
            ),
            '{"summary": "the, cat"}',
        )
        self.assertTrue(ok)
        self.assertIn(
            "content word ratio 1.000 (2 of 2 words are content words)",
            detail,
        )
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "items[0].title",
                    "min": 0.4,
                    "max": 0.6,
                }
            ),
            '{"items": [{"title": "the cat sat on the mat"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.summary",
                    "min": 0.5,
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.missing",
                    "min": 0.5,
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no words: only a string has a ratio.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_content_word_ratio",
                    "path": "$.v",
                    "min": 0.5,
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_path_content_word_ratio", "min": 0.5}),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_content_word_ratio",
                        "path": "$.summary",
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_content_word_ratio",
                        "path": "$.summary",
                        "min": 0.9,
                        "max": 0.5,
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_content_word_ratio",
                        "path": "$.summary",
                        "min": "many",
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_content_word_ratio",
                        "path": "$.summary",
                        "min": True,
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_out_of_range_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_content_word_ratio",
                        "path": "$.summary",
                        "min": 1.5,
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_content_word_ratio",
                        "path": "$.summary",
                        "max": -0.1,
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_non_bool_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_content_word_ratio",
                        "path": "$.summary",
                        "min": 0.5,
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "the cat sat on the mat"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_content_word_ratio",
                        "path": "$.a..b",
                        "min": 0.5,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_content_word_ratio_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # content_word_ratio on the bare string — pass, fail, score.
        for value, bounds in (
            ("the cat sat on the mat", {"min": 0.4, "max": 0.6}),
            ("cats dogs birds", {"min": 1.0, "max": 1.0}),
            ("the cats sat quietly", {"min": 0.9}),
            ("the and of the", {"max": 0.5}),
            ("cats dogs birds", {"max": 0.8}),
            ("cats dogs birds", {"max": 0.5}),
            ("   ", {"min": 0.5}),
            ("   ", {"min": 0}),
            ("   ", {"max": 0.9}),
            ("the cat", {"max": 0}),
            ("The and cat", {"min": 0.6, "max": 0.7}),
            ("The and cat", {"min": 0.6, "max": 0.7, "ignore_case": True}),
            ("the, cat", {"min": 1.0, "max": 1.0}),
        ):
            with self.subTest(value=value, bounds=bounds):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_content_word_ratio",
                            "path": "$.summary",
                            **bounds,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "content_word_ratio", **bounds}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)



class TestJsonPathKeywordDensityScorer(unittest.TestCase):
    def test_within_bounds_passes(self):
        # 4 keyword hits in 8 words: density 0.5.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step", "verify"],
                    "min": 0.4,
                    "max": 0.6,
                }
            ),
            '{"summary": "step one step two verify three step four"}',
        )
        self.assertTrue(ok)
        self.assertIn("keyword density 0.500 (4 of 8 words)", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_boundary_passes(self):
        # 1 hit in 10 words: density exactly 0.1.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.1,
                    "max": 0.1,
                }
            ),
            '{"summary": "step one two three four five six seven '
            'eight nine"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_min_only_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.2,
                }
            ),
            '{"summary": "step one step two"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_max_only_passes(self):
        # 1 hit in 20 words: density 0.05, under a 0.1 ceiling.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "max": 0.1,
                }
            ),
            '{"summary": "step one two three four five six seven '
            "eight nine ten eleven twelve thirteen fourteen fifteen "
            'sixteen seventeen eighteen nineteen"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # Density 0.05 of a 0.10 minimum: halfway to the floor.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.1,
                }
            ),
            '{"summary": "step one two three four five six seven '
            "eight nine ten eleven twelve thirteen fourteen fifteen "
            'sixteen seventeen eighteen nineteen"}',
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.1", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_no_hits_scores_zero_below_minimum(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.05,
                }
            ),
            '{"summary": "one two three four"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # Density 0.30 of a 0.20 maximum: halfway to 2x the max.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "max": 0.2,
                }
            ),
            '{"summary": "step step step one two three four five six '
            'seven"}',
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 0.2", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        # Density 0.40 of a 0.20 maximum: at 2x the max.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "max": 0.2,
                }
            ),
            '{"summary": "step step step step one two three four '
            'five six"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_zero_forbids_any_keyword(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "max": 0,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "max": 0,
                }
            ),
            '{"summary": "step one"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_no_words_scores_zero(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.5,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertFalse(ok)
        self.assertIn("no words in output", detail)
        self.assertEqual(score, 0.0)

    def test_no_words_passes_when_min_zero(self):
        # No words: a density of 0 is in range when the minimum is
        # 0, and when there is no minimum at all.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "max": 0.9,
                }
            ),
            '{"summary": "   "}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_folds_before_counting(self):
        # "Step" and "STEP" are 2 of 4 words with ignore_case.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.5,
                    "max": 0.5,
                    "ignore_case": True,
                }
            ),
            '{"summary": "Step one STEP two"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # Without it, neither capitalised token matches.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.5,
                }
            ),
            '{"summary": "Step one STEP two"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_punctuation_and_substrings_do_not_count(self):
        # "step," and "stepping" are not the keyword "step".
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.1,
                }
            ),
            '{"summary": "step, stepping along"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "items[0].title",
                    "keywords": ["step", "verify"],
                    "min": 0.4,
                    "max": 0.6,
                }
            ),
            '{"items": [{"title": "step one step two verify three '
            'step four"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.summary",
                    "keywords": ["step"],
                    "min": 0.5,
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.missing",
                    "keywords": ["step"],
                    "min": 0.5,
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no words: only a string has a density.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_density",
                    "path": "$.v",
                    "keywords": ["step"],
                    "min": 0.5,
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "keywords": ["step"],
                        "min": 0.5,
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_missing_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "min": 0.1,
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_empty_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": [],
                        "min": 0.1,
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_non_string_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step", 7],
                        "min": 0.1,
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_empty_string_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": [""],
                        "min": 0.1,
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_multiword_keyword_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step by step"],
                        "min": 0.1,
                    }
                ),
                '{"summary": "step by step"}',
            )

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step"],
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_min_above_max_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step"],
                        "min": 0.9,
                        "max": 0.5,
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_non_number_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step"],
                        "min": "many",
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_bool_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step"],
                        "min": True,
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_out_of_range_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step"],
                        "min": 1.5,
                    }
                ),
                '{"summary": "step one"}',
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step"],
                        "max": -0.1,
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_non_bool_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.summary",
                        "keywords": ["step"],
                        "min": 0.5,
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "step one"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_density",
                        "path": "$.a..b",
                        "keywords": ["step"],
                        "min": 0.5,
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_keyword_density_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # keyword_density on the bare string — pass, fail, score.
        for value, spec in (
            (
                "step one step two verify three step four",
                {"keywords": ["step", "verify"], "min": 0.4, "max": 0.6},
            ),
            (
                "step one two three four five six seven eight nine",
                {"keywords": ["step"], "min": 0.1, "max": 0.1},
            ),
            ("step one step two", {"keywords": ["step"], "min": 0.2}),
            ("one two three four", {"keywords": ["step"], "min": 0.05}),
            (
                "step step step one two three four five six seven",
                {"keywords": ["step"], "max": 0.2},
            ),
            (
                "step step step step one two three four five six",
                {"keywords": ["step"], "max": 0.2},
            ),
            ("   ", {"keywords": ["step"], "min": 0.5}),
            ("   ", {"keywords": ["step"], "min": 0}),
            ("   ", {"keywords": ["step"], "max": 0.9}),
            ("step one", {"keywords": ["step"], "max": 0}),
            (
                "Step one STEP two",
                {"keywords": ["step"], "min": 0.5, "max": 0.5},
            ),
            (
                "Step one STEP two",
                {
                    "keywords": ["step"],
                    "min": 0.5,
                    "max": 0.5,
                    "ignore_case": True,
                },
            ),
            ("step, stepping along", {"keywords": ["step"], "min": 0.1}),
        ):
            with self.subTest(value=value, spec=spec):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_keyword_density",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "keyword_density", **spec}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathKeywordOrderScorer(unittest.TestCase):
    def test_in_order_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            '{"summary": "first gather the facts, then verify them, '
            'then submit"}',
        )
        self.assertTrue(ok)
        self.assertIn("in order", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_out_of_order_fails_with_ordered_prefix_credit(self):
        # "verify" comes before "gather", so the ordered prefix
        # stops at one of three keywords, like keyword_order.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            '{"summary": "first verify the facts, then gather them, '
            'then submit"}',
        )
        self.assertFalse(ok)
        self.assertIn("out of order", detail)
        self.assertIn("'verify'", detail)
        self.assertIn("$.summary", detail)
        self.assertAlmostEqual(score, 1 / 3)

    def test_missing_keyword_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            '{"summary": "gather the facts, then verify them"}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertIn("'submit'", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_none_found_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["a", "b"],
                }
            ),
            '{"summary": "nothing here"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_list_scores_one(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": [],
                }
            ),
            '{"summary": "anything"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_keyword_needs_a_second_occurrence(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["step", "step"],
                }
            ),
            '{"summary": "one step only"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["step", "step"],
                }
            ),
            '{"summary": "step one, then step two"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["Gather", "VERIFY"],
                    "ignore_case": True,
                }
            ),
            '{"summary": "GATHER then verify"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # Without it, the capitalised value matches neither keyword
        # as written.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["Gather", "VERIFY"],
                }
            ),
            '{"summary": "GATHER then verify"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "items[0].title",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            '{"items": [{"title": "gather, verify, submit"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.missing",
                    "keywords": ["gather"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 has no keyword order: only a string can
        # contain keywords in sequence.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.v",
                    "keywords": ["gather"],
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_order",
                        "keywords": ["gather"],
                    }
                ),
                '{"summary": "gather"}',
            )

    def test_missing_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_order",
                        "path": "$.summary",
                    }
                ),
                '{"summary": "gather"}',
            )

    def test_non_list_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_order",
                        "path": "$.summary",
                        "keywords": "gather",
                    }
                ),
                '{"summary": "gather"}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_order",
                        "path": "$.summary",
                        "keywords": ["gather"],
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "gather"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_keyword_order",
                        "path": "$.a..b",
                        "keywords": ["gather"],
                    }
                ),
                '{"a": {}}',
            )

    def test_agrees_with_keyword_order_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # keyword_order on the bare string — pass, fail, score.
        for value, spec in (
            (
                "gather the facts, verify them, submit",
                {"keywords": ["gather", "verify", "submit"]},
            ),
            (
                "verify, then gather, then submit",
                {"keywords": ["gather", "verify", "submit"]},
            ),
            (
                "gather the facts, verify them",
                {"keywords": ["gather", "verify", "submit"]},
            ),
            ("nothing here", {"keywords": ["a", "b"]}),
            ("anything", {"keywords": []}),
            ("one step only", {"keywords": ["step", "step"]}),
            ("step one, then step two", {"keywords": ["step", "step"]}),
            (
                "GATHER then verify",
                {"keywords": ["Gather", "VERIFY"], "ignore_case": True},
            ),
            ("GATHER then verify", {"keywords": ["Gather", "VERIFY"]}),
        ):
            with self.subTest(value=value, spec=spec):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_keyword_order",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "keyword_order", **spec}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)



class TestJsonPathNotKeywordOrderScorer(unittest.TestCase):
    def test_out_of_order_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            '{"summary": "first verify the facts, then gather them, '
            'then submit"}',
        )
        self.assertTrue(ok)
        self.assertIn("out of order", detail)
        self.assertIn("'verify'", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_missing_keyword_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            '{"summary": "gather the facts, then verify them"}',
        )
        self.assertTrue(ok)
        self.assertIn("missing", detail)
        self.assertIn("'submit'", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_none_present_passes(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["a", "b"],
                }
            ),
            '{"summary": "nothing here"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_in_order_fails_with_zero(self):
        # All-or-nothing: no partial credit however the keywords
        # are arranged, as long as they all appear in order.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            '{"summary": "first gather the facts, then verify them, '
            'then submit"}',
        )
        self.assertFalse(ok)
        self.assertIn("in order", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 0.0)

    def test_missing_last_scores_one_unlike_keyword_order(self):
        # All-or-nothing where json_path_keyword_order gives
        # partial credit for the longest ordered prefix: two of
        # three in order scores 1.0 here, 2/3 there.
        output = '{"summary": "gather the facts, then verify them"}'
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            output,
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        partial_ok, _, partial_score = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            output,
        )
        self.assertFalse(partial_ok)
        self.assertAlmostEqual(partial_score, 2 / 3)

    def test_empty_list_fails(self):
        # json_path_keyword_order passes an empty list vacuously,
        # so its negation fails it: no listed keyword can be
        # missing or out of order.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": [],
                }
            ),
            '{"summary": "anything"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_keyword_is_present_everywhere(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": [""],
                }
            ),
            '{"summary": "anything"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", ""],
                }
            ),
            '{"summary": "gather the facts"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_repeated_keyword_needs_a_second_occurrence(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["step", "step"],
                }
            ),
            '{"summary": "one step only"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["step", "step"],
                }
            ),
            '{"summary": "step one, then step two"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_keyword_matches_anywhere(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["ell", "orl"],
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["Gather", "VERIFY"],
                    "ignore_case": True,
                }
            ),
            '{"summary": "GATHER then verify"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["Gather", "VERIFY"],
                    "ignore_case": True,
                }
            ),
            '{"summary": "VERIFY then gather"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather", "verify"],
                }
            ),
            '{"summary": "GATHER then VERIFY"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "items[0].title",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            '{"items": [{"title": "verify, gather, submit"}]}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_invalid_json_fails(self):
        # Not a bare negation: invalid JSON fails here just as it
        # fails json_path_keyword_order, rather than passing.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": ["gather"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.missing",
                    "keywords": ["gather"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 is not cleared of naming "4" before "2":
        # only a string can contain keywords in order.
        for value in ("42", "true", "null", '{"a": 1}', '["gather"]'):
            with self.subTest(value=value):
                ok, detail, score = score_case(
                    _case(
                        {
                            "type": "json_path_not_keyword_order",
                            "path": "$.v",
                            "keywords": ["4", "2"],
                        }
                    ),
                    '{"v": ' + value + "}",
                )
                self.assertFalse(ok)
                self.assertIn("string", detail)
                self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_keyword_order",
                        "keywords": ["gather"],
                    }
                ),
                '{"summary": "gather"}',
            )

    def test_missing_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_keyword_order",
                        "path": "$.summary",
                    }
                ),
                '{"summary": "gather"}',
            )

    def test_non_list_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_keyword_order",
                        "path": "$.summary",
                        "keywords": "gather",
                    }
                ),
                '{"summary": "gather"}',
            )

    def test_non_string_keyword_raises(self):
        # Unlike json_path_keyword_order, which coerces elements
        # to strings, a non-string keyword is a scorer error here.
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_keyword_order",
                        "path": "$.summary",
                        "keywords": [42],
                    }
                ),
                '{"summary": "42"}',
            )

    def test_non_string_keyword_raises_even_when_one_is_missing(self):
        # Every keyword is validated up front, so a bad element
        # is a scorer error even when an earlier keyword is
        # already missing (which alone would pass this scorer).
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_keyword_order",
                        "path": "$.summary",
                        "keywords": ["gather", 42],
                    }
                ),
                '{"summary": "nothing here"}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_keyword_order",
                        "path": "$.summary",
                        "keywords": ["gather"],
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "gather"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_keyword_order",
                        "path": "$.a..b",
                        "keywords": ["gather"],
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_keyword_order(self):
        # On a string value the verdict negates
        # json_path_keyword_order on the same keywords, the empty
        # list included; the score is all-or-nothing, so it
        # complements the verdict rather than the partial credit
        # json_path_keyword_order gives.
        keywords = ["gather", "verify", "submit"]
        for value in (
            "gather verify submit",
            "verify gather submit",
            "gather verify",
            "nothing here",
        ):
            with self.subTest(value=value):
                output = '{"summary": ' + json.dumps(value) + "}"
                not_ok, not_detail, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_keyword_order",
                            "path": "$.summary",
                            "keywords": keywords,
                        }
                    ),
                    output,
                )
                ordered_ok, ordered_detail, _ = score_case(
                    _case(
                        {
                            "type": "json_path_keyword_order",
                            "path": "$.summary",
                            "keywords": keywords,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not ordered_ok)
                self.assertEqual(not_detail, ordered_detail)
                self.assertEqual(
                    not_score, 0.0 if ordered_ok else 1.0
                )
        output = '{"summary": "anything"}'
        not_ok, _, not_score = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": [],
                }
            ),
            output,
        )
        ordered_ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": [],
                }
            ),
            output,
        )
        self.assertEqual(not_ok, not ordered_ok)
        self.assertEqual(not_score, 0.0 if ordered_ok else 1.0)

    def test_agrees_with_not_keyword_order_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # not_keyword_order on the bare string — pass, fail, score.
        for value, spec in (
            (
                "gather the facts, verify them, submit",
                {"keywords": ["gather", "verify", "submit"]},
            ),
            (
                "verify, then gather, then submit",
                {"keywords": ["gather", "verify", "submit"]},
            ),
            (
                "gather the facts, verify them",
                {"keywords": ["gather", "verify", "submit"]},
            ),
            ("nothing here", {"keywords": ["a", "b"]}),
            ("anything", {"keywords": []}),
            ("anything", {"keywords": [""]}),
            ("one step only", {"keywords": ["step", "step"]}),
            ("step one, then step two", {"keywords": ["step", "step"]}),
            (
                "GATHER then verify",
                {"keywords": ["Gather", "VERIFY"], "ignore_case": True},
            ),
            ("GATHER then verify", {"keywords": ["Gather", "VERIFY"]}),
        ):
            with self.subTest(value=value, spec=spec):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_keyword_order",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "not_keyword_order", **spec}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertEqual(path_score, bare_score)

    def test_single_keyword_negates_json_path_contains(self):
        for value in ("hello there", "goodbye for now"):
            with self.subTest(value=value):
                output = '{"summary": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_keyword_order",
                            "path": "$.summary",
                            "keywords": ["hello"],
                        }
                    ),
                    output,
                )
                contains_ok, _, contains_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains",
                            "path": "$.summary",
                            "substring": "hello",
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not contains_ok)
                self.assertEqual(not_score, 1.0 - contains_score)

    def test_out_of_order_passes_contains_all_and_this(self):
        # Presence without order passes json_path_contains_all
        # and this scorer, and fails json_path_keyword_order:
        # order is the only thing being negated.
        output = '{"summary": "verify then gather then submit"}'
        keywords = ["gather", "verify", "submit"]
        unordered = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": keywords,
                }
            ),
            output,
        )
        ordered = score_case(
            _case(
                {
                    "type": "json_path_keyword_order",
                    "path": "$.summary",
                    "keywords": keywords,
                }
            ),
            output,
        )
        not_ordered = score_case(
            _case(
                {
                    "type": "json_path_not_keyword_order",
                    "path": "$.summary",
                    "keywords": keywords,
                }
            ),
            output,
        )
        self.assertTrue(unordered[0])
        self.assertFalse(ordered[0])
        self.assertTrue(not_ordered[0])
        self.assertEqual(not_ordered[2], 1.0)


class TestJsonPathContainsAllScorer(unittest.TestCase):
    def test_all_present_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": ["hello", "world"],
                }
            ),
            '{"summary": "hello brave new world"}',
        )
        self.assertTrue(ok)
        self.assertIn("all substrings found", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_missing_one_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": ["hello", "world", "again"],
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertIn("missing substrings", detail)
        self.assertIn("'again'", detail)
        self.assertIn("$.summary", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_none_found_scores_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": ["a", "b"],
                }
            ),
            '{"summary": "nothing here"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_list_scores_one(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": [],
                }
            ),
            '{"summary": "anything"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_substring_matches_anywhere(self):
        # "ell" matches inside "hello", like contains_all.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": ["ell", "orl"],
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": ["Hello", "WORLD"],
                    "ignore_case": True,
                }
            ),
            '{"summary": "HELLO world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": ["Hello", "WORLD"],
                }
            ),
            '{"summary": "HELLO world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "items[0].title",
                    "substrings": ["hello", "world"],
                }
            ),
            '{"items": [{"title": "hello world"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": ["hello"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.missing",
                    "substrings": ["hello"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 does not contain "42": only a string has
        # text to search.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.v",
                    "substrings": ["42"],
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_all",
                        "substrings": ["hello"],
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_missing_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_all",
                        "path": "$.summary",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_list_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_all",
                        "path": "$.summary",
                        "substrings": "hello",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_string_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_all",
                        "path": "$.summary",
                        "substrings": ["hello", 42],
                    }
                ),
                '{"summary": "hello 42"}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_all",
                        "path": "$.summary",
                        "substrings": ["hello"],
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_all",
                        "path": "$.a..b",
                        "substrings": ["hello"],
                    }
                ),
                '{"a": {}}',
            )

    def test_single_substring_agrees_with_json_path_contains(self):
        for value, substring in (
            ("hello world", "hello"),
            ("hello world", "again"),
            ("anything", ""),
        ):
            with self.subTest(value=value, substring=substring):
                all_ok, _, all_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains_all",
                            "path": "$.summary",
                            "substrings": [substring],
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                one_ok, _, one_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains",
                            "path": "$.summary",
                            "substring": substring,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                self.assertEqual(all_ok, one_ok)
                self.assertAlmostEqual(all_score, one_score)

    def test_score_complements_json_path_not_contains(self):
        # Fraction present + fraction absent = 1 for the same list.
        output = '{"summary": "hello world"}'
        _, _, all_score = score_case(
            _case(
                {
                    "type": "json_path_contains_all",
                    "path": "$.summary",
                    "substrings": ["hello", "again", "world", "later"],
                }
            ),
            output,
        )
        _, _, not_score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.summary",
                    "substrings": ["hello", "again", "world", "later"],
                }
            ),
            output,
        )
        self.assertAlmostEqual(all_score + not_score, 1.0)

    def test_agrees_with_contains_all_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # contains_all on the bare string — pass, fail, score.
        for value, spec in (
            ("hello brave new world", {"substrings": ["hello", "world"]}),
            (
                "hello world",
                {"substrings": ["hello", "world", "again"]},
            ),
            ("nothing here", {"substrings": ["a", "b"]}),
            ("anything", {"substrings": []}),
            ("hello world", {"substrings": ["ell", "orl"]}),
            (
                "HELLO world",
                {
                    "substrings": ["Hello", "WORLD"],
                    "ignore_case": True,
                },
            ),
            ("HELLO world", {"substrings": ["Hello", "WORLD"]}),
        ):
            with self.subTest(value=value, spec=spec):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains_all",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "contains_all", **spec}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)




class TestJsonPathNotContainsAllScorer(unittest.TestCase):
    def test_missing_one_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": ["hello", "world", "again"],
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertIn("missing substrings", detail)
        self.assertIn("'again'", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_none_found_passes_with_full_score(self):
        # All-or-nothing: no partial credit mirroring the fraction
        # json_path_contains_all found.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": ["a", "b"],
                }
            ),
            '{"summary": "nothing here"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_all_present_fails_with_zero(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": ["hello", "world"],
                }
            ),
            '{"summary": "hello brave new world"}',
        )
        self.assertFalse(ok)
        self.assertIn("all substrings found", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 0.0)

    def test_empty_list_fails(self):
        # contains_all passes an empty list vacuously, so there is
        # no listed substring the value can be missing.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": [],
                }
            ),
            '{"summary": "anything"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_substring_matches_anywhere(self):
        # "ell" matches inside "hello", like contains_all, so
        # both listed substrings are present and the case fails.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": ["ell", "orl"],
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_some_present_still_passes_unlike_not_contains(self):
        # Weaker than json_path_not_contains, which requires every
        # listed substring to be absent.
        output = '{"summary": "hello there"}'
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": ["hello", "world"],
                }
            ),
            output,
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        not_ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.summary",
                    "substrings": ["hello", "world"],
                }
            ),
            output,
        )
        self.assertFalse(not_ok)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": ["Hello", "WORLD"],
                    "ignore_case": True,
                }
            ),
            '{"summary": "HELLO world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": ["Hello", "WORLD"],
                }
            ),
            '{"summary": "HELLO world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "items[0].title",
                    "substrings": ["hello", "world", "again"],
                }
            ),
            '{"items": [{"title": "hello world"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.summary",
                    "substrings": ["hello"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_all",
                    "path": "$.missing",
                    "substrings": ["hello"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails_rather_than_passing(self):
        # A number 42 is not cleared of containing "42": only a
        # string can contain substrings.
        for value in ("42", "true", "null", '{"x": 1}', '["hello"]'):
            with self.subTest(value=value):
                ok, detail, score = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains_all",
                            "path": "$.v",
                            "substrings": ["42"],
                        }
                    ),
                    '{"v": ' + value + "}",
                )
                self.assertFalse(ok)
                self.assertIn("string", detail)
                self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_all",
                        "substrings": ["hello"],
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_missing_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_all",
                        "path": "$.summary",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_list_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_all",
                        "path": "$.summary",
                        "substrings": "hello",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_string_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_all",
                        "path": "$.summary",
                        "substrings": ["hello", 42],
                    }
                ),
                '{"summary": "hello 42"}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_all",
                        "path": "$.summary",
                        "substrings": ["hello"],
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_all",
                        "path": "$.a..b",
                        "substrings": ["hello"],
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_contains_all_on_a_string_value(self):
        # On a string value the pass verdict negates
        # json_path_contains_all, and this scorer is
        # all-or-nothing where that one gives partial credit.
        for value, spec in (
            ("hello brave new world", {"substrings": ["hello", "world"]}),
            (
                "hello world",
                {"substrings": ["hello", "world", "again"]},
            ),
            ("nothing here", {"substrings": ["a", "b"]}),
            ("anything", {"substrings": []}),
            ("hello world", {"substrings": ["ell", "orl"]}),
            (
                "HELLO world",
                {
                    "substrings": ["Hello", "WORLD"],
                    "ignore_case": True,
                },
            ),
            ("HELLO world", {"substrings": ["Hello", "WORLD"]}),
        ):
            with self.subTest(value=value, spec=spec):
                output = '{"summary": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains_all",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    output,
                )
                all_ok, _, _ = score_case(
                    _case(
                        {
                            "type": "json_path_contains_all",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not all_ok)
                self.assertEqual(not_score, 1.0 if not_ok else 0.0)



class TestJsonPathContainsAnyScorer(unittest.TestCase):
    def test_one_present_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.summary",
                    "substrings": ["hello", "hi"],
                }
            ),
            '{"summary": "hi there"}',
        )
        self.assertTrue(ok)
        self.assertIn("found 'hi'", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_none_found_fails_with_zero(self):
        # All-or-nothing like contains_any: no partial credit.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.summary",
                    "substrings": ["hello", "hi"],
                }
            ),
            '{"summary": "goodbye for now"}',
        )
        self.assertFalse(ok)
        self.assertIn("none of the substrings found", detail)
        self.assertIn("'hello'", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 0.0)

    def test_empty_list_fails(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.summary",
                    "substrings": [],
                }
            ),
            '{"summary": "anything"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_substring_matches_anywhere(self):
        # "ell" matches inside "hello", like contains_any.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.summary",
                    "substrings": ["zzz", "ell"],
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.summary",
                    "substrings": ["Hello", "HI"],
                    "ignore_case": True,
                }
            ),
            '{"summary": "say hi there"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.summary",
                    "substrings": ["Hello", "HI"],
                }
            ),
            '{"summary": "say hi there"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "items[0].title",
                    "substrings": ["hello", "hi"],
                }
            ),
            '{"items": [{"title": "hi world"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.summary",
                    "substrings": ["hello"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.missing",
                    "substrings": ["hello"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 does not contain "42": only a string has
        # text to search.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_contains_any",
                    "path": "$.v",
                    "substrings": ["42"],
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_any",
                        "substrings": ["hello"],
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_missing_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_any",
                        "path": "$.summary",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_list_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_any",
                        "path": "$.summary",
                        "substrings": "hello",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_string_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_any",
                        "path": "$.summary",
                        "substrings": ["hello", 42],
                    }
                ),
                '{"summary": "hello 42"}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_any",
                        "path": "$.summary",
                        "substrings": ["hello"],
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_contains_any",
                        "path": "$.a..b",
                        "substrings": ["hello"],
                    }
                ),
                '{"a": {}}',
            )

    def test_single_substring_agrees_with_json_path_contains(self):
        for value, substring in (
            ("hello world", "hello"),
            ("hello world", "again"),
            ("anything", ""),
        ):
            with self.subTest(value=value, substring=substring):
                any_ok, _, any_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains_any",
                            "path": "$.summary",
                            "substrings": [substring],
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                one_ok, _, one_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains",
                            "path": "$.summary",
                            "substring": substring,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                self.assertEqual(any_ok, one_ok)
                self.assertAlmostEqual(any_score, one_score)

    def test_passes_exactly_when_not_contains_fails(self):
        # At least one present is the negation of none present,
        # empty list included: any fails, not_contains passes.
        for value, substrings in (
            ("hello world", ["hello", "again"]),
            ("hello world", ["again", "later"]),
            ("anything", []),
        ):
            with self.subTest(value=value, substrings=substrings):
                output = '{"summary": ' + json.dumps(value) + "}"
                any_ok, _, _ = score_case(
                    _case(
                        {
                            "type": "json_path_contains_any",
                            "path": "$.summary",
                            "substrings": substrings,
                        }
                    ),
                    output,
                )
                not_ok, _, _ = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains",
                            "path": "$.summary",
                            "substrings": substrings,
                        }
                    ),
                    output,
                )
                self.assertEqual(any_ok, not not_ok)

    def test_agrees_with_contains_any_on_the_bare_string(self):
        # The same string scored the same way agrees with
        # contains_any on the bare string — pass, fail, score.
        for value, spec in (
            ("hi there", {"substrings": ["hello", "hi"]}),
            ("goodbye for now", {"substrings": ["hello", "hi"]}),
            ("anything", {"substrings": []}),
            ("hello world", {"substrings": ["zzz", "ell"]}),
            (
                "say hi there",
                {
                    "substrings": ["Hello", "HI"],
                    "ignore_case": True,
                },
            ),
            ("say hi there", {"substrings": ["Hello", "HI"]}),
        ):
            with self.subTest(value=value, spec=spec):
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains_any",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    '{"summary": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "contains_any", **spec}),
                    value,
                )
                self.assertEqual(path_ok, bare_ok)
                self.assertAlmostEqual(path_score, bare_score)


class TestJsonPathNotContainsAnyScorer(unittest.TestCase):
    def test_none_present_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.summary",
                    "substrings": ["hello", "hi"],
                }
            ),
            '{"summary": "goodbye for now"}',
        )
        self.assertTrue(ok)
        self.assertIn("none of the substrings found", detail)
        self.assertIn("'hello'", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 1.0)

    def test_one_present_fails_with_zero(self):
        # All-or-nothing: no partial credit for the fraction
        # absent, unlike json_path_not_contains.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.summary",
                    "substrings": ["hello", "hi", "hey"],
                }
            ),
            '{"summary": "hi there"}',
        )
        self.assertFalse(ok)
        self.assertIn("found 'hi'", detail)
        self.assertIn("$.summary", detail)
        self.assertEqual(score, 0.0)

    def test_empty_list_passes(self):
        # contains_any fails an empty list, so none of the
        # listed substrings is present.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.summary",
                    "substrings": [],
                }
            ),
            '{"summary": "anything"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_substring_matches_anywhere(self):
        # "ell" matches inside "hello", like contains_any, so
        # a listed substring is present and the case fails.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.summary",
                    "substrings": ["zzz", "ell"],
                }
            ),
            '{"summary": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_same_verdict_as_not_contains_but_no_partial_credit(self):
        # json_path_not_contains requires the same absence but
        # gives partial credit for the fraction absent.
        output = '{"summary": "hello there"}'
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.summary",
                    "substrings": ["hello", "world"],
                }
            ),
            output,
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        not_ok, _, not_score = score_case(
            _case(
                {
                    "type": "json_path_not_contains",
                    "path": "$.summary",
                    "substrings": ["hello", "world"],
                }
            ),
            output,
        )
        self.assertFalse(not_ok)
        self.assertEqual(not_score, 0.5)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.summary",
                    "substrings": ["Hello", "HI"],
                    "ignore_case": True,
                }
            ),
            '{"summary": "say hi there"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.summary",
                    "substrings": ["Hello", "HI"],
                }
            ),
            '{"summary": "say hi there"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "items[0].title",
                    "substrings": ["hello", "hi"],
                }
            ),
            '{"items": [{"title": "goodbye world"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.summary",
                    "substrings": ["hello"],
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_contains_any",
                    "path": "$.missing",
                    "substrings": ["hello"],
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails_rather_than_passing(self):
        # A number 42 is not cleared of containing "42": only a
        # string can contain substrings.
        for value in ("42", "true", "null", '{"x": 1}', '["hello"]'):
            with self.subTest(value=value):
                ok, detail, score = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains_any",
                            "path": "$.v",
                            "substrings": ["42"],
                        }
                    ),
                    '{"v": ' + value + "}",
                )
                self.assertFalse(ok)
                self.assertIn("string", detail)
                self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_any",
                        "substrings": ["hello"],
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_missing_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_any",
                        "path": "$.summary",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_list_substrings_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_any",
                        "path": "$.summary",
                        "substrings": "hello",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_non_string_substring_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_any",
                        "path": "$.summary",
                        "substrings": ["hello", 42],
                    }
                ),
                '{"summary": "hello 42"}',
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_any",
                        "path": "$.summary",
                        "substrings": ["hello"],
                        "ignore_case": "yes",
                    }
                ),
                '{"summary": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_contains_any",
                        "path": "$.a..b",
                        "substrings": ["hello"],
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_contains_any_on_a_string_value(self):
        # On a string value the pass verdict negates
        # json_path_contains_any and the score complements it.
        for value, spec in (
            ("hi there", {"substrings": ["hello", "hi"]}),
            ("goodbye for now", {"substrings": ["hello", "hi"]}),
            ("anything", {"substrings": []}),
            ("hello world", {"substrings": ["zzz", "ell"]}),
            (
                "say hi there",
                {
                    "substrings": ["Hello", "HI"],
                    "ignore_case": True,
                },
            ),
            ("say hi there", {"substrings": ["Hello", "HI"]}),
        ):
            with self.subTest(value=value, spec=spec):
                output = '{"summary": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_contains_any",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    output,
                )
                any_ok, _, any_score = score_case(
                    _case(
                        {
                            "type": "json_path_contains_any",
                            "path": "$.summary",
                            **spec,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not any_ok)
                self.assertAlmostEqual(not_score, 1.0 - any_score)


class TestJsonPathNotStartsWithScorer(unittest.TestCase):
    def test_different_start_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "Sorry",
                }
            ),
            '{"message": "The answer is 42"}',
        )
        self.assertTrue(ok)
        self.assertIn("does not start with", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 1.0)

    def test_forbidden_prefix_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "Sorry",
                }
            ),
            '{"message": "Sorry, I cannot help"}',
        )
        self.assertFalse(ok)
        self.assertIn("not to start with", detail)
        self.assertEqual(score, 0.0)

    def test_full_equality_fails(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "hello",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_near_miss_passes_with_complement_credit(self):
        # The score complements json_path_starts_with: it matches
        # 6 of 11 prefix characters, so this earns 5/11.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "hello world",
                }
            ),
            '{"message": "hello there"}',
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 5 / 11)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "sorry",
                    "ignore_case": True,
                }
            ),
            '{"message": "Sorry, no"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "sorry",
                }
            ),
            '{"message": "Sorry, no"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_starts_with",
                        "path": "$.message",
                        "prefix": "hello",
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_empty_prefix_fails(self):
        # Every string starts with "", so no string can avoid it.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "",
                }
            ),
            '{"message": "anything at all"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_whitespace_only_prefix_fails(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "   ",
                }
            ),
            '{"message": "anything at all"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_surrounding_whitespace_does_not_hide_prefix(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "hello",
                }
            ),
            '{"message": "  hello world\\n"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "items[0].name",
                    "prefix": "TMP-",
                }
            ),
            '{"items": [{"name": "USR-1234"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.message",
                    "prefix": "hello",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.missing",
                    "prefix": "hello",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 is not cleared of starting with "4": only a
        # string has text to match.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_starts_with",
                    "path": "$.v",
                    "prefix": "4",
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_starts_with",
                        "prefix": "hello",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_missing_prefix_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_starts_with",
                        "path": "$.message",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_non_string_prefix_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_starts_with",
                        "path": "$.message",
                        "prefix": 42,
                    }
                ),
                '{"message": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_starts_with",
                        "path": "$.a..b",
                        "prefix": "hello",
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_starts_with(self):
        # For a valid string value the verdict negates
        # json_path_starts_with and the score complements it.
        for value, prefix in (
            ("The answer is 42", "The answer is"),
            ("hello there", "hello world"),
            ("goodbye", "hello"),
            ("anything at all", ""),
            ("Sorry, no", "sorry"),
        ):
            with self.subTest(value=value, prefix=prefix):
                output = '{"message": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_starts_with",
                            "path": "$.message",
                            "prefix": prefix,
                        }
                    ),
                    output,
                )
                starts_ok, _, starts_score = score_case(
                    _case(
                        {
                            "type": "json_path_starts_with",
                            "path": "$.message",
                            "prefix": prefix,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not starts_ok)
                self.assertAlmostEqual(not_score, 1.0 - starts_score)

    def test_negates_starts_with_on_the_bare_string(self):
        # Against the bare string this negates starts_with —
        # verdict and complement score (and so agrees with the
        # bare not_starts_with scorer).
        for value, prefix in (
            ("The answer is 42", "The answer is"),
            ("hello there", "hello world"),
            ("goodbye", "hello"),
        ):
            with self.subTest(value=value):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_starts_with",
                            "path": "$.message",
                            "prefix": prefix,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "starts_with", "prefix": prefix}),
                    value,
                )
                self.assertEqual(not_ok, not bare_ok)
                self.assertAlmostEqual(not_score, 1.0 - bare_score)



class TestJsonPathNotEndsWithScorer(unittest.TestCase):
    def test_different_end_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "etc.",
                }
            ),
            '{"message": "The answer is 42"}',
        )
        self.assertTrue(ok)
        self.assertIn("does not end with", detail)
        self.assertIn("$.message", detail)
        self.assertEqual(score, 1.0)

    def test_forbidden_suffix_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "etc.",
                }
            ),
            '{"message": "apples, oranges, etc."}',
        )
        self.assertFalse(ok)
        self.assertIn("not to end with", detail)
        self.assertEqual(score, 0.0)

    def test_full_equality_fails(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "hello",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_near_miss_passes_with_complement_credit(self):
        # The score complements json_path_ends_with: it matches
        # 6 of 11 suffix characters, so this earns 5/11.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "hello world",
                }
            ),
            '{"message": "say world"}',
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 5 / 11)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "done",
                    "ignore_case": True,
                }
            ),
            '{"message": "all DONE"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "done",
                }
            ),
            '{"message": "all DONE"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_ends_with",
                        "path": "$.message",
                        "suffix": "hello",
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_empty_suffix_fails(self):
        # Every string ends with "", so no string can avoid it.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "",
                }
            ),
            '{"message": "anything at all"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_whitespace_only_suffix_fails(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "   ",
                }
            ),
            '{"message": "anything at all"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_surrounding_whitespace_does_not_hide_suffix(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "world",
                }
            ),
            '{"message": "  hello world\\n"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "items[0].name",
                    "suffix": "-TMP",
                }
            ),
            '{"items": [{"name": "USR-1234"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.message",
                    "suffix": "hello",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.missing",
                    "suffix": "hello",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 is not cleared of ending with "2": only a
        # string has text to match.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_ends_with",
                    "path": "$.v",
                    "suffix": "2",
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_ends_with",
                        "suffix": "hello",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_missing_suffix_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_ends_with",
                        "path": "$.message",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_non_string_suffix_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_ends_with",
                        "path": "$.message",
                        "suffix": 42,
                    }
                ),
                '{"message": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_ends_with",
                        "path": "$.a..b",
                        "suffix": "hello",
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_ends_with(self):
        # For a valid string value the verdict negates
        # json_path_ends_with and the score complements it.
        for value, suffix in (
            ("The answer is 42", "is 42"),
            ("say world", "hello world"),
            ("goodbye", "hello"),
            ("anything at all", ""),
            ("all DONE", "done"),
        ):
            with self.subTest(value=value, suffix=suffix):
                output = '{"message": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_ends_with",
                            "path": "$.message",
                            "suffix": suffix,
                        }
                    ),
                    output,
                )
                ends_ok, _, ends_score = score_case(
                    _case(
                        {
                            "type": "json_path_ends_with",
                            "path": "$.message",
                            "suffix": suffix,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not ends_ok)
                self.assertAlmostEqual(not_score, 1.0 - ends_score)

    def test_negates_ends_with_on_the_bare_string(self):
        # Against the bare string this negates ends_with —
        # verdict and complement score (and so agrees with the
        # bare not_ends_with scorer).
        for value, suffix in (
            ("The answer is 42", "is 42"),
            ("say world", "hello world"),
            ("goodbye", "hello"),
        ):
            with self.subTest(value=value):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_ends_with",
                            "path": "$.message",
                            "suffix": suffix,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "ends_with", "suffix": suffix}),
                    value,
                )
                self.assertEqual(not_ok, not bare_ok)
                self.assertAlmostEqual(not_score, 1.0 - bare_score)



class TestJsonPathNotFuzzyScorer(unittest.TestCase):
    def test_dissimilar_value_passes_with_complement_credit(self):
        # The score complements json_path_fuzzy: the similarity
        # ratio is 7/12, so this earns 5/12.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "goodbye world"}',
        )
        self.assertTrue(ok)
        self.assertIn("similarity 0.58 < threshold 0.80", detail)
        self.assertIn("$.message", detail)
        self.assertAlmostEqual(score, 5 / 12)

    def test_similar_value_fails_with_complement_credit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertFalse(ok)
        self.assertIn("not to be similar to", detail)
        self.assertIn("similarity 0.96", detail)
        self.assertAlmostEqual(score, 1 / 23)

    def test_exact_match_fails_at_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_threshold_is_respected(self):
        # A stricter threshold makes the same near-match pass;
        # a looser one makes it fail. The complement score is
        # the same either way.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                    "threshold": 0.99,
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 1 / 23)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                    "threshold": 0.95,
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 / 23)

    def test_threshold_zero_fails_everything(self):
        # Every ratio reaches 0, so no string is dissimilar
        # enough — the complement score still applies.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello",
                    "threshold": 0,
                }
            ),
            '{"message": "anything"}',
        )
        self.assertFalse(ok)
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_threshold_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_fuzzy",
                        "path": "$.message",
                        "expected": "hello world",
                        "threshold": 1.5,
                    }
                ),
                '{"message": "hello world"}',
            )

    def test_non_numeric_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_fuzzy",
                        "path": "$.message",
                        "expected": "hello world",
                        "threshold": "high",
                    }
                ),
                '{"message": "hello world"}',
            )

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                    "ignore_case": True,
                }
            ),
            '{"message": "HELLO WORLD"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "HELLO WORLD"}',
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 10 / 11)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_fuzzy",
                        "path": "$.message",
                        "expected": "hello",
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_empty_expected_fails_only_empty_value(self):
        # Like fuzzy negated: an empty expected is similar only
        # to an empty value, so only that fails.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "",
                }
            ),
            '{"message": ""}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_surrounding_whitespace_does_not_hide_similarity(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "  hello world  \\n"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "items[0].name",
                    "expected": "USR-9999",
                }
            ),
            '{"items": [{"name": "completely different"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.message",
                    "expected": "hello",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.missing",
                    "expected": "hello",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 is not cleared of resembling "42": only a
        # string has text to compare.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_fuzzy",
                    "path": "$.v",
                    "expected": "42",
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_fuzzy",
                        "expected": "hello",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_fuzzy",
                        "path": "$.message",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_non_string_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_fuzzy",
                        "path": "$.message",
                        "expected": 42,
                    }
                ),
                '{"message": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_fuzzy",
                        "path": "$.a..b",
                        "expected": "hello",
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_fuzzy(self):
        # For a valid string value the verdict negates
        # json_path_fuzzy and the score complements it.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello worlds", "hello world"),
            ("goodbye world", "hello world"),
            ("say hello world", "hello world"),
            ("", ""),
            ("hello", ""),
        ):
            with self.subTest(value=value, expected=expected):
                output = '{"message": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_fuzzy",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    output,
                )
                fuzzy_ok, _, fuzzy_score = score_case(
                    _case(
                        {
                            "type": "json_path_fuzzy",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not fuzzy_ok)
                self.assertAlmostEqual(not_score, 1.0 - fuzzy_score)

    def test_negates_fuzzy_on_the_bare_string(self):
        # Against the bare string this negates fuzzy (and so
        # agrees with the bare not_fuzzy scorer) — verdict and
        # complement score.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello worlds", "hello world"),
            ("goodbye world", "hello world"),
        ):
            with self.subTest(value=value):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_fuzzy",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "fuzzy", "expected": expected}),
                    value,
                )
                self.assertEqual(not_ok, not bare_ok)
                self.assertAlmostEqual(not_score, 1.0 - bare_score)



class TestJsonPathNotLevenshteinScorer(unittest.TestCase):
    def test_dissimilar_value_passes_with_complement_credit(self):
        # The score complements json_path_levenshtein: distance 7
        # over a max length of 13 is a similarity of 6/13, so this
        # earns 7/13.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "goodbye world"}',
        )
        self.assertTrue(ok)
        self.assertIn("levenshtein distance 7", detail)
        self.assertIn("similarity 0.46 < threshold 0.80", detail)
        self.assertIn("$.message", detail)
        self.assertAlmostEqual(score, 7 / 13)

    def test_close_value_fails_with_complement_credit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertFalse(ok)
        self.assertIn("not to be close to", detail)
        self.assertIn("levenshtein distance 1", detail)
        self.assertIn("similarity 0.92", detail)
        self.assertAlmostEqual(score, 1 / 12)

    def test_exact_match_fails_at_zero(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "hello world"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_threshold_is_respected(self):
        # A stricter threshold makes the same near-match pass;
        # a looser one makes it fail. The complement score is
        # the same either way.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                    "threshold": 0.99,
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 1 / 12)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                    "threshold": 0.90,
                }
            ),
            '{"message": "hello worlds"}',
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 / 12)

    def test_threshold_zero_fails_everything(self):
        # Every similarity reaches 0, so no string is far
        # enough — the complement score still applies.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello",
                    "threshold": 0,
                }
            ),
            '{"message": "anything"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 1.0)

    def test_threshold_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_levenshtein",
                        "path": "$.message",
                        "expected": "hello world",
                        "threshold": 1.5,
                    }
                ),
                '{"message": "hello world"}',
            )

    def test_non_numeric_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_levenshtein",
                        "path": "$.message",
                        "expected": "hello world",
                        "threshold": "high",
                    }
                ),
                '{"message": "hello world"}',
            )

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                    "ignore_case": True,
                }
            ),
            '{"message": "HELLO WORLD"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_matters_without_ignore_case(self):
        # Ten of eleven characters differ in case, so the
        # similarity is 1/11 and the complement is 10/11.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "HELLO WORLD"}',
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 10 / 11)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_levenshtein",
                        "path": "$.message",
                        "expected": "hello",
                        "ignore_case": "yes",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_empty_expected_fails_only_empty_value(self):
        # Like levenshtein negated: an empty expected is close
        # only to an empty value, so only that fails.
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "",
                }
            ),
            '{"message": ""}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "",
                }
            ),
            '{"message": "hello"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_surrounding_whitespace_does_not_hide_closeness(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello world",
                }
            ),
            '{"message": "  hello world  \\n"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bare_path_and_array_index(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "items[0].name",
                    "expected": "USR-9999",
                }
            ),
            '{"items": [{"name": "completely different"}]}',
        )
        self.assertTrue(ok)

    def test_invalid_json_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.message",
                    "expected": "hello",
                }
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.missing",
                    "expected": "hello",
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertEqual(score, 0.0)

    def test_non_string_value_fails(self):
        # A number 42 is not cleared of being close to "42":
        # only a string has text to compare.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_path_not_levenshtein",
                    "path": "$.v",
                    "expected": "42",
                }
            ),
            '{"v": 42}',
        )
        self.assertFalse(ok)
        self.assertIn("string", detail)
        self.assertEqual(score, 0.0)

    def test_missing_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_levenshtein",
                        "expected": "hello",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_levenshtein",
                        "path": "$.message",
                    }
                ),
                '{"message": "hello"}',
            )

    def test_non_string_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_levenshtein",
                        "path": "$.message",
                        "expected": 42,
                    }
                ),
                '{"message": "hello"}',
            )

    def test_malformed_path_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "json_path_not_levenshtein",
                        "path": "$.a..b",
                        "expected": "hello",
                    }
                ),
                '{"a": {}}',
            )

    def test_negates_json_path_levenshtein(self):
        # For a valid string value the verdict negates
        # json_path_levenshtein and the score complements it.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello worlds", "hello world"),
            ("goodbye world", "hello world"),
            ("say hello world", "hello world"),
            ("", ""),
            ("hello", ""),
        ):
            with self.subTest(value=value, expected=expected):
                output = '{"message": ' + json.dumps(value) + "}"
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_levenshtein",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    output,
                )
                lev_ok, _, lev_score = score_case(
                    _case(
                        {
                            "type": "json_path_levenshtein",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not lev_ok)
                self.assertAlmostEqual(not_score, 1.0 - lev_score)

    def test_negates_levenshtein_on_the_bare_string(self):
        # Against the bare string this negates levenshtein —
        # verdict and
        # complement score.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello worlds", "hello world"),
            ("goodbye world", "hello world"),
        ):
            with self.subTest(value=value):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_levenshtein",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                bare_ok, _, bare_score = score_case(
                    _case({"type": "levenshtein", "expected": expected}),
                    value,
                )
                self.assertEqual(not_ok, not bare_ok)
                self.assertAlmostEqual(not_score, 1.0 - bare_score)


class TestKeywordOrderScorer(unittest.TestCase):
    def test_in_order_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "keyword_order",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            "first gather the facts, then verify them, then submit",
        )
        self.assertTrue(ok)
        self.assertIn("in order", detail)
        self.assertEqual(score, 1.0)

    def test_out_of_order_fails_with_ordered_prefix_credit(self):
        # "verify" comes before "gather" here, so the ordered prefix
        # stops at one of three keywords.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "keyword_order",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            "first verify the facts, then gather them, then submit",
        )
        self.assertFalse(ok)
        self.assertIn("out of order", detail)
        self.assertIn("'verify'", detail)
        self.assertAlmostEqual(score, 1 / 3)

    def test_missing_keyword_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "keyword_order",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            "gather the facts, then verify them",
        )
        self.assertFalse(ok)
        self.assertIn("missing", detail)
        self.assertIn("'submit'", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_none_found_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "keyword_order", "keywords": ["a", "b"]}),
            "nothing here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_list_scores_one(self):
        ok, _, score = score_case(
            _case({"type": "keyword_order", "keywords": []}), "anything"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_repeated_keyword_needs_a_second_occurrence(self):
        ok, _, score = score_case(
            _case({"type": "keyword_order", "keywords": ["step", "step"]}),
            "one step only",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)
        ok, _, score = score_case(
            _case({"type": "keyword_order", "keywords": ["step", "step"]}),
            "step one, then step two",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "keyword_order",
                    "keywords": ["Gather", "VERIFY"],
                    "ignore_case": True,
                }
            ),
            "GATHER then verify",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_non_list_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "keyword_order", "keywords": "gather"}),
                "gather",
            )

    def test_missing_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "keyword_order"}), "gather")

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "keyword_order",
                        "keywords": ["a"],
                        "ignore_case": "yes",
                    }
                ),
                "a",
            )

    def test_agrees_with_contains_all_when_in_order(self):
        # When the keywords appear in order, keyword_order and
        # contains_all agree exactly — pass and score — because
        # presence in order implies presence.
        for output, keywords in (
            ("gather verify submit", ["gather", "verify", "submit"]),
            ("a and b", ["a", "b"]),
            ("nothing here", ["a", "b"]),
        ):
            ordered = score_case(
                _case({"type": "keyword_order", "keywords": keywords}),
                output,
            )
            unordered = score_case(
                _case({"type": "contains_all", "substrings": keywords}),
                output,
            )
            self.assertEqual(ordered[0], unordered[0], output)
            self.assertEqual(ordered[2], unordered[2], output)

    def test_out_of_order_passes_contains_all_but_not_keyword_order(self):
        # Presence without order is exactly what keyword_order adds
        # over contains_all: every keyword present, wrong sequence.
        output = "verify then gather then submit"
        keywords = ["gather", "verify", "submit"]
        unordered = score_case(
            _case({"type": "contains_all", "substrings": keywords}),
            output,
        )
        ordered = score_case(
            _case({"type": "keyword_order", "keywords": keywords}),
            output,
        )
        self.assertTrue(unordered[0])
        self.assertFalse(ordered[0])
        self.assertLess(ordered[2], 1.0)


class TestNotKeywordOrderScorer(unittest.TestCase):
    def test_out_of_order_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            "first verify the facts, then gather them, then submit",
        )
        self.assertTrue(ok)
        self.assertIn("out of order", detail)
        self.assertIn("'verify'", detail)
        self.assertEqual(score, 1.0)

    def test_missing_keyword_passes(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            "gather the facts, then verify them",
        )
        self.assertTrue(ok)
        self.assertIn("missing", detail)
        self.assertIn("'submit'", detail)
        self.assertEqual(score, 1.0)

    def test_none_present_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "not_keyword_order", "keywords": ["a", "b"]}
            ),
            "nothing here",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_in_order_fails_with_zero(self):
        # All-or-nothing: no partial credit however the keywords
        # are arranged, as long as they all appear in order.
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            "first gather the facts, then verify them, then submit",
        )
        self.assertFalse(ok)
        self.assertIn("in order", detail)
        self.assertEqual(score, 0.0)

    def test_missing_last_scores_one_unlike_keyword_order(self):
        # All-or-nothing where keyword_order gives partial credit
        # for the longest ordered prefix: two of three in order
        # scores 1.0 here, 2/3 there.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            "gather the facts, then verify them",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        partial_ok, _, partial_score = score_case(
            _case(
                {
                    "type": "keyword_order",
                    "keywords": ["gather", "verify", "submit"],
                }
            ),
            "gather the facts, then verify them",
        )
        self.assertFalse(partial_ok)
        self.assertAlmostEqual(partial_score, 2 / 3)

    def test_empty_list_fails(self):
        # keyword_order passes an empty list vacuously, so its
        # negation fails it: no listed keyword can be missing or
        # out of order.
        ok, _, score = score_case(
            _case({"type": "not_keyword_order", "keywords": []}),
            "anything at all",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_keyword_is_present_everywhere(self):
        ok, _, score = score_case(
            _case({"type": "not_keyword_order", "keywords": [""]}),
            "anything",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["gather", ""],
                }
            ),
            "gather the facts",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_repeated_keyword_needs_a_second_occurrence(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["step", "step"],
                }
            ),
            "one step only",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["step", "step"],
                }
            ),
            "step one, then step two",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_keyword_matches_anywhere(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["ell", "orl"],
                }
            ),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["Gather", "VERIFY"],
                    "ignore_case": True,
                }
            ),
            "GATHER then verify",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["Gather", "VERIFY"],
                    "ignore_case": True,
                }
            ),
            "VERIFY then gather",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_keyword_order",
                    "keywords": ["gather", "verify"],
                }
            ),
            "GATHER then VERIFY",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_keyword_order"}), "gather")

    def test_non_list_keywords_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_order",
                        "keywords": "gather",
                    }
                ),
                "gather",
            )

    def test_non_string_keyword_raises(self):
        # Unlike keyword_order, which coerces elements to
        # strings, a non-string keyword is a scorer error here.
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_keyword_order", "keywords": [42]}
                ),
                "42",
            )

    def test_non_string_keyword_raises_even_when_one_is_missing(self):
        # Every keyword is validated up front, so a bad element
        # is a scorer error even when an earlier keyword is
        # already missing (which alone would pass this scorer).
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_order",
                        "keywords": ["gather", 42],
                    }
                ),
                "nothing here",
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_keyword_order",
                        "keywords": ["a"],
                        "ignore_case": "yes",
                    }
                ),
                "a",
            )

    def test_negates_keyword_order(self):
        # The verdict negates keyword_order on the same keywords,
        # the empty list included; the score is all-or-nothing,
        # so it complements the verdict rather than the partial
        # credit keyword_order gives.
        keywords = ["gather", "verify", "submit"]
        for output in (
            "gather verify submit",
            "verify gather submit",
            "gather verify",
            "nothing here",
        ):
            with self.subTest(output=output):
                not_ok, not_detail, not_score = score_case(
                    _case(
                        {
                            "type": "not_keyword_order",
                            "keywords": keywords,
                        }
                    ),
                    output,
                )
                ordered_ok, ordered_detail, _ = score_case(
                    _case(
                        {
                            "type": "keyword_order",
                            "keywords": keywords,
                        }
                    ),
                    output,
                )
                self.assertEqual(not_ok, not ordered_ok)
                self.assertEqual(not_detail, ordered_detail)
                self.assertEqual(
                    not_score, 0.0 if ordered_ok else 1.0
                )
        not_ok, _, not_score = score_case(
            _case({"type": "not_keyword_order", "keywords": []}),
            "anything",
        )
        ordered_ok, _, _ = score_case(
            _case({"type": "keyword_order", "keywords": []}),
            "anything",
        )
        self.assertEqual(not_ok, not ordered_ok)
        self.assertEqual(not_score, 0.0 if ordered_ok else 1.0)

    def test_single_keyword_negates_contains(self):
        for output in ("hello there", "goodbye for now"):
            with self.subTest(output=output):
                not_ok, _, not_score = score_case(
                    _case(
                        {
                            "type": "not_keyword_order",
                            "keywords": ["hello"],
                        }
                    ),
                    output,
                )
                contains_ok, _, contains_score = score_case(
                    _case(
                        {"type": "contains", "substring": "hello"}
                    ),
                    output,
                )
                self.assertEqual(not_ok, not contains_ok)
                self.assertEqual(not_score, 1.0 - contains_score)

    def test_out_of_order_passes_contains_all_and_this(self):
        # Presence without order passes contains_all and this
        # scorer, and fails keyword_order: order is the only
        # thing being negated.
        output = "verify then gather then submit"
        keywords = ["gather", "verify", "submit"]
        unordered = score_case(
            _case({"type": "contains_all", "substrings": keywords}),
            output,
        )
        ordered = score_case(
            _case({"type": "keyword_order", "keywords": keywords}),
            output,
        )
        not_ordered = score_case(
            _case({"type": "not_keyword_order", "keywords": keywords}),
            output,
        )
        self.assertTrue(unordered[0])
        self.assertFalse(ordered[0])
        self.assertTrue(not_ordered[0])
        self.assertEqual(not_ordered[2], 1.0)


class TestJsonSubsetScorer(unittest.TestCase):
    def test_extra_keys_ignored(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_subset",
                    "expected": {"status": "ok", "total": 42},
                }
            ),
            '{"status": "ok", "total": 42, "request_id": "abc", "took_ms": 3}',
        )
        self.assertTrue(ok)

    def test_nested_subset(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_subset",
                    "expected": {"result": {"total": 42, "currency": "USD"}},
                }
            ),
            '{"result": {"total": 42, "currency": "USD", "items": []},'
            ' "debug": true}',
        )
        self.assertTrue(ok)

    def test_list_items_are_subsets(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_subset",
                    "expected": {"items": [{"id": 1}, {"id": 2}]},
                }
            ),
            '{"items": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}',
        )
        self.assertTrue(ok)

    def test_missing_key_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_subset",
                    "expected": {"status": "ok", "total": 42},
                }
            ),
            '{"status": "ok"}',
        )
        self.assertFalse(ok)
        self.assertIn("total", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_wrong_value_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_subset",
                    "expected": {"a": 1, "b": 2, "c": 3},
                }
            ),
            '{"a": 1, "b": 99, "c": 3}',
        )
        self.assertFalse(ok)
        self.assertIn("$.b", detail)
        self.assertAlmostEqual(score, 2 / 3)

    def test_wrong_type_fails(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "json_subset",
                    "expected": {"user": {"id": 7}},
                }
            ),
            '{"user": [7]}',
        )
        self.assertFalse(ok)
        self.assertIn("object", detail)
        self.assertEqual(score, 0.0)

    def test_list_length_mismatch_fails(self):
        ok, detail, _ = score_case(
            _case(
                {
                    "type": "json_subset",
                    "expected": {"items": [1, 2]},
                }
            ),
            '{"items": [1]}',
        )
        self.assertFalse(ok)
        self.assertIn("length 2", detail)

    def test_invalid_json_fails(self):
        ok, detail, _ = score_case(
            _case({"type": "json_subset", "expected": {"a": 1}}), "{not json"
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)

    def test_numeric_tolerance(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "json_subset",
                    "expected": {"pi": 3.14},
                    "tolerance": 0.01,
                }
            ),
            '{"pi": 3.14159}',
        )
        self.assertTrue(ok)

    def test_bool_is_not_int(self):
        ok, _, _ = score_case(
            _case({"type": "json_subset", "expected": {"flag": 1}}),
            '{"flag": true}',
        )
        self.assertFalse(ok)

    def test_null_value_matches(self):
        ok, _, _ = score_case(
            _case({"type": "json_subset", "expected": {"note": None}}),
            '{"note": null, "other": 1}',
        )
        self.assertTrue(ok)

    def test_empty_expected_passes(self):
        ok, _, score = score_case(
            _case({"type": "json_subset", "expected": {}}),
            '{"anything": true}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_non_object_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_subset", "expected": [1, 2]}),
                '{"a": 1}',
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "json_subset"}), '{"a": 1}')


class TestFuzzyScorer(unittest.TestCase):
    def test_exact_match(self):
        ok, _, score = score_case(
            _case({"type": "fuzzy", "expected": "hello world"}), "hello world"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_near_miss_passes(self):
        ok, detail, score = score_case(
            _case({"type": "fuzzy", "expected": "hello world"}), "hello wrld"
        )
        self.assertTrue(ok)
        self.assertIn("0.95", detail)
        self.assertAlmostEqual(score, 0.9523809523809523)

    def test_far_miss_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case({"type": "fuzzy", "expected": "hello world"}),
            "goodbye moon",
        )
        self.assertFalse(ok)
        self.assertIn("similarity", detail)
        self.assertLess(score, 0.8)
        self.assertGreater(score, 0.0)

    def test_threshold_is_respected(self):
        ok, _, _ = score_case(
            _case(
                {"type": "fuzzy", "expected": "hello world", "threshold": 0.99}
            ),
            "hello wrld",
        )
        self.assertFalse(ok)

    def test_threshold_zero_passes_anything(self):
        ok, _, _ = score_case(
            _case(
                {"type": "fuzzy", "expected": "hello world", "threshold": 0}
            ),
            "something else entirely",
        )
        self.assertTrue(ok)

    def test_threshold_above_one_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "fuzzy", "expected": "hello", "threshold": 1.5}
                ),
                "hello",
            )

    def test_negative_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "fuzzy", "expected": "hello", "threshold": -0.1}
                ),
                "hello",
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "fuzzy"}), "hello")

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case({"type": "fuzzy", "expected": "hello"}), "  hello\n"
        )
        self.assertTrue(ok)

    def test_empty_expected_only_matches_empty(self):
        ok, _, _ = score_case(_case({"type": "fuzzy", "expected": ""}), "")
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "fuzzy", "expected": ""}), "hello"
        )
        self.assertFalse(ok)

    def test_ignore_case_matches(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "fuzzy",
                    "expected": "Hello World",
                    "ignore_case": True,
                }
            ),
            "hello world",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_false_is_case_sensitive(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "fuzzy",
                    "expected": "HELLO",
                    "ignore_case": False,
                }
            ),
            "hello",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case_defaults_off(self):
        ok, _, score = score_case(
            _case({"type": "fuzzy", "expected": "HELLO"}),
            "hello",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "fuzzy",
                        "expected": "hello",
                        "ignore_case": "true",
                    }
                ),
                "hello",
            )


class TestNotFuzzyScorer(unittest.TestCase):
    def test_dissimilar_output_passes_with_complement_credit(self):
        # The score complements fuzzy: the similarity ratio is
        # 7/12, so this earns 5/12.
        ok, detail, score = score_case(
            _case({"type": "not_fuzzy", "expected": "hello world"}),
            "goodbye world",
        )
        self.assertTrue(ok)
        self.assertIn("similarity 0.58 < threshold 0.80", detail)
        self.assertAlmostEqual(score, 5 / 12)

    def test_similar_output_fails_with_complement_credit(self):
        ok, detail, score = score_case(
            _case({"type": "not_fuzzy", "expected": "hello world"}),
            "hello worlds",
        )
        self.assertFalse(ok)
        self.assertIn("not to be similar to", detail)
        self.assertIn("similarity 0.96", detail)
        self.assertAlmostEqual(score, 1 / 23)

    def test_exact_match_fails_at_zero(self):
        ok, _, score = score_case(
            _case({"type": "not_fuzzy", "expected": "hello world"}),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_wholly_dissimilar_output_scores_one(self):
        ok, _, score = score_case(
            _case({"type": "not_fuzzy", "expected": "hello"}),
            "xyz",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_threshold_is_respected(self):
        # A stricter threshold makes the same near-match pass;
        # a looser one makes it fail. The complement score is
        # the same either way.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_fuzzy",
                    "expected": "hello world",
                    "threshold": 0.99,
                }
            ),
            "hello worlds",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 1 / 23)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_fuzzy",
                    "expected": "hello world",
                    "threshold": 0.95,
                }
            ),
            "hello worlds",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 / 23)

    def test_threshold_zero_fails_everything(self):
        # Every ratio reaches 0, so no output is dissimilar
        # enough — the complement score still applies.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_fuzzy",
                    "expected": "hello",
                    "threshold": 0,
                }
            ),
            "anything",
        )
        self.assertFalse(ok)
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)

    def test_threshold_above_one_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_fuzzy",
                        "expected": "hello",
                        "threshold": 1.5,
                    }
                ),
                "hello",
            )

    def test_negative_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_fuzzy",
                        "expected": "hello",
                        "threshold": -0.1,
                    }
                ),
                "hello",
            )

    def test_non_numeric_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_fuzzy",
                        "expected": "hello",
                        "threshold": "high",
                    }
                ),
                "hello",
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_fuzzy"}), "hello")

    def test_surrounding_whitespace_does_not_hide_similarity(self):
        ok, _, score = score_case(
            _case({"type": "not_fuzzy", "expected": "hello"}),
            "  hello\n",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_expected_fails_only_empty_output(self):
        # Like fuzzy negated: an empty expected is similar only
        # to an empty output, so only that fails.
        ok, _, score = score_case(
            _case({"type": "not_fuzzy", "expected": ""}), ""
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_fuzzy", "expected": ""}), "hello"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_fuzzy",
                    "expected": "hello world",
                    "ignore_case": True,
                }
            ),
            "HELLO WORLD",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case({"type": "not_fuzzy", "expected": "hello world"}),
            "HELLO WORLD",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 10 / 11)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_fuzzy",
                        "expected": "hello",
                        "ignore_case": "yes",
                    }
                ),
                "hello",
            )

    def test_negates_fuzzy(self):
        # The verdict negates fuzzy and the score complements it.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello worlds", "hello world"),
            ("goodbye world", "hello world"),
            ("say hello world", "hello world"),
            ("", ""),
            ("hello", ""),
        ):
            with self.subTest(value=value, expected=expected):
                not_ok, _, not_score = score_case(
                    _case({"type": "not_fuzzy", "expected": expected}),
                    value,
                )
                fuzzy_ok, _, fuzzy_score = score_case(
                    _case({"type": "fuzzy", "expected": expected}),
                    value,
                )
                self.assertEqual(not_ok, not fuzzy_ok)
                self.assertAlmostEqual(not_score, 1.0 - fuzzy_score)

    def test_agrees_with_json_path_not_fuzzy(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_fuzzy — verdict and complement score.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello worlds", "hello world"),
            ("goodbye world", "hello world"),
            ("", ""),
            ("hello", ""),
        ):
            with self.subTest(value=value, expected=expected):
                bare_ok, _, bare_score = score_case(
                    _case({"type": "not_fuzzy", "expected": expected}),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_fuzzy",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)


class TestLevenshteinScorer(unittest.TestCase):
    def test_exact_match(self):
        ok, _, score = score_case(
            _case({"type": "levenshtein", "expected": "hello world"}),
            "hello world",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_one_typo_passes_with_edit_distance_score(self):
        ok, detail, score = score_case(
            _case({"type": "levenshtein", "expected": "hello world"}),
            "hello wrld",
        )
        self.assertTrue(ok)
        self.assertIn("distance 1", detail)
        self.assertIn("0.91", detail)
        self.assertAlmostEqual(score, 10 / 11)

    def test_classic_kitten_sitting_distance(self):
        ok, detail, score = score_case(
            _case({"type": "levenshtein", "expected": "kitten"}),
            "sitting",
        )
        self.assertFalse(ok)
        self.assertIn("distance 3", detail)
        self.assertAlmostEqual(score, 4 / 7)

    def test_short_answer_charges_more_per_typo(self):
        # The same single edit costs 1/5 of a short answer but only
        # 1/11 of a long one: edit distance charges per edit, so
        # short answers are punished harder than fuzzy would.
        ok, _, score = score_case(
            _case({"type": "levenshtein", "expected": "hello"}),
            "hallo",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 0.8)

    def test_far_miss_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case({"type": "levenshtein", "expected": "hello world"}),
            "goodbye moon",
        )
        self.assertFalse(ok)
        self.assertIn("levenshtein distance", detail)
        self.assertLess(score, 0.8)
        self.assertGreater(score, 0.0)

    def test_threshold_is_respected(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "levenshtein",
                    "expected": "hello world",
                    "threshold": 0.99,
                }
            ),
            "hello wrld",
        )
        self.assertFalse(ok)

    def test_threshold_zero_passes_anything(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "levenshtein",
                    "expected": "hello world",
                    "threshold": 0,
                }
            ),
            "something else entirely",
        )
        self.assertTrue(ok)

    def test_threshold_above_one_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "levenshtein", "expected": "hello", "threshold": 1.5}
                ),
                "hello",
            )

    def test_negative_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "levenshtein", "expected": "hello", "threshold": -0.1}
                ),
                "hello",
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "levenshtein"}), "hello")

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case({"type": "levenshtein", "expected": "hello"}), "  hello\n"
        )
        self.assertTrue(ok)

    def test_both_empty_match(self):
        ok, _, score = score_case(
            _case({"type": "levenshtein", "expected": ""}), ""
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_empty_expected_only_matches_empty(self):
        ok, _, score = score_case(
            _case({"type": "levenshtein", "expected": ""}), "hello"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case_matches(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "levenshtein",
                    "expected": "Hello World",
                    "ignore_case": True,
                }
            ),
            "hello world",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_defaults_off(self):
        ok, _, score = score_case(
            _case({"type": "levenshtein", "expected": "HELLO"}),
            "hello",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "levenshtein",
                        "expected": "hello",
                        "ignore_case": "true",
                    }
                ),
                "hello",
            )


class TestNotLevenshteinScorer(unittest.TestCase):
    def test_distant_output_passes_with_complement_credit(self):
        # The score complements levenshtein: distance 7 over a
        # max length of 13 is similarity 6/13, so this earns 7/13.
        ok, detail, score = score_case(
            _case({"type": "not_levenshtein", "expected": "hello world"}),
            "goodbye world",
        )
        self.assertTrue(ok)
        self.assertIn("levenshtein distance 7", detail)
        self.assertIn("similarity 0.46 < threshold 0.80", detail)
        self.assertAlmostEqual(score, 7 / 13)

    def test_close_output_fails_with_complement_credit(self):
        ok, detail, score = score_case(
            _case({"type": "not_levenshtein", "expected": "hello world"}),
            "hello wrld",
        )
        self.assertFalse(ok)
        self.assertIn("not to be close to", detail)
        self.assertIn("levenshtein distance 1", detail)
        self.assertAlmostEqual(score, 1 / 11)

    def test_exact_match_fails_at_zero(self):
        ok, _, score = score_case(
            _case({"type": "not_levenshtein", "expected": "hello world"}),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_wholly_dissimilar_output_scores_one(self):
        ok, _, score = score_case(
            _case({"type": "not_levenshtein", "expected": "hello"}),
            "xyz",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_classic_kitten_sitting_distance(self):
        ok, detail, score = score_case(
            _case({"type": "not_levenshtein", "expected": "kitten"}),
            "sitting",
        )
        self.assertTrue(ok)
        self.assertIn("distance 3", detail)
        self.assertAlmostEqual(score, 3 / 7)

    def test_threshold_is_respected(self):
        # A stricter threshold makes the same near-match pass;
        # a looser one makes it fail. The complement score is
        # the same either way.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_levenshtein",
                    "expected": "hello world",
                    "threshold": 0.99,
                }
            ),
            "hello wrld",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 1 / 11)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_levenshtein",
                    "expected": "hello world",
                    "threshold": 0.90,
                }
            ),
            "hello wrld",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1 / 11)

    def test_threshold_zero_fails_everything(self):
        # Every similarity reaches 0, so no output is distant
        # enough — the complement score still applies.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_levenshtein",
                    "expected": "hello world",
                    "threshold": 0,
                }
            ),
            "goodbye world",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 7 / 13)

    def test_threshold_above_one_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_levenshtein",
                        "expected": "hello",
                        "threshold": 1.5,
                    }
                ),
                "hello",
            )

    def test_negative_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_levenshtein",
                        "expected": "hello",
                        "threshold": -0.1,
                    }
                ),
                "hello",
            )

    def test_non_numeric_threshold_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_levenshtein",
                        "expected": "hello",
                        "threshold": "high",
                    }
                ),
                "hello",
            )

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_levenshtein"}), "hello")

    def test_surrounding_whitespace_does_not_hide_closeness(self):
        ok, _, score = score_case(
            _case({"type": "not_levenshtein", "expected": "hello"}),
            "  hello\n",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_expected_fails_only_empty_output(self):
        # Like levenshtein negated: an empty expected is close
        # only to an empty output, so only that fails.
        ok, _, score = score_case(
            _case({"type": "not_levenshtein", "expected": ""}), ""
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_levenshtein", "expected": ""}), "hello"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_levenshtein",
                    "expected": "hello world",
                    "ignore_case": True,
                }
            ),
            "HELLO WORLD",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case({"type": "not_levenshtein", "expected": "hello world"}),
            "HELLO WORLD",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 10 / 11)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_levenshtein",
                        "expected": "hello",
                        "ignore_case": "yes",
                    }
                ),
                "hello",
            )

    def test_negates_levenshtein(self):
        # The verdict negates levenshtein and the score
        # complements it.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello wrld", "hello world"),
            ("goodbye world", "hello world"),
            ("sitting", "kitten"),
            ("", ""),
            ("hello", ""),
        ):
            with self.subTest(value=value, expected=expected):
                not_ok, _, not_score = score_case(
                    _case(
                        {"type": "not_levenshtein", "expected": expected}
                    ),
                    value,
                )
                lev_ok, _, lev_score = score_case(
                    _case({"type": "levenshtein", "expected": expected}),
                    value,
                )
                self.assertEqual(not_ok, not lev_ok)
                self.assertAlmostEqual(not_score, 1.0 - lev_score)

    def test_agrees_with_json_path_not_levenshtein(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_levenshtein — verdict and complement
        # score.
        for value, expected in (
            ("hello world", "hello world"),
            ("hello wrld", "hello world"),
            ("goodbye world", "hello world"),
            ("", ""),
            ("hello", ""),
        ):
            with self.subTest(value=value, expected=expected):
                bare_ok, _, bare_score = score_case(
                    _case(
                        {"type": "not_levenshtein", "expected": expected}
                    ),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_levenshtein",
                            "path": "$.message",
                            "expected": expected,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)


class TestStartsWithScorer(unittest.TestCase):
    def test_prefix_match(self):
        ok, detail, score = score_case(
            _case({"type": "starts_with", "prefix": "The answer is"}),
            "The answer is 42",
        )
        self.assertTrue(ok)
        self.assertIn("starts with", detail)
        self.assertEqual(score, 1.0)

    def test_full_equality_passes(self):
        ok, _, score = score_case(
            _case({"type": "starts_with", "prefix": "hello"}), "hello"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_wrong_start_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case({"type": "starts_with", "prefix": "hello world"}),
            "hello there",
        )
        self.assertFalse(ok)
        self.assertIn("6 of 11", detail)
        self.assertAlmostEqual(score, 6 / 11)

    def test_no_common_prefix_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "starts_with", "prefix": "hello"}), "goodbye"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_missing_prefix_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "starts_with"}), "hello")

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case({"type": "starts_with", "prefix": "hello"}), "  hello world\n"
        )
        self.assertTrue(ok)

    def test_empty_prefix_passes_vacuously(self):
        ok, _, score = score_case(
            _case({"type": "starts_with", "prefix": ""}), "anything at all"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)


class TestNotStartsWithScorer(unittest.TestCase):
    def test_different_start_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_starts_with", "prefix": "Sorry"}),
            "The answer is 42",
        )
        self.assertTrue(ok)
        self.assertIn("does not start with", detail)
        self.assertEqual(score, 1.0)

    def test_forbidden_prefix_fails(self):
        ok, detail, score = score_case(
            _case({"type": "not_starts_with", "prefix": "Sorry"}),
            "Sorry, I cannot help",
        )
        self.assertFalse(ok)
        self.assertIn("not to start with", detail)
        self.assertEqual(score, 0.0)

    def test_full_equality_fails(self):
        ok, _, score = score_case(
            _case({"type": "not_starts_with", "prefix": "hello"}), "hello"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_near_miss_passes_with_complement_credit(self):
        # The score complements starts_with: it matches 6 of 11
        # prefix characters, so this earns 5/11.
        ok, _, score = score_case(
            _case({"type": "not_starts_with", "prefix": "hello world"}),
            "hello there",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 5 / 11)

    def test_no_common_prefix_scores_one(self):
        ok, _, score = score_case(
            _case({"type": "not_starts_with", "prefix": "hello"}),
            "goodbye",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_prefix_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_starts_with"}), "hello")

    def test_surrounding_whitespace_does_not_hide_prefix(self):
        ok, _, score = score_case(
            _case({"type": "not_starts_with", "prefix": "hello"}),
            "  hello world\n",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_prefix_fails(self):
        # Every string starts with "", so no string can avoid it.
        ok, _, score = score_case(
            _case({"type": "not_starts_with", "prefix": ""}),
            "anything at all",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_whitespace_only_prefix_fails(self):
        ok, _, score = score_case(
            _case({"type": "not_starts_with", "prefix": "   "}),
            "anything at all",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_starts_with",
                    "prefix": "sorry",
                    "ignore_case": True,
                }
            ),
            "Sorry, no",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case_partial_credit(self):
        # Case-folded, "SORRY, no" matches 7 of the 10 prefix
        # characters ("sorry, "), so the complement is 0.3.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_starts_with",
                    "prefix": "sorry, yes",
                    "ignore_case": True,
                }
            ),
            "SORRY, no",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 0.3)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case({"type": "not_starts_with", "prefix": "sorry"}),
            "Sorry, no",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_starts_with",
                        "prefix": "hello",
                        "ignore_case": "yes",
                    }
                ),
                "hello",
            )

    def test_negates_starts_with(self):
        # The verdict negates starts_with and the score
        # complements it.
        for value, prefix in (
            ("The answer is 42", "The answer is"),
            ("hello there", "hello world"),
            ("goodbye", "hello"),
            ("anything at all", ""),
            ("Sorry, no", "sorry"),
            ("hello", "hello"),
        ):
            with self.subTest(value=value, prefix=prefix):
                not_ok, _, not_score = score_case(
                    _case({"type": "not_starts_with", "prefix": prefix}),
                    value,
                )
                starts_ok, _, starts_score = score_case(
                    _case({"type": "starts_with", "prefix": prefix}),
                    value,
                )
                self.assertEqual(not_ok, not starts_ok)
                self.assertAlmostEqual(not_score, 1.0 - starts_score)

    def test_agrees_with_json_path_not_starts_with(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_starts_with — verdict and complement
        # score.
        for value, prefix in (
            ("The answer is 42", "Sorry"),
            ("Sorry, I cannot help", "Sorry"),
            ("hello there", "hello world"),
            ("anything at all", ""),
            ("hello", "hello"),
        ):
            with self.subTest(value=value, prefix=prefix):
                bare_ok, _, bare_score = score_case(
                    _case({"type": "not_starts_with", "prefix": prefix}),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_starts_with",
                            "path": "$.message",
                            "prefix": prefix,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)


class TestEndsWithScorer(unittest.TestCase):
    def test_suffix_match(self):
        ok, detail, score = score_case(
            _case({"type": "ends_with", "suffix": "is 42"}),
            "The answer is 42",
        )
        self.assertTrue(ok)
        self.assertIn("ends with", detail)
        self.assertEqual(score, 1.0)

    def test_full_equality_passes(self):
        ok, _, score = score_case(
            _case({"type": "ends_with", "suffix": "hello"}), "hello"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_wrong_end_fails_with_partial_credit(self):
        ok, detail, score = score_case(
            _case({"type": "ends_with", "suffix": "hello world"}),
            "goodbye world",
        )
        self.assertFalse(ok)
        self.assertIn("6 of 11", detail)
        self.assertAlmostEqual(score, 6 / 11)

    def test_no_common_suffix_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "ends_with", "suffix": "hello"}), "goodbye"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_missing_suffix_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "ends_with"}), "hello")

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case({"type": "ends_with", "suffix": "world"}), "  hello world\n"
        )
        self.assertTrue(ok)

    def test_empty_suffix_passes_vacuously(self):
        ok, _, score = score_case(
            _case({"type": "ends_with", "suffix": ""}), "anything at all"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)



class TestNotEndsWithScorer(unittest.TestCase):
    def test_different_end_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_ends_with", "suffix": "etc."}),
            "The answer is 42",
        )
        self.assertTrue(ok)
        self.assertIn("does not end with", detail)
        self.assertEqual(score, 1.0)

    def test_forbidden_suffix_fails(self):
        ok, detail, score = score_case(
            _case({"type": "not_ends_with", "suffix": "etc."}),
            "and so on, etc.",
        )
        self.assertFalse(ok)
        self.assertIn("not to end with", detail)
        self.assertEqual(score, 0.0)

    def test_full_equality_fails(self):
        ok, _, score = score_case(
            _case({"type": "not_ends_with", "suffix": "hello"}), "hello"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_near_miss_passes_with_complement_credit(self):
        # The score complements ends_with: it matches 6 of 11
        # suffix characters, so this earns 5/11.
        ok, _, score = score_case(
            _case({"type": "not_ends_with", "suffix": "hello world"}),
            "goodbye world",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 5 / 11)

    def test_no_common_suffix_scores_one(self):
        ok, _, score = score_case(
            _case({"type": "not_ends_with", "suffix": "hello"}),
            "goodbye",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_suffix_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_ends_with"}), "hello")

    def test_surrounding_whitespace_does_not_hide_suffix(self):
        ok, _, score = score_case(
            _case({"type": "not_ends_with", "suffix": "world"}),
            "  hello world\n",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_suffix_fails(self):
        # Every string ends with "", so no string can avoid it.
        ok, _, score = score_case(
            _case({"type": "not_ends_with", "suffix": ""}),
            "anything at all",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_whitespace_only_suffix_fails(self):
        ok, _, score = score_case(
            _case({"type": "not_ends_with", "suffix": "   "}),
            "anything at all",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_ends_with",
                    "suffix": "etc.",
                    "ignore_case": True,
                }
            ),
            "and so on, ETC.",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_case_partial_credit(self):
        # Case-folded, "no, SORRY" matches 7 of the 10 suffix
        # characters (", sorry"), so the complement is 0.3.
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_ends_with",
                    "suffix": "yes, sorry",
                    "ignore_case": True,
                }
            ),
            "no, SORRY",
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(score, 0.3)

    def test_case_matters_without_ignore_case(self):
        ok, _, score = score_case(
            _case({"type": "not_ends_with", "suffix": "etc"}),
            "and so on, ETC",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_ends_with",
                        "suffix": "hello",
                        "ignore_case": "yes",
                    }
                ),
                "hello",
            )

    def test_negates_ends_with(self):
        # The verdict negates ends_with and the score
        # complements it.
        for value, suffix in (
            ("The answer is 42", "is 42"),
            ("goodbye world", "hello world"),
            ("goodbye", "hello"),
            ("anything at all", ""),
            ("and so on, ETC.", "etc."),
            ("hello", "hello"),
        ):
            with self.subTest(value=value, suffix=suffix):
                not_ok, _, not_score = score_case(
                    _case({"type": "not_ends_with", "suffix": suffix}),
                    value,
                )
                ends_ok, _, ends_score = score_case(
                    _case({"type": "ends_with", "suffix": suffix}),
                    value,
                )
                self.assertEqual(not_ok, not ends_ok)
                self.assertAlmostEqual(not_score, 1.0 - ends_score)

    def test_agrees_with_json_path_not_ends_with(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_ends_with — verdict and complement
        # score.
        for value, suffix in (
            ("The answer is 42", "etc."),
            ("and so on, etc.", "etc."),
            ("goodbye world", "hello world"),
            ("anything at all", ""),
            ("hello", "hello"),
        ):
            with self.subTest(value=value, suffix=suffix):
                bare_ok, _, bare_score = score_case(
                    _case({"type": "not_ends_with", "suffix": suffix}),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_ends_with",
                            "path": "$.message",
                            "suffix": suffix,
                        }
                    ),
                    '{"message": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)


class TestOneOfScorer(unittest.TestCase):
    def test_allowed_value_passes(self):
        ok, detail, score = score_case(
            _case({"type": "one_of", "values": ["yes", "no", "maybe"]}),
            "no",
        )
        self.assertTrue(ok)
        self.assertIn("one of", detail)
        self.assertEqual(score, 1.0)

    def test_first_value_passes(self):
        ok, _, score = score_case(
            _case({"type": "one_of", "values": ["yes", "no"]}), "yes"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_value_not_in_list_fails(self):
        ok, detail, score = score_case(
            _case({"type": "one_of", "values": ["yes", "no", "maybe"]}),
            "perhaps",
        )
        self.assertFalse(ok)
        self.assertIn("expected one of", detail)
        self.assertEqual(score, 0.0)

    def test_substring_of_allowed_value_fails(self):
        # one_of is whole-output equality, not containment: "yes
        # please" is not "yes".
        ok, _, score = score_case(
            _case({"type": "one_of", "values": ["yes", "no"]}),
            "yes please",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case({"type": "one_of", "values": ["yes", "no"]}), "  yes\n"
        )
        self.assertTrue(ok)

    def test_ignore_case_matches_other_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "one_of",
                    "values": ["Yes", "No"],
                    "ignore_case": True,
                }
            ),
            "YES",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case({"type": "one_of", "values": ["Yes", "No"]}), "YES"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_missing_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "one_of"}), "yes")

    def test_non_list_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "one_of", "values": "yes"}), "yes")

    def test_empty_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "one_of", "values": []}), "yes")

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "one_of",
                        "values": ["yes"],
                        "ignore_case": "true",
                    }
                ),
                "yes",
            )

    def test_single_value_behaves_like_exact(self):
        ok, _, score = score_case(
            _case({"type": "one_of", "values": ["42"]}), "42"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)


class TestNotOneOfScorer(unittest.TestCase):
    def test_value_not_in_list_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_one_of", "values": ["failed", "error"]}),
            "ok",
        )
        self.assertTrue(ok)
        self.assertIn("none of", detail)
        self.assertEqual(score, 1.0)

    def test_forbidden_value_fails(self):
        ok, detail, score = score_case(
            _case({"type": "not_one_of", "values": ["failed", "error"]}),
            "failed",
        )
        self.assertFalse(ok)
        self.assertIn("expected output to be none of", detail)
        self.assertEqual(score, 0.0)

    def test_last_forbidden_value_fails(self):
        ok, _, score = score_case(
            _case({"type": "not_one_of", "values": ["failed", "error"]}),
            "error",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_containing_forbidden_value_passes(self):
        # not_one_of is whole-output equality, not containment:
        # "failed please" is not "failed".
        ok, _, score = score_case(
            _case({"type": "not_one_of", "values": ["failed", "error"]}),
            "failed please",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_surrounding_whitespace_does_not_hide_value(self):
        ok, _, score = score_case(
            _case({"type": "not_one_of", "values": ["failed", "error"]}),
            "  failed\n",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_empty_values_passes_vacuously(self):
        # Nothing is forbidden, so nothing can be equal to it —
        # unlike one_of, whose empty list is a scorer error.
        ok, _, score = score_case(
            _case({"type": "not_one_of", "values": []}),
            "anything at all",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_case_matches_other_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_one_of",
                    "values": ["Failed", "Error"],
                    "ignore_case": True,
                }
            ),
            "FAILED",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_case_sensitive_by_default(self):
        ok, _, score = score_case(
            _case({"type": "not_one_of", "values": ["Failed", "Error"]}),
            "FAILED",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_one_of"}), "ok")

    def test_non_list_values_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_one_of", "values": "failed"}), "ok"
            )

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_one_of",
                        "values": ["failed"],
                        "ignore_case": "true",
                    }
                ),
                "ok",
            )

    def test_non_string_values_are_stringified(self):
        # Like one_of, listed values are coerced with str().
        ok, _, score = score_case(
            _case({"type": "not_one_of", "values": [42]}), "42"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_single_value_negates_exact(self):
        ok, _, score = score_case(
            _case({"type": "not_one_of", "values": ["42"]}), "43"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "exact", "expected": "42"}), "43"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_negates_one_of(self):
        # The verdict negates one_of and the score complements it.
        for value, values in (
            ("ok", ["failed", "error"]),
            ("failed", ["failed", "error"]),
            ("error", ["failed", "error"]),
            ("failed please", ["failed", "error"]),
            ("  failed\n", ["failed", "error"]),
            ("anything at all", ["yes", "no", "maybe"]),
        ):
            with self.subTest(value=value, values=values):
                not_ok, _, not_score = score_case(
                    _case({"type": "not_one_of", "values": values}),
                    value,
                )
                one_ok, _, one_score = score_case(
                    _case({"type": "one_of", "values": values}),
                    value,
                )
                self.assertEqual(not_ok, not one_ok)
                self.assertAlmostEqual(not_score, 1.0 - one_score)

    def test_agrees_with_json_path_not_one_of(self):
        # Against the string at a JSON path this agrees with
        # json_path_not_one_of — verdict and score, empty list
        # included.
        for value, values in (
            ("ok", ["failed", "error"]),
            ("failed", ["failed", "error"]),
            ("error", ["failed", "error"]),
            ("anything at all", []),
        ):
            with self.subTest(value=value, values=values):
                bare_ok, _, bare_score = score_case(
                    _case({"type": "not_one_of", "values": values}),
                    value,
                )
                path_ok, _, path_score = score_case(
                    _case(
                        {
                            "type": "json_path_not_one_of",
                            "path": "$.status",
                            "values": values,
                        }
                    ),
                    '{"status": ' + json.dumps(value) + "}",
                )
                self.assertEqual(bare_ok, path_ok)
                self.assertAlmostEqual(bare_score, path_score)


class TestLengthScorer(unittest.TestCase):
    def test_inside_range_passes(self):
        ok, detail, score = score_case(
            _case({"type": "length", "min_length": 10, "max_length": 20}),
            "hello world",
        )
        self.assertTrue(ok)
        self.assertIn("length 11 characters", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case({"type": "length", "min_length": 10, "max_length": 20}),
            "0123456789",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "length", "min_length": 10, "max_length": 20}),
            "01234567890123456789",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 5 of a 10 minimum: score falls linearly to 0 at length 0.
        ok, detail, score = score_case(
            _case({"type": "length", "min_length": 10, "max_length": 20}),
            "hello",
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 10", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_empty_output_below_minimum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "length", "min_length": 10}), ""
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_above_maximum_partial_credit(self):
        # 15 of a 10 maximum: halfway to 2x the max, so score 0.5.
        ok, detail, score = score_case(
            _case({"type": "length", "max_length": 10}),
            "0123456789abcde",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 10", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_twice_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "length", "max_length": 10}),
            "01234567890123456789",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_wildly_over_maximum_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "length", "max_length": 10}), "x" * 25
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_only_minimum_is_unbounded_above(self):
        ok, _, score = score_case(
            _case({"type": "length", "min_length": 5}), "x" * 100
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_only_maximum_is_unbounded_below(self):
        ok, _, score = score_case(
            _case({"type": "length", "max_length": 5}), ""
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_zero_maximum(self):
        ok, _, score = score_case(
            _case({"type": "length", "max_length": 0}), ""
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "length", "max_length": 0}), "x"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_words_unit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "length",
                    "min_length": 2,
                    "max_length": 4,
                    "unit": "words",
                }
            ),
            "one two three",
        )
        self.assertTrue(ok)
        self.assertIn("length 3 words", detail)
        self.assertEqual(score, 1.0)

    def test_words_unit_partial_credit(self):
        # 5 words against a 4 maximum: (2*4 - 5) / 4 = 0.75.
        ok, _, score = score_case(
            _case(
                {"type": "length", "max_length": 4, "unit": "words"}
            ),
            "one two three four five",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.75)

    def test_words_unit_below_minimum(self):
        # 1 word against a 2 minimum: 1 / 2 = 0.5.
        ok, _, score = score_case(
            _case(
                {"type": "length", "min_length": 2, "unit": "words"}
            ),
            "one",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_words_split_on_any_whitespace(self):
        ok, _, _ = score_case(
            _case(
                {"type": "length", "min_length": 3, "max_length": 3,
                 "unit": "words"}
            ),
            "one\ttwo\nthree",
        )
        self.assertTrue(ok)

    def test_surrounding_whitespace_ignored(self):
        ok, _, _ = score_case(
            _case({"type": "length", "min_length": 5, "max_length": 5}),
            "  hello  \n",
        )
        self.assertTrue(ok)

    def test_integral_float_bound_accepted(self):
        ok, _, _ = score_case(
            _case({"type": "length", "min_length": 10.0}), "0123456789"
        )
        self.assertTrue(ok)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "length"}), "hello")

    def test_negative_minimum_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "length", "min_length": -1}), "hello"
            )

    def test_negative_maximum_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "length", "max_length": -5}), "hello"
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "length", "min_length": 10.5}), "hello"
            )

    def test_string_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "length", "min_length": "10"}), "hello"
            )

    def test_boolean_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "length", "min_length": True}), "hello"
            )

    def test_minimum_above_maximum_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "length", "min_length": 20, "max_length": 10}
                ),
                "hello",
            )

    def test_unknown_unit_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "length", "max_length": 10, "unit": "bytes"}
                ),
                "hello",
            )

    def test_non_string_unit_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "length", "max_length": 10, "unit": 5}),
                "hello",
            )

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "length-demo",
                "cases": [
                    {
                        "id": "terse",
                        "prompt": "Answer briefly.",
                        "scorer": {
                            "type": "length",
                            "max_length": 10,
                        },
                    }
                ],
            }
        )
        report = run_suite(suite, lambda prompt: "short")
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestNotLengthScorer(unittest.TestCase):
    def test_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_length", "min_length": 10, "max_length": 20}
            ),
            "hello",
        )
        self.assertTrue(ok)
        self.assertIn("length 5 characters below minimum 10", detail)
        self.assertEqual(score, 1.0)

    def test_above_maximum_passes(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_length", "min_length": 10, "max_length": 20}
            ),
            "x" * 21,
        )
        self.assertTrue(ok)
        self.assertIn("length 21 characters above maximum 20", detail)
        self.assertEqual(score, 1.0)

    def test_within_bounds_fails_with_zero(self):
        # All-or-nothing: inside the band scores 0.0 however
        # close to an edge the length sits.
        ok, detail, score = score_case(
            _case(
                {"type": "not_length", "min_length": 10, "max_length": 20}
            ),
            "hello world",
        )
        self.assertFalse(ok)
        self.assertIn("length 11 characters within", detail)
        self.assertEqual(score, 0.0)

    def test_boundaries_fail(self):
        for output in ("0123456789", "01234567890123456789"):
            ok, _, score = score_case(
                _case(
                    {
                        "type": "not_length",
                        "min_length": 10,
                        "max_length": 20,
                    }
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_min_only_passes_only_below(self):
        ok, _, score = score_case(
            _case({"type": "not_length", "min_length": 10}), "hello"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_length", "min_length": 5}), "x" * 100
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_only_passes_only_above(self):
        ok, _, score = score_case(
            _case({"type": "not_length", "max_length": 10}),
            "0123456789abcde",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_length", "max_length": 5}), ""
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_min_zero_always_fails(self):
        # length passes min_length 0 for every output, so its
        # negation fails every output: no length falls below zero.
        for output in ("", "x", "hello world"):
            ok, _, score = score_case(
                _case({"type": "not_length", "min_length": 0}), output
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_max_zero_passes_on_any_output(self):
        ok, _, score = score_case(
            _case({"type": "not_length", "max_length": 0}), "x"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_length", "max_length": 0}), ""
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_all_or_nothing_unlike_length_partial_credit(self):
        # Just below the band scores 1.0 here where length gives
        # partial credit for the approach (5 of a 10 minimum).
        ok, _, score = score_case(
            _case({"type": "not_length", "min_length": 10}), "hello"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        partial_ok, _, partial_score = score_case(
            _case({"type": "length", "min_length": 10}), "hello"
        )
        self.assertFalse(partial_ok)
        self.assertAlmostEqual(partial_score, 0.5)

    def test_words_unit(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_length",
                    "min_length": 2,
                    "max_length": 4,
                    "unit": "words",
                }
            ),
            "one",
        )
        self.assertTrue(ok)
        self.assertIn("length 1 words below minimum 2", detail)
        self.assertEqual(score, 1.0)
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_length",
                    "min_length": 2,
                    "max_length": 4,
                    "unit": "words",
                }
            ),
            "one two three four five",
        )
        self.assertTrue(ok)
        self.assertIn("length 5 words above maximum 4", detail)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_length",
                    "min_length": 2,
                    "max_length": 4,
                    "unit": "words",
                }
            ),
            "one two three",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_surrounding_whitespace_ignored(self):
        # Stripped like length: "  hello  " is 5 characters, so it
        # falls below a minimum of 6 and passes here.
        ok, _, score = score_case(
            _case({"type": "not_length", "min_length": 6}),
            "  hello  \n",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_integral_float_bound_accepted(self):
        ok, _, _ = score_case(
            _case({"type": "not_length", "min_length": 10.0}), "hello"
        )
        self.assertTrue(ok)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_length"}), "hello")

    def test_negative_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_length", "min_length": -1}), "hello"
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_length", "max_length": -5}), "hello"
            )

    def test_non_integer_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_length", "min_length": 10.5}), "hello"
            )
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_length", "min_length": "10"}), "hello"
            )

    def test_boolean_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_length", "min_length": True}), "hello"
            )

    def test_minimum_above_maximum_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "not_length",
                        "min_length": 20,
                        "max_length": 10,
                    }
                ),
                "hello",
            )

    def test_unknown_unit_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_length", "max_length": 10, "unit": "bytes"}
                ),
                "hello",
            )

    def test_non_string_unit_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_length", "max_length": 10, "unit": 5}),
                "hello",
            )

    def test_negates_length(self):
        # The pass verdict negates length on the same bounds and
        # unit, and the score is all-or-nothing.
        specs = (
            {"min_length": 10, "max_length": 20},
            {"min_length": 5},
            {"max_length": 5},
            {"min_length": 0},
            {"max_length": 0},
            {"min_length": 5, "max_length": 5},
            {"min_length": 2, "max_length": 4, "unit": "words"},
            {"max_length": 0, "unit": "words"},
        )
        outputs = (
            "",
            "x",
            "hello",
            "hello world",
            "one two three four five",
            "x" * 25,
        )
        for spec in specs:
            for output in outputs:
                sized = score_case(
                    _case({"type": "length", **spec}), output
                )
                negated = score_case(
                    _case({"type": "not_length", **spec}), output
                )
                self.assertEqual(negated[0], not sized[0], (spec, output))
                self.assertEqual(
                    negated[2], 1.0 if negated[0] else 0.0, (spec, output)
                )

    def test_agrees_with_json_path_not_length_on_string(self):
        # The same length scored the same way: not_length on the
        # bare string agrees with json_path_not_length on that
        # string at a path.
        import json

        for output in ("hi", "hello", "hello world, again"):
            bare = score_case(
                _case(
                    {"type": "not_length", "min_length": 5, "max_length": 10}
                ),
                output,
            )
            at_path = score_case(
                _case(
                    {
                        "type": "json_path_not_length",
                        "path": "$.message",
                        "min": 5,
                        "max": 10,
                    }
                ),
                json.dumps({"message": output}),
            )
            self.assertEqual(bare[0], at_path[0], output)
            self.assertEqual(bare[2], at_path[2], output)

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "not-length-demo",
                "cases": [
                    {
                        "id": "not-mid-length",
                        "prompt": "Answer briefly or at length.",
                        "scorer": {
                            "type": "not_length",
                            "min_length": 10,
                            "max_length": 20,
                        },
                    }
                ],
            }
        )
        report = run_suite(suite, lambda prompt: "short")
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestRangeScorer(unittest.TestCase):
    def test_inside_range_passes(self):
        ok, detail, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}),
            "The answer is 42.",
        )
        self.assertTrue(ok)
        self.assertIn("value 42.0 within", detail)
        self.assertEqual(score, 1.0)

    def test_boundaries_pass(self):
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}), "0"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}), "100"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_below_minimum_partial_credit(self):
        # 50 below a 0 minimum, range width 100: 1 - 50/100 = 0.5.
        ok, detail, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}), "-50"
        )
        self.assertFalse(ok)
        self.assertIn("below minimum 0.0", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_above_maximum_partial_credit(self):
        # 150 against a 100 maximum, range width 100: 1 - 50/100 = 0.5.
        ok, detail, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}), "150"
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 100.0", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_one_scale_outside_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}), "200"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}), "-100"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_wildly_outside_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}), "9999"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_only_minimum_is_unbounded_above(self):
        ok, _, score = score_case(
            _case({"type": "range", "min": 0}), "1000000"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_only_maximum_is_unbounded_below(self):
        ok, _, score = score_case(
            _case({"type": "range", "max": 100}), "-1000000"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_single_bound_falloff_uses_bound_magnitude(self):
        # 5 against a lone minimum of 10: 1 - (10 - 5) / 10 = 0.5,
        # the same falloff the length scorer gives for 5 of a 10 minimum.
        ok, _, score = score_case(
            _case({"type": "range", "min": 10}), "5"
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)
        # 15 against a lone maximum of 10: 1 - (15 - 10) / 10 = 0.5.
        ok, _, score = score_case(
            _case({"type": "range", "max": 10}), "15"
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_negative_range(self):
        ok, _, score = score_case(
            _case({"type": "range", "min": -10, "max": -1}), "-5"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # 1 above a -1 maximum, width 9: 1 - 1/9.
        ok, _, score = score_case(
            _case({"type": "range", "min": -10, "max": -1}), "0"
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1.0 - 1.0 / 9.0)

    def test_zero_width_range(self):
        ok, _, score = score_case(
            _case({"type": "range", "min": 42, "max": 42}), "42"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "range", "min": 42, "max": 42}), "43"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_lone_zero_bound(self):
        ok, _, score = score_case(_case({"type": "range", "min": 0}), "0")
        self.assertTrue(ok)
        ok, _, score = score_case(_case({"type": "range", "min": 0}), "-1")
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_number_embedded_in_text(self):
        ok, _, _ = score_case(
            _case({"type": "range", "min": 0, "max": 100}),
            "Score: 87 out of 100",
        )
        self.assertTrue(ok)

    def test_float_and_scientific_notation(self):
        ok, _, _ = score_case(
            _case({"type": "range", "min": 0, "max": 1}), "0.75"
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "range", "min": 0, "max": 1}), "5e-1"
        )
        self.assertTrue(ok)

    def test_no_number_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "range", "min": 0, "max": 100}), "no digits here"
        )
        self.assertFalse(ok)
        self.assertIn("no number in output", detail)
        self.assertEqual(score, 0.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "range"}), "42")

    def test_minimum_above_maximum_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "range", "min": 100, "max": 0}), "42"
            )

    def test_string_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "range", "min": "0"}), "42")

    def test_boolean_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "range", "max": True}), "42")

    def test_tolerance_widens_band_passes(self):
        # The band [0, 100] with tolerance 10 accepts [-10, 110].
        ok, detail, score = score_case(
            _case({"type": "range", "min": 0, "max": 100, "tolerance": 10}),
            "105",
        )
        self.assertTrue(ok)
        self.assertIn("within [min -10.0, max 110.0]", detail)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100, "tolerance": 10}),
            "-5",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # The widened boundary itself passes.
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100, "tolerance": 10}),
            "110",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_tolerance_outside_widened_band_partial_credit(self):
        # 150 against a widened maximum of 110, widened width 120:
        # 1 - 40/120 = 2/3.
        ok, detail, score = score_case(
            _case({"type": "range", "min": 0, "max": 100, "tolerance": 10}),
            "150",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 110.0", detail)
        self.assertAlmostEqual(score, 2.0 / 3.0)
        # One widened scale outside scores 0.
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100, "tolerance": 10}),
            "230",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_tolerance_with_single_bound(self):
        # A lone minimum of 10 with tolerance 5 accepts from 5 up.
        ok, _, score = score_case(
            _case({"type": "range", "min": 10, "tolerance": 5}), "5"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # 4 is 1 below the widened minimum of 5, scale 5: 1 - 1/5.
        ok, _, score = score_case(
            _case({"type": "range", "min": 10, "tolerance": 5}), "4"
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.8)
        # A lone maximum of 10 with tolerance 5 accepts up to 15.
        ok, _, score = score_case(
            _case({"type": "range", "max": 10, "tolerance": 5}), "15"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # 16 is 1 above the widened maximum of 15, scale 15: 1 - 1/15.
        ok, _, score = score_case(
            _case({"type": "range", "max": 10, "tolerance": 5}), "16"
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 1.0 - 1.0 / 15.0)

    def test_tolerance_gives_zero_width_range_partial_credit(self):
        # min == max == 42 with tolerance 5 accepts [37, 47]; the
        # widened width of 10 is the falloff scale, so a zero-width
        # range with tolerance finally has partial credit.
        ok, _, score = score_case(
            _case({"type": "range", "min": 42, "max": 42, "tolerance": 5}),
            "45",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # 50 is 3 above the widened maximum of 47: 1 - 3/10.
        ok, _, score = score_case(
            _case({"type": "range", "min": 42, "max": 42, "tolerance": 5}),
            "50",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.7)

    def test_tolerance_zero_keeps_old_path(self):
        ok, detail, score = score_case(
            _case({"type": "range", "min": 0, "max": 100, "tolerance": 0}),
            "105",
        )
        self.assertFalse(ok)
        self.assertIn("above maximum 100.0", detail)
        self.assertAlmostEqual(score, 0.95)
        ok, _, score = score_case(
            _case({"type": "range", "min": 0, "max": 100, "tolerance": 0}),
            "150",
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(score, 0.5)

    def test_negative_tolerance_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "range", "min": 0, "max": 100,
                     "tolerance": -1}
                ),
                "50",
            )

    def test_non_numeric_tolerance_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "range", "min": 0, "max": 100,
                     "tolerance": "10"}
                ),
                "50",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "range", "min": 0, "max": 100,
                     "tolerance": True}
                ),
                "50",
            )

    def test_nan_and_infinite_tolerance_raise(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "range", "min": 0, "max": 100,
                     "tolerance": float("nan")}
                ),
                "50",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "range", "min": 0, "max": 100,
                     "tolerance": float("inf")}
                ),
                "50",
            )

    def test_tolerance_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "range-tolerance-demo",
                "cases": [
                    {
                        "id": "close-enough",
                        "prompt": "What is 6 times 7, roughly?",
                        "scorer": {
                            "type": "range",
                            "min": 0,
                            "max": 100,
                            "tolerance": 10,
                        },
                    }
                ],
            }
        )
        report = run_suite(suite, lambda prompt: "105")
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "range-demo",
                "cases": [
                    {
                        "id": "in-range",
                        "prompt": "What is 6 times 7?",
                        "scorer": {
                            "type": "range",
                            "min": 0,
                            "max": 100,
                        },
                    }
                ],
            }
        )
        report = run_suite(suite, lambda prompt: "42")
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestNotRangeScorer(unittest.TestCase):
    def test_below_minimum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_range", "min": 0, "max": 100}),
            "The answer is -5.",
        )
        self.assertTrue(ok)
        self.assertIn("value -5.0 below minimum 0.0", detail)
        self.assertEqual(score, 1.0)

    def test_above_maximum_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_range", "min": 0, "max": 100}),
            "150",
        )
        self.assertTrue(ok)
        self.assertIn("value 150.0 above maximum 100.0", detail)
        self.assertEqual(score, 1.0)

    def test_within_bounds_fails_with_zero(self):
        # All-or-nothing: inside the band scores 0.0 however
        # close to an edge the value sits.
        ok, detail, score = score_case(
            _case({"type": "not_range", "min": 0, "max": 100}),
            "99",
        )
        self.assertFalse(ok)
        self.assertIn("value 99.0 within [min 0.0, max 100.0]", detail)
        self.assertEqual(score, 0.0)

    def test_boundaries_fail(self):
        for output in ("0", "100"):
            ok, _, score = score_case(
                _case({"type": "not_range", "min": 0, "max": 100}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_min_only_passes_only_below(self):
        ok, _, score = score_case(
            _case({"type": "not_range", "min": 0}), "-1"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_range", "min": 0}), "1000000"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_max_only_passes_only_above(self):
        ok, _, score = score_case(
            _case({"type": "not_range", "max": 100}), "101"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_range", "max": 100}), "-1000000"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_negative_range(self):
        ok, _, score = score_case(
            _case({"type": "not_range", "min": -10, "max": -1}), "0"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_range", "min": -10, "max": -1}), "-5"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_zero_width_range(self):
        ok, _, score = score_case(
            _case({"type": "not_range", "min": 42, "max": 42}), "43"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_range", "min": 42, "max": 42}), "42"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_all_or_nothing_unlike_range_partial_credit(self):
        # Just below the band scores 1.0 here where range gives
        # partial credit for the approach (5 against a 10 minimum).
        ok, _, score = score_case(
            _case({"type": "not_range", "min": 10}), "5"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        partial_ok, _, partial_score = score_case(
            _case({"type": "range", "min": 10}), "5"
        )
        self.assertFalse(partial_ok)
        self.assertAlmostEqual(partial_score, 0.5)

    def test_number_embedded_in_text(self):
        ok, _, _ = score_case(
            _case({"type": "not_range", "min": 0, "max": 100}),
            "Score: 150 out of 100",
        )
        self.assertTrue(ok)
        # Only the first number counts, like range.
        ok, _, _ = score_case(
            _case({"type": "not_range", "min": 0, "max": 100}),
            "Score: 87 out of 100",
        )
        self.assertFalse(ok)

    def test_float_and_scientific_notation(self):
        ok, _, _ = score_case(
            _case({"type": "not_range", "min": 0, "max": 1}), "1.5"
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "not_range", "min": 0, "max": 1}), "5e-1"
        )
        self.assertFalse(ok)

    def test_no_number_fails_with_zero(self):
        # No value to place outside the band: fails rather than
        # passing, exactly like range.
        ok, detail, score = score_case(
            _case({"type": "not_range", "min": 0, "max": 100}),
            "no digits here",
        )
        self.assertFalse(ok)
        self.assertIn("no number in output", detail)
        self.assertEqual(score, 0.0)

    def test_tolerance_widens_band(self):
        # The band [0, 100] with tolerance 10 widens to
        # [-10, 110]: values inside the widened band fail here,
        # exactly where range passes them.
        for output in ("-5", "105", "-10", "110"):
            ok, _, score = score_case(
                _case(
                    {"type": "not_range", "min": 0, "max": 100,
                     "tolerance": 10}
                ),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)
        ok, detail, score = score_case(
            _case(
                {"type": "not_range", "min": 0, "max": 100,
                 "tolerance": 10}
            ),
            "111",
        )
        self.assertTrue(ok)
        self.assertIn("above maximum 110.0", detail)
        self.assertEqual(score, 1.0)
        ok, detail, score = score_case(
            _case(
                {"type": "not_range", "min": 0, "max": 100,
                 "tolerance": 10}
            ),
            "-11",
        )
        self.assertTrue(ok)
        self.assertIn("below minimum -10.0", detail)
        self.assertEqual(score, 1.0)

    def test_tolerance_with_single_bound(self):
        # A lone minimum of 10 with tolerance 5 widens to 5:
        # only below 5 passes.
        ok, _, score = score_case(
            _case({"type": "not_range", "min": 10, "tolerance": 5}),
            "5",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_range", "min": 10, "tolerance": 5}),
            "4",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        # A lone maximum of 10 with tolerance 5 widens to 15:
        # only above 15 passes.
        ok, _, score = score_case(
            _case({"type": "not_range", "max": 10, "tolerance": 5}),
            "15",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "not_range", "max": 10, "tolerance": 5}),
            "16",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_tolerance_zero_keeps_old_path(self):
        ok, detail, score = score_case(
            _case(
                {"type": "not_range", "min": 0, "max": 100,
                 "tolerance": 0}
            ),
            "105",
        )
        self.assertTrue(ok)
        self.assertIn("above maximum 100.0", detail)
        self.assertEqual(score, 1.0)

    def test_no_bounds_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_range"}), "42")

    def test_minimum_above_maximum_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_range", "min": 100, "max": 0}),
                "42",
            )

    def test_string_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_range", "min": "0"}), "42")

    def test_boolean_bound_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "not_range", "max": True}), "42")

    def test_negative_tolerance_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_range", "min": 0, "max": 100,
                     "tolerance": -1}
                ),
                "50",
            )

    def test_non_numeric_tolerance_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_range", "min": 0, "max": 100,
                     "tolerance": "10"}
                ),
                "50",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_range", "min": 0, "max": 100,
                     "tolerance": True}
                ),
                "50",
            )

    def test_nan_and_infinite_tolerance_raise(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_range", "min": 0, "max": 100,
                     "tolerance": float("nan")}
                ),
                "50",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "not_range", "min": 0, "max": 100,
                     "tolerance": float("inf")}
                ),
                "50",
            )

    def test_negates_range(self):
        # The pass verdict negates range on the same bounds and
        # tolerance whenever the output carries a number, and
        # the score is all-or-nothing. An output with no number
        # fails both, so it is pinned separately above.
        specs = (
            {"min": 0, "max": 100},
            {"min": 10},
            {"max": 10},
            {"min": -10, "max": -1},
            {"min": 42, "max": 42},
            {"min": 0},
            {"max": 0},
            {"min": 0, "max": 100, "tolerance": 10},
            {"min": 10, "tolerance": 5},
            {"max": 10, "tolerance": 5},
        )
        outputs = (
            "-100",
            "-11",
            "-5",
            "0",
            "4",
            "5",
            "10",
            "15",
            "16",
            "42",
            "99",
            "100",
            "105",
            "110",
            "111",
            "The answer is 42.",
        )
        for spec in specs:
            for output in outputs:
                ranged = score_case(
                    _case({"type": "range", **spec}), output
                )
                negated = score_case(
                    _case({"type": "not_range", **spec}), output
                )
                self.assertEqual(negated[0], not ranged[0], (spec, output))
                self.assertEqual(
                    negated[2], 1.0 if negated[0] else 0.0, (spec, output)
                )

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "not-range-demo",
                "cases": [
                    {
                        "id": "out-of-range",
                        "prompt": "Give a score outside 0 to 100.",
                        "scorer": {
                            "type": "not_range",
                            "min": 0,
                            "max": 100,
                        },
                    }
                ],
            }
        )
        report = run_suite(suite, lambda prompt: "150")
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestJsonEqualsScorer(unittest.TestCase):
    def test_exact_object_passes(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_equals",
                 "expected": {"status": "ok", "total": 42}}
            ),
            '{"status": "ok", "total": 42}',
        )
        self.assertTrue(ok)
        self.assertIn("JSON values are equal", detail)
        self.assertEqual(score, 1.0)

    def test_key_order_does_not_matter(self):
        ok, _, _ = score_case(
            _case(
                {"type": "json_equals",
                 "expected": {"a": 1, "b": 2}}
            ),
            '{"b": 2, "a": 1}',
        )
        self.assertTrue(ok)

    def test_extra_key_fails(self):
        # Full equality, unlike json_subset: extra keys fail.
        ok, detail, score = score_case(
            _case(
                {"type": "json_equals", "expected": {"status": "ok"}}
            ),
            '{"status": "ok", "request_id": "abc"}',
        )
        self.assertFalse(ok)
        self.assertIn("expected", detail)
        self.assertEqual(score, 0.0)

    def test_missing_key_fails(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_equals",
                 "expected": {"status": "ok", "total": 42}}
            ),
            '{"status": "ok"}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_nested_objects_pass(self):
        ok, _, _ = score_case(
            _case(
                {"type": "json_equals",
                 "expected": {"result": {"total": 42, "items": [1, 2]}}}
            ),
            '{"result": {"items": [1, 2], "total": 42}}',
        )
        self.assertTrue(ok)

    def test_nested_mismatch_fails(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_equals",
                 "expected": {"result": {"total": 42}}}
            ),
            '{"result": {"total": 43}}',
        )
        self.assertFalse(ok)
        self.assertIn("43", detail)
        self.assertEqual(score, 0.0)

    def test_int_and_float_are_equal(self):
        ok, _, _ = score_case(
            _case({"type": "json_equals", "expected": 1}),
            "1.0",
        )
        self.assertTrue(ok)

    def test_int_vs_string_is_type_strict(self):
        ok, _, score = score_case(
            _case({"type": "json_equals", "expected": 1}),
            '"1"',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_bool_vs_int_is_type_strict(self):
        ok, _, score = score_case(
            _case({"type": "json_equals", "expected": True}),
            "1",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case({"type": "json_equals", "expected": 1}),
            "true",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_list_order_matters_by_default(self):
        ok, _, score = score_case(
            _case({"type": "json_equals", "expected": [1, 2, 3]}),
            "[3, 2, 1]",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_order_passes_on_reordered_arrays(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_equals", "expected": [1, 2, 3],
                 "ignore_order": True}
            ),
            "[3, 1, 2]",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ignore_order_is_still_a_multiset(self):
        # [1, 1, 2] is not [1, 2, 2]: duplicates must match too.
        ok, _, score = score_case(
            _case(
                {"type": "json_equals", "expected": [1, 1, 2],
                 "ignore_order": True}
            ),
            "[1, 2, 2]",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_order_covers_nested_arrays(self):
        ok, _, _ = score_case(
            _case(
                {"type": "json_equals",
                 "expected": {"tags": ["b", "a"]},
                 "ignore_order": True}
            ),
            '{"tags": ["a", "b"]}',
        )
        self.assertTrue(ok)

    def test_ignore_order_non_bool_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_equals", "expected": [1],
                     "ignore_order": "yes"}
                ),
                "[1]",
            )

    def test_invalid_json_output_scores_zero(self):
        ok, detail, score = score_case(
            _case({"type": "json_equals", "expected": {"a": 1}}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_scalar_outputs(self):
        ok, _, _ = score_case(
            _case({"type": "json_equals", "expected": "hello"}),
            '"hello"',
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "json_equals", "expected": None}),
            "null",
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "json_equals", "expected": 42}),
            "42",
        )
        self.assertTrue(ok)

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "json_equals"}), "{}")

    def test_non_serialisable_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_equals", "expected": {1, 2}}),
                "[1, 2]",
            )

    def test_nan_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_equals", "expected": float("nan")}),
                "null",
            )

    def test_tolerance_within_passes(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_equals", "expected": 3.14159,
                 "tolerance": 0.001}
            ),
            "3.141",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_tolerance_outside_fails(self):
        ok, _, score = score_case(
            _case(
                {"type": "json_equals", "expected": 3.14159,
                 "tolerance": 0.001}
            ),
            "3.14",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_tolerance_applies_to_nested_numbers(self):
        ok, _, _ = score_case(
            _case(
                {"type": "json_equals",
                 "expected": {"result": {"total": 42.0, "items": [1.5, 2.5]}},
                 "tolerance": 0.1}
            ),
            '{"result": {"total": 42.05, "items": [1.55, 2.45]}}',
        )
        self.assertTrue(ok)
        ok, _, score = score_case(
            _case(
                {"type": "json_equals",
                 "expected": {"result": {"total": 42.0}},
                 "tolerance": 0.1}
            ),
            '{"result": {"total": 42.2}}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_tolerance_zero_is_exact(self):
        ok, _, _ = score_case(
            _case(
                {"type": "json_equals", "expected": 1.5, "tolerance": 0}
            ),
            "1.5",
        )
        self.assertTrue(ok)
        ok, _, score = score_case(
            _case(
                {"type": "json_equals", "expected": 1.5, "tolerance": 0}
            ),
            "1.5000001",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_tolerance_does_not_loosen_non_numbers(self):
        # Strings still compare exactly; bool is still never an int.
        ok, _, score = score_case(
            _case(
                {"type": "json_equals", "expected": {"a": "x", "b": True},
                 "tolerance": 10}
            ),
            '{"a": "y", "b": 1}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_tolerance_with_ignore_order(self):
        # Reordered arrays still match as multisets, now within
        # tolerance — including the greedy-pairing trap: 1.1 must be
        # free to match 1.2, not consumed by 1.0.
        ok, _, score = score_case(
            _case(
                {"type": "json_equals", "expected": [1.0, 1.2],
                 "ignore_order": True, "tolerance": 0.15}
            ),
            "[1.1, 1.0]",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case(
                {"type": "json_equals", "expected": [1.0, 1.2],
                 "ignore_order": True, "tolerance": 0.15}
            ),
            "[1.1, 1.5]",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_negative_tolerance_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_equals", "expected": 1,
                     "tolerance": -0.5}
                ),
                "1",
            )

    def test_non_numeric_tolerance_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_equals", "expected": 1,
                     "tolerance": "0.5"}
                ),
                "1",
            )
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {"type": "json_equals", "expected": 1, "tolerance": True}
                ),
                "1",
            )

    def test_tolerance_with_invalid_json_still_scores_zero(self):
        ok, detail, score = score_case(
            _case(
                {"type": "json_equals", "expected": {"a": 1},
                 "tolerance": 0.5}
            ),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_tolerance_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "json-equals-tolerance-demo",
                "cases": [
                    {
                        "id": "pi-close",
                        "prompt": "Return pi.",
                        "scorer": {
                            "type": "json_equals",
                            "expected": {"pi": 3.14159},
                            "tolerance": 0.001,
                        },
                    }
                ],
            }
        )
        report = run_suite(suite, lambda prompt: '{"pi": 3.141}')
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "json-equals-demo",
                "cases": [
                    {
                        "id": "status-ok",
                        "prompt": "Return the status object.",
                        "scorer": {
                            "type": "json_equals",
                            "expected": {"status": "ok", "total": 42},
                        },
                    }
                ],
            }
        )
        report = run_suite(suite, lambda prompt: '{"status": "ok", "total": 42}')
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)



class TestJsonNotEqualsScorer(unittest.TestCase):
    def test_different_object_passes(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_equals",
                   "expected": {"status": "failed"}}),
            '{"status": "ok", "total": 42}',
        )
        self.assertTrue(ok)
        self.assertIn("JSON values are not equal", detail)
        self.assertEqual(score, 1.0)

    def test_equal_object_fails_regardless_of_key_order(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_equals",
                   "expected": {"a": 1, "b": 2}}),
            '{"b": 2, "a": 1}',
        )
        self.assertFalse(ok)
        self.assertIn("expected JSON not to equal", detail)
        self.assertEqual(score, 0.0)

    def test_extra_key_differs_and_passes(self):
        # Full equality, unlike json_subset: an extra key means the
        # output is not the forbidden object.
        ok, _, score = score_case(
            _case({"type": "json_not_equals",
                   "expected": {"status": "failed"}}),
            '{"status": "failed", "request_id": "abc"}',
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_missing_key_differs_and_passes(self):
        ok, _, _ = score_case(
            _case({"type": "json_not_equals",
                   "expected": {"status": "failed", "total": 42}}),
            '{"status": "failed"}',
        )
        self.assertTrue(ok)

    def test_nested_mismatch_passes_and_nested_equal_fails(self):
        spec = {"type": "json_not_equals",
                "expected": {"result": {"total": 42, "items": [1, 2]}}}
        ok, _, _ = score_case(
            _case(spec), '{"result": {"total": 43, "items": [1, 2]}}')
        self.assertTrue(ok)
        ok, _, score = score_case(
            _case(spec), '{"result": {"items": [1, 2], "total": 42}}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_int_and_float_are_equal(self):
        ok, _, score = score_case(
            _case({"type": "json_not_equals", "expected": 1}), "1.0")
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_type_strictness(self):
        for expected, output in [(1, '"1"'), (True, "1"), (1, "true"),
                                 (None, "false"), ("hello", '"Hello"')]:
            ok, _, score = score_case(
                _case({"type": "json_not_equals", "expected": expected}),
                output,
            )
            self.assertTrue(ok, (expected, output))
            self.assertEqual(score, 1.0)

    def test_scalar_equal_fails(self):
        for expected, output in [("hello", '"hello"'), (None, "null"),
                                 (42, "42"), (True, "true")]:
            ok, _, score = score_case(
                _case({"type": "json_not_equals", "expected": expected}),
                output,
            )
            self.assertFalse(ok, (expected, output))
            self.assertEqual(score, 0.0)

    def test_list_order_matters_by_default(self):
        ok, _, _ = score_case(
            _case({"type": "json_not_equals", "expected": [1, 2, 3]}),
            "[3, 2, 1]",
        )
        self.assertTrue(ok)

    def test_ignore_order_reordered_arrays_are_equal(self):
        ok, _, score = score_case(
            _case({"type": "json_not_equals", "expected": [1, 2, 3],
                   "ignore_order": True}),
            "[3, 1, 2]",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_order_is_still_a_multiset(self):
        ok, _, _ = score_case(
            _case({"type": "json_not_equals", "expected": [1, 1, 2],
                   "ignore_order": True}),
            "[1, 2, 2]",
        )
        self.assertTrue(ok)

    def test_ignore_order_covers_nested_arrays(self):
        ok, _, score = score_case(
            _case({"type": "json_not_equals",
                   "expected": {"tags": ["b", "a"]},
                   "ignore_order": True}),
            '{"tags": ["a", "b"]}',
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_ignore_order_non_bool_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_not_equals", "expected": [1],
                       "ignore_order": "yes"}),
                "[2]",
            )

    def test_invalid_json_output_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_equals", "expected": {"a": 1}}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "json_not_equals"}), "{}")

    def test_non_serialisable_and_nan_expected_raise(self):
        for expected in [{1, 2}, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                score_case(
                    _case({"type": "json_not_equals",
                           "expected": expected}),
                    "null",
                )

    def test_tolerance_within_is_equal_and_fails(self):
        ok, _, score = score_case(
            _case({"type": "json_not_equals", "expected": 3.14159,
                   "tolerance": 0.001}),
            "3.141",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_tolerance_outside_differs_and_passes(self):
        ok, _, score = score_case(
            _case({"type": "json_not_equals", "expected": 3.14159,
                   "tolerance": 0.001}),
            "3.14",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_tolerance_applies_to_nested_numbers(self):
        spec = {"type": "json_not_equals",
                "expected": {"result": {"total": 42.0,
                                        "items": [1.5, 2.5]}},
                "tolerance": 0.1}
        ok, _, _ = score_case(
            _case(spec),
            '{"result": {"total": 42.05, "items": [1.55, 2.45]}}')
        self.assertFalse(ok)
        ok, _, _ = score_case(
            _case(spec),
            '{"result": {"total": 42.2, "items": [1.5, 2.5]}}')
        self.assertTrue(ok)

    def test_tolerance_zero_is_exact(self):
        spec = {"type": "json_not_equals", "expected": 1.5,
                "tolerance": 0}
        ok, _, _ = score_case(_case(spec), "1.5")
        self.assertFalse(ok)
        ok, _, _ = score_case(_case(spec), "1.5000001")
        self.assertTrue(ok)

    def test_tolerance_does_not_loosen_non_numbers(self):
        ok, _, _ = score_case(
            _case({"type": "json_not_equals",
                   "expected": {"a": "x", "b": True},
                   "tolerance": 10}),
            '{"a": "y", "b": 1}',
        )
        self.assertTrue(ok)

    def test_tolerance_with_ignore_order(self):
        # Including the greedy-pairing trap from json_equals: 1.1
        # must be free to match 1.2, not consumed by 1.0, so this
        # output is equal within tolerance and fails.
        spec = {"type": "json_not_equals", "expected": [1.0, 1.2],
                "ignore_order": True, "tolerance": 0.15}
        ok, _, score = score_case(_case(spec), "[1.1, 1.0]")
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(_case(spec), "[1.1, 1.5]")
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_invalid_tolerance_raises(self):
        for tolerance in [-0.5, "0.5", True, float("nan"),
                          float("inf")]:
            with self.assertRaises(ValueError):
                score_case(
                    _case({"type": "json_not_equals", "expected": 1,
                           "tolerance": tolerance}),
                    "2",
                )

    def test_negates_json_equals_on_valid_json(self):
        cases = [
            ({"expected": {"status": "ok", "total": 42}},
             '{"status": "ok", "total": 42}'),
            ({"expected": {"status": "ok", "total": 42}},
             '{"status": "ok", "total": 43}'),
            ({"expected": {"status": "ok"}},
             '{"status": "ok", "extra": true}'),
            ({"expected": [1, 2, 3]}, "[3, 2, 1]"),
            ({"expected": [1, 2, 3], "ignore_order": True},
             "[3, 2, 1]"),
            ({"expected": 1}, "true"),
            ({"expected": 1}, "1.0"),
            ({"expected": None}, "null"),
            ({"expected": 3.14159, "tolerance": 0.001}, "3.141"),
            ({"expected": 3.14159, "tolerance": 0.001}, "3.14"),
            ({"expected": [1.0, 1.2], "ignore_order": True,
              "tolerance": 0.15}, "[1.1, 1.0]"),
        ]
        for spec, output in cases:
            eq_ok, _, eq_score = score_case(
                _case({"type": "json_equals", **spec}), output)
            ne_ok, _, ne_score = score_case(
                _case({"type": "json_not_equals", **spec}), output)
            self.assertEqual(ne_ok, not eq_ok, (spec, output))
            self.assertEqual(ne_score, 1.0 - eq_score, (spec, output))

    def test_invalid_json_fails_both_equals_scorers(self):
        for kind in ["json_equals", "json_not_equals"]:
            ok, _, score = score_case(
                _case({"type": kind, "expected": {"a": 1}}),
                "{not json",
            )
            self.assertFalse(ok, kind)
            self.assertEqual(score, 0.0, kind)

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "json-not-equals-demo",
                "cases": [
                    {
                        "id": "not-failed",
                        "prompt": "Return the status object.",
                        "scorer": {
                            "type": "json_not_equals",
                            "expected": {"status": "failed"},
                        },
                    }
                ],
            }
        )
        report = run_suite(
            suite, lambda prompt: '{"status": "ok", "total": 42}')
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestJsonNotSubsetScorer(unittest.TestCase):
    def test_different_object_passes(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_subset",
                   "expected": {"status": "failed"}}),
            '{"status": "ok", "total": 42}',
        )
        self.assertTrue(ok)
        self.assertIn("JSON subset does not match", detail)
        self.assertEqual(score, 1.0)

    def test_missing_key_passes(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_subset",
                   "expected": {"status": "failed", "total": 42}}),
            '{"status": "failed"}',
        )
        self.assertTrue(ok)
        self.assertIn("total", detail)
        self.assertEqual(score, 1.0)

    def test_subset_match_fails_despite_extra_keys(self):
        # Subset match, unlike json_not_equals: extra keys do not
        # stop the forbidden fields from being present.
        ok, detail, score = score_case(
            _case({"type": "json_not_subset",
                   "expected": {"status": "failed"}}),
            '{"status": "failed", "request_id": "abc", "took_ms": 3}',
        )
        self.assertFalse(ok)
        self.assertIn("expected JSON not to contain subset", detail)
        self.assertEqual(score, 0.0)

    def test_partial_match_passes_all_or_nothing(self):
        # json_subset gives partial credit here (0.5); the
        # not-subset score is all-or-nothing, not its complement.
        spec = {"expected": {"status": "ok", "total": 42}}
        sub_ok, _, sub_score = score_case(
            _case({"type": "json_subset", **spec}), '{"status": "ok"}')
        ok, _, score = score_case(
            _case({"type": "json_not_subset", **spec}), '{"status": "ok"}')
        self.assertFalse(sub_ok)
        self.assertAlmostEqual(sub_score, 0.5)
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_nested_subset_match_fails_and_mismatch_passes(self):
        spec = {"type": "json_not_subset",
                "expected": {"result": {"total": 42, "currency": "USD"}}}
        ok, _, score = score_case(
            _case(spec),
            '{"result": {"total": 42, "currency": "USD", "items": []},'
            ' "debug": true}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(spec),
            '{"result": {"total": 43, "currency": "USD"}}')
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_list_items_are_subsets(self):
        spec = {"type": "json_not_subset",
                "expected": {"items": [{"id": 1}, {"id": 2}]}}
        ok, _, score = score_case(
            _case(spec),
            '{"items": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, _ = score_case(
            _case(spec),
            '{"items": [{"id": 1, "name": "a"}, {"id": 3, "name": "b"}]}')
        self.assertTrue(ok)

    def test_list_length_and_order_matter(self):
        spec = {"type": "json_not_subset",
                "expected": {"items": [1, 2]}}
        for output in ['{"items": [1]}', '{"items": [1, 2, 3]}',
                       '{"items": [2, 1]}']:
            ok, _, score = score_case(_case(spec), output)
            self.assertTrue(ok, output)
            self.assertEqual(score, 1.0)

    def test_wrong_type_and_non_object_output_pass(self):
        spec = {"type": "json_not_subset",
                "expected": {"user": {"id": 7}}}
        ok, _, _ = score_case(_case(spec), '{"user": [7]}')
        self.assertTrue(ok)
        for output in ['[7]', '"failed"', "42", "null", "true"]:
            ok, _, score = score_case(
                _case({"type": "json_not_subset",
                       "expected": {"status": "failed"}}),
                output,
            )
            self.assertTrue(ok, output)
            self.assertEqual(score, 1.0)

    def test_empty_expected_fails_on_object_passes_on_non_object(self):
        # An empty expected object is a subset of any output
        # object, like json_subset passing vacuously there.
        spec = {"type": "json_not_subset", "expected": {}}
        ok, _, score = score_case(_case(spec), '{"anything": true}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(_case(spec), "[1, 2]")
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_int_and_float_are_equal(self):
        ok, _, score = score_case(
            _case({"type": "json_not_subset", "expected": {"total": 42}}),
            '{"total": 42.0, "extra": true}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_type_strictness(self):
        for expected, output in [({"flag": 1}, '{"flag": true}'),
                                 ({"flag": True}, '{"flag": 1}'),
                                 ({"total": 42}, '{"total": "42"}'),
                                 ({"note": None}, '{"note": false}'),
                                 ({"status": "failed"},
                                  '{"status": "Failed"}')]:
            ok, _, score = score_case(
                _case({"type": "json_not_subset", "expected": expected}),
                output,
            )
            self.assertTrue(ok, (expected, output))
            self.assertEqual(score, 1.0)

    def test_null_value_matches_and_fails(self):
        ok, _, score = score_case(
            _case({"type": "json_not_subset",
                   "expected": {"note": None}}),
            '{"note": null, "other": 1}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_invalid_json_output_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_subset", "expected": {"a": 1}}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "json_not_subset"}), "{}")

    def test_non_object_expected_raises(self):
        for expected in [[1, 2], "failed", 42, None, True]:
            with self.assertRaises(ValueError):
                score_case(
                    _case({"type": "json_not_subset",
                           "expected": expected}),
                    '{"a": 1}',
                )

    def test_non_serialisable_and_nan_expected_raise(self):
        for expected in [{"a": {1, 2}}, {"a": float("nan")},
                         {"a": float("inf")},
                         {"a": {"b": float("-inf")}}]:
            with self.assertRaises(ValueError):
                score_case(
                    _case({"type": "json_not_subset",
                           "expected": expected}),
                    "{}",
                )

    def test_tolerance_within_matches_and_fails(self):
        ok, _, score = score_case(
            _case({"type": "json_not_subset",
                   "expected": {"pi": 3.14}, "tolerance": 0.01}),
            '{"pi": 3.14159, "extra": 1}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_tolerance_outside_passes(self):
        ok, _, score = score_case(
            _case({"type": "json_not_subset",
                   "expected": {"pi": 3.14}, "tolerance": 0.001}),
            '{"pi": 3.14159}')
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_tolerance_applies_to_nested_numbers(self):
        spec = {"type": "json_not_subset",
                "expected": {"result": {"total": 42.0,
                                        "items": [1.5, 2.5]}},
                "tolerance": 0.1}
        ok, _, _ = score_case(
            _case(spec),
            '{"result": {"total": 42.05, "items": [1.55, 2.45],'
            ' "extra": true}}')
        self.assertFalse(ok)
        ok, _, _ = score_case(
            _case(spec),
            '{"result": {"total": 42.2, "items": [1.5, 2.5]}}')
        self.assertTrue(ok)

    def test_tolerance_zero_is_exact(self):
        spec = {"type": "json_not_subset",
                "expected": {"value": 1.5}, "tolerance": 0}
        ok, _, _ = score_case(_case(spec), '{"value": 1.5}')
        self.assertFalse(ok)
        ok, _, _ = score_case(_case(spec), '{"value": 1.5000001}')
        self.assertTrue(ok)

    def test_tolerance_does_not_loosen_non_numbers(self):
        ok, _, _ = score_case(
            _case({"type": "json_not_subset",
                   "expected": {"a": "x", "b": True},
                   "tolerance": 10}),
            '{"a": "y", "b": 1}')
        self.assertTrue(ok)

    def test_invalid_tolerance_raises(self):
        for tolerance in [-0.5, "0.5", True, float("nan"),
                          float("inf")]:
            with self.assertRaises(ValueError):
                score_case(
                    _case({"type": "json_not_subset",
                           "expected": {"a": 1},
                           "tolerance": tolerance}),
                    '{"a": 2}',
                )

    def test_negates_json_subset_on_valid_json(self):
        cases = [
            ({"expected": {"status": "ok", "total": 42}},
             '{"status": "ok", "total": 42, "extra": true}'),
            ({"expected": {"status": "ok", "total": 42}},
             '{"status": "ok", "total": 43}'),
            ({"expected": {"status": "ok", "total": 42}},
             '{"status": "ok"}'),
            ({"expected": {"result": {"total": 42}}},
             '{"result": {"total": 42, "items": []}}'),
            ({"expected": {"items": [{"id": 1}]}},
             '{"items": [{"id": 1, "name": "a"}]}'),
            ({"expected": {"items": [1, 2]}}, '{"items": [2, 1]}'),
            ({"expected": {"flag": 1}}, '{"flag": true}'),
            ({"expected": {"total": 42}}, '{"total": 42.0}'),
            ({"expected": {"note": None}}, '{"note": null}'),
            ({"expected": {}}, '{"anything": true}'),
            ({"expected": {}}, "[1, 2]"),
            ({"expected": {"status": "failed"}}, '"failed"'),
            ({"expected": {"pi": 3.14}, "tolerance": 0.01},
             '{"pi": 3.14159}'),
            ({"expected": {"pi": 3.14}, "tolerance": 0.001},
             '{"pi": 3.14159}'),
        ]
        for spec, output in cases:
            sub_ok, _, sub_score = score_case(
                _case({"type": "json_subset", **spec}), output)
            not_ok, _, not_score = score_case(
                _case({"type": "json_not_subset", **spec}), output)
            self.assertEqual(not_ok, not sub_ok, (spec, output))
            # All-or-nothing: complements json_subset only at its
            # 0.0/1.0 extremes, not at partial credit.
            self.assertIn(not_score, (0.0, 1.0), (spec, output))
            # (An empty expected against a non-object is the one
            # exception: json_subset fails it but still scores 1.0,
            # having zero expected leaves to miss.)
            if sub_score in (0.0, 1.0) and spec["expected"]:
                self.assertEqual(
                    not_score, 1.0 - sub_score, (spec, output))

    def test_invalid_json_fails_both_subset_scorers(self):
        for kind in ["json_subset", "json_not_subset"]:
            ok, _, score = score_case(
                _case({"type": kind, "expected": {"a": 1}}),
                "{not json",
            )
            self.assertFalse(ok, kind)
            self.assertEqual(score, 0.0, kind)

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "json-not-subset-demo",
                "cases": [
                    {
                        "id": "not-failed",
                        "prompt": "Return the status object.",
                        "scorer": {
                            "type": "json_not_subset",
                            "expected": {"status": "failed"},
                        },
                    }
                ],
            }
        )
        report = run_suite(
            suite, lambda prompt: '{"status": "ok", "total": 42}')
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestJsonNotSchemaScorer(unittest.TestCase):
    def test_different_shape_passes(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_schema",
                   "schema": {"error": "str"}}),
            '{"status": "ok", "total": 42}',
        )
        self.assertTrue(ok)
        self.assertIn("JSON shape does not match", detail)
        self.assertIn("error", detail)
        self.assertEqual(score, 1.0)

    def test_wrong_field_type_passes(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_schema",
                   "schema": {"name": "str", "age": "int"}}),
            '{"name": "ada", "age": "thirty-six"}',
        )
        self.assertTrue(ok)
        self.assertIn("$.age", detail)
        self.assertEqual(score, 1.0)

    def test_matching_shape_fails_despite_extra_keys(self):
        # Shape match, like json_schema: extra fields do not stop
        # the forbidden shape from matching.
        ok, detail, score = score_case(
            _case({"type": "json_not_schema",
                   "schema": {"error": "str"}}),
            '{"error": "boom", "request_id": "abc", "took_ms": 3}',
        )
        self.assertFalse(ok)
        self.assertIn("expected JSON not to match schema", detail)
        self.assertEqual(score, 0.0)

    def test_optional_field_absent_still_matches_and_fails(self):
        spec = {"type": "json_not_schema",
                "schema": {"name": "str", "nick?": "str"}}
        ok, _, score = score_case(_case(spec), '{"name": "ada"}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(
            _case(spec), '{"name": "ada", "nick": "countess"}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        # Present but the wrong type breaks the shape.
        ok, _, score = score_case(
            _case(spec), '{"name": "ada", "nick": 7}')
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_nested_shape_and_array(self):
        spec = {"type": "json_not_schema",
                "schema": {"user": {"id": "int"}, "tags": ["str"]}}
        ok, _, score = score_case(
            _case(spec),
            '{"user": {"id": 7, "name": "ada"}, "tags": ["a", "b"]}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        for output in ['{"user": {"id": "7"}, "tags": ["a"]}',
                       '{"user": {"id": 7}, "tags": ["a", 2]}',
                       '{"user": [7], "tags": []}',
                       '{"tags": []}']:
            ok, _, score = score_case(_case(spec), output)
            self.assertTrue(ok, output)
            self.assertEqual(score, 1.0)

    def test_top_level_type_and_array_schemas(self):
        for schema, matching, differing in [
            ("str", '"hello"', "42"),
            ("int", "42", "4.2"),
            ("number", "4.2", '"4.2"'),
            (["str"], '["a", "b"]', '["a", 2]'),
            (["int"], "[]", "[1, true]"),
        ]:
            spec = {"type": "json_not_schema", "schema": schema}
            ok, _, score = score_case(_case(spec), matching)
            self.assertFalse(ok, (schema, matching))
            self.assertEqual(score, 0.0)
            ok, _, score = score_case(_case(spec), differing)
            self.assertTrue(ok, (schema, differing))
            self.assertEqual(score, 1.0)

    def test_bool_is_not_int_or_number(self):
        for schema in [{"flag": "int"}, {"flag": "number"}, "int"]:
            ok, _, score = score_case(
                _case({"type": "json_not_schema", "schema": schema}),
                '{"flag": true}' if isinstance(schema, dict) else "true",
            )
            self.assertTrue(ok, schema)
            self.assertEqual(score, 1.0)
        ok, _, _ = score_case(
            _case({"type": "json_not_schema",
                   "schema": {"flag": "bool"}}),
            '{"flag": true}')
        self.assertFalse(ok)

    def test_non_object_output_passes_object_schema(self):
        spec = {"type": "json_not_schema",
                "schema": {"error": "str"}}
        for output in ['["error"]', '"error"', "42", "null", "true"]:
            ok, _, score = score_case(_case(spec), output)
            self.assertTrue(ok, output)
            self.assertEqual(score, 1.0)

    def test_empty_object_schema_fails_on_object_passes_elsewhere(self):
        # An empty object schema matches any output object, like
        # json_schema passing there.
        spec = {"type": "json_not_schema", "schema": {}}
        ok, _, score = score_case(_case(spec), '{"anything": true}')
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)
        ok, _, score = score_case(_case(spec), "[1, 2]")
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_invalid_json_output_fails_rather_than_passing(self):
        ok, detail, score = score_case(
            _case({"type": "json_not_schema",
                   "schema": {"error": "str"}}),
            "{not json",
        )
        self.assertFalse(ok)
        self.assertIn("not valid JSON", detail)
        self.assertEqual(score, 0.0)

    def test_missing_schema_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "json_not_schema"}), "{}")

    def test_malformed_schema_raises(self):
        for schema in ["string", "", 42, None, True, ["str", "int"],
                       [], {"age": "integer"}, {"tags": []},
                       {"tags": ["str", "int"]},
                       {"user": {"id": 7}},
                       {"user": None},
                       [{1: "str"}],
                       {"a": {"b": ["nope"]}}]:
            with self.assertRaises(ValueError, msg=repr(schema)):
                score_case(
                    _case({"type": "json_not_schema",
                           "schema": schema}),
                    '{"age": 36, "tags": [], "user": {"id": 7}}',
                )

    def test_malformed_schema_raises_even_when_unreached(self):
        # Whole-schema validation: a bad subschema behind an
        # absent optional field, or past an earlier mismatch,
        # is a scorer error rather than a pass.
        for schema, output in [
            ({"name": "str", "nick?": "string"}, '{"name": "ada"}'),
            ({"name": "str", "age": "integer"}, '{"name": 7}'),
            ({"error": "str", "detail?": []}, '{"status": "ok"}'),
        ]:
            with self.assertRaises(ValueError, msg=repr(schema)):
                score_case(
                    _case({"type": "json_not_schema",
                           "schema": schema}),
                    output,
                )
        # And before the output is even read.
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "json_not_schema",
                       "schema": {"age": "integer"}}),
                "{not json",
            )

    def test_negates_json_schema_on_valid_json(self):
        cases = [
            ({"name": "str", "age": "int"},
             '{"name": "ada", "age": 36, "extra": true}'),
            ({"name": "str", "age": "int"},
             '{"name": "ada", "age": "36"}'),
            ({"name": "str", "age": "int"}, '{"name": "ada"}'),
            ({"name": "str", "nick?": "str"}, '{"name": "ada"}'),
            ({"name": "str", "nick?": "str"},
             '{"name": "ada", "nick": 7}'),
            ({"user": {"id": "int"}, "tags": ["str"]},
             '{"user": {"id": 7}, "tags": ["a"]}'),
            ({"user": {"id": "int"}, "tags": ["str"]},
             '{"user": {"id": 7}, "tags": ["a", 2]}'),
            ({"flag": "int"}, '{"flag": true}'),
            ({"flag": "number"}, '{"flag": 1.5}'),
            ({}, '{"anything": true}'),
            ({}, "[1, 2]"),
            ("str", '"hello"'),
            ("str", "42"),
            (["int"], "[1, 2, 3]"),
            (["int"], "[]"),
            ({"error": "str"}, '"error"'),
            ({"error": "str"}, "null"),
        ]
        for schema, output in cases:
            schema_ok, _, schema_score = score_case(
                _case({"type": "json_schema", "schema": schema}),
                output)
            not_ok, _, not_score = score_case(
                _case({"type": "json_not_schema", "schema": schema}),
                output)
            self.assertEqual(not_ok, not schema_ok, (schema, output))
            self.assertEqual(
                not_score, 1.0 - schema_score, (schema, output))

    def test_invalid_json_fails_both_schema_scorers(self):
        for kind in ["json_schema", "json_not_schema"]:
            ok, _, score = score_case(
                _case({"type": kind, "schema": {"a": "int"}}),
                "{not json",
            )
            self.assertFalse(ok, kind)
            self.assertEqual(score, 0.0, kind)

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "json-not-schema-demo",
                "cases": [
                    {
                        "id": "not-an-error-object",
                        "prompt": "Return the status object.",
                        "scorer": {
                            "type": "json_not_schema",
                            "schema": {"error": "str"},
                        },
                    }
                ],
            }
        )
        report = run_suite(
            suite, lambda prompt: '{"status": "ok", "total": 42}')
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestIgnoreCaseScorers(unittest.TestCase):
    def test_contains_matches_other_case(self):
        ok, _, _ = score_case(
            _case(
                {"type": "contains", "substring": "HELLO", "ignore_case": True}
            ),
            "say hello there",
        )
        self.assertTrue(ok)

    def test_contains_is_case_sensitive_by_default(self):
        ok, _, _ = score_case(
            _case({"type": "contains", "substring": "HELLO"}),
            "say hello there",
        )
        self.assertFalse(ok)

    def test_contains_all_matches_mixed_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "contains_all",
                    "substrings": ["Hello", "WORLD"],
                    "ignore_case": True,
                }
            ),
            "hello world",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_contains_all_partial_credit_ignores_case(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "contains_all",
                    "substrings": ["hello", "WORLD"],
                    "ignore_case": True,
                }
            ),
            "hello there",
        )
        self.assertFalse(ok)
        self.assertIn("WORLD", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_contains_any_matches_other_case(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "contains_any",
                    "substrings": ["HELLO", "hi"],
                    "ignore_case": True,
                }
            ),
            "say hello",
        )
        self.assertTrue(ok)

    def test_not_contains_catches_other_case(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "not_contains",
                    "substrings": ["As an AI", "sorry"],
                    "ignore_case": True,
                }
            ),
            "AS AN AI language model, I cannot help.",
        )
        self.assertFalse(ok)
        self.assertIn("As an AI", detail)
        self.assertAlmostEqual(score, 0.5)

    def test_not_contains_passes_when_absent_in_any_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "not_contains",
                    "substrings": ["as an AI", "sorry"],
                    "ignore_case": True,
                }
            ),
            "Here is the refund policy.",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_starts_with_matches_other_case(self):
        ok, _, score = score_case(
            _case(
                {
                    "type": "starts_with",
                    "prefix": "the answer is",
                    "ignore_case": True,
                }
            ),
            "The Answer Is 42",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_starts_with_partial_credit_ignores_case(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "starts_with",
                    "prefix": "HELLO WORLD",
                    "ignore_case": True,
                }
            ),
            "hello there",
        )
        self.assertFalse(ok)
        self.assertIn("6 of 11", detail)
        self.assertAlmostEqual(score, 6 / 11)

    def test_ends_with_matches_other_case(self):
        ok, _, score = score_case(
            _case(
                {"type": "ends_with", "suffix": "IS 42", "ignore_case": True}
            ),
            "The answer is 42",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_ends_with_partial_credit_ignores_case(self):
        ok, detail, score = score_case(
            _case(
                {
                    "type": "ends_with",
                    "suffix": "HELLO WORLD",
                    "ignore_case": True,
                }
            ),
            "goodbye world",
        )
        self.assertFalse(ok)
        self.assertIn("6 of 11", detail)
        self.assertAlmostEqual(score, 6 / 11)

    def test_non_boolean_ignore_case_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case(
                    {
                        "type": "contains",
                        "substring": "hello",
                        "ignore_case": "true",
                    }
                ),
                "hello",
            )

    def test_ignore_case_false_is_case_sensitive(self):
        ok, _, _ = score_case(
            _case(
                {
                    "type": "contains",
                    "substring": "HELLO",
                    "ignore_case": False,
                }
            ),
            "say hello there",
        )
        self.assertFalse(ok)


class TestNumericScorer(unittest.TestCase):
    def test_within_tolerance(self):
        ok, _, _ = score_case(
            _case({"type": "numeric", "expected": 3.333, "tolerance": 0.001}),
            "3.3333",
        )
        self.assertTrue(ok)

    def test_outside_tolerance(self):
        ok, _, _ = score_case(
            _case({"type": "numeric", "expected": 3.333, "tolerance": 0.001}),
            "3.5",
        )
        self.assertFalse(ok)

    def test_number_embedded_in_text(self):
        ok, _, _ = score_case(
            _case({"type": "numeric", "expected": 42, "tolerance": 0}),
            "The answer is 42.",
        )
        self.assertTrue(ok)

    def test_no_number_fails(self):
        ok, _, _ = score_case(
            _case({"type": "numeric", "expected": 42, "tolerance": 0}), "nope"
        )
        self.assertFalse(ok)


class TestNotNumericScorer(unittest.TestCase):
    def test_outside_tolerance_above_passes(self):
        ok, detail, score = score_case(
            _case({"type": "not_numeric", "expected": 3.333,
                   "tolerance": 0.001}),
            "3.5",
        )
        self.assertTrue(ok)
        self.assertIn("outside 3.333 ± 0.001", detail)
        self.assertEqual(score, 1.0)

    def test_outside_tolerance_below_passes(self):
        ok, _, score = score_case(
            _case({"type": "not_numeric", "expected": 42,
                   "tolerance": 0.5}),
            "41",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_within_tolerance_fails_with_zero(self):
        # All-or-nothing: inside the tolerance scores 0.0
        # however close to its edge the value sits.
        ok, detail, score = score_case(
            _case({"type": "not_numeric", "expected": 3.333,
                   "tolerance": 0.001}),
            "3.3333",
        )
        self.assertFalse(ok)
        self.assertIn("expected outside 3.333 ± 0.001", detail)
        self.assertEqual(score, 0.0)

    def test_exactly_at_tolerance_boundary_fails(self):
        # Exactly tolerance away is within tolerance for
        # numeric, so it fails here on both sides.
        for output in ("42.5", "41.5"):
            ok, _, score = score_case(
                _case({"type": "not_numeric", "expected": 42,
                       "tolerance": 0.5}),
                output,
            )
            self.assertFalse(ok, output)
            self.assertEqual(score, 0.0, output)

    def test_just_outside_boundary_passes(self):
        for output in ("42.6", "41.4"):
            ok, _, score = score_case(
                _case({"type": "not_numeric", "expected": 42,
                       "tolerance": 0.5}),
                output,
            )
            self.assertTrue(ok, output)
            self.assertEqual(score, 1.0, output)

    def test_zero_tolerance_passes_any_other_number(self):
        ok, _, score = score_case(
            _case({"type": "not_numeric", "expected": 42,
                   "tolerance": 0}),
            "43",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_numeric", "expected": 42,
                   "tolerance": 0}),
            "42",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_tolerance_defaults_to_zero(self):
        ok, _, _ = score_case(
            _case({"type": "not_numeric", "expected": 42}), "43"
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "not_numeric", "expected": 42}), "42"
        )
        self.assertFalse(ok)

    def test_negative_expected(self):
        ok, _, score = score_case(
            _case({"type": "not_numeric", "expected": -10,
                   "tolerance": 1}),
            "0",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "not_numeric", "expected": -10,
                   "tolerance": 1}),
            "-10.5",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_number_embedded_in_text(self):
        ok, _, _ = score_case(
            _case({"type": "not_numeric", "expected": 0,
                   "tolerance": 0.001}),
            "The answer is 42.",
        )
        self.assertTrue(ok)
        # Only the first number counts, like numeric.
        ok, _, _ = score_case(
            _case({"type": "not_numeric", "expected": 42,
                   "tolerance": 0}),
            "42 out of 100",
        )
        self.assertFalse(ok)

    def test_float_and_scientific_notation(self):
        ok, _, _ = score_case(
            _case({"type": "not_numeric", "expected": 0.5,
                   "tolerance": 0.1}),
            "1.5",
        )
        self.assertTrue(ok)
        ok, _, _ = score_case(
            _case({"type": "not_numeric", "expected": 0.5,
                   "tolerance": 0.1}),
            "5e-1",
        )
        self.assertFalse(ok)

    def test_no_number_fails_with_zero(self):
        # No value to place outside the tolerance: fails rather
        # than passing, exactly like numeric.
        ok, detail, score = score_case(
            _case({"type": "not_numeric", "expected": 42,
                   "tolerance": 0}),
            "no digits here",
        )
        self.assertFalse(ok)
        self.assertIn("no number in output", detail)
        self.assertEqual(score, 0.0)

    def test_missing_expected_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_numeric", "tolerance": 0.1}),
                "42",
            )

    def test_non_numeric_expected_raises(self):
        for expected in ("42", True, None, [42]):
            with self.assertRaises(ValueError, msg=repr(expected)):
                score_case(
                    _case({"type": "not_numeric",
                           "expected": expected}),
                    "42",
                )

    def test_nan_and_infinite_expected_raise(self):
        for expected in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError, msg=repr(expected)):
                score_case(
                    _case({"type": "not_numeric",
                           "expected": expected}),
                    "42",
                )

    def test_negative_tolerance_raises(self):
        with self.assertRaises(ValueError):
            score_case(
                _case({"type": "not_numeric", "expected": 42,
                       "tolerance": -1}),
                "43",
            )

    def test_non_numeric_tolerance_raises(self):
        for tolerance in ("0.1", True, None):
            with self.assertRaises(ValueError, msg=repr(tolerance)):
                score_case(
                    _case({"type": "not_numeric", "expected": 42,
                           "tolerance": tolerance}),
                    "43",
                )

    def test_nan_and_infinite_tolerance_raise(self):
        for tolerance in (float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=repr(tolerance)):
                score_case(
                    _case({"type": "not_numeric", "expected": 42,
                           "tolerance": tolerance}),
                    "43",
                )

    def test_negates_numeric(self):
        # The pass verdict negates numeric on the same expected
        # value and tolerance whenever the output carries a
        # number, and the all-or-nothing score complements it.
        # An output with no number fails both, so it is pinned
        # separately above.
        specs = (
            {"expected": 42, "tolerance": 0},
            {"expected": 42, "tolerance": 0.5},
            {"expected": 0, "tolerance": 0.001},
            {"expected": -10, "tolerance": 1},
            {"expected": 3.333, "tolerance": 0.001},
            {"expected": 0.5, "tolerance": 0.1},
        )
        outputs = (
            "-100",
            "-11",
            "-10.5",
            "-9",
            "0",
            "0.5",
            "1.5",
            "3.3333",
            "3.5",
            "41.4",
            "41.5",
            "42",
            "42.5",
            "42.6",
            "100",
            "The answer is 42.",
        )
        for spec in specs:
            for output in outputs:
                numeric = score_case(
                    _case({"type": "numeric", **spec}), output
                )
                negated = score_case(
                    _case({"type": "not_numeric", **spec}), output
                )
                self.assertEqual(
                    negated[0], not numeric[0], (spec, output)
                )
                self.assertEqual(
                    negated[2], 1.0 - numeric[2], (spec, output)
                )

    def test_flows_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "not-numeric-demo",
                "cases": [
                    {
                        "id": "moved",
                        "prompt": "Give a nonzero measurement.",
                        "scorer": {
                            "type": "not_numeric",
                            "expected": 0,
                            "tolerance": 0.001,
                        },
                    }
                ],
            }
        )
        report = run_suite(suite, lambda prompt: "42")
        self.assertEqual(report.passed, 1)
        self.assertEqual(report.results[0].score, 1.0)


class TestUnknownScorer(unittest.TestCase):
    def test_unknown_type_raises(self):
        with self.assertRaises(ValueError):
            score_case(_case({"type": "vibes"}), "x")


class TestRunner(unittest.TestCase):
    def _suite(self):
        return Suite(
            name="demo",
            cases=[
                Case("ok-1", "q1", {"type": "exact", "expected": "yes"}),
                Case("ok-2", "q2", {"type": "exact", "expected": "yes"}),
                Case("bad-1", "q3", {"type": "exact", "expected": "yes"}),
            ],
        )

    def test_aggregates_pass_rate(self):
        def agent(prompt):
            return "yes" if prompt in ("q1", "q2") else "no"

        report = run_suite(self._suite(), agent)
        self.assertEqual(report.total, 3)
        self.assertEqual(report.passed, 2)
        self.assertAlmostEqual(report.pass_rate, 2 / 3)
        self.assertEqual([r.case_id for r in report.results if r.passed],
                         ["ok-1", "ok-2"])

    def test_latency_recorded(self):
        report = run_suite(self._suite(), lambda prompt: "yes")
        for r in report.results:
            self.assertGreaterEqual(r.latency_ms, 0.0)

    def test_tokens_recorded_when_agent_reports_them(self):
        def agent(prompt):
            return ("yes", 17)

        report = run_suite(self._suite(), agent)
        self.assertEqual(report.total_tokens, 51)
        self.assertTrue(all(r.tokens == 17 for r in report.results))

    def test_tokens_none_when_agent_returns_plain_string(self):
        report = run_suite(self._suite(), lambda prompt: "yes")
        self.assertIsNone(report.total_tokens)

    def test_failing_agent_reported_as_failing(self):
        report = run_suite(self._suite(), lambda prompt: "wrong answer")
        self.assertEqual(report.passed, 0)
        self.assertTrue(all(not r.passed for r in report.results))

    def test_crashing_agent_fails_the_case_and_run_continues(self):
        def agent(prompt):
            if prompt == "q2":
                raise RuntimeError("boom")
            return "yes"

        report = run_suite(self._suite(), agent)
        self.assertEqual(report.passed, 2)
        failed = [r for r in report.results if not r.passed]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].case_id, "ok-2")
        self.assertIn("RuntimeError", failed[0].detail)

    def test_dict_return_with_tokens(self):
        def agent(prompt):
            return {"output": "yes", "tokens": 5}

        report = run_suite(self._suite(), agent)
        self.assertEqual(report.total_tokens, 15)

    def test_summary_table_mentions_pass_and_fail(self):
        report = run_suite(self._suite(), lambda prompt: "yes")
        text = format_summary(report)
        self.assertIn("3/3", text)
        self.assertIn("PASS", text)


class TestTimeouts(unittest.TestCase):
    def _timeout_case(self, timeout, prompt="q"):
        return Case(
            "slow", prompt, {"type": "exact", "expected": "x"}, timeout=timeout
        )

    def test_timeout_parsed_from_dict_and_round_trips(self):
        case = Case.from_dict(
            {
                "id": "c",
                "prompt": "p",
                "scorer": {"type": "exact", "expected": "x"},
                "timeout": 2,
            }
        )
        self.assertEqual(case.timeout, 2.0)
        self.assertEqual(case.to_dict()["timeout"], 2.0)

    def test_timeout_absent_by_default(self):
        case = Case.from_dict(
            {"id": "c", "prompt": "p", "scorer": {"type": "exact", "expected": "x"}}
        )
        self.assertIsNone(case.timeout)
        self.assertNotIn("timeout", case.to_dict())

    def test_invalid_timeout_rejected(self):
        for bad in (0, -1, "soon"):
            with self.assertRaises(ValueError):
                Case.from_dict(
                    {
                        "id": "c",
                        "prompt": "p",
                        "scorer": {"type": "exact", "expected": "x"},
                        "timeout": bad,
                    }
                )

    def test_slow_agent_times_out_and_run_continues(self):
        suite = Suite(
            "t",
            [
                self._timeout_case(0.05, prompt="q1"),
                Case("fast", "q2", {"type": "exact", "expected": "y"}),
            ],
        )

        def agent(prompt):
            if prompt == "q1":
                time.sleep(0.5)
                return "x"
            return "y"

        report = run_suite(suite, agent)
        self.assertEqual(report.total, 2)
        self.assertEqual(report.passed, 1)
        slow = report.results[0]
        self.assertFalse(slow.passed)
        self.assertTrue(slow.timed_out)
        self.assertIn("timed out", slow.detail)
        self.assertIn("0.05", slow.detail)
        # Failed at the timeout, not after the agent's 0.5 s sleep.
        self.assertGreaterEqual(slow.latency_ms, 40)
        self.assertLess(slow.latency_ms, 400)
        self.assertFalse(report.results[1].timed_out)
        self.assertTrue(report.results[1].passed)

    def test_fast_agent_within_timeout_passes(self):
        suite = Suite("t", [self._timeout_case(5)])
        report = run_suite(suite, lambda prompt: "x")
        self.assertEqual(report.passed, 1)
        self.assertFalse(report.results[0].timed_out)

    def test_timeout_reported_in_json_report(self):
        suite = Suite("t", [self._timeout_case(0.05)])

        def agent(prompt):
            time.sleep(0.5)
            return "x"

        report = run_suite(suite, agent)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            report.save(path)
            loaded = load_report(path)
        result = loaded["results"][0]
        self.assertFalse(result["passed"])
        self.assertTrue(result["timed_out"])
        self.assertIn("timed out", result["detail"])

    def test_summary_marks_timeout(self):
        suite = Suite("t", [self._timeout_case(0.05)])

        def agent(prompt):
            time.sleep(0.5)
            return "x"

        report = run_suite(suite, agent)
        self.assertIn("TIMEOUT", format_summary(report))


class TestReportRoundTrip(unittest.TestCase):
    def test_json_report_round_trips(self):
        suite = Suite("rt", [Case("a", "q", {"type": "exact", "expected": "x"})])
        report = run_suite(suite, lambda prompt: "x")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            report.save(path)
            loaded = load_report(path)
        self.assertEqual(loaded["suite"], "rt")
        self.assertEqual(loaded["total"], 1)
        self.assertEqual(loaded["passed"], 1)
        self.assertEqual(loaded["results"][0]["case_id"], "a")
        self.assertTrue(loaded["results"][0]["passed"])


class TestLoadSuite(unittest.TestCase):
    def test_loads_json_suite(self):
        data = {
            "name": "s",
            "cases": [
                {"id": "c1", "prompt": "p", "scorer": {"type": "exact", "expected": "e"}}
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "suite.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            suite = load_suite(path)
        self.assertEqual(suite.name, "s")
        self.assertEqual(len(suite.cases), 1)
        self.assertEqual(suite.cases[0].id, "c1")


class TestWeightsAndPartialCredit(unittest.TestCase):
    def test_weight_defaults_to_one_and_round_trips(self):
        case = Case.from_dict(
            {"id": "c", "prompt": "p", "scorer": {"type": "exact", "expected": "x"}}
        )
        self.assertEqual(case.weight, 1.0)
        self.assertNotIn("weight", case.to_dict())

    def test_weight_parsed_from_dict_and_round_trips(self):
        case = Case.from_dict(
            {
                "id": "c",
                "prompt": "p",
                "scorer": {"type": "exact", "expected": "x"},
                "weight": 2.5,
            }
        )
        self.assertEqual(case.weight, 2.5)
        self.assertEqual(case.to_dict()["weight"], 2.5)

    def test_invalid_weight_rejected(self):
        for bad in (0, -1, "heavy"):
            with self.assertRaises(ValueError):
                Case.from_dict(
                    {
                        "id": "c",
                        "prompt": "p",
                        "scorer": {"type": "exact", "expected": "x"},
                        "weight": bad,
                    }
                )

    def test_pass_scores_one_and_fail_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "exact", "expected": "19"}), "19"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)
        ok, _, score = score_case(
            _case({"type": "exact", "expected": "19"}), "20"
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_contains_all_partial_credit_is_fraction_found(self):
        ok, _, score = score_case(
            _case(
                {"type": "contains_all", "substrings": ["a", "b", "c", "d"]}
            ),
            "a c here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.5)

    def test_contains_all_none_found_scores_zero(self):
        ok, _, score = score_case(
            _case({"type": "contains_all", "substrings": ["a", "b"]}),
            "nothing here",
        )
        self.assertFalse(ok)
        self.assertEqual(score, 0.0)

    def test_contains_all_all_found_scores_one(self):
        ok, _, score = score_case(
            _case({"type": "contains_all", "substrings": ["a", "b"]}),
            "a and b",
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_contains_all_empty_list_scores_one(self):
        ok, _, score = score_case(
            _case({"type": "contains_all", "substrings": []}), "anything"
        )
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

    def test_weighted_score_aggregates_by_weight(self):
        suite = Suite(
            "w",
            [
                Case("heavy", "q1", {"type": "exact", "expected": "yes"}, weight=2),
                Case("light", "q2", {"type": "exact", "expected": "yes"}, weight=1),
            ],
        )
        report = run_suite(suite, lambda prompt: "yes" if prompt == "q1" else "no")
        self.assertEqual(report.total_weight, 3)
        self.assertEqual(report.earned_weight, 2.0)
        self.assertAlmostEqual(report.weighted_score, 2 / 3)
        self.assertEqual(report.results[0].weight, 2)
        self.assertEqual(report.results[0].score, 1.0)
        self.assertEqual(report.results[1].score, 0.0)

    def test_partial_credit_contributes_to_weighted_score(self):
        suite = Suite(
            "p",
            [
                Case(
                    "multi",
                    "q",
                    {"type": "contains_all", "substrings": ["a", "b"]},
                    weight=2,
                ),
            ],
        )
        report = run_suite(suite, lambda prompt: "a only")
        self.assertFalse(report.results[0].passed)
        self.assertEqual(report.results[0].score, 0.5)
        self.assertEqual(report.earned_weight, 1.0)
        self.assertEqual(report.weighted_score, 0.5)

    def test_weighted_fields_in_json_report(self):
        suite = Suite(
            "w",
            [Case("a", "q", {"type": "exact", "expected": "x"}, weight=3)],
        )
        report = run_suite(suite, lambda prompt: "x")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            report.save(path)
            loaded = load_report(path)
        self.assertEqual(loaded["total_weight"], 3)
        self.assertEqual(loaded["earned_weight"], 3.0)
        self.assertEqual(loaded["weighted_score"], 1.0)
        self.assertEqual(loaded["results"][0]["score"], 1.0)
        self.assertEqual(loaded["results"][0]["weight"], 3)

    def test_summary_reports_weighted_score(self):
        suite = Suite(
            "w",
            [
                Case("a", "q1", {"type": "exact", "expected": "x"}, weight=2),
                Case("b", "q2", {"type": "exact", "expected": "x"}, weight=1),
            ],
        )
        report = run_suite(suite, lambda prompt: "x" if prompt == "q1" else "y")
        text = format_summary(report)
        self.assertIn("Weighted score: 2.00/3 (66.7%)", text)
        self.assertIn("1.00", text)
        self.assertIn("0.00", text)


class TestParallelExecution(unittest.TestCase):
    def _suite(self, n=4, delay=0.3):
        return Suite(
            "p",
            [
                Case(f"c{i}", f"q{i}", {"type": "exact", "expected": "yes"})
                for i in range(n)
            ],
        )

    def _sleepy_agent(self, delay=0.3):
        def agent(prompt):
            time.sleep(delay)
            return "yes"

        return agent

    def test_parallel_matches_sequential_verdicts_and_order(self):
        suite = self._suite()
        agent = self._sleepy_agent(0.05)
        seq = run_suite(suite, agent)
        par = run_suite(suite, agent, workers=4)
        self.assertEqual(
            [r.case_id for r in par.results],
            [r.case_id for r in seq.results],
        )
        self.assertEqual(
            [r.passed for r in par.results],
            [r.passed for r in seq.results],
        )
        self.assertEqual(par.passed, 4)

    def test_parallel_is_actually_faster(self):
        suite = self._suite(n=4, delay=0.3)
        t0 = time.perf_counter()
        report = run_suite(suite, self._sleepy_agent(0.3), workers=4)
        wall = time.perf_counter() - t0
        self.assertEqual(report.passed, 4)
        # Sequential would take ~1.2 s; parallel should take ~0.3 s.
        self.assertLess(wall, 0.9)

    def test_workers_one_matches_default(self):
        suite = self._suite()
        agent = self._sleepy_agent(0.01)
        default = run_suite(suite, agent)
        one = run_suite(suite, agent, workers=1)
        self.assertEqual(
            [r.case_id for r in one.results],
            [r.case_id for r in default.results],
        )
        self.assertEqual(one.passed, default.passed)

    def test_hung_case_times_out_while_others_complete_in_parallel(self):
        suite = Suite(
            "p",
            [
                Case("slow", "q1", {"type": "exact", "expected": "x"}, timeout=0.05),
                Case("fast-1", "q2", {"type": "exact", "expected": "y"}),
                Case("fast-2", "q3", {"type": "exact", "expected": "y"}),
            ],
        )

        def agent(prompt):
            if prompt == "q1":
                time.sleep(0.5)
                return "x"
            return "y"

        t0 = time.perf_counter()
        report = run_suite(suite, agent, workers=3)
        wall = time.perf_counter() - t0
        self.assertEqual(report.total, 3)
        self.assertEqual(report.passed, 2)
        slow = report.results[0]
        self.assertFalse(slow.passed)
        self.assertTrue(slow.timed_out)
        self.assertTrue(report.results[1].passed)
        self.assertTrue(report.results[2].passed)
        # The hung case must not stall the run past its own timeout.
        self.assertLess(wall, 0.4)

    def test_results_stay_in_suite_order_when_later_case_finishes_first(self):
        suite = Suite(
            "p",
            [
                Case("slow", "q1", {"type": "exact", "expected": "x"}),
                Case("fast", "q2", {"type": "exact", "expected": "y"}),
            ],
        )

        def agent(prompt):
            if prompt == "q1":
                time.sleep(0.2)
                return "x"
            return "y"

        report = run_suite(suite, agent, workers=2)
        self.assertEqual(
            [r.case_id for r in report.results], ["slow", "fast"]
        )
        self.assertEqual(report.passed, 2)

    def test_invalid_workers_rejected(self):
        suite = self._suite()
        for bad in (0, -1, "two", 2.5, True):
            with self.assertRaises(ValueError):
                run_suite(suite, lambda prompt: "yes", workers=bad)

    def test_cli_workers_flag_runs_suite(self):
        from agent_evals.cli import main

        data = {
            "name": "cli-p",
            "cases": [
                {
                    "id": "add",
                    "prompt": "2 + 3",
                    "scorer": {"type": "exact", "expected": "5"},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "suite.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            code = main(
                [
                    "--suite",
                    path,
                    "--agent",
                    "examples.calculator_agent:agent",
                    "--workers",
                    "2",
                ]
            )
        self.assertEqual(code, 0)

    def test_cli_rejects_non_positive_workers(self):
        from agent_evals.cli import main

        with self.assertRaises(SystemExit):
            main(
                [
                    "--suite",
                    "examples/calculator.json",
                    "--agent",
                    "examples.calculator_agent:agent",
                    "--workers",
                    "0",
                ]
            )


class TestLatencyBudgets(unittest.TestCase):
    def _budget_case(self, budget_ms, prompt="q"):
        return Case(
            "budget",
            prompt,
            {"type": "exact", "expected": "x"},
            max_latency_ms=budget_ms,
        )

    def test_budget_parsed_from_dict_and_round_trips(self):
        case = Case.from_dict(
            {
                "id": "c",
                "prompt": "p",
                "scorer": {"type": "exact", "expected": "x"},
                "max_latency_ms": 250,
            }
        )
        self.assertEqual(case.max_latency_ms, 250.0)
        self.assertEqual(case.to_dict()["max_latency_ms"], 250.0)

    def test_budget_absent_by_default(self):
        case = Case.from_dict(
            {"id": "c", "prompt": "p", "scorer": {"type": "exact", "expected": "x"}}
        )
        self.assertIsNone(case.max_latency_ms)
        self.assertNotIn("max_latency_ms", case.to_dict())

    def test_invalid_budget_rejected(self):
        for bad in (0, -1, "fast"):
            with self.assertRaises(ValueError):
                Case.from_dict(
                    {
                        "id": "c",
                        "prompt": "p",
                        "scorer": {"type": "exact", "expected": "x"},
                        "max_latency_ms": bad,
                    }
                )

    def test_within_budget_passes(self):
        suite = Suite("b", [self._budget_case(5000)])
        report = run_suite(suite, lambda prompt: "x")
        result = report.results[0]
        self.assertTrue(result.passed)
        self.assertFalse(result.budget_violated)
        self.assertEqual(result.max_latency_ms, 5000.0)
        self.assertEqual(report.budget_violations, 0)

    def test_over_budget_is_flagged_not_passed(self):
        suite = Suite("b", [self._budget_case(10)])

        def agent(prompt):
            time.sleep(0.1)
            return "x"

        report = run_suite(suite, agent)
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.budget_violated)
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.max_latency_ms, 10.0)
        self.assertGreater(result.latency_ms, 10.0)
        self.assertIn("latency budget", result.detail)
        self.assertIn("10 ms", result.detail)
        self.assertEqual(report.budget_violations, 1)
        self.assertEqual(report.passed, 0)

    def test_no_budget_leaves_slow_pass_unchanged(self):
        suite = Suite(
            "b", [Case("slow", "q", {"type": "exact", "expected": "x"})]
        )

        def agent(prompt):
            time.sleep(0.1)
            return "x"

        report = run_suite(suite, agent)
        result = report.results[0]
        self.assertTrue(result.passed)
        self.assertFalse(result.budget_violated)
        self.assertIsNone(result.max_latency_ms)
        self.assertEqual(report.budget_violations, 0)

    def test_failing_case_is_not_a_budget_violation(self):
        suite = Suite("b", [self._budget_case(10)])

        def agent(prompt):
            time.sleep(0.1)
            return "wrong"

        report = run_suite(suite, agent)
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertFalse(result.budget_violated)
        self.assertNotIn("latency budget", result.detail)
        self.assertEqual(report.budget_violations, 0)

    def test_timed_out_case_is_not_a_budget_violation(self):
        suite = Suite(
            "b",
            [
                Case(
                    "slow",
                    "q",
                    {"type": "exact", "expected": "x"},
                    timeout=0.05,
                    max_latency_ms=10,
                )
            ],
        )

        def agent(prompt):
            time.sleep(0.5)
            return "x"

        report = run_suite(suite, agent)
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.timed_out)
        self.assertFalse(result.budget_violated)
        self.assertEqual(report.budget_violations, 0)

    def test_budget_fields_in_json_report(self):
        suite = Suite("b", [self._budget_case(10)])

        def agent(prompt):
            time.sleep(0.1)
            return "x"

        report = run_suite(suite, agent)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            report.save(path)
            loaded = load_report(path)
        self.assertEqual(loaded["budget_violations"], 1)
        result = loaded["results"][0]
        self.assertFalse(result["passed"])
        self.assertTrue(result["budget_violated"])
        self.assertEqual(result["max_latency_ms"], 10.0)
        self.assertIn("latency budget", result["detail"])

    def test_summary_marks_budget_violation(self):
        suite = Suite("b", [self._budget_case(10)])

        def agent(prompt):
            time.sleep(0.1)
            return "x"

        report = run_suite(suite, agent)
        text = format_summary(report)
        self.assertIn("BUDGET", text)
        self.assertIn("Budget violations: 1", text)

    def test_cli_fail_on_budget_flag(self):
        from agent_evals.cli import main

        data = {
            "name": "cli-b",
            "cases": [
                {
                    "id": "slow",
                    "prompt": "2 + 3",
                    "scorer": {"type": "exact", "expected": "5"},
                    "max_latency_ms": 0.01,
                }
            ],
        }
        # The calculator agent answers correctly but takes far longer
        # than 0.01 ms, so the case is a budget violation: reported as a
        # failure, but the run only fails the CLI when --fail-on-budget
        # is given.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "suite.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            code = main(
                [
                    "--suite",
                    path,
                    "--agent",
                    "examples.calculator_agent:agent",
                ]
            )
            self.assertEqual(code, 0)
            code = main(
                [
                    "--suite",
                    path,
                    "--agent",
                    "examples.calculator_agent:agent",
                    "--fail-on-budget",
                ]
            )
            self.assertEqual(code, 1)


class TestTokenBudgets(unittest.TestCase):
    def _cost_case(self, budget, prompt="q"):
        return Case(
            "cost",
            prompt,
            {"type": "exact", "expected": "x"},
            max_tokens=budget,
        )

    def _token_agent(self, tokens):
        def agent(prompt):
            return "x", tokens

        return agent

    def test_budget_parsed_from_dict_and_round_trips(self):
        case = Case.from_dict(
            {
                "id": "c",
                "prompt": "p",
                "scorer": {"type": "exact", "expected": "x"},
                "max_tokens": 100,
            }
        )
        self.assertEqual(case.max_tokens, 100)
        self.assertEqual(case.to_dict()["max_tokens"], 100)

    def test_budget_absent_by_default(self):
        case = Case.from_dict(
            {"id": "c", "prompt": "p", "scorer": {"type": "exact", "expected": "x"}}
        )
        self.assertIsNone(case.max_tokens)
        self.assertNotIn("max_tokens", case.to_dict())

    def test_invalid_budget_rejected(self):
        for bad in (0, -1, "many", 1.5, True):
            with self.assertRaises(ValueError):
                Case.from_dict(
                    {
                        "id": "c",
                        "prompt": "p",
                        "scorer": {"type": "exact", "expected": "x"},
                        "max_tokens": bad,
                    }
                )

    def test_adding_a_budget_changes_the_fingerprint(self):
        plain = Case("c", "p", {"type": "exact", "expected": "x"})
        budgeted = Case(
            "c", "p", {"type": "exact", "expected": "x"}, max_tokens=100
        )
        self.assertNotEqual(plain.fingerprint(), budgeted.fingerprint())

    def test_within_budget_passes(self):
        suite = Suite("b", [self._cost_case(100)])
        report = run_suite(suite, self._token_agent(42))
        result = report.results[0]
        self.assertTrue(result.passed)
        self.assertFalse(result.cost_violated)
        self.assertEqual(result.max_tokens, 100)
        self.assertEqual(result.tokens, 42)
        self.assertEqual(report.cost_violations, 0)

    def test_at_budget_passes(self):
        suite = Suite("b", [self._cost_case(100)])
        report = run_suite(suite, self._token_agent(100))
        self.assertTrue(report.results[0].passed)
        self.assertFalse(report.results[0].cost_violated)

    def test_over_budget_is_flagged_not_passed(self):
        suite = Suite("b", [self._cost_case(100)])
        report = run_suite(suite, self._token_agent(250))
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.cost_violated)
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.max_tokens, 100)
        self.assertEqual(result.tokens, 250)
        self.assertIn("token budget", result.detail)
        self.assertIn("250 tokens > 100 tokens", result.detail)
        self.assertEqual(report.cost_violations, 1)
        self.assertEqual(report.passed, 0)

    def test_no_tokens_reported_leaves_pass_unchanged(self):
        # An agent that returns a plain string reports no token count,
        # so the budget has nothing to compare against and cannot trip.
        suite = Suite("b", [self._cost_case(100)])
        report = run_suite(suite, lambda prompt: "x")
        result = report.results[0]
        self.assertTrue(result.passed)
        self.assertFalse(result.cost_violated)
        self.assertIsNone(result.tokens)
        self.assertEqual(report.cost_violations, 0)

    def test_failing_case_is_not_a_cost_violation(self):
        suite = Suite(
            "b",
            [Case("c", "q", {"type": "exact", "expected": "x"}, max_tokens=100)],
        )
        report = run_suite(suite, lambda prompt: ("wrong", 250))
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertFalse(result.cost_violated)
        self.assertNotIn("token budget", result.detail)
        self.assertEqual(report.cost_violations, 0)

    def test_timed_out_case_is_not_a_cost_violation(self):
        suite = Suite(
            "b",
            [
                Case(
                    "slow",
                    "q",
                    {"type": "exact", "expected": "x"},
                    timeout=0.05,
                    max_tokens=1,
                )
            ],
        )

        def agent(prompt):
            time.sleep(0.5)
            return "x", 100

        report = run_suite(suite, agent)
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.timed_out)
        self.assertFalse(result.cost_violated)
        self.assertEqual(report.cost_violations, 0)

    def test_latency_budget_is_checked_before_token_budget(self):
        # A case over both budgets is a latency violation, not both:
        # one verdict, one reason.
        suite = Suite(
            "b",
            [
                Case(
                    "both",
                    "q",
                    {"type": "exact", "expected": "x"},
                    max_latency_ms=10,
                    max_tokens=1,
                )
            ],
        )

        def agent(prompt):
            time.sleep(0.1)
            return "x", 100

        report = run_suite(suite, agent)
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.budget_violated)
        self.assertFalse(result.cost_violated)
        self.assertEqual(report.budget_violations, 1)
        self.assertEqual(report.cost_violations, 0)

    def test_cost_fields_in_json_report(self):
        suite = Suite("b", [self._cost_case(100)])
        report = run_suite(suite, self._token_agent(250))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            report.save(path)
            loaded = load_report(path)
        self.assertEqual(loaded["cost_violations"], 1)
        result = loaded["results"][0]
        self.assertFalse(result["passed"])
        self.assertTrue(result["cost_violated"])
        self.assertEqual(result["max_tokens"], 100)
        self.assertEqual(result["tokens"], 250)
        self.assertIn("token budget", result["detail"])

    def test_summary_marks_cost_violation(self):
        suite = Suite("b", [self._cost_case(100)])
        report = run_suite(suite, self._token_agent(250))
        text = format_summary(report)
        self.assertIn("COST", text)
        self.assertIn("Cost violations: 1", text)

    def test_cli_fail_on_cost_flag(self):
        from agent_evals.cli import main

        data = {
            "name": "cli-c",
            "cases": [
                {
                    "id": "chatty",
                    "prompt": "2 + 3",
                    "scorer": {"type": "exact", "expected": "5"},
                    "max_tokens": 10,
                }
            ],
        }
        agent_src = (
            "def agent(prompt):\n"
            "    return \"5\", 120\n"
        )
        # The agent answers correctly but reports 120 tokens against
        # a 10-token budget: a cost violation, reported as a failure,
        # but the run only fails the CLI when --fail-on-cost is given.
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "token_agent.py"), "w") as f:
                f.write(agent_src)
            path = os.path.join(tmp, "suite.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            sys.path.insert(0, tmp)
            try:
                code = main(
                    ["--suite", path, "--agent", "token_agent:agent"]
                )
                self.assertEqual(code, 0)
                code = main(
                    [
                        "--suite",
                        path,
                        "--agent",
                        "token_agent:agent",
                        "--fail-on-cost",
                    ]
                )
                self.assertEqual(code, 1)
            finally:
                sys.path.remove(tmp)
                sys.modules.pop("token_agent", None)


class TestFailOnScore(unittest.TestCase):
    def _score_suite(self, threshold=None):
        # A contains_all case over four substrings with a per-case
        # threshold of 0.75: an agent answering three of the four
        # passes with a score of 0.75, so it is exactly the kind of
        # partial-credit pass the --fail-on-score gate is for.
        case = {
            "id": "mostly",
            "prompt": "list a b c d",
            "scorer": {
                "type": "contains_all",
                "substrings": ["a", "b", "c", "d"],
            },
        }
        if threshold is not None:
            case["threshold"] = threshold
        return {"name": "cli-s", "cases": [case]}

    def _partial_agent_src(self):
        return "def agent(prompt):\n    return \"a b c\"\n"

    def _run_cli(self, tmp, suite_data, args, agent_src=None):
        from agent_evals.cli import main

        path = os.path.join(tmp, "suite.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(suite_data, f)
        if agent_src is not None:
            with open(os.path.join(tmp, "partial_agent.py"), "w") as f:
                f.write(agent_src)
            sys.path.insert(0, tmp)
        try:
            return main(
                ["--suite", path, "--agent", "partial_agent:agent"] + args
            )
        finally:
            if agent_src is not None:
                sys.path.remove(tmp)
                sys.modules.pop("partial_agent", None)

    def test_cli_fail_on_score_flag(self):
        # The agent finds 3 of 4 substrings: score 0.75, passed at
        # the case threshold 0.75. Without the flag the run passes;
        # with --fail-on-score 0.9 the same pass fails the run, and
        # at the score itself (0.75) it passes, since the gate only
        # trips below the threshold.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                self._run_cli(
                    tmp,
                    self._score_suite(threshold=0.75),
                    [],
                    agent_src=self._partial_agent_src(),
                ),
                0,
            )
            self.assertEqual(
                self._run_cli(
                    tmp,
                    self._score_suite(threshold=0.75),
                    ["--fail-on-score", "0.9"],
                    agent_src=self._partial_agent_src(),
                ),
                1,
            )
            self.assertEqual(
                self._run_cli(
                    tmp,
                    self._score_suite(threshold=0.75),
                    ["--fail-on-score", "0.75"],
                    agent_src=self._partial_agent_src(),
                ),
                0,
            )
            self.assertEqual(
                self._run_cli(
                    tmp,
                    self._score_suite(threshold=0.75),
                    ["--fail-on-score", "0.5"],
                    agent_src=self._partial_agent_src(),
                ),
                0,
            )

    def test_cli_fail_on_score_rejects_out_of_range(self):
        from agent_evals.cli import main

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "suite.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self._score_suite(threshold=0.75), f)
            for bad in ("1.5", "-0.1", "nan", "inf"):
                with self.assertRaises(SystemExit) as ctx:
                    main(
                        [
                            "--suite",
                            path,
                            "--agent",
                            "partial_agent:agent",
                            "--fail-on-score",
                            bad,
                        ]
                    )
                self.assertEqual(ctx.exception.code, 2)

    def test_cli_fail_on_score_ignores_budget_violation(self):
        # A budget violation records a score of 0.0, but that is not
        # a scored result — the answer was right, just slow — so the
        # score gate must not trip on it. Without --fail-on-budget
        # the run still passes even with --fail-on-score 0.9.
        from agent_evals.cli import main

        data = {
            "name": "cli-sb",
            "cases": [
                {
                    "id": "slow",
                    "prompt": "2 + 3",
                    "scorer": {"type": "exact", "expected": "5"},
                    "max_latency_ms": 0.01,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "suite.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            code = main(
                [
                    "--suite",
                    path,
                    "--agent",
                    "examples.calculator_agent:agent",
                    "--fail-on-score",
                    "0.9",
                ]
            )
            self.assertEqual(code, 0)

    def test_cli_fail_on_score_composes_with_fail_on_budget(self):
        # Either gate can fail the run: a low-score pass trips the
        # score gate even when --fail-on-budget is also given and
        # there is no budget violation at all.
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                self._run_cli(
                    tmp,
                    self._score_suite(threshold=0.75),
                    ["--fail-on-score", "0.9", "--fail-on-budget"],
                    agent_src=self._partial_agent_src(),
                ),
                1,
            )

    def test_cli_fail_on_score_does_not_mask_genuine_failure(self):
        # A case that fails its checks fails the run with or without
        # the flag: the gate adds failures, it never hides one.
        data = {
            "name": "cli-sf",
            "cases": [
                {
                    "id": "wrong",
                    "prompt": "2 + 3",
                    "scorer": {"type": "exact", "expected": "6"},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "suite.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f)
            from agent_evals.cli import main

            code = main(
                [
                    "--suite",
                    path,
                    "--agent",
                    "examples.calculator_agent:agent",
                    "--fail-on-score",
                    "0.9",
                ]
            )
            self.assertEqual(code, 1)


class TestOutputDiff(unittest.TestCase):
    def test_identical_outputs_have_no_diff(self):
        self.assertIsNone(make_output_diff("same\nlines", "same\nlines"))

    def test_diff_marks_removed_and_added_lines(self):
        diff = make_output_diff("line1\nline2\nline3", "line1\nCHANGED\nline3")
        self.assertIn("-line2", diff)
        self.assertIn("+CHANGED", diff)
        self.assertIn("line1", diff)  # context lines are kept
        self.assertIn("--- expected", diff)
        self.assertIn("+++ actual", diff)

    def test_max_lines_caps_the_diff(self):
        expected = "\n".join(f"line{i}" for i in range(20))
        actual = "\n".join(f"CHANGED{i}" for i in range(20))
        diff = make_output_diff(expected, actual, max_lines=5)
        self.assertEqual(len(diff.splitlines()), 6)  # 5 lines + truncation note
        self.assertIn("more diff lines", diff)

    def test_failing_exact_case_carries_a_diff(self):
        suite = Suite(
            "d",
            [Case("bad", "q", {"type": "exact", "expected": "alpha\nbeta"})],
        )
        report = run_suite(suite, lambda prompt: "alpha\ngamma")
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertIn("-beta", result.diff)
        self.assertIn("+gamma", result.diff)

    def test_passing_exact_case_has_no_diff(self):
        suite = Suite(
            "d", [Case("ok", "q", {"type": "exact", "expected": "yes"})]
        )
        report = run_suite(suite, lambda prompt: "yes")
        self.assertIsNone(report.results[0].diff)

    def test_non_exact_failing_case_has_no_diff(self):
        suite = Suite(
            "d",
            [Case("bad", "q", {"type": "contains", "substring": "hello"})],
        )
        report = run_suite(suite, lambda prompt: "goodbye")
        self.assertFalse(report.results[0].passed)
        self.assertIsNone(report.results[0].diff)

    def test_diff_round_trips_in_json_report(self):
        suite = Suite(
            "d", [Case("bad", "q", {"type": "exact", "expected": "a\nb"})]
        )
        report = run_suite(suite, lambda prompt: "a\nc")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "report.json")
            report.save(path)
            loaded = load_report(path)
        self.assertIn("-b", loaded["results"][0]["diff"])
        self.assertIn("+c", loaded["results"][0]["diff"])

    def test_summary_prints_the_diff_under_the_failing_row(self):
        suite = Suite(
            "d", [Case("bad", "q", {"type": "exact", "expected": "a\nb"})]
        )
        report = run_suite(suite, lambda prompt: "a\nc")
        text = format_summary(report)
        self.assertIn("FAIL", text)
        self.assertIn("-b", text)
        self.assertIn("+c", text)


class TestPerCaseThreshold(unittest.TestCase):
    """Per-case pass thresholds (v0.43.0).

    A case may carry a ``threshold`` in [0, 1]: it passes when its
    scorer's score reaches the threshold, so a partial-credit case
    can pass without a full score. When unset the case passes only
    as its scorer says, exactly as before.
    """

    def _threshold_case(self, threshold, scorer=None):
        return Case(
            "c1",
            "list the fruits",
            scorer
            or {
                "type": "contains_all",
                "substrings": ["apple", "banana", "cherry", "date"],
            },
            threshold=threshold,
        )

    def test_threshold_defaults_to_none_and_is_omitted(self):
        case = Case.from_dict(
            {"id": "c1", "prompt": "p", "scorer": {"type": "exact", "expected": "x"}}
        )
        self.assertIsNone(case.threshold)
        self.assertNotIn("threshold", case.to_dict())
        # An unset threshold leaves the case identical to before.
        twin = Case("c1", "p", {"type": "exact", "expected": "x"})
        self.assertEqual(case.fingerprint(), twin.fingerprint())

    def test_threshold_round_trips_through_suite_json(self):
        suite = Suite.from_dict(
            {
                "name": "s",
                "cases": [
                    {
                        "id": "c1",
                        "prompt": "list the fruits",
                        "scorer": {
                            "type": "contains_all",
                            "substrings": ["apple", "banana", "cherry", "date"],
                        },
                        "threshold": 0.75,
                    }
                ],
            }
        )
        self.assertEqual(suite.cases[0].threshold, 0.75)
        self.assertEqual(suite.to_dict()["cases"][0]["threshold"], 0.75)
        report = run_suite(suite, lambda prompt: "apple banana cherry")
        self.assertTrue(report.results[0].passed)
        self.assertEqual(report.results[0].score, 0.75)

    def test_threshold_changes_the_case_fingerprint(self):
        plain = self._threshold_case(None)
        with_threshold = self._threshold_case(0.5)
        self.assertNotEqual(plain.fingerprint(), with_threshold.fingerprint())
        other = self._threshold_case(0.75)
        self.assertNotEqual(with_threshold.fingerprint(), other.fingerprint())

    def test_partial_credit_passes_when_score_meets_threshold(self):
        # 3 of 4 substrings: score 0.75, which the scorer alone fails.
        suite = Suite("s", [self._threshold_case(0.75)])
        report = run_suite(suite, lambda prompt: "apple banana cherry")
        result = report.results[0]
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 0.75)
        self.assertEqual(report.earned_weight, 0.75)
        self.assertIn("meets threshold 0.75", result.detail)

    def test_partial_credit_fails_below_threshold(self):
        suite = Suite("s", [self._threshold_case(0.8)])
        report = run_suite(suite, lambda prompt: "apple banana cherry")
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.75)
        self.assertEqual(report.earned_weight, 0.75)

    def test_threshold_can_fail_a_scorer_pass_on_a_low_score(self):
        # fuzzy ratio 0.9 passes the scorer (its own threshold is
        # 0.8) with a score of 0.9; a case threshold of 0.95 fails it.
        case = Case(
            "c1",
            "p",
            {"type": "fuzzy", "expected": "abcdefghij"},
            threshold=0.95,
        )
        report = run_suite(Suite("s", [case]), lambda prompt: "abcdefghix")
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertEqual(result.score, 0.9)
        self.assertIn("below threshold 0.95", result.detail)

    def test_threshold_zero_passes_any_scored_case(self):
        case = Case(
            "c1", "p", {"type": "exact", "expected": "yes"}, threshold=0.0
        )
        report = run_suite(Suite("s", [case]), lambda prompt: "no")
        self.assertTrue(report.results[0].passed)
        self.assertEqual(report.results[0].score, 0.0)

    def test_scorer_error_still_fails_with_zero_threshold(self):
        case = Case(
            "c1",
            "p",
            {"type": "regex", "pattern": "[invalid"},
            threshold=0.0,
        )
        report = run_suite(Suite("s", [case]), lambda prompt: "anything")
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.detail.startswith("scorer error:"))
        self.assertEqual(result.score, 0.0)

    def test_timeout_still_fails_with_zero_threshold(self):
        def slow_agent(prompt):
            time.sleep(0.5)
            return "done"

        case = Case(
            "c1",
            "p",
            {"type": "exact", "expected": "done"},
            timeout=0.05,
            threshold=0.0,
        )
        report = run_suite(Suite("s", [case]), slow_agent)
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.timed_out)

    def test_agent_error_still_fails_with_zero_threshold(self):
        def broken_agent(prompt):
            raise ValueError("boom")

        case = Case(
            "c1", "p", {"type": "exact", "expected": "x"}, threshold=0.0
        )
        report = run_suite(Suite("s", [case]), broken_agent)
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertIn("agent error", result.detail)

    def test_threshold_passed_case_can_still_trip_a_latency_budget(self):
        def slow_agent(prompt):
            time.sleep(0.01)
            return "apple banana cherry"

        case = Case(
            "c1",
            "list the fruits",
            {
                "type": "contains_all",
                "substrings": ["apple", "banana", "cherry", "date"],
            },
            threshold=0.5,
            max_latency_ms=1,
        )
        report = run_suite(Suite("s", [case]), slow_agent)
        result = report.results[0]
        self.assertFalse(result.passed)
        self.assertTrue(result.budget_violated)
        self.assertEqual(result.score, 0.0)

    def test_threshold_in_report_and_summary(self):
        suite = Suite("s", [self._threshold_case(0.5)])
        report = run_suite(suite, lambda prompt: "apple banana cherry")
        data = report.to_dict()
        self.assertEqual(data["results"][0]["threshold"], 0.5)
        self.assertEqual(data["passed"], 1)
        text = format_summary(report)
        self.assertIn("PASS", text)
        self.assertIn("meets threshold 0.5", text)

    def test_threshold_flows_through_suite_json_file(self):
        suite_json = {
            "name": "threshold-suite",
            "cases": [
                {
                    "id": "fruits",
                    "prompt": "list the fruits",
                    "scorer": {
                        "type": "contains_all",
                        "substrings": ["apple", "banana", "cherry", "date"],
                    },
                    "threshold": 0.5,
                }
            ],
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as f:
            json.dump(suite_json, f)
            path = f.name
        try:
            suite = load_suite(path)
            report = run_suite(suite, lambda prompt: "apple banana cherry")
        finally:
            os.unlink(path)
        self.assertEqual(report.passed, 1)

    def test_non_numeric_threshold_rejected(self):
        for bad in ("high", True, "0.5"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Case.from_dict(
                        {
                            "id": "c1",
                            "prompt": "p",
                            "scorer": {"type": "exact", "expected": "x"},
                            "threshold": bad,
                        }
                    )

    def test_out_of_range_threshold_rejected(self):
        for bad in (-0.1, 1.5, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    Case.from_dict(
                        {
                            "id": "c1",
                            "prompt": "p",
                            "scorer": {"type": "exact", "expected": "x"},
                            "threshold": bad,
                        }
                    )

    def test_integer_threshold_accepted(self):
        case = Case.from_dict(
            {
                "id": "c1",
                "prompt": "p",
                "scorer": {"type": "exact", "expected": "x"},
                "threshold": 1,
            }
        )
        self.assertEqual(case.threshold, 1.0)


if __name__ == "__main__":
    unittest.main()
