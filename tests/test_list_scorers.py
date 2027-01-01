"""Tests for --list-scorers and the scorer registry (v0.69.0).

``--list-scorers`` prints every scorer the harness knows, with an
example spec and a one-line description, and exits without a suite or
an agent — for writing suite files without opening the README. The
registry in ``agent_evals.evals`` is the source of truth: its example
specs are real specs, so the listing can never drift from the
dispatcher — every listed type must be accepted by ``score_case``.
"""

import io
import unittest
from contextlib import redirect_stdout

from agent_evals.cli import main
from agent_evals.evals import SCORER_TYPES, Case, format_scorer_list, score_case

# The registry order mirrors the README scorer table, so a new scorer
# is added at the end of both in the same change.
EXPECTED_TYPES = [
    "exact",
    "not_exact",
    "contains",
    "contains_all",
    "contains_any",
    "keyword_order",
    "not_keyword_order",
    "not_contains",
    "not_contains_all",
    "not_contains_any",
    "count",
    "not_count",
    "regex",
    "regex_count",
    "not_regex_count",
    "regex_any",
    "regex_all",
    "not_regex",
    "not_regex_all",
    "not_regex_any",
    "word_count",
    "not_word_count",
    "unique_words",
    "not_unique_words",
    "sentence_count",
    "not_sentence_count",
    "keyword_density",
    "not_keyword_density",
    "avg_sentence_length",
    "not_avg_sentence_length",
    "sentence_length_variance",
    "not_sentence_length_variance",
    "avg_word_length",
    "not_avg_word_length",
    "word_length_variance",
    "not_word_length_variance",
    "readability",
    "not_readability",
    "syllable_count",
    "not_syllable_count",
    "type_token_ratio",
    "not_type_token_ratio",
    "hapax_ratio",
    "not_hapax_ratio",
    "stopword_ratio",
    "not_stopword_ratio",
    "content_word_ratio",
    "not_content_word_ratio",
    "contains_regex",
    "not_contains_regex",
    "json_schema",
    "json_not_schema",
    "json_path",
    "json_path_not_exact",
    "json_path_numeric",
    "json_path_not_numeric",
    "json_path_count",
    "json_path_not_count",
    "json_path_length",
    "json_path_not_length",
    "json_path_exists",
    "json_path_not_exists",
    "json_path_type",
    "json_path_not_type",
    "json_path_type_any",
    "json_path_not_type_any",
    "json_path_keys_all",
    "json_path_keys_any",
    "json_path_not_keys_any",
    "json_path_regex",
    "json_path_not_regex",
    "json_path_contains",
    "json_path_not_contains",
    "json_path_regex_any",
    "json_path_regex_all",
    "json_path_not_regex_all",
    "json_path_not_regex_any",
    "json_path_one_of",
    "json_path_not_one_of",
    "json_path_starts_with",
    "json_path_starts_with_any",
    "json_path_ends_with",
    "json_path_ends_with_any",
    "json_path_fuzzy",
    "json_path_levenshtein",
    "json_path_word_count",
    "json_path_not_word_count",
    "json_path_unique_words",
    "json_path_not_unique_words",
    "json_path_sentence_count",
    "json_path_not_sentence_count",
    "json_path_avg_sentence_length",
    "json_path_not_avg_sentence_length",
    "json_path_sentence_length_variance",
    "json_path_not_sentence_length_variance",
    "json_path_avg_word_length",
    "json_path_not_avg_word_length",
    "json_path_word_length_variance",
    "json_path_not_word_length_variance",
    "json_path_readability",
    "json_path_not_readability",
    "json_path_syllable_count",
    "json_path_not_syllable_count",
    "json_path_type_token_ratio",
    "json_path_not_type_token_ratio",
    "json_path_hapax_ratio",
    "json_path_not_hapax_ratio",
    "json_path_stopword_ratio",
    "json_path_not_stopword_ratio",
    "json_path_content_word_ratio",
    "json_path_not_content_word_ratio",
    "json_path_keyword_density",
    "json_path_not_keyword_density",
    "json_path_keyword_order",
    "json_path_not_keyword_order",
    "json_path_contains_all",
    "json_path_not_contains_all",
    "json_path_contains_any",
    "json_path_not_contains_any",
    "json_path_contains_regex",
    "json_path_not_contains_regex",
    "json_path_regex_count",
    "json_path_not_regex_count",
    "json_path_substring_count",
    "json_path_not_substring_count",
    "json_path_not_starts_with",
    "json_path_not_starts_with_any",
    "json_path_not_ends_with",
    "json_path_not_ends_with_any",
    "json_path_not_fuzzy",
    "json_path_not_levenshtein",
    "json_subset",
    "json_not_subset",
    "json_equals",
    "json_not_equals",
    "fuzzy",
    "not_fuzzy",
    "levenshtein",
    "not_levenshtein",
    "starts_with",
    "not_starts_with",
    "starts_with_any",
    "not_starts_with_any",
    "ends_with",
    "not_ends_with",
    "ends_with_any",
    "not_ends_with_any",
    "one_of",
    "not_one_of",
    "length",
    "not_length",
    "range",
    "not_range",
    "numeric",
    "not_numeric",
    "judge",
]


class TestScorerRegistry(unittest.TestCase):
    def test_registry_lists_every_scorer_once_in_readme_order(self):
        self.assertEqual(
            [kind for kind, _, _ in SCORER_TYPES], EXPECTED_TYPES
        )

    def test_every_example_spec_is_accepted_by_score_case(self):
        # The listing must never name a scorer the dispatcher does
        # not know, and its example specs must be real specs: score
        # a sample output with each one and require a score in
        # [0, 1], not a scorer error. Pass or fail does not matter
        # here — only that the type is known and the spec is valid.
        for kind, spec, _ in SCORER_TYPES:
            case = Case(
                id="x",
                prompt="q",
                scorer={"type": kind, **spec},
            )
            with self.subTest(kind=kind):
                passed, _, score = score_case(case, "hello world 42")
                self.assertIsInstance(passed, bool)
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 1.0)

    def test_registry_descriptions_are_nonempty_one_liners(self):
        for kind, _, description in SCORER_TYPES:
            with self.subTest(kind=kind):
                self.assertTrue(description)
                self.assertNotIn("\n", description)

    def test_format_lists_every_scorer_with_its_example_spec(self):
        rendered = format_scorer_list()
        self.assertIn(f"Scorers ({len(SCORER_TYPES)}):", rendered)
        for kind, spec, _ in SCORER_TYPES:
            with self.subTest(kind=kind):
                self.assertIn(kind, rendered)
                # The example spec renders as JSON with the type first.
                self.assertIn(f'"type": "{kind}"', rendered)
                for key in spec:
                    self.assertIn(f'"{key}"', rendered)


class TestListScorersCli(unittest.TestCase):
    def _run(self, args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(args)
        return code, out.getvalue()

    def test_lists_scorers_with_no_suite_and_no_agent(self):
        code, out = self._run(["--list-scorers"])
        self.assertEqual(code, 0)
        self.assertIn("Scorers (156):", out)
        for kind in EXPECTED_TYPES:
            self.assertIn(kind, out)
        self.assertIn('"type": "exact"', out)
        self.assertIn('"type": "avg_word_length"', out)
        self.assertIn("average word length in characters", out)
        self.assertIn('"type": "word_length_variance"', out)
        self.assertIn("word-length variance falls in a bounded range", out)
        self.assertIn('"type": "json_path_avg_word_length"', out)
        self.assertIn(
            "the average word length in characters of the string at "
            "the JSON path falls in a bounded range",
            out,
        )
        self.assertIn('"type": "json_path_word_length_variance"', out)
        self.assertIn(
            "the word-length variance of the string at the JSON path "
            "falls in a bounded range",
            out,
        )
        self.assertIn('"type": "json_path_count"', out)
        self.assertIn(
            "number of items at the JSON path falls in a bounded range",
            out,
        )
        self.assertIn('"type": "json_path_not_numeric"', out)
        self.assertIn(
            "the number at the JSON path falls outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "json_path_not_count"', out)
        self.assertIn(
            "number of items at the JSON path falls outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "json_path_not_length"', out)
        self.assertIn(
            "length of the value at the JSON path falls outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "not_length"', out)
        self.assertIn(
            "the output's length falls outside the range",
            out,
        )
        self.assertIn('"type": "not_range"', out)
        self.assertIn(
            "the first number in the output falls outside the range",
            out,
        )
        self.assertIn('"type": "not_numeric"', out)
        self.assertIn(
            "the first number in the output is outside tolerance "
            "of expected",
            out,
        )
        self.assertIn('"type": "not_word_count"', out)
        self.assertIn(
            "the output has a number of words outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "not_unique_words"', out)
        self.assertIn(
            "the output has a number of distinct words outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "not_sentence_count"', out)
        self.assertIn(
            "the output has a number of sentences outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "not_keyword_density"', out)
        self.assertIn(
            "keyword density falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "not_avg_sentence_length"', out)
        self.assertIn(
            "average words per sentence falls outside "
            "the bounded range",
            out,
        )
        self.assertIn(
            '"type": "not_sentence_length_variance"', out
        )
        self.assertIn(
            "sentence-length variance falls outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "not_avg_word_length"', out)
        self.assertIn(
            "average word length in characters falls outside "
            "the bounded range",
            out,
        )
        self.assertIn(
            '"type": "not_word_length_variance"', out
        )
        self.assertIn(
            "word-length variance falls outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "not_readability"', out)
        self.assertIn(
            "Flesch reading ease falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "not_syllable_count"', out)
        self.assertIn(
            "the output has a number of syllables outside "
            "the bounded range",
            out,
        )
        self.assertIn('"type": "not_type_token_ratio"', out)
        self.assertIn(
            "type-token ratio falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "not_hapax_ratio"', out)
        self.assertIn(
            "hapax ratio falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "not_stopword_ratio"', out)
        self.assertIn(
            "stopword ratio falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "not_content_word_ratio"', out)
        self.assertIn(
            "content word ratio falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "json_path_exists"', out)
        self.assertIn("the value at the JSON path exists", out)
        self.assertIn('"type": "json_path_regex"', out)
        self.assertIn(
            "the string at the JSON path matches the regex", out
        )
        self.assertIn('"type": "json_path_not_regex"', out)
        self.assertIn(
            "the string at the JSON path matches none of the listed regexes",
            out,
        )
        self.assertIn('"type": "json_path_contains"', out)
        self.assertIn(
            "the string at the JSON path contains the substring", out
        )
        self.assertIn('"type": "json_path_not_contains"', out)
        self.assertIn(
            "the string at the JSON path contains none of the listed "
            "substrings",
            out,
        )
        self.assertIn('"type": "json_path_regex_any"', out)
        self.assertIn(
            "at least one of the listed regexes matches anywhere in "
            "the string at the JSON path",
            out,
        )
        self.assertIn('"type": "json_path_regex_all"', out)
        self.assertIn(
            "every listed regex matches anywhere in the string at "
            "the JSON path",
            out,
        )
        self.assertIn('"type": "json_path_not_regex_all"', out)
        self.assertIn(
            "not every listed regex matches anywhere in the "
            "string at the JSON path",
            out,
        )
        self.assertIn('"type": "json_path_not_regex_any"', out)
        self.assertIn(
            "none of the listed regexes matches anywhere in "
            "the string at the JSON path",
            out,
        )
        self.assertIn('"type": "json_path_one_of"', out)
        self.assertIn(
            "the value at the JSON path equals one of the listed values",
            out,
        )
        self.assertIn('"type": "json_path_not_one_of"', out)
        self.assertIn(
            "the value at the JSON path equals none of the listed values",
            out,
        )
        self.assertIn('"type": "json_path_starts_with"', out)
        self.assertIn(
            "the string at the JSON path starts with the prefix",
            out,
        )
        self.assertIn('"type": "json_path_starts_with_any"', out)
        self.assertIn(
            "the string at the JSON path starts with at least "
            "one listed prefix",
            out,
        )
        self.assertIn('"type": "json_path_ends_with"', out)
        self.assertIn(
            "the string at the JSON path ends with the suffix",
            out,
        )
        self.assertIn('"type": "json_path_ends_with_any"', out)
        self.assertIn(
            "the string at the JSON path ends with at least "
            "one listed suffix",
            out,
        )
        self.assertIn('"type": "json_path_fuzzy"', out)
        self.assertIn(
            "the string at the JSON path is similar enough to the "
            "expected string",
            out,
        )
        self.assertIn('"type": "json_path_levenshtein"', out)
        self.assertIn(
            "the string at the JSON path is close enough to the "
            "expected string by edit distance",
            out,
        )
        self.assertIn('"type": "json_path_word_count"', out)
        self.assertIn(
            "the string at the JSON path has a bounded number of words",
            out,
        )
        self.assertIn('"type": "json_path_not_word_count"', out)
        self.assertIn(
            "the string at the JSON path has a number of words "
            "outside the bounded range",
            out,
        )
        self.assertIn('"type": "json_path_unique_words"', out)
        self.assertIn(
            "the string at the JSON path has a bounded number of "
            "distinct words",
            out,
        )
        self.assertIn('"type": "json_path_not_unique_words"', out)
        self.assertIn(
            "the string at the JSON path has a number of distinct "
            "words outside the bounded range",
            out,
        )
        self.assertIn('"type": "json_path_sentence_count"', out)
        self.assertIn(
            "the string at the JSON path has a bounded number of "
            "sentences",
            out,
        )
        self.assertIn('"type": "json_path_not_sentence_count"', out)
        self.assertIn(
            "the string at the JSON path has a number of sentences "
            "outside the bounded range",
            out,
        )
        self.assertIn('"type": "json_path_avg_sentence_length"', out)
        self.assertIn(
            "the average words per sentence of the string at the "
            "JSON path falls in a bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_avg_sentence_length"', out
        )
        self.assertIn(
            "the average words per sentence of the string at the "
            "JSON path falls outside the bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_sentence_length_variance"', out
        )
        self.assertIn(
            "the sentence-length variance of the string at the JSON "
            "path falls in a bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_sentence_length_variance"', out
        )
        self.assertIn(
            "the sentence-length variance of the string at the JSON "
            "path falls outside the bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_avg_word_length"', out
        )
        self.assertIn(
            "the average word length in characters of the string "
            "at the JSON path falls outside the bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_word_length_variance"', out
        )
        self.assertIn(
            "the word-length variance of the string at the JSON "
            "path falls outside the bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_readability"', out
        )
        self.assertIn(
            "the Flesch reading ease of the string at the JSON "
            "path falls outside the bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_syllable_count"', out
        )
        self.assertIn(
            "the string at the JSON path has a number of "
            "syllables outside the bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_type_token_ratio"', out
        )
        self.assertIn(
            "the type-token ratio of the string at the JSON "
            "path falls outside the bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_hapax_ratio"', out
        )
        self.assertIn(
            "the hapax ratio of the string at the JSON "
            "path falls outside the bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_stopword_ratio"', out
        )
        self.assertIn(
            "the stopword ratio of the string at the JSON "
            "path falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "syllable_count"', out)
        self.assertIn(
            "the output has a bounded number of syllables", out
        )
        self.assertIn('"type": "regex_any"', out)
        self.assertIn(
            "at least one of the listed regexes matches anywhere in the output",
            out,
        )
        self.assertIn('"type": "regex_all"', out)
        self.assertIn(
            "every listed regex matches anywhere in the output",
            out,
        )
        self.assertIn('"type": "not_regex"', out)
        self.assertIn(
            "the output matches none of the listed regexes",
            out,
        )
        self.assertIn('"type": "not_regex_all"', out)
        self.assertIn(
            "not every listed regex matches anywhere in the output",
            out,
        )
        self.assertIn('"type": "not_regex_any"', out)
        self.assertIn(
            "none of the listed regexes matches anywhere in the output",
            out,
        )
        self.assertIn('"type": "not_contains_all"', out)
        self.assertIn(
            "output is missing at least one listed substring",
            out,
        )
        self.assertIn('"type": "not_contains_any"', out)
        self.assertIn(
            "none of the listed substrings appears in the output",
            out,
        )
        self.assertIn('"type": "not_keyword_order"', out)
        self.assertIn('"type": "not_count"', out)
        self.assertIn(
            "output contains the substring a number of times "
            "outside the bounded range",
            out,
        )
        self.assertIn('"type": "not_regex_count"', out)
        self.assertIn(
            "the regex matches a number of times "
            "outside the bounded range",
            out,
        )
        self.assertIn(
            "the output does not contain the keywords "
            "in the given order",
            out,
        )
        self.assertIn('"type": "json_path_content_word_ratio"', out)
        self.assertIn(
            "the content word ratio of the string at the JSON path "
            "falls in a bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_content_word_ratio"', out
        )
        self.assertIn(
            "the content word ratio of the string at the JSON "
            "path falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "json_path_keyword_density"', out)
        self.assertIn(
            "the keyword density of the string at the JSON path "
            "falls in a bounded range",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_keyword_density"', out
        )
        self.assertIn(
            "the keyword density of the string at the JSON "
            "path falls outside the bounded range",
            out,
        )
        self.assertIn('"type": "json_path_keyword_order"', out)
        self.assertIn(
            "the string at the JSON path contains the keywords "
            "in the given order",
            out,
        )
        self.assertIn('"type": "json_path_not_keyword_order"', out)
        self.assertIn(
            "the string at the JSON path does not contain the "
            "keywords in the given order",
            out,
        )
        self.assertIn('"type": "json_path_contains_all"', out)
        self.assertIn(
            "the string at the JSON path contains every listed "
            "substring",
            out,
        )
        self.assertIn('"type": "json_path_not_contains_all"', out)
        self.assertIn(
            "the string at the JSON path is missing at least one "
            "listed substring",
            out,
        )
        self.assertIn('"type": "json_path_contains_any"', out)
        self.assertIn(
            "the string at the JSON path contains at least one "
            "listed substring",
            out,
        )
        self.assertIn('"type": "json_path_not_contains_any"', out)
        self.assertIn(
            "the string at the JSON path contains none of the "
            "listed substrings",
            out,
        )
        self.assertIn('"type": "not_contains_regex"', out)
        self.assertIn(
            "the output contains no match for the regex",
            out,
        )
        self.assertIn('"type": "json_path_contains_regex"', out)
        self.assertIn(
            "the string at the JSON path contains a match for "
            "the regex",
            out,
        )
        self.assertIn('"type": "json_path_not_contains_regex"', out)
        self.assertIn(
            "the string at the JSON path contains no match for "
            "the regex",
            out,
        )
        self.assertIn('"type": "json_path_regex_count"', out)
        self.assertIn(
            "the regex matches a bounded number of times in "
            "the string at the JSON path",
            out,
        )
        self.assertIn('"type": "json_path_not_regex_count"', out)
        self.assertIn(
            "the regex matches a number of times outside the "
            "bounded range in the string at the JSON path",
            out,
        )
        self.assertIn('"type": "json_path_substring_count"', out)
        self.assertIn(
            "the literal substring occurs a bounded number of "
            "times in the string at the JSON path",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_substring_count"', out
        )
        self.assertIn(
            "the literal substring occurs a number of times "
            "outside the bounded range in the string at the "
            "JSON path",
            out,
        )
        self.assertIn('"type": "json_path_not_starts_with"', out)
        self.assertIn(
            "the string at the JSON path does not start with "
            "the prefix",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_starts_with_any"', out
        )
        self.assertIn(
            "the string at the JSON path starts with none "
            "of the listed prefixes",
            out,
        )
        self.assertIn('"type": "json_path_not_ends_with"', out)
        self.assertIn(
            "the string at the JSON path does not end with "
            "the suffix",
            out,
        )
        self.assertIn(
            '"type": "json_path_not_ends_with_any"', out
        )
        self.assertIn(
            "the string at the JSON path ends with none "
            "of the listed suffixes",
            out,
        )
        self.assertIn('"type": "json_path_not_fuzzy"', out)
        self.assertIn(
            "the string at the JSON path is not similar to "
            "the expected string",
            out,
        )
        self.assertIn('"type": "json_path_not_levenshtein"', out)
        self.assertIn(
            "the string at the JSON path is not close to "
            "the expected string by edit distance",
            out,
        )
        self.assertIn('"type": "not_fuzzy"', out)
        self.assertIn(
            "the output is not similar to the expected string",
            out,
        )
        self.assertIn('"type": "not_levenshtein"', out)
        self.assertIn(
            "the output is not close to the expected string by "
            "edit distance",
            out,
        )
        self.assertIn('"type": "not_starts_with"', out)
        self.assertIn(
            "the output does not start with the prefix",
            out,
        )
        self.assertIn('"type": "starts_with_any"', out)
        self.assertIn(
            "the output starts with at least one listed prefix",
            out,
        )
        self.assertIn('"type": "not_starts_with_any"', out)
        self.assertIn(
            "the output starts with none of the listed prefixes",
            out,
        )
        self.assertIn('"type": "not_ends_with"', out)
        self.assertIn(
            "the output does not end with the suffix",
            out,
        )
        self.assertIn('"type": "ends_with_any"', out)
        self.assertIn(
            "the output ends with at least one listed suffix",
            out,
        )
        self.assertIn('"type": "not_ends_with_any"', out)
        self.assertIn(
            "the output ends with none of the listed suffixes",
            out,
        )
        self.assertIn('"type": "not_one_of"', out)
        self.assertIn(
            "the output equals none of the listed values",
            out,
        )
        self.assertIn('"type": "not_exact"', out)
        self.assertIn(
            "output does not equal the expected string",
            out,
        )
        self.assertIn('"type": "json_path_not_exact"', out)
        self.assertIn(
            "the value at the JSON path does not equal the expected value",
            out,
        )
        self.assertIn('"type": "json_path_not_exists"', out)
        self.assertIn(
            "the value at the JSON path does not exist",
            out,
        )
        self.assertIn('"type": "json_path_type"', out)
        self.assertIn(
            "the value at the JSON path has the expected type",
            out,
        )
        self.assertIn('"type": "json_path_not_type"', out)
        self.assertIn(
            "the value at the JSON path does not have the named type",
            out,
        )
        self.assertIn('"type": "json_path_type_any"', out)
        self.assertIn(
            "the value at the JSON path has one of the listed types",
            out,
        )
        self.assertIn('"type": "json_path_not_type_any"', out)
        self.assertIn(
            "the value at the JSON path has none of the listed types",
            out,
        )
        self.assertIn('"type": "json_path_keys_all"', out)
        self.assertIn(
            "the object at the JSON path has every listed key",
            out,
        )
        self.assertIn('"type": "json_path_keys_any"', out)
        self.assertIn(
            "the object at the JSON path has at least one listed key",
            out,
        )
        self.assertIn('"type": "json_path_not_keys_any"', out)
        self.assertIn(
            "the object at the JSON path has none of the listed keys",
            out,
        )
        self.assertIn('"type": "json_not_schema"', out)
        self.assertIn(
            "output is valid JSON without the given shape",
            out,
        )
        self.assertIn('"type": "json_not_subset"', out)
        self.assertIn(
            "the output JSON does not contain every expected field "
            "with a matching value",
            out,
        )
        self.assertIn('"type": "json_not_equals"', out)
        self.assertIn(
            "the output JSON is not deeply equal to the expected value",
            out,
        )

    def test_list_scorers_never_imports_an_agent(self):
        # A bogus agent spec must not matter: listing never loads it.
        code, out = self._run(
            ["--list-scorers", "--agent", "does.not.exist:agent"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Scorers (156):", out)

    def test_list_scorers_never_reads_a_suite(self):
        # A nonexistent suite path must not matter either: listing
        # needs no suite file.
        code, out = self._run(
            ["--list-scorers", "--suite", "does/not/exist.json"]
        )
        self.assertEqual(code, 0)
        self.assertIn("Scorers (156):", out)

    def test_suite_still_required_without_list_scorers(self):
        with self.assertRaises(SystemExit) as caught:
            main(["--agent", "examples.calculator_agent:agent"])
        self.assertEqual(caught.exception.code, 2)

    def test_agent_still_required_without_a_list_flag(self):
        with self.assertRaises(SystemExit) as caught:
            main(["--suite", "examples/calculator.json"])
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
