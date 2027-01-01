# agent-evals

A lightweight, deterministic eval harness for AI agents. Pure Python 3
standard library — no model calls, no API keys, no network.

An eval suite is a list of cases (prompt + expected behaviour). Each case
runs against a user-supplied agent function, and a deterministic scorer
judges the output. The runner records per-case pass/fail, latency, and token
counts (when the agent reports them), prints a summary table, and writes a
JSON report. A case may set a `timeout` in seconds, so a hung agent fails
that case instead of the run. A case may also carry a `weight`, so some
cases count more than others, and some scorers give partial credit.
Cases may also carry `tags`, so `--tag smoke` runs only the smoke cases.

## What it is

- A small runner for evaluating an agent callable against a suite of cases.
- One hundred and fifty-six scorers: exact match, not-exact match, substring, contains-all,
  contains-any, keyword order, not-keyword-order, not-contains, not-contains-all, not-contains-any, count, not-count, word count, not-word-count, unique words, not-unique-words, sentence count, not-sentence-count, keyword density, not-keyword-density, average sentence length, not-average sentence length, sentence length variance, not-sentence-length variance, average word length, not-average word length, word length variance, not-word-length variance, readability, not-readability, syllable count, not-syllable count, type-token ratio, not-type-token ratio, hapax ratio, not-hapax ratio, stopword ratio, not-stopword ratio, content word ratio, not-content-word ratio, regex, regex-any, regex-all, not-regex, not-regex-all, not-regex-any, regex-count, not-regex-count,
  contains-regex, not-contains-regex, JSON-schema shape, JSON not-schema shape, JSON-path value, JSON-path
  not-exact value, JSON-path numeric range, JSON-path not-numeric range, JSON-path count, JSON-path not-count, JSON-path length, JSON-path not-length, JSON-path existence, JSON-path not-existence, JSON-path type, JSON-path not-type, JSON-path type-any, JSON-path not-type-any, JSON-path keys-all, JSON-path keys-any, JSON-path not-keys-any, JSON-path
  regex, JSON-path not-regex, JSON-path substring, JSON-path not-contains, JSON-path regex-any, JSON-path
  regex-all, JSON-path not-regex-all, JSON-path not-regex-any, JSON-path one-of, JSON-path not-one-of, JSON-path
  starts-with, JSON-path starts-with-any, JSON-path ends-with, JSON-path fuzzy similarity, JSON-path levenshtein similarity, JSON-path word count, JSON-path not-word count, JSON-path
  unique words, JSON-path not-unique words, JSON-path sentence count, JSON-path
  not-sentence count, JSON-path average sentence
  length, JSON-path not-average sentence length, JSON-path sentence length variance, JSON-path
  not-sentence length variance, JSON-path average
  word length, JSON-path not-average word length, JSON-path word length variance, JSON-path
  not-word length variance, JSON-path readability, JSON-path not-readability, JSON-path syllable count, JSON-path not-syllable count, JSON-path type-token ratio, JSON-path not-type-token ratio, JSON-path hapax ratio, JSON-path not-hapax ratio, JSON-path stopword ratio, JSON-path not-stopword ratio, JSON-path
  content word ratio, JSON-path not-content-word ratio, JSON-path keyword density, JSON-path not-keyword-density, JSON-path keyword order, JSON-path not-keyword-order, JSON-path contains-all, JSON-path not-contains-all, JSON-path contains-any, JSON-path not-contains-any, JSON-path contains-regex, JSON-path not-contains-regex, JSON-path regex-count, JSON-path not-regex-count, JSON-path substring-count, JSON-path not-starts-with, JSON-path not-starts-with-any, JSON-path not-ends-with, JSON-path not-ends-with-any, JSON-path not-fuzzy, JSON-path not-levenshtein, JSON subset, JSON not-subset, JSON equality, JSON not-equality, fuzzy similarity, not-fuzzy similarity, levenshtein similarity, not-levenshtein similarity, starts with, not-starts-with, starts-with-any, not-starts-with-any, ends with, not-ends-with, ends-with-any, not-ends-with-any, one of, not-one-of,
  length range, not-length range,
  numeric range, not-numeric range, numeric tolerance, not-numeric tolerance, and a judge scorer that scores
  free-form output against a rubric with a pluggable judge (a
  deterministic built-in stub judge by default; bring your own LLM
  judge as a callable or an HTTP endpoint).
- A CLI that runs a suite JSON file against an agent named as
  `module:attribute` and exits 0 only when every case passes (a case
  that passes its checks but exceeds its latency budget does not fail
  the run unless `--fail-on-budget` is given, and a case that passes
  its checks but exceeds its token budget does not fail the run
  unless `--fail-on-cost` is given; `--fail-on-score 0.9` also fails
  the run when a case passes its checks but scores below 0.9, so a
  partial-credit pass can gate CI too). With `--repeat N` it
  runs the suite N times and flags flaky cases that pass sometimes
  and fail other times, and `--repeat N --fail-on-output-change`
  fails the run when a case's answer changed across the repetitions,
  even one that passed every time — and the stability report carries
  a unified diff of each changed answer against the first one, so
  what drifted is visible at a glance. With `--junit results.xml` it also writes the
  run as JUnit XML, so CI systems can ingest the results.

## What it is not

- Not a model-as-judge by default: nothing here calls an LLM, and no
  scorer asks a model for an opinion unless you register a judge that
  does. Same output, same verdict, every run — the built-in stub
  judge is deterministic, and a custom judge is opt-in.
- Not a benchmark dataset: the three example suites are tiny on purpose.
  Bring your own cases.
- Not a tracing or observability tool. For recording what an agent did,
  see [blackbox](https://github.com/muhammadrashid4587/blackbox).

## Quickstart

```bash
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent
python -m agent_evals.cli --suite examples/kv_store.json \
    --agent examples.kv_agent:agent --report reports/kv.json
```

Or from Python:

```python
from agent_evals import Suite, run_suite, format_summary
from examples.kv_agent import make_agent

suite = Suite.from_dict({
    "name": "kv",
    "cases": [
        {"id": "set", "prompt": "SET a 1",
         "scorer": {"type": "exact", "expected": "OK"}},
        {"id": "get", "prompt": "GET a",
         "scorer": {"type": "exact", "expected": "1"}},
    ],
})
report = run_suite(suite, make_agent())
print(format_summary(report))
report.save("report.json")
```

## The agent under test

A callable `agent(prompt) -> ...` returning one of:

- a `str` — the agent's output (token count unknown),
- a `(output, tokens)` tuple,
- a `dict` with an `"output"` key and an optional `"tokens"` key.

An agent that raises an exception fails that case with the exception in the
detail; the run continues with the remaining cases.

## Scorers

| type | spec | passes when |
| --- | --- | --- |
| `exact` | `{"expected": "19"}` | output equals the expected string (surrounding whitespace ignored; optional `"ignore_case": true` for a case-insensitive match) |
| `not_exact` | `{"expected": "failed"}` | output does not equal the expected string (surrounding whitespace ignored; optional `"ignore_case": true` for a case-insensitive match) |
| `contains` | `{"substring": "hello"}` | output contains the substring (optional `"ignore_case": true` for a case-insensitive match) |
| `contains_all` | `{"substrings": ["hello", "world"]}` | output contains every listed substring (empty list passes; optional `"ignore_case": true`) |
| `contains_any` | `{"substrings": ["hello", "hi"]}` | output contains at least one listed substring (empty list fails; optional `"ignore_case": true`) |
| `keyword_order` | `{"keywords": ["step", "verify", "done"]}` | output contains the keywords in the given order (empty list passes; optional `"ignore_case": true`) |
| `not_keyword_order` | `{"keywords": ["step", "verify", "done"]}` | output does not contain the keywords in the given order (empty list fails; all-or-nothing; optional `"ignore_case": true`) |
| `not_contains` | `{"substrings": ["as an AI", "sorry"]}` | output contains none of the listed substrings (empty list passes; optional `"ignore_case": true`) |
| `not_contains_all` | `{"substrings": ["hello", "world"]}` | output is missing at least one listed substring (empty list fails; all-or-nothing; optional `"ignore_case": true`) |
| `not_contains_any` | `{"substrings": ["hello", "hi"]}` | none of the listed substrings appears in the output (empty list passes; all-or-nothing; optional `"ignore_case": true`) |
| `count` | `{"substring": "step", "min": 2, "max": 3}` | output contains the substring a bounded number of times (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `not_count` | `{"substring": "step", "min": 2, "max": 3}` | output contains the substring a number of times outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`) |
| `regex` | `{"pattern": "^\\d+$"}` | the regex matches anywhere in the output (optional `"ignore_case": true` for a case-insensitive match) |
| `regex_count` | `{"pattern": "\\d+", "min": 2, "max": 3}` | the regex matches a bounded number of times (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `not_regex_count` | `{"pattern": "\\d+", "min": 2, "max": 3}` | the regex matches a number of times outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`) |
| `regex_any` | `{"patterns": ["^\\d+$", "yes\|no"]}` | at least one of the listed regexes matches anywhere in the output (empty list fails; optional `"ignore_case": true`) |
| `regex_all` | `{"patterns": ["^\\d+$", "yes\|no"]}` | every listed regex matches anywhere in the output (empty list passes; partial credit is the fraction matched; optional `"ignore_case": true`) |
| `not_regex` | `{"patterns": ["error", "fail"]}` | the output matches none of the listed regexes (empty list passes; partial credit is the fraction not matched; optional `"ignore_case": true`) |
| `not_regex_all` | `{"patterns": ["^\\d+$", "yes\|no"]}` | not every listed regex matches anywhere in the output (empty list fails; all-or-nothing; optional `"ignore_case": true`) |
| `not_regex_any` | `{"patterns": ["^\\d+$", "yes\|no"]}` | none of the listed regexes matches anywhere in the output (empty list passes; all-or-nothing; optional `"ignore_case": true`) |
| `word_count` | `{"min": 10, "max": 50}` | the output has a bounded number of words (at least one of `min`/`max` required) |
| `not_word_count` | `{"min": 10, "max": 50}` | the output has a number of words outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing) |
| `unique_words` | `{"min": 5, "max": 20}` | the output has a bounded number of distinct words (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `not_unique_words` | `{"min": 5, "max": 20}` | the output has a number of distinct words outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`) |
| `sentence_count` | `{"min": 2, "max": 5}` | the output has a bounded number of sentences (at least one of `min`/`max` required) |
| `not_sentence_count` | `{"min": 2, "max": 5}` | the output has a number of sentences outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing) |
| `keyword_density` | `{"keywords": ["step", "verify"], "min": 0.02, "max": 0.10}` | the output's keyword density (keyword occurrences / total words) falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `not_keyword_density` | `{"keywords": ["step", "verify"], "min": 0.02, "max": 0.10}` | the output's keyword density (keyword occurrences / total words) falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`) |
| `avg_sentence_length` | `{"min": 8, "max": 25}` | the output's average words per sentence falls in a bounded range (at least one of `min`/`max` required) |
| `not_avg_sentence_length` | `{"min": 8, "max": 25}` | the output's average words per sentence falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing) |
| `sentence_length_variance` | `{"min": 1, "max": 4}` | the output's sentence-length variance (population variance of words per sentence) falls in a bounded range (at least one of `min`/`max` required) |
| `not_sentence_length_variance` | `{"min": 1, "max": 4}` | the output's sentence-length variance (population variance of words per sentence) falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing) |
| `avg_word_length` | `{"min": 4, "max": 8}` | the output's average word length in characters falls in a bounded range (at least one of `min`/`max` required) |
| `not_avg_word_length` | `{"min": 4, "max": 8}` | the output's average word length in characters falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing) |
| `word_length_variance` | `{"min": 1, "max": 9}` | the output's word-length variance (population variance of characters per word) falls in a bounded range (at least one of `min`/`max` required) |
| `not_word_length_variance` | `{"min": 1, "max": 9}` | the output's word-length variance (population variance of characters per word) falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing) |
| `readability` | `{"min": 60, "max": 90}` | the output's Flesch reading ease falls in a bounded range (at least one of `min`/`max` required) |
| `not_readability` | `{"min": 60, "max": 90}` | the output's Flesch reading ease falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing) |
| `syllable_count` | `{"min": 5, "max": 20}` | the output has a bounded number of syllables (at least one of `min`/`max` required) |
| `not_syllable_count` | `{"min": 5, "max": 20}` | the output has a number of syllables outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing) |
| `type_token_ratio` | `{"min": 0.5, "max": 0.9}` | the output's type-token ratio (distinct words / total words) falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `not_type_token_ratio` | `{"min": 0.5, "max": 0.9}` | the output's type-token ratio (distinct words / total words) falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`) |
| `hapax_ratio` | `{"min": 0.5, "max": 0.9}` | the output's hapax ratio (words used exactly once / total words) falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `not_hapax_ratio` | `{"min": 0.5, "max": 0.9}` | the output's hapax ratio (words used exactly once / total words) falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`) |
| `stopword_ratio` | `{"min": 0.1, "max": 0.4}` | the output's stopword ratio (words in the built-in English stopword list / total words) falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `not_stopword_ratio` | `{"min": 0.1, "max": 0.4}` | the output's stopword ratio (words in the built-in English stopword list / total words) falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`) |
| `content_word_ratio` | `{"min": 0.6, "max": 0.9}` | the output's content word ratio (words not in the built-in English stopword list / total words) falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `not_content_word_ratio` | `{"min": 0.6, "max": 0.9}` | the output's content word ratio (words not in the built-in English stopword list / total words) falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`) |
| `contains_regex` | `{"pattern": "^\\d+$"}` | the regex matches anywhere in the output (optional `"ignore_case": true` for a case-insensitive match; a non-string `pattern` is a scorer error) |
| `not_contains_regex` | `{"pattern": "^\\d+$"}` | the output contains no match for the regex (all-or-nothing; score complements `contains_regex`; optional `"ignore_case": true` for a case-insensitive match; a non-string or invalid `pattern` is a scorer error) |
| `json_schema` | `{"schema": {"name": "str", "age": "int"}}` | output is valid JSON with the given shape |
| `json_not_schema` | `{"schema": {"error": "str"}}` | output is valid JSON without the given shape (extra fields do not stop the shape matching; invalid JSON fails) |
| `json_path` | `{"path": "$.result.total", "expected": 42}` | the value at the JSON path equals the expected value (optional `tolerance` for numbers) |
| `json_path_not_exact` | `{"path": "$.result.status", "expected": "failed"}` | the value at the JSON path does not equal the expected value (optional `tolerance` for numbers; invalid JSON or a missing path fails) |
| `json_path_numeric` | `{"path": "$.result.score", "min": 80, "max": 100}` | the number at the JSON path falls in a bounded range (at least one of `min`/`max` required; optional `tolerance` widens the band) |
| `json_path_not_numeric` | `{"path": "$.result.score", "min": 80, "max": 100}` | the number at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `tolerance` widens the band it must fall outside; invalid JSON, a missing path, or a non-number value fails) |
| `json_path_count` | `{"path": "$.items", "min": 2, "max": 5}` | the number of items at the JSON path falls in a bounded range (at least one of `min`/`max` required) |
| `json_path_not_count` | `{"path": "$.items", "min": 2, "max": 5}` | the number of items at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a scalar value fails) |
| `json_path_length` | `{"path": "$.message", "min": 5, "max": 50}` | the length of the value at the JSON path falls in a bounded range (at least one of `min`/`max` required) |
| `json_path_not_length` | `{"path": "$.message", "min": 5, "max": 50}` | the length of the value at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a scalar value fails) |
| `json_path_exists` | `{"path": "$.result.id"}` | the value at the JSON path exists (optional `"non_null": true` requires it not be null) |
| `json_path_not_exists` | `{"path": "$.result.error"}` | the value at the JSON path does not exist (a present `null` still counts as present; invalid JSON fails) |
| `json_path_type` | `{"path": "$.result.total", "expected_type": "int"}` | the value at the JSON path has the expected type (`"str"`, `"int"`, `"float"`, `"bool"`, `"list"`, `"dict"`, or `"null"`; `bool` is never an `int`, `42` is not a `float`; invalid JSON or a missing path fails, an unknown type name is a scorer error) |
| `json_path_not_type` | `{"path": "$.result.total", "expected_type": "str"}` | the value at the JSON path does not have the named type (`"str"`, `"int"`, `"float"`, `"bool"`, `"list"`, `"dict"`, or `"null"`; `bool` is never an `int`, `42` is not a `float`; invalid JSON or a missing path fails rather than passing, an unknown type name is a scorer error) |
| `json_path_type_any` | `{"path": "$.result.total", "expected_types": ["int", "float"]}` | the value at the JSON path has one of the listed types (`"str"`, `"int"`, `"float"`, `"bool"`, `"list"`, `"dict"`, or `"null"`; empty list fails; `bool` is never an `int`, `42` is not a `float`; invalid JSON or a missing path fails, an unknown or non-string type name is a scorer error) |
| `json_path_not_type_any` | `{"path": "$.result.total", "expected_types": ["str", "null"]}` | the value at the JSON path has none of the listed types (`"str"`, `"int"`, `"float"`, `"bool"`, `"list"`, `"dict"`, or `"null"`; empty list passes; `bool` is never an `int`, `42` is not a `float`; invalid JSON or a missing path fails rather than passing, an unknown or non-string type name is a scorer error) |
| `json_path_keys_all` | `{"path": "$.result", "keys": ["id", "status", "total"]}` | the object at the JSON path has every listed key (partial credit is the fraction of listed keys present; empty list passes; a present `null` or falsy value still counts, extra keys are fine; invalid JSON, a missing path, or a non-object value fails; a missing, non-list, or non-string-entry `keys` is a scorer error) |
| `json_path_keys_any` | `{"path": "$.result", "keys": ["id", "uuid"]}` | the object at the JSON path has at least one listed key (all-or-nothing; empty list fails; a present `null` or falsy value still counts, extra keys are fine; invalid JSON, a missing path, or a non-object value fails; a missing, non-list, or non-string-entry `keys` is a scorer error) |
| `json_path_not_keys_any` | `{"path": "$.result", "keys": ["password", "token"]}` | the object at the JSON path has none of the listed keys (all-or-nothing, complementing `json_path_keys_any`; empty list passes; a present `null` or falsy value still counts as present, extra keys are fine; invalid JSON, a missing path, or a non-object value fails rather than passing; a missing, non-list, or non-string-entry `keys` is a scorer error) |
| `json_path_regex` | `{"path": "$.result.id", "pattern": "^USR-\\d+$"}` | the string at the JSON path matches the regex (optional `"ignore_case": true`) |
| `json_path_not_regex` | `{"path": "$.message", "patterns": ["error", "fail"]}` | the string at the JSON path matches none of the listed regexes (empty list passes; partial credit is the fraction not matched; optional `"ignore_case": true`) |
| `json_path_contains` | `{"path": "$.message", "substring": "hello"}` | the string at the JSON path contains the substring (optional `"ignore_case": true`) |
| `json_path_not_contains` | `{"path": "$.message", "substrings": ["as an AI", "sorry"]}` | the string at the JSON path contains none of the listed substrings (empty list passes; partial credit is the fraction absent; optional `"ignore_case": true`) |
| `json_path_regex_any` | `{"path": "$.message", "patterns": ["^\\d+$", "yes\|no"]}` | at least one of the listed regexes matches anywhere in the string at the JSON path (empty list fails; optional `"ignore_case": true`) |
| `json_path_regex_all` | `{"path": "$.message", "patterns": ["^\\d+$", "yes\|no"]}` | every listed regex matches anywhere in the string at the JSON path (empty list passes; partial credit is the fraction matched; optional `"ignore_case": true`) |
| `json_path_not_regex_all` | `{"path": "$.message", "patterns": ["^\\d+$", "yes\|no"]}` | not every listed regex matches anywhere in the string at the JSON path (empty list fails; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_not_regex_any` | `{"path": "$.message", "patterns": ["^\\d+$", "yes\|no"]}` | none of the listed regexes matches anywhere in the string at the JSON path (empty list passes; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_one_of` | `{"path": "$.result.status", "values": ["ok", "done", "pending"]}` | the value at the JSON path equals one of the listed values (optional `tolerance` for numbers) |
| `json_path_not_one_of` | `{"path": "$.result.status", "values": ["failed", "error"]}` | the value at the JSON path equals none of the listed values (empty list passes; optional `tolerance` for numbers) |
| `json_path_starts_with` | `{"path": "$.message", "prefix": "The answer is"}` | the string at the JSON path starts with the prefix (optional `"ignore_case": true`) |
| `json_path_starts_with_any` | `{"path": "$.message", "prefixes": ["The answer is", "Answer:"]}` | the string at the JSON path starts with at least one listed prefix (surrounding whitespace ignored; partial credit is the best prefix match fraction; an empty list fails, an empty prefix passes; optional `"ignore_case": true`) |
| `json_path_ends_with` | `{"path": "$.message", "suffix": "is 42"}` | the string at the JSON path ends with the suffix (optional `"ignore_case": true`) |
| `json_path_ends_with_any` | `{"path": "$.message", "suffixes": ["is 42", "Thank you"]}` | the string at the JSON path ends with at least one listed suffix (surrounding whitespace ignored; partial credit is the best suffix match fraction; an empty list fails, an empty suffix passes; optional `"ignore_case": true`) |
| `json_path_fuzzy` | `{"path": "$.message", "expected": "hello world", "threshold": 0.8}` | the string at the JSON path is similar enough to the expected string (SequenceMatcher ratio at or above `threshold`, default 0.8; optional `"ignore_case": true`) |
| `json_path_levenshtein` | `{"path": "$.message", "expected": "hello world", "threshold": 0.8}` | the string at the JSON path is close enough to the expected string by edit distance (similarity `1 - distance / max_len` at or above `threshold`, default 0.8; optional `"ignore_case": true`) |
| `json_path_word_count` | `{"path": "$.summary", "min": 10, "max": 50}` | the string at the JSON path has a bounded number of words (at least one of `min`/`max` required) |
| `json_path_not_word_count` | `{"path": "$.summary", "min": 10, "max": 50}` | the string at the JSON path has a number of words outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_unique_words` | `{"path": "$.summary", "min": 5, "max": 20}` | the string at the JSON path has a bounded number of distinct words (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `json_path_not_unique_words` | `{"path": "$.summary", "min": 5, "max": 20}` | the string at the JSON path has a number of distinct words outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_sentence_count` | `{"path": "$.summary", "min": 2, "max": 5}` | the string at the JSON path has a bounded number of sentences (at least one of `min`/`max` required) |
| `json_path_not_sentence_count` | `{"path": "$.summary", "min": 2, "max": 5}` | the string at the JSON path has a number of sentences outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_avg_sentence_length` | `{"path": "$.summary", "min": 8, "max": 25}` | the average words per sentence of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required) |
| `json_path_not_avg_sentence_length` | `{"path": "$.summary", "min": 8, "max": 25}` | the average words per sentence of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_sentence_length_variance` | `{"path": "$.summary", "min": 1, "max": 4}` | the sentence-length variance of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required) |
| `json_path_not_sentence_length_variance` | `{"path": "$.summary", "min": 1, "max": 4}` | the sentence-length variance of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_avg_word_length` | `{"path": "$.summary", "min": 4, "max": 8}` | the average word length in characters of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required) |
| `json_path_not_avg_word_length` | `{"path": "$.summary", "min": 4, "max": 8}` | the average word length in characters of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_word_length_variance` | `{"path": "$.summary", "min": 1, "max": 9}` | the word-length variance of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required) |
| `json_path_not_word_length_variance` | `{"path": "$.summary", "min": 1, "max": 9}` | the word-length variance of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_readability` | `{"path": "$.summary", "min": 60, "max": 90}` | the Flesch reading ease of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required) |
| `json_path_not_readability` | `{"path": "$.summary", "min": 60, "max": 90}` | the Flesch reading ease of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_syllable_count` | `{"path": "$.summary", "min": 5, "max": 20}` | the string at the JSON path has a bounded number of syllables (at least one of `min`/`max` required) |
| `json_path_not_syllable_count` | `{"path": "$.summary", "min": 5, "max": 20}` | the string at the JSON path has a number of syllables outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_type_token_ratio` | `{"path": "$.summary", "min": 0.5, "max": 0.9}` | the type-token ratio of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `json_path_not_type_token_ratio` | `{"path": "$.summary", "min": 0.5, "max": 0.9}` | the type-token ratio of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_hapax_ratio` | `{"path": "$.summary", "min": 0.5, "max": 0.9}` | the hapax ratio of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `json_path_not_hapax_ratio` | `{"path": "$.summary", "min": 0.5, "max": 0.9}` | the hapax ratio of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_stopword_ratio` | `{"path": "$.summary", "min": 0.1, "max": 0.4}` | the stopword ratio of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `json_path_not_stopword_ratio` | `{"path": "$.summary", "min": 0.1, "max": 0.4}` | the stopword ratio of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_content_word_ratio` | `{"path": "$.summary", "min": 0.6, "max": 0.9}` | the content word ratio of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `json_path_not_content_word_ratio` | `{"path": "$.summary", "min": 0.6, "max": 0.9}` | the content word ratio of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_keyword_density` | `{"path": "$.summary", "keywords": ["step", "verify"], "min": 0.02, "max": 0.10}` | the keyword density of the string at the JSON path falls in a bounded range (at least one of `min`/`max` required; optional `"ignore_case": true`) |
| `json_path_not_keyword_density` | `{"path": "$.summary", "keywords": ["step", "verify"], "min": 0.02, "max": 0.10}` | the keyword density of the string at the JSON path falls outside the bounded range (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_keyword_order` | `{"path": "$.summary", "keywords": ["step", "verify", "done"]}` | the string at the JSON path contains the keywords in the given order (empty list passes; optional `"ignore_case": true`) |
| `json_path_not_keyword_order` | `{"path": "$.summary", "keywords": ["step", "verify", "done"]}` | the string at the JSON path does not contain the keywords in the given order (empty list fails; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_contains_all` | `{"path": "$.summary", "substrings": ["hello", "world"]}` | the string at the JSON path contains every listed substring (empty list passes; partial credit is the fraction found; optional `"ignore_case": true`) |
| `json_path_not_contains_all` | `{"path": "$.summary", "substrings": ["hello", "world"]}` | the string at the JSON path is missing at least one listed substring (empty list fails; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_contains_any` | `{"path": "$.summary", "substrings": ["hello", "hi"]}` | the string at the JSON path contains at least one listed substring (empty list fails; optional `"ignore_case": true`) |
| `json_path_not_contains_any` | `{"path": "$.summary", "substrings": ["hello", "hi"]}` | the string at the JSON path contains none of the listed substrings (empty list passes; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_contains_regex` | `{"path": "$.message", "pattern": "\\d+"}` | the string at the JSON path contains a match for the regex (all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails; a non-string or invalid `pattern` is a scorer error) |
| `json_path_not_contains_regex` | `{"path": "$.message", "pattern": "\\d+"}` | the string at the JSON path contains no match for the regex (all-or-nothing; score complements `json_path_contains_regex` on a string value; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails; a non-string or invalid `pattern` is a scorer error) |
| `json_path_regex_count` | `{"path": "$.message", "pattern": "\\d+", "min": 2, "max": 3}` | the regex matches a bounded number of times in the string at the JSON path (at least one of `min`/`max` required; partial credit like `regex_count`; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails; a non-string or invalid `pattern` is a scorer error) |
| `json_path_not_regex_count` | `{"path": "$.message", "pattern": "\\d+", "min": 2, "max": 3}` | the regex matches a number of times outside the bounded range in the string at the JSON path (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails; a non-string or invalid `pattern` is a scorer error) |
| `json_path_substring_count` | `{"path": "$.message", "substring": "step", "min": 2, "max": 3}` | the literal substring occurs a bounded number of times in the string at the JSON path (at least one of `min`/`max` required; partial credit like `count`; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails; a missing, empty, or non-string `substring` is a scorer error) |
| `json_path_not_substring_count` | `{"path": "$.message", "substring": "step", "min": 2, "max": 3}` | the literal substring occurs a number of times outside the bounded range in the string at the JSON path (below `min` or above `max`; at least one of `min`/`max` required; all-or-nothing; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails; a missing, empty, or non-string `substring` is a scorer error) |
| `json_path_not_starts_with` | `{"path": "$.message", "prefix": "Sorry"}` | the string at the JSON path does not start with the prefix (score complements `json_path_starts_with`; an empty prefix fails; optional `"ignore_case": true`) |
| `json_path_not_starts_with_any` | `{"path": "$.message", "prefixes": ["Sorry", "As an AI"]}` | the string at the JSON path starts with none of the listed prefixes (surrounding whitespace ignored; score complements `json_path_starts_with_any`; an empty list passes, an empty prefix fails; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_not_ends_with` | `{"path": "$.message", "suffix": "etc."}` | the string at the JSON path does not end with the suffix (score complements `json_path_ends_with`; an empty suffix fails; optional `"ignore_case": true`) |
| `json_path_not_ends_with_any` | `{"path": "$.message", "suffixes": ["etc.", "and so on"]}` | the string at the JSON path ends with none of the listed suffixes (surrounding whitespace ignored; score complements `json_path_ends_with_any`; an empty list passes, an empty suffix fails; optional `"ignore_case": true`; invalid JSON, a missing path, or a non-string value fails) |
| `json_path_not_fuzzy` | `{"path": "$.message", "expected": "hello world", "threshold": 0.8}` | the string at the JSON path is not similar to the expected string (SequenceMatcher ratio below `threshold`, default 0.8; score complements `json_path_fuzzy`; optional `"ignore_case": true`) |
| `json_path_not_levenshtein` | `{"path": "$.message", "expected": "hello world", "threshold": 0.8}` | the string at the JSON path is not close to the expected string by edit distance (similarity `1 - distance / max_len` below `threshold`, default 0.8; score complements `json_path_levenshtein`; optional `"ignore_case": true`) |
| `json_subset` | `{"expected": {"status": "ok", "total": 42}}` | the output JSON contains every expected field with a matching value; extra fields are ignored (optional `tolerance` for numbers) |
| `json_not_subset` | `{"expected": {"status": "failed"}}` | the output JSON does not contain every expected field with a matching value; extra fields do not stop the subset matching (optional `tolerance` for numbers; invalid JSON fails) |
| `json_equals` | `{"expected": {"status": "ok", "total": 42}}` | the output JSON is deeply equal to the expected value (optional `ignore_order` to compare arrays as multisets, optional `tolerance` for numbers) |
| `json_not_equals` | `{"expected": {"status": "failed"}}` | the output JSON is not deeply equal to the expected value (optional `ignore_order` to compare arrays as multisets, optional `tolerance` for numbers; invalid JSON fails) |
| `fuzzy` | `{"expected": "hello world", "threshold": 0.8}` | the output is similar enough to the expected string (SequenceMatcher ratio at or above `threshold`, default 0.8; optional `"ignore_case": true` for a case-insensitive comparison) |
| `not_fuzzy` | `{"expected": "hello world", "threshold": 0.8}` | the output is not similar to the expected string (SequenceMatcher ratio below `threshold`, default 0.8; score complements `fuzzy`; optional `"ignore_case": true` for a case-insensitive comparison) |
| `levenshtein` | `{"expected": "hello world", "threshold": 0.8}` | the output is close enough to the expected string by edit distance (similarity `1 - distance / max_len` at or above `threshold`, default 0.8; optional `"ignore_case": true` for a case-insensitive comparison) |
| `not_levenshtein` | `{"expected": "hello world", "threshold": 0.8}` | the output is not close to the expected string by edit distance (similarity `1 - distance / max_len` below `threshold`, default 0.8; score complements `levenshtein`; optional `"ignore_case": true` for a case-insensitive comparison) |
| `starts_with` | `{"prefix": "The answer is"}` | the output starts with the prefix (surrounding whitespace ignored; optional `"ignore_case": true`) |
| `not_starts_with` | `{"prefix": "Sorry"}` | the output does not start with the prefix (surrounding whitespace ignored; score complements `starts_with`; an empty prefix fails; optional `"ignore_case": true`) |
| `starts_with_any` | `{"prefixes": ["The answer is", "Answer:"]}` | the output starts with at least one listed prefix (surrounding whitespace ignored; partial credit is the best prefix match fraction; an empty list fails, an empty prefix passes; optional `"ignore_case": true`) |
| `not_starts_with_any` | `{"prefixes": ["Sorry", "As an AI"]}` | the output starts with none of the listed prefixes (surrounding whitespace ignored; score complements `starts_with_any`; an empty list passes, an empty prefix fails; optional `"ignore_case": true`) |
| `ends_with` | `{"suffix": "is 42"}` | the output ends with the suffix (surrounding whitespace ignored; optional `"ignore_case": true`) |
| `not_ends_with` | `{"suffix": "etc."}` | the output does not end with the suffix (surrounding whitespace ignored; score complements `ends_with`; an empty suffix fails; optional `"ignore_case": true`) |
| `ends_with_any` | `{"suffixes": ["is 42", "Thank you"]}` | the output ends with at least one listed suffix (surrounding whitespace ignored; partial credit is the best suffix match fraction; an empty list fails, an empty suffix passes; optional `"ignore_case": true`) |
| `not_ends_with_any` | `{"suffixes": ["etc.", "and so on"]}` | the output ends with none of the listed suffixes (surrounding whitespace ignored; score complements `ends_with_any`; an empty list passes, an empty suffix fails; optional `"ignore_case": true`) |
| `one_of` | `{"values": ["yes", "no", "maybe"]}` | the output equals one of the listed values (surrounding whitespace ignored; optional `"ignore_case": true`) |
| `not_one_of` | `{"values": ["failed", "error"]}` | the output equals none of the listed values (surrounding whitespace ignored; empty list passes; optional `"ignore_case": true`) |
| `length` | `{"min_length": 10, "max_length": 100}` | the output's length falls in the range (at least one bound required; optional `"unit": "words"` for word count instead of characters) |
| `not_length` | `{"min_length": 10, "max_length": 100}` | the output's length falls outside the range (below `min_length` or above `max_length`; at least one bound required; all-or-nothing; optional `"unit": "words"` for word count instead of characters) |
| `range` | `{"min": 0, "max": 100}` | the first number in the output falls in the range (at least one bound required; optional `"tolerance"` widens the accepted band) |
| `not_range` | `{"min": 0, "max": 100}` | the first number in the output falls outside the range (below `min` or above `max`; at least one bound required; all-or-nothing; no number in the output fails; optional `"tolerance"` widens the band it must fall outside) |
| `numeric` | `{"expected": 3.333, "tolerance": 0.001}` | the first number in the output is within tolerance of expected |
| `not_numeric` | `{"expected": 0, "tolerance": 0.001}` | the first number in the output is outside tolerance of expected (all-or-nothing; score complements `numeric`; no number in the output fails) |
| `judge` | `{"judge": "stub", "rubric": {"criteria": [...]}}` | a judge scores the output against the rubric (see below) |

To see every scorer without opening this file, `--list-scorers`
prints all one hundred and fifty-six with an example spec and a one-line
description, and exits without a suite or an agent:

```bash
python -m agent_evals.cli --list-scorers
# Scorers (156):
#   exact                               {"type": "exact", "expected": "19"}  output equals the expected string
#   not_exact                           {"type": "not_exact", "expected": "failed"}  output does not equal the expected string
#   json_path_not_exact                 {"type": "json_path_not_exact", "path": "$.result.status", "expected": "failed"}  the value at the JSON path does not equal the expected value
#   avg_word_length                     {"type": "avg_word_length", "min": 4, "max": 8}  average word length in characters falls in a bounded range
#   word_length_variance                {"type": "word_length_variance", "min": 1, "max": 9}  word-length variance falls in a bounded range
#   json_path_count                     {"type": "json_path_count", "path": "$.items", "min": 2, "max": 5}  the number of items at the JSON path falls in a bounded range
#   json_path_not_count                 {"type": "json_path_not_count", "path": "$.items", "min": 2, "max": 5}  the number of items at the JSON path falls outside the bounded range
#   json_path_not_numeric               {"type": "json_path_not_numeric", "path": "$.result.score", "min": 80, "max": 100}  the number at the JSON path falls outside the bounded range
#   not_word_count                      {"type": "not_word_count", "min": 10, "max": 50}  the output has a number of words outside the bounded range
#   not_unique_words                    {"type": "not_unique_words", "min": 5, "max": 20}  the output has a number of distinct words outside the bounded range
#   not_sentence_count                  {"type": "not_sentence_count", "min": 2, "max": 5}  the output has a number of sentences outside the bounded range
#   not_keyword_density                 {"type": "not_keyword_density", "keywords": ["step", "verify"], "min": 0.02, "max": 0.1}  keyword density falls outside the bounded range
#   not_avg_sentence_length             {"type": "not_avg_sentence_length", "min": 8, "max": 25}  average words per sentence falls outside the bounded range
#   not_sentence_length_variance        {"type": "not_sentence_length_variance", "min": 1, "max": 4}  sentence-length variance falls outside the bounded range
#   not_avg_word_length                 {"type": "not_avg_word_length", "min": 4, "max": 8}  average word length in characters falls outside the bounded range
#   not_word_length_variance            {"type": "not_word_length_variance", "min": 1, "max": 9}  word-length variance falls outside the bounded range
#   not_readability                     {"type": "not_readability", "min": 60, "max": 90}  Flesch reading ease falls outside the bounded range
#   not_syllable_count                  {"type": "not_syllable_count", "min": 5, "max": 20}  the output has a number of syllables outside the bounded range
#   not_type_token_ratio                {"type": "not_type_token_ratio", "min": 0.5, "max": 0.9}  type-token ratio falls outside the bounded range
#   not_hapax_ratio                     {"type": "not_hapax_ratio", "min": 0.5, "max": 0.9}  hapax ratio falls outside the bounded range
#   not_stopword_ratio                  {"type": "not_stopword_ratio", "min": 0.1, "max": 0.4}  stopword ratio falls outside the bounded range
#   not_content_word_ratio              {"type": "not_content_word_ratio", "min": 0.6, "max": 0.9}  content word ratio falls outside the bounded range
#   json_path_length                    {"type": "json_path_length", "path": "$.message", "min": 5, "max": 50}  the length of the value at the JSON path falls in a bounded range
#   json_path_not_length                {"type": "json_path_not_length", "path": "$.message", "min": 5, "max": 50}  the length of the value at the JSON path falls outside the bounded range
#   json_path_exists                    {"type": "json_path_exists", "path": "$.result.id"}  the value at the JSON path exists
#   json_path_not_exists                {"type": "json_path_not_exists", "path": "$.result.error"}  the value at the JSON path does not exist
#   json_path_type                          {"type": "json_path_type", "path": "$.result.total", "expected_type": "int"}  the value at the JSON path has the expected type
#   json_path_not_type                     {"type": "json_path_not_type", "path": "$.result.total", "expected_type": "str"}  the value at the JSON path does not have the named type
#   json_path_type_any                      {"type": "json_path_type_any", "path": "$.result.total", "expected_types": ["int", "float"]}  the value at the JSON path has one of the listed types
#   json_path_not_type_any                  {"type": "json_path_not_type_any", "path": "$.result.total", "expected_types": ["str", "null"]}  the value at the JSON path has none of the listed types
#   json_path_keys_all                      {"type": "json_path_keys_all", "path": "$.result", "keys": ["id", "status", "total"]}  the object at the JSON path has every listed key
#   json_path_keys_any                      {"type": "json_path_keys_any", "path": "$.result", "keys": ["id", "uuid"]}  the object at the JSON path has at least one listed key
#   json_path_not_keys_any                  {"type": "json_path_not_keys_any", "path": "$.result", "keys": ["password", "token"]}  the object at the JSON path has none of the listed keys
#   json_path_regex                     {"type": "json_path_regex", "path": "$.result.id", "pattern": "^USR-\\d+$"}  the string at the JSON path matches the regex
#   json_path_not_regex                 {"type": "json_path_not_regex", "path": "$.message", "patterns": ["error", "fail"]}  the string at the JSON path matches none of the listed regexes
#   json_path_contains                  {"type": "json_path_contains", "path": "$.message", "substring": "hello"}  the string at the JSON path contains the substring
#   json_path_not_contains              {"type": "json_path_not_contains", "path": "$.message", "substrings": ["as an AI", "sorry"]}  the string at the JSON path contains none of the listed substrings
#   json_path_regex_any                 {"type": "json_path_regex_any", "path": "$.message", "patterns": ["^\\d+$", "yes|no"]}  at least one of the listed regexes matches anywhere in the string at the JSON path
#   json_path_regex_all                 {"type": "json_path_regex_all", "path": "$.message", "patterns": ["^\\d+$", "yes|no"]}  every listed regex matches anywhere in the string at the JSON path
#   json_path_not_regex_all             {"type": "json_path_not_regex_all", "path": "$.message", "patterns": ["^\\d+$", "yes|no"]}  not every listed regex matches anywhere in the string at the JSON path
#   json_path_not_regex_any             {"type": "json_path_not_regex_any", "path": "$.message", "patterns": ["^\\d+$", "yes|no"]}  none of the listed regexes matches anywhere in the string at the JSON path
#   json_path_one_of                    {"type": "json_path_one_of", "path": "$.result.status", "values": ["ok", "done", "pending"]}  the value at the JSON path equals one of the listed values
#   json_path_not_one_of                {"type": "json_path_not_one_of", "path": "$.result.status", "values": ["failed", "error"]}  the value at the JSON path equals none of the listed values
#   json_path_starts_with               {"type": "json_path_starts_with", "path": "$.message", "prefix": "The answer is"}  the string at the JSON path starts with the prefix
#   json_path_starts_with_any           {"type": "json_path_starts_with_any", "path": "$.message", "prefixes": ["The answer is", "Answer:"]}  the string at the JSON path starts with at least one listed prefix
#   json_path_ends_with                 {"type": "json_path_ends_with", "path": "$.message", "suffix": "is 42"}  the string at the JSON path ends with the suffix
#   json_path_ends_with_any             {"type": "json_path_ends_with_any", "path": "$.message", "suffixes": ["is 42", "Thank you"]}  the string at the JSON path ends with at least one listed suffix
#   json_path_fuzzy                     {"type": "json_path_fuzzy", "path": "$.message", "expected": "hello world", "threshold": 0.8}  the string at the JSON path is similar enough to the expected string
#   json_path_levenshtein               {"type": "json_path_levenshtein", "path": "$.message", "expected": "hello world", "threshold": 0.8}  the string at the JSON path is close enough to the expected string by edit distance
#   json_path_word_count                {"type": "json_path_word_count", "path": "$.summary", "min": 10, "max": 50}  the string at the JSON path has a bounded number of words
#   json_path_not_word_count            {"type": "json_path_not_word_count", "path": "$.summary", "min": 10, "max": 50}  the string at the JSON path has a number of words outside the bounded range
#   json_path_unique_words              {"type": "json_path_unique_words", "path": "$.summary", "min": 5, "max": 20}  the string at the JSON path has a bounded number of distinct words
#   json_path_not_unique_words          {"type": "json_path_not_unique_words", "path": "$.summary", "min": 5, "max": 20}  the string at the JSON path has a number of distinct words outside the bounded range
#   json_path_sentence_count            {"type": "json_path_sentence_count", "path": "$.summary", "min": 2, "max": 5}  the string at the JSON path has a bounded number of sentences
#   json_path_not_sentence_count        {"type": "json_path_not_sentence_count", "path": "$.summary", "min": 2, "max": 5}  the string at the JSON path has a number of sentences outside the bounded range
#   json_path_avg_sentence_length       {"type": "json_path_avg_sentence_length", "path": "$.summary", "min": 8, "max": 25}  the average words per sentence of the string at the JSON path falls in a bounded range
#   json_path_not_avg_sentence_length   {"type": "json_path_not_avg_sentence_length", "path": "$.summary", "min": 8, "max": 25}  the average words per sentence of the string at the JSON path falls outside the bounded range
#   json_path_sentence_length_variance  {"type": "json_path_sentence_length_variance", "path": "$.summary", "min": 1, "max": 4}  the sentence-length variance of the string at the JSON path falls in a bounded range
#   json_path_not_sentence_length_variance  {"type": "json_path_not_sentence_length_variance", "path": "$.summary", "min": 1, "max": 4}  the sentence-length variance of the string at the JSON path falls outside the bounded range
#   json_path_avg_word_length           {"type": "json_path_avg_word_length", "path": "$.summary", "min": 4, "max": 8}  the average word length in characters of the string at the JSON path falls in a bounded range
#   json_path_not_avg_word_length       {"type": "json_path_not_avg_word_length", "path": "$.summary", "min": 4, "max": 8}  the average word length in characters of the string at the JSON path falls outside the bounded range
#   json_path_word_length_variance      {"type": "json_path_word_length_variance", "path": "$.summary", "min": 1, "max": 9}  the word-length variance of the string at the JSON path falls in a bounded range
#   json_path_not_word_length_variance  {"type": "json_path_not_word_length_variance", "path": "$.summary", "min": 1, "max": 9}  the word-length variance of the string at the JSON path falls outside the bounded range
#   json_path_readability               {"type": "json_path_readability", "path": "$.summary", "min": 60, "max": 90}  the Flesch reading ease of the string at the JSON path falls in a bounded range
#   json_path_not_readability           {"type": "json_path_not_readability", "path": "$.summary", "min": 60, "max": 90}  the Flesch reading ease of the string at the JSON path falls outside the bounded range
#   json_path_syllable_count            {"type": "json_path_syllable_count", "path": "$.summary", "min": 5, "max": 20}  the string at the JSON path has a bounded number of syllables
#   json_path_not_syllable_count        {"type": "json_path_not_syllable_count", "path": "$.summary", "min": 5, "max": 20}  the string at the JSON path has a number of syllables outside the bounded range
#   json_path_type_token_ratio          {"type": "json_path_type_token_ratio", "path": "$.summary", "min": 0.5, "max": 0.9}  the type-token ratio of the string at the JSON path falls in a bounded range
#   json_path_not_type_token_ratio          {"type": "json_path_not_type_token_ratio", "path": "$.summary", "min": 0.5, "max": 0.9}  the type-token ratio of the string at the JSON path falls outside the bounded range
#   json_path_hapax_ratio               {"type": "json_path_hapax_ratio", "path": "$.summary", "min": 0.5, "max": 0.9}  the hapax ratio of the string at the JSON path falls in a bounded range
#   json_path_not_hapax_ratio               {"type": "json_path_not_hapax_ratio", "path": "$.summary", "min": 0.5, "max": 0.9}  the hapax ratio of the string at the JSON path falls outside the bounded range
#   json_path_stopword_ratio            {"type": "json_path_stopword_ratio", "path": "$.summary", "min": 0.1, "max": 0.4}  the stopword ratio of the string at the JSON path falls in a bounded range
#   json_path_not_stopword_ratio            {"type": "json_path_not_stopword_ratio", "path": "$.summary", "min": 0.1, "max": 0.4}  the stopword ratio of the string at the JSON path falls outside the bounded range
#   json_path_content_word_ratio        {"type": "json_path_content_word_ratio", "path": "$.summary", "min": 0.6, "max": 0.9}  the content word ratio of the string at the JSON path falls in a bounded range
#   json_path_not_content_word_ratio        {"type": "json_path_not_content_word_ratio", "path": "$.summary", "min": 0.6, "max": 0.9}  the content word ratio of the string at the JSON path falls outside the bounded range
#   json_path_keyword_density           {"type": "json_path_keyword_density", "path": "$.summary", "keywords": ["step", "verify"], "min": 0.02, "max": 0.1}  the keyword density of the string at the JSON path falls in a bounded range
#   json_path_not_keyword_density       {"type": "json_path_not_keyword_density", "path": "$.summary", "keywords": ["step", "verify"], "min": 0.02, "max": 0.1}  the keyword density of the string at the JSON path falls outside the bounded range
#   json_path_keyword_order             {"type": "json_path_keyword_order", "path": "$.summary", "keywords": ["step", "verify", "done"]}  the string at the JSON path contains the keywords in the given order
#   json_path_not_keyword_order         {"type": "json_path_not_keyword_order", "path": "$.summary", "keywords": ["step", "verify", "done"]}  the string at the JSON path does not contain the keywords in the given order
#   json_path_contains_all              {"type": "json_path_contains_all", "path": "$.summary", "substrings": ["hello", "world"]}  the string at the JSON path contains every listed substring
#   json_path_not_contains_all          {"type": "json_path_not_contains_all", "path": "$.summary", "substrings": ["hello", "world"]}  the string at the JSON path is missing at least one listed substring
#   json_path_contains_any              {"type": "json_path_contains_any", "path": "$.summary", "substrings": ["hello", "hi"]}  the string at the JSON path contains at least one listed substring
#   json_path_not_contains_any          {"type": "json_path_not_contains_any", "path": "$.summary", "substrings": ["hello", "hi"]}  the string at the JSON path contains none of the listed substrings
#   json_path_contains_regex                {"type": "json_path_contains_regex", "path": "$.message", "pattern": "\\d+"}  the string at the JSON path contains a match for the regex
#   json_path_not_contains_regex            {"type": "json_path_not_contains_regex", "path": "$.message", "pattern": "\\d+"}  the string at the JSON path contains no match for the regex
#   json_path_regex_count                   {"type": "json_path_regex_count", "path": "$.message", "pattern": "\\d+", "min": 2, "max": 3}  the regex matches a bounded number of times in the string at the JSON path
#   json_path_not_regex_count               {"type": "json_path_not_regex_count", "path": "$.message", "pattern": "\\d+", "min": 2, "max": 3}  the regex matches a number of times outside the bounded range in the string at the JSON path
#   json_path_substring_count               {"type": "json_path_substring_count", "path": "$.message", "substring": "step", "min": 2, "max": 3}  the literal substring occurs a bounded number of times in the string at the JSON path
#   json_path_not_substring_count           {"type": "json_path_not_substring_count", "path": "$.message", "substring": "step", "min": 2, "max": 3}  the literal substring occurs a number of times outside the bounded range in the string at the JSON path
#   not_contains_regex                      {"type": "not_contains_regex", "pattern": "^\\d+$"}  the output contains no match for the regex
#   json_path_not_starts_with           {"type": "json_path_not_starts_with", "path": "$.message", "prefix": "Sorry"}  the string at the JSON path does not start with the prefix
#   json_path_not_starts_with_any           {"type": "json_path_not_starts_with_any", "path": "$.message", "prefixes": ["Sorry", "As an AI"]}  the string at the JSON path starts with none of the listed prefixes
#   json_path_not_ends_with             {"type": "json_path_not_ends_with", "path": "$.message", "suffix": "etc."}  the string at the JSON path does not end with the suffix
#   json_path_not_ends_with_any             {"type": "json_path_not_ends_with_any", "path": "$.message", "suffixes": ["etc.", "and so on"]}  the string at the JSON path ends with none of the listed suffixes
#   json_path_not_fuzzy                 {"type": "json_path_not_fuzzy", "path": "$.message", "expected": "hello world", "threshold": 0.8}  the string at the JSON path is not similar to the expected string
#   json_path_not_levenshtein           {"type": "json_path_not_levenshtein", "path": "$.message", "expected": "hello world", "threshold": 0.8}  the string at the JSON path is not close to the expected string by edit distance
#   not_fuzzy                           {"type": "not_fuzzy", "expected": "hello world", "threshold": 0.8}  the output is not similar to the expected string
#   not_levenshtein                     {"type": "not_levenshtein", "expected": "hello world", "threshold": 0.8}  the output is not close to the expected string by edit distance
#   not_starts_with                     {"type": "not_starts_with", "prefix": "Sorry"}  the output does not start with the prefix
#   starts_with_any                {"type": "starts_with_any", "prefixes": ["The answer is", "Answer:"]}  the output starts with at least one listed prefix
#   not_starts_with_any            {"type": "not_starts_with_any", "prefixes": ["Sorry", "As an AI"]}  the output starts with none of the listed prefixes
#   not_ends_with                       {"type": "not_ends_with", "suffix": "etc."}  the output does not end with the suffix
#   ends_with_any                  {"type": "ends_with_any", "suffixes": ["is 42", "Thank you"]}  the output ends with at least one listed suffix
#   not_ends_with_any              {"type": "not_ends_with_any", "suffixes": ["etc.", "and so on"]}  the output ends with none of the listed suffixes
#   not_one_of                          {"type": "not_one_of", "values": ["failed", "error"]}  the output equals none of the listed values
#   keyword_order                       {"type": "keyword_order", "keywords": ["step", "verify", "done"]}  the output contains the keywords in the given order
#   regex_any                           {"type": "regex_any", "patterns": ["^\\d+$", "yes|no"]}  at least one of the listed regexes matches anywhere in the output
#   regex_all                           {"type": "regex_all", "patterns": ["^\\d+$", "yes|no"]}  every listed regex matches anywhere in the output
#   not_regex                           {"type": "not_regex", "patterns": ["error", "fail"]}  the output matches none of the listed regexes
#   not_regex_all                       {"type": "not_regex_all", "patterns": ["^\\d+$", "yes|no"]}  not every listed regex matches anywhere in the output
#   not_regex_any                       {"type": "not_regex_any", "patterns": ["^\\d+$", "yes|no"]}  none of the listed regexes matches anywhere in the output
#   not_contains_all                    {"type": "not_contains_all", "substrings": ["hello", "world"]}  output is missing at least one listed substring
#   not_contains_any                    {"type": "not_contains_any", "substrings": ["hello", "hi"]}  none of the listed substrings appears in the output
#   not_keyword_order                   {"type": "not_keyword_order", "keywords": ["step", "verify", "done"]}  the output does not contain the keywords in the given order
#   not_count                           {"type": "not_count", "substring": "step", "min": 2, "max": 3}  output contains the substring a number of times outside the bounded range
#   not_length                          {"type": "not_length", "min_length": 10, "max_length": 100}  the output's length falls outside the range
#   not_range                           {"type": "not_range", "min": 0, "max": 100}  the first number in the output falls outside the range
#   not_numeric                         {"type": "not_numeric", "expected": 0, "tolerance": 0.001}  the first number in the output is outside tolerance of expected
#   not_regex_count                     {"type": "not_regex_count", "pattern": "\\d+", "min": 2, "max": 3}  the regex matches a number of times outside the bounded range
#   judge                               {"type": "judge", "judge": "stub", "rubric": {"criteria": [{"name": "mentions hello", "must_mention": ["hello"]}]}}  a judge scores the output against a rubric
```

The list comes from the `SCORER_TYPES` registry in
`agent_evals/evals.py`, whose example specs are real specs — every
one is accepted by `score_case` — so the listing and the dispatcher
cannot drift apart: a scorer added to one without the other fails
the tests. Or from Python: `agent_evals.format_scorer_list()`
returns the same text.

The JSON-schema shape language: a type name (`str`, `int`, `float`,
`bool`, `list`, `dict`, `number`), a dict of `field -> subschema` for
objects (a field name ending in `?` is optional), or a one-element list
`[subschema]` for arrays. `bool` is never accepted as `int`.

The `json_not_schema` scorer is the not-shape counterpart of
`json_schema`: where that scorer checks that the output JSON
matches a shape, this one checks that it does not — a response
that must not come back as an error object, a payload that must
not fall back to a legacy shape, a result that must not be a
bare list of strings. The shape language is the same one
`json_schema` uses, optional `?` fields included, and extra
fields in the output do not stop the shape from matching, so
`{"error": "boom", "request_id": "abc"}` still fails a
`{"error": "str"}` schema. `bool` is never accepted as `int`
or `number`, so `true` does not match either. An empty object
schema `{}` matches any output object, so it fails there, while
a non-object output cannot match it and passes. An output that
is not valid JSON fails rather than passing: unparseable output
is not evidence the forbidden shape is absent, so this is not a
bare negation of `json_schema` on that input. A missing
`schema`, or a malformed one anywhere in the schema (an unknown
type name, an array schema without exactly one element, a
non-string field name, or a subschema that is not a type name,
object, or array schema), is a scorer error, checked over the
whole schema before the output is read, so a malformed
subschema behind an absent optional field cannot slip through
as a pass. The score is all-or-nothing, like `json_schema`:
1.0 when the shape does not match, 0.0 when it does, so on
valid JSON the verdict negates `json_schema` and the score
complements it — that consistency check is pinned in the
tests.

The JSON-path language: an optional leading `$`, dot-separated keys, and
`[n]` array indices, e.g. `$.result.total` or `items[0].name`. A missing
key or index fails the case; a malformed path is a scorer error. Numbers
compare with an optional `tolerance`; `bool` is never accepted as `int`.

The `json_path_not_exact` scorer is the not-exact counterpart of
`json_path`: where that scorer checks that the value at a path
equals an expected value, this one checks that it does not — an
agent that must not return a forbidden status, a total that must
not be a canned placeholder, a verdict that must not read exactly
`failed`. It uses the same path language, so `$.result.status`
and `items[0].state` both work. The comparison is the same
equality `json_path` uses — numbers compare within an optional
`tolerance`, and a bool is never equal to an int — so a value of
`42` matches a forbidden `42` or `42.0`, but a value of `true`
never matches a forbidden `1`, and any JSON value can be
forbidden, including `null`, a list, or an object (tolerance
applies to a top-level number at the path, as in `json_path`).
An output that is not valid JSON fails with a score of 0.0, and
a missing key or index fails the same way: a value that is not
there is not evidence it differs from the forbidden one, so this
is not a bare negation of `json_path` on those inputs. A missing
`path` or `expected`, a malformed path, or a non-numeric,
negative, NaN, or infinite `tolerance` is a scorer error. The
score is all-or-nothing like `json_path`: 1.0 when the value
differs, 0.0 otherwise, so on a value that is present the
verdict negates `json_path` and the score complements it. It
agrees with a single-value `json_path_not_one_of`, and a string
value scored the same way agrees with bare `not_exact` on that
string — those consistency checks are pinned in the tests.

The `json_path_numeric` scorer is the numeric counterpart of
`json_path`: where `json_path` checks that the value at a path equals
an expected value, `json_path_numeric` checks that a number at a path
falls in `[min, max]` — an agent that returns `{"result": {"score":
87}}` scored against a band of 80 to 100, a confidence that has to
stay in [0, 1], a latency field that must stay under a ceiling. It
uses the same path language, so `$.result.score` and
`items[0].price` both work, and the same failure modes: an output
that is not valid JSON fails with a score of 0.0, a missing key or
index fails the same way, and a value at the path that is not a
number — a string, a bool, null, an object — fails too, because a
bool is never accepted as a number. It passes when the number falls
in `[min, max]`; at least one bound is required, and a missing bound
is unbounded on that side, so `{"min": 80}` only sets a floor and
`{"max": 100}` only sets a ceiling, and bounds may be negative. An
optional `tolerance` widens the accepted band by that amount on each
bounded side, the same widening `range` applies. It gives partial
credit like `range` (the `count`/`length` convention for numbers):
the score falls linearly from 1.0 at the widened bound to 0.0 one
scale away, where the scale is the widened range width when both
bounds are present or the magnitude of the single widened bound
otherwise, so a value just outside the band still earns most of its
weight and one a full scale outside earns nothing; a zero scale
(`min == max` with no tolerance, or a lone bound of 0 with no
tolerance) gives no partial credit. A band collapsed to one value
with a tolerance is the same check as `json_path` with that expected
value and tolerance, and the same number scored the same way agrees
with `range` on the bare number — the two consistency checks are
pinned in the tests.

The `json_path_not_numeric` scorer is the outside-the-bounds
counterpart of `json_path_numeric`: where that scorer checks
that a number at a path falls in `[min, max]`, this one checks
that it does not — a score field that must not settle in the
mid-range, a confidence that must escape [0, 1] to flag a
broken answer, a latency field that must fall under or over a
safe band rather than inside it. It uses the same path
language, so `$.result.score` and `items[0].price` both work,
and the same failure modes: an output that is not valid JSON
fails with a score of 0.0 rather than passing, a missing key
or index fails the same way, and a value at the path that is
not a number — a string, a bool, null, an object — fails too,
because a bool is never accepted as a number; on those inputs
this is not a bare negation of `json_path_numeric`, which also
fails them. It passes when the number falls below `min` or
above `max`; at least one bound is required, and a missing
bound is unbounded on that side, so `{"min": 80}` passes only
below eighty and `{"max": 100}` passes only above a hundred,
and bounds may be negative. An optional `tolerance` widens the
band the same way it does for `json_path_numeric` — the value
must fall outside `[min - tolerance, max + tolerance]` — so a
float answer close to the range still fails here, exactly
where `json_path_numeric` passes it. The score is
all-or-nothing, complementing `json_path_numeric` on a numeric
value: 1.0 when the value falls outside the widened band, 0.0
when it falls inside, where `json_path_numeric` gives partial
credit on the approach to the band. A missing `path`, a
malformed path, a non-numeric bound, `min` above `max`,
neither bound given, or a non-numeric, negative, NaN, or
infinite `tolerance` is a scorer error. On a numeric value
the pass verdict negates `json_path_numeric` on the same path
and bounds, and the same number scored the same way agrees
with `not_range` on the bare number — both consistency checks
are pinned in the tests.

The `json_path_count` scorer is the count counterpart of
`json_path_numeric`: where that scorer checks that a number at a
path falls in a band, `json_path_count` checks that the number of
items at a path falls in `[min, max]` — an agent that returns
`{"items": [...]}` scored against a band of 2 to 5 results, a
config object that has to carry at least three keys, a list that
must stay under a ceiling. The count is the array length for a
list, or the key count for an object, so a list of three and a
dict of three keys are both a count of 3. It uses the same path
language, so `$.items` and `result.tags` both work, and the same
failure modes: an output that is not valid JSON fails with a score
of 0.0, a missing key or index fails the same way, and a value at
the path that is not a list or an object — a string, a number, a
bool, null — fails too, because a scalar has no items to count.
It passes when the count falls in `[min, max]`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 2}` only sets a floor and `{"max": 5}` only sets a
ceiling, and bounds are non-negative integers because a count is
a whole number. It gives partial credit like `count`: below the
minimum the score is `n / min` (0 when the container is empty),
above the maximum it falls linearly to 0 at twice the maximum, so
a value just outside the band still earns most of its weight and
one wildly outside earns nothing; a maximum of 0 gives no partial
credit above it, so any item scores 0.0. A non-integer or negative
bound, `min` above `max`, or neither bound given is a scorer
error. The same count scored the same way agrees with `count` on
the bare output — 2 occurrences against a floor of 4 is 0.5 either
way — and a list and a dict with the same size agree with each
other — both consistency checks are pinned in the tests.

The `json_path_not_count` scorer is the outside-the-bounds
counterpart of `json_path_count`: where that scorer checks that
the number of items at a path falls in `[min, max]`, this one
checks that it does not — an agent whose result list must not
settle into a set size band, a config object that must carry
either very few keys or many, a list that must come in under or
over a size band rather than inside it. The count is the array
length for a list, or the key count for an object, like
`json_path_count`, so a list of three and a dict of three keys
are both a count of 3. It uses the same path language, so
`$.items` and `result.tags` both work. It passes when the count
falls below `min` or above `max`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 2}` passes only below two items and `{"max": 5}` passes
only above five, and bounds are non-negative integers because a
count is a whole number. A `min` of 0 always fails on a
countable value, because `json_path_count` passes it for every
count: no count can fall below zero. The score is
all-or-nothing, complementing `json_path_count` on a countable
value: 1.0 when the count falls outside the band, 0.0 when it
falls inside, where `json_path_count` gives partial credit on
the approach to the band. An output that is not valid JSON
fails with a score of 0.0 rather than passing, a missing key or
index fails the same way, and a value at the path that is not a
list or an object — a string, a number, a bool, null — fails
too, because a scalar has no items to count; on those inputs
this is not a bare negation of `json_path_count`, which also
fails them. A missing `path`, a malformed path, a non-integer
or negative bound, `min` above `max`, or neither bound given
is a scorer error. On a countable value the pass verdict
negates `json_path_count` on the same path and bounds, and the
same count scored the same way agrees with `not_count` on the
bare output — both consistency checks are pinned in the tests.

The `json_path_length` scorer is the length counterpart of
`json_path_count`: where that scorer counts the items of a list or
an object at a path, `json_path_length` measures the length of
whatever sits at the path — the character count for a string, the
item count for a list, the key count for an object, so a summary
that has to run 20 to 200 characters, a title that must stay under
60 characters, and a list that must hold 2 to 5 results are all
the same check. It uses the same path language, so `$.message`
and `results[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0, a missing
key or index fails the same way, and a value at the path that is
not a string, a list, or an object — a number, a bool, null —
fails too, because a scalar has no length to measure. It passes
when the length falls in `[min, max]`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 5}` only sets a floor and `{"max": 50}` only sets a
ceiling, and bounds are non-negative integers because a length is
a whole number. It gives partial credit like `count`: below the
minimum the score is `n / min` (0 when the value is empty), above
the maximum it falls linearly to 0 at twice the maximum, so a
value just outside the band still earns most of its weight and
one wildly outside earns nothing; a maximum of 0 gives no partial
credit above it, so any non-empty value scores 0.0. A non-integer
or negative bound, `min` above `max`, or neither bound given is a
scorer error. The same length scored the same way agrees with
`json_path_count` on a list and with `length` on a bare string —
2 items against a floor of 4 is 0.5 either way, and so is 2
characters — both consistency checks are pinned in the tests.

The `json_path_not_length` scorer is the outside-the-bounds
counterpart of `json_path_length`: where that scorer checks that
the length of the value at a path falls in `[min, max]`, this
one checks that it does not — a summary that must come in either
terse or thorough rather than mid-length, a title that must not
settle into a set size band, a result list that must hold either
very few items or many. The length is the character count for a
string, the item count for a list, or the key count for an
object, like `json_path_length`, so a string of three
characters, a list of three, and a dict of three keys are all a
length of 3. It uses the same path language, so `$.message` and
`results[0].title` both work. It passes when the length falls
below `min` or above `max`; at least one bound is required, and
a missing bound is unbounded on that side, so `{"min": 5}`
passes only below five and `{"max": 50}` passes only above
fifty, and bounds are non-negative integers because a length is
a whole number. A `min` of 0 always fails on a measurable value,
because `json_path_length` passes it for every length: no
length can fall below zero. The score is all-or-nothing,
complementing `json_path_length` on a measurable value: 1.0 when
the length falls outside the band, 0.0 when it falls inside,
where `json_path_length` gives partial credit on the approach to
the band. An output that is not valid JSON fails with a score of
0.0 rather than passing, a missing key or index fails the same
way, and a value at the path that is not a string, a list, or an
object — a number, a bool, null — fails too, because a scalar
has no length to measure; on those inputs this is not a bare
negation of `json_path_length`, which also fails them. A missing
`path`, a malformed path, a non-integer or negative bound, `min`
above `max`, or neither bound given is a scorer error. On a
measurable value the pass verdict negates `json_path_length` on
the same path and bounds, and the same length scored the same
way agrees with `json_path_not_count` on a container — both
consistency checks are pinned in the tests.

The `json_path_exists` scorer is the existence counterpart of
`json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_exists` checks only that the
path resolves — an agent that has to return a `result.id` at all,
a response that must carry an `error` field whether or not it is
set, a payload that must include a `metadata` object. Any value
counts as existing, including a falsy one: `0`, `false`, `""`, an
empty list, and `null` all pass, because presence is not
truthiness. It uses the same path language, so `$.result.id` and
`items[0].name` both work, and the same failure modes: an output
that is not valid JSON fails with a score of 0.0, and a missing
key or index fails the same way. An optional `"non_null": true`
requires the value not be null, so a field that is present but
explicitly null fails when it is set. The score is all-or-nothing,
like `exact`: 1.0 on a pass, 0.0 on a fail — existence is binary,
so there is no partial credit to give. A missing `path`, a
malformed path, or a non-boolean `non_null` is a scorer error.
Existence passes exactly when `json_path`, given the value
actually at the path as its expected value, passes — the
consistency check is pinned in the tests.

The `json_path_not_exists` scorer is the not-existence
counterpart of `json_path_exists`: where that scorer checks that
a path resolves, this one checks that it does not — an agent
that must not return an `error` field on success, a response
that must not leak a `debug` object, a payload that must omit a
deprecated key. Any present value counts as existing, including
a falsy one: `0`, `false`, `""`, an empty list, and `null` all
fail, because presence is not truthiness — this complements
`json_path_exists` without its `non_null` option, so a present
`null` is still present. It uses the same path language, so
`$.result.error` and `items[0].error` both work; the root path
`$` always exists, so it always fails. An output that is not
valid JSON fails with a score of 0.0 rather than passing:
unparseable output is not evidence the field is absent, so this
is not a bare negation of `json_path_exists` on that input. A
missing `path` or a malformed path is a scorer error. The score
is all-or-nothing like `json_path_exists`: 1.0 when the path is
absent, 0.0 otherwise, so on valid JSON the verdict negates
`json_path_exists` and the score complements it — that
consistency check is pinned in the tests.

The `json_path_type` scorer is the path-level counterpart of
the `json_schema` shape check: where that scorer checks the
whole output against a shape, `json_path_type` checks one
field whose type matters but whose value varies — a
`result.total` that must come back a number rather than a
numeric string, an `items` field that must be a list, an
`error` field that must be explicitly null on success. The
`expected_type` is one of `"str"`, `"int"`, `"float"`,
`"bool"`, `"list"`, `"dict"`, or `"null"` — the `json_schema`
type names minus `"number"` (a path check names one concrete
type, so `42` is an `"int"` and not a `"float"`, while `42.0`
is a `"float"` and not an `"int"`), plus `"null"`, which only
an explicitly null value matches. `bool` is never accepted as
`int` or `float`, like `json_schema`: `true` is a `"bool"` and
nothing else. It uses the same path language, so
`$.result.total` and `items[0].name` both work, and the root
path `$` checks the whole document. An output that is not
valid JSON fails with a score of 0.0, and a missing key or
index fails the same way — an absent field has no type, so it
does not match even `"null"`. A missing `path`, a malformed
path, or a missing, non-string, or unknown `expected_type` is
a scorer error, checked before the output is read. The score
is all-or-nothing, like `json_path_exists`: 1.0 on a pass, 0.0
on a fail. On a single field it agrees with `json_schema`
given that field's type name, for every name the two share —
that consistency check is pinned in the tests.


The `json_path_not_type` scorer is the not-type counterpart
of `json_path_type`: where that scorer checks that a field
has a named type, this one checks that it does not — a
`result.total` that must not come back as a numeric string,
an `error` field that must not be null on failure, an
`items` field that must not collapse to a bare object. The
`expected_type` names the forbidden type and takes the same
names `json_path_type` does — `"str"`, `"int"`, `"float"`,
`"bool"`, `"list"`, `"dict"`, or `"null"` — with the same
distinctions: `bool` is never `int` or `float`, so `true`
passes a not-`"int"` check, and `42` passes a not-`"float"`
check while `42.0` fails one. Only an explicitly null value
is `"null"`, so `0`, `false`, and `""` all pass a
not-`"null"` check. It uses the same path language, so
`$.result.total` and `items[0].name` both work, and the root
path `$` checks the whole document. An output that is not
valid JSON fails with a score of 0.0 rather than passing —
unparseable output is not evidence the forbidden type is
absent — and a missing key or index fails the same way,
because an absent field has no type to clear, so this is not
a bare negation of `json_path_type` on those inputs. A
missing `path`, a malformed path, or a missing, non-string,
or unknown `expected_type` is a scorer error, checked before
the output is read, like `json_path_type`. The score is
all-or-nothing, like `json_path_type`: 1.0 when the value
has some other type, 0.0 otherwise, so on a present value
the verdict negates `json_path_type` and the score
complements it — that consistency check is pinned in the
tests.


The `json_path_type_any` scorer is the any-of counterpart
of `json_path_type`: where that scorer checks that a field
has one named type, this one checks that it has any of a
list of them — a `result.total` that may legitimately come
back an `int` or a `float` but never a numeric string, an
`error` field that may be a `str` or explicitly `null`, an
`items` field that may be a `list` or a `dict`. The
`expected_types` list takes the same names
`json_path_type` does — `"str"`, `"int"`, `"float"`,
`"bool"`, `"list"`, `"dict"`, or `"null"` — with the same
distinctions: `bool` is never `int` or `float`, so `true`
matches only `"bool"` even in a list naming `"int"`, and
`42` matches `"int"` but not `"float"` while `42.0`
matches `"float"` but not `"int"`, so listing both is how
a numeric field accepts either. Only an explicitly null
value is `"null"`, so `0`, `false`, and `""` do not match
a list naming only `"null"`. An empty `expected_types`
list fails, because no listed type can match. It uses the
same path language, so `$.result.total` and
`items[0].name` both work, and the root path `$` checks
the whole document. An output that is not valid JSON fails
with a score of 0.0, and a missing key or index fails the
same way — an absent field has no type, so it matches no
listed name, not even `"null"`. A missing `path`, a
malformed path, or a missing or non-list `expected_types`,
or a non-string or unknown entry in it, is a scorer
error, checked before the output is read, like
`json_path_type`. The score is all-or-nothing, like
`json_path_type`: 1.0 when the value's type is listed,
0.0 otherwise, so on a single-name list the verdict and
score agree with `json_path_type` — that consistency
check is pinned in the tests.

The `json_path_not_type_any` scorer is the not-any
counterpart of `json_path_type_any`: where that scorer
checks that a field has one of a list of types, this one
checks that it has none of them — a `result.total` that
must not come back a numeric string or `null`, an `error`
field that must not be a bare `str` or `bool`, an `items`
field that must not collapse to a `dict` or `null`. The
`expected_types` list names the forbidden types and takes
the same names `json_path_type` does — `"str"`, `"int"`,
`"float"`, `"bool"`, `"list"`, `"dict"`, or `"null"` —
with the same distinctions: `bool` is never `int` or
`float`, so `true` passes a list naming `"int"` and
`"float"`, and `42` passes a list naming only `"float"`
while `42.0` fails one naming `"float"`. Only an
explicitly null value is `"null"`, so `0`, `false`, and
`""` all pass a list naming only `"null"`. An empty
`expected_types` list passes, because no listed type is
forbidden. It uses the same path language, so
`$.result.total` and `items[0].name` both work, and the
root path `$` checks the whole document. An output that
is not valid JSON fails with a score of 0.0 rather than
passing — unparseable output is not evidence the
forbidden types are absent — and a missing key or index
fails the same way, because an absent field has no type
to clear, so this is not a bare negation of
`json_path_type_any` on those inputs. A missing `path`, a
malformed path, or a missing or non-list
`expected_types`, or a non-string or unknown entry in it,
is a scorer error, checked before the output is read,
like `json_path_type_any`. The score is all-or-nothing,
like `json_path_type_any`: 1.0 when the value's type is
not listed, 0.0 otherwise, so on a present value the
verdict negates `json_path_type_any` and the score
complements it, and on a single-name list it agrees with
`json_path_not_type` — both consistency checks are
pinned in the tests.

The `json_path_keys_all` scorer is the object-shape
counterpart of `contains_all`: where that scorer checks
that every listed substring is present in the output
text, this one checks that every listed key is present
on the object at a path — a `result` object that must
carry `id`, `status`, and `total` whatever their values,
a `metadata` object that must name its `source` and
`version`, a `user` object that must not drop its
`email`. Only presence counts, like `json_path_exists`:
a key whose value is `null`, `0`, `false`, or `""` is
still present, extra keys on the object are fine, and
the values themselves are not checked. An empty `keys`
list passes on a present object, because there is
nothing required to be present. It uses the same path
language, so `$.result` and `results[0]` both work, and
the root path `$` checks the whole document. An output
that is not valid JSON fails with a score of 0.0, a
missing key or index fails the same way, and a value at
the path that is not an object — a list, a string, a
number, a bool, or `null` — fails too, even for an empty
`keys` list, because there is no object whose keys could
be checked. A missing `path`, a malformed path, or a
missing or non-list `keys`, or a non-string entry in it,
is a scorer error, checked before the output is read.
Partial credit, like `contains_all`: the score is the
fraction of listed keys present, so an object carrying
two of three required keys earns two thirds of its
weight, and a case only counts as passed when every key
is present. On a single-key list the verdict and score
agree with `json_path_exists` on that key under the
object — that consistency check is pinned in the tests.

The `json_path_keys_any` scorer is the any-of counterpart
of `json_path_keys_all`: where that scorer checks that
every listed key is present on the object at a path, this
one checks that at least one of them is — a `result`
object that may carry its identifier as `id` or `uuid`, a
`contact` object reachable by `email` or `phone`, an
`error` object naming either a `code` or a `message`.
Only presence counts, like `json_path_exists`: a key
whose value is `null`, `0`, `false`, or `""` is still
present, extra keys on the object are fine, and the
values themselves are not checked. An empty `keys` list
fails, because no listed key can be present, like
`contains_any` on an empty list. It uses the same path
language, so `$.result` and `results[0]` both work, and
the root path `$` checks the whole document. An output
that is not valid JSON fails with a score of 0.0, a
missing key or index fails the same way, and a value at
the path that is not an object — a list, a string, a
number, a bool, or `null` — fails too, even for an empty
`keys` list, because there is no object whose keys could
be checked. A missing `path`, a malformed path, or a
missing or non-list `keys`, or a non-string entry in it,
is a scorer error, checked before the output is read,
like `json_path_keys_all`. The score is all-or-nothing,
like `contains_any`: 1.0 when at least one listed key is
present, 0.0 otherwise. On a single-key list the verdict
and score agree with both `json_path_keys_all` and
`json_path_exists` on that key under the object — those
consistency checks are pinned in the tests.

The `json_path_not_keys_any` scorer is the not-any
counterpart of `json_path_keys_any`: where that scorer
checks that at least one listed key is present on the
object at a path, this one checks that none of them is —
a `result` object that must not leak `password` or
`token`, a `user` object that must not expose `ssn` or
`secret`, a public `profile` that must not carry `email`
or `phone`. Only presence counts, like
`json_path_exists`: a key whose value is `null`, `0`,
`false`, or `""` is still present and fails, extra
unlisted keys on the object are fine, and the values
themselves are not checked. An empty `keys` list passes
on a present object, because there is nothing forbidden
to be present, like `json_path_not_type_any`. It uses
the same path language, so `$.result` and `results[0]`
both work, and the root path `$` checks the whole
document. An output that is not valid JSON fails with a
score of 0.0 rather than passing, a missing key or index
fails the same way, and a value at the path that is not
an object — a list, a string, a number, a bool, or
`null` — fails too, even for an empty `keys` list,
because there is no object whose keys could be checked.
A missing `path`, a malformed path, or a missing or
non-list `keys`, or a non-string entry in it, is a
scorer error, checked before the output is read, like
`json_path_keys_any`. The score is all-or-nothing and
complements `json_path_keys_any` on a present object:
1.0 when no listed key is present, 0.0 otherwise. On a
single-key list the verdict and score are the negation
of `json_path_keys_any` and of `json_path_exists` on
that key under the object — those consistency checks are
pinned in the tests.

The `json_path_regex` scorer is the regex counterpart of
`json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_regex` checks that a string
at a path matches a pattern — an agent that has to return an id
shaped like `USR-1234`, a status field that must read `ok` or
`done`, a timestamp in ISO form. The pattern matches anywhere in
the string, like `regex`, so `^USR-\d+$` anchors the whole value
while `\d+` only needs digits somewhere in it. It uses the same
path language, so `$.result.id` and `items[0].name` both work, and
the same failure modes: an output that is not valid JSON fails
with a score of 0.0, a missing key or index fails the same way,
and a value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string has text to
match, so a number `42` does not match `^\d+$` even though its
string form would. It accepts an optional `"ignore_case": true`,
matching with `re.IGNORECASE` like `regex` and `contains_regex`.
The score is all-or-nothing, like `regex`: 1.0 on a match, 0.0 on
a miss. A missing `path` or `pattern`, a non-string `pattern`, an
invalid regex, or a malformed path is a scorer error. The same
string scored the same way agrees with `regex` on the bare string
— and a literal pattern that matches the whole value agrees with
`json_path` given that value as expected — both consistency checks
are pinned in the tests.

The `json_path_not_regex` scorer is the not-regex counterpart of
`json_path_regex`: where that scorer checks that a string at a path
matches a pattern, `json_path_not_regex` checks that a string at a
path matches none of the listed regexes — an agent that has to
return a message that must not look like an error code, a status
field that must not read `fail` or `error`, a summary that must not
contain a forbidden token shape. The patterns match anywhere in the
string, like `regex_all`, so `^USR-\d+$` anchors the whole value
while `\d+` only needs digits somewhere in it. It uses the same
path language, so `$.message` and `items[0].name` both work, and
the same failure modes: an output that is not valid JSON fails with
a score of 0.0, a missing key or index fails the same way, and a
value at the path that is not a string — a number, a bool, null, an
object — fails too, because only a string has text to match, so a
number `42` does not match `^\d+$` even though its string form
would. It accepts an optional `"ignore_case": true`, matching with
`re.IGNORECASE` like `regex`. Partial credit like `not_contains`:
the score is the fraction of listed patterns that did not match, so
a value that trips one of four forbidden patterns still earns most
of its weight, and a case only counts as passed when no listed
pattern matched (score 1.0). An empty `patterns` list passes
vacuously: there is nothing forbidden to find. A missing `path` or
`patterns`, a non-list `patterns`, a non-string element of it, an
invalid regex, or a malformed path is a scorer error. The same
string scored the same way passes exactly when `json_path_regex`
with the same single pattern fails — and its score is the
complement of `json_path_regex_all` with the same patterns — both
consistency checks are pinned in the tests.

The `json_path_contains` scorer is the substring counterpart of
`json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_contains` checks that a string
at a path contains a substring — an agent that has to return a
message mentioning `hello`, a status field that must contain `ok`,
a summary that must name a term. The substring matches anywhere in
the string, like `contains`, so `ell` matches `hello` while `ok`
matches a status of `all ok here`. It uses the same path language,
so `$.message` and `items[0].name` both work, and the same failure
modes: an output that is not valid JSON fails with a score of 0.0,
a missing key or index fails the same way, and a value at the path
that is not a string — a number, a bool, null, an object — fails
too, because only a string has text to search, so a number `42`
does not contain `"42"` even though its string form would. It
accepts an optional `"ignore_case": true`, case-folding both the
substring and the value like `contains`. The score is
all-or-nothing, like `contains`: 1.0 on a match, 0.0 on a miss, and
an empty substring passes vacuously, because every string contains
it. A missing `path` or `substring`, a non-string `substring`, or
a malformed path is a scorer error. The same string scored the
same way agrees with `contains` on the bare string — and a
substring that is the whole value agrees with `json_path` given
that value as expected — both consistency checks are pinned in
the tests.

The `json_path_not_contains` scorer is the not-contains
counterpart of `json_path_contains`: where that scorer checks that
a string at a path contains a substring, `json_path_not_contains`
checks that a string at a path contains none of the listed
substrings — an agent that has to return a message that must not
say `as an AI`, a status field that must not apologise, a summary
that must not leak a forbidden token. The substrings match
anywhere in the string, like `not_contains`, so `sorr` fails a
value of `sorry about that`. It uses the same path language, so
`$.message` and `items[0].name` both work, and the same failure
modes: an output that is not valid JSON fails with a score of 0.0,
a missing key or index fails the same way, and a value at the path
that is not a string — a number, a bool, null, an object — fails
too, because only a string has text to search, so a number `42`
does not contain `"42"` even though its string form would. It
accepts an optional `"ignore_case": true`, case-folding both the
substrings and the value like `not_contains`. It gives partial
credit like `not_contains`: the score is the fraction of listed
substrings that are absent, so a value that slips in one of four
forbidden phrases still earns most of its weight, and an empty
`substrings` list passes vacuously, because there is nothing
forbidden to find. A missing `path`, a missing or non-list
`substrings`, a non-string element of it, or a malformed path is
a scorer error. The same string scored the same way agrees with
`not_contains` on the bare string — and a single forbidden
substring passes exactly when `json_path_contains` with the same
substring fails — both consistency checks are pinned in the
tests.

The `json_path_regex_any` scorer is the regex-any counterpart of
`json_path_regex`: where that scorer checks that one pattern
matches a string at a path, `json_path_regex_any` checks that at
least one of several listed patterns matches — an agent that has
to return a status that may read `ok` or `done`, a date field
that may be `2027-01-09` or `Jan 9`, a code field that may use
either of two spellings. The patterns match anywhere in the
string, like `regex_any`, so `^USR-\d+$` anchors the whole value
while `\d+` only needs digits somewhere in it. It uses the same
path language, so `$.message` and `items[0].name` both work, and
the same failure modes: an output that is not valid JSON fails
with a score of 0.0, a missing key or index fails the same way,
and a value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string has text to
match, so a number `42` does not match `^\d+$` even though its
string form would. It accepts an optional `"ignore_case": true`,
matching with `re.IGNORECASE` like `regex_any`. The score is
all-or-nothing, like `regex_any`: 1.0 on a match, 0.0 otherwise,
and an empty `patterns` list fails, because no listed pattern can
match. Every pattern is compiled up front, so an invalid regex is
a scorer error even when an earlier pattern already matched, and
a non-string pattern is one too, like `contains_regex`. A missing
`path`, a missing or non-list `patterns`, or a malformed path is
a scorer error. The same string scored the same way agrees with
`regex_any` on the bare string — and a single pattern is the same
check as `json_path_regex`, and a literal pattern matching the
whole value agrees with `json_path` given that value as expected
— all three consistency checks are pinned in the tests.

The `json_path_regex_all` scorer is the regex-all counterpart of
`json_path_regex`: where that scorer checks that one pattern
matches a string at a path, `json_path_regex_all` checks that
every listed pattern matches — an agent that has to return a
status that reads `ok` and carries a date, a summary that has to
name a term and cite a number, a code field that has to use a
required import and a required call. The patterns match anywhere
in the string, like `regex_all`, so `^USR-\d+$` anchors the whole
value while `\d+` only needs digits somewhere in it. It uses the
same path language, so `$.message` and `items[0].name` both work,
and the same failure modes: an output that is not valid JSON fails
with a score of 0.0, a missing key or index fails the same way,
and a value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string has text to
match, so a number `42` does not match `^\d+$` even though its
string form would. It accepts an optional `"ignore_case": true`,
matching with `re.IGNORECASE` like `regex_all`. It gives partial
credit like `regex_all`: the score is the fraction of listed
patterns that matched, so a value that matches two of three
patterns still earns most of its weight, and an empty `patterns`
list passes vacuously, because there is nothing required to be
present. Every pattern is compiled up front, so an invalid regex
is a scorer error even when an earlier pattern already failed to
match, and a non-string pattern is one too, like
`contains_regex`. A missing `path`, a missing or non-list
`patterns`, or a malformed path is a scorer error. The same string
scored the same way agrees with `regex_all` on the bare string —
and a single pattern is the same check as `json_path_regex`, and
a literal pattern matching the whole value agrees with `json_path`
given that value as expected — all three consistency checks are
pinned in the tests.

The `json_path_not_regex_all` scorer is the not-all
counterpart of `json_path_regex_all`: where that scorer
checks that every listed pattern matches a string at a path,
`json_path_not_regex_all` checks that they do not all match
— an agent whose message must not combine every forbidden
shape, a summary that must not carry both a date and a
verdict pattern, a code field that must not use both a
required import and a required call. It is weaker than
`json_path_not_regex`, which requires none of the listed
patterns to match: here a value matching some but not all
of them still passes. It delegates to `regex_all` on the
extracted string and negates the verdict, so the patterns
match anywhere in the value, and an empty `patterns` list
fails, because `regex_all` passes it vacuously — there is
no listed pattern the value can fail to match. It uses the
same path language, so `$.message` and `items[0].name` both
work, and the same failure modes as `json_path_regex_all`:
an output that is not valid JSON fails with a score of 0.0
rather than passing, a missing key or index fails the same
way, and a value at the path that is not a string — a
number, a bool, null, an object — fails too, because only
a string has text to match, so a number `42` is not
cleared of matching `^\d+$` even though its string form
would; on those inputs this is not a bare negation of
`json_path_regex_all`, which also fails them. It is
all-or-nothing: 1.0 when at least one listed pattern does
not match, 0.0 when every one does, with no partial credit
mirroring the fraction `json_path_regex_all` matched. It
accepts an optional `"ignore_case": true`, matching with
`re.IGNORECASE` like `regex_all`. Every pattern is compiled
up front, so an invalid regex is a scorer error even when
an earlier pattern already failed to match, and a
non-string pattern is one too, like `contains_regex`. A
missing `path`, a missing or non-list `patterns`, a
non-boolean `ignore_case`, or a malformed path is a scorer
error. On a string value the pass verdict negates
`json_path_regex_all` — that consistency check is pinned
in the tests.

The `json_path_not_regex_any` scorer is the not-any
counterpart of `json_path_regex_any`: where that scorer
checks that at least one listed pattern matches a string at
a path, `json_path_not_regex_any` checks that none of them
does — an agent whose message must not carry any forbidden
shape, a status field that must not read as an error code
or a retry marker, a summary that must not cite a date or a
verdict pattern. It is stricter than
`json_path_not_regex_all`, which only requires that not
every pattern matches: here a value matching even one of
them fails. It delegates to `regex_any` on the extracted
string and negates the verdict, so the patterns match
anywhere in the value, and an empty `patterns` list passes
vacuously, because `regex_any` fails it — there is no
listed pattern the value can match. It uses the same path
language, so `$.message` and `items[0].name` both work, and
the same failure modes as `json_path_regex_any`: an output
that is not valid JSON fails with a score of 0.0 rather
than passing, a missing key or index fails the same way,
and a value at the path that is not a string — a number, a
bool, null, an object — fails too, because only a string
has text to match, so a number `42` is not cleared of
matching `^\d+$` even though its string form would; on
those inputs this is not a bare negation of
`json_path_regex_any`, which also fails them. It is
all-or-nothing: 1.0 when no listed pattern matches, 0.0
when at least one does, with no partial credit for the
fraction not matched the way `json_path_not_regex` gives.
It accepts an optional `"ignore_case": true`, matching with
`re.IGNORECASE` like `regex_any`. Every pattern is compiled
up front, so an invalid regex is a scorer error even when
an earlier pattern already matched, and a non-string pattern
is one too, like `contains_regex`. A missing `path`, a
missing or non-list `patterns`, a non-boolean
`ignore_case`, or a malformed path is a scorer error. On a
string value the pass verdict negates
`json_path_regex_any` and the score complements it — that
consistency check is pinned in the tests.

The `json_path_one_of` scorer is the one-of counterpart of
`json_path`: where that scorer checks that the value at a path
equals one expected value, `json_path_one_of` checks that it
equals any of a listed set — an agent that has to return a status
that may read `ok`, `done`, or `pending`, a verdict from a fixed
vocabulary, a choice from a menu. It uses the same path language,
so `$.result.status` and `items[0].state` both work, and the same
failure modes: an output that is not valid JSON fails with a score
of 0.0, and a missing key or index fails the same way. The
comparison is the same equality `json_path` uses — numbers compare
within an optional `tolerance`, and a bool is never equal to an
int — so a value of `42` matches a listed `42` or `42.0`, but a
value of `true` never matches a listed `1`, and any JSON value can
be a member, including `null`, a list, or an object. An empty
`values` list fails, because no listed value can match. A missing
`path`, a missing or non-list `values`, a malformed path, or a bad
`tolerance` is a scorer error. The score is all-or-nothing like
`json_path`: 1.0 on a match, 0.0 otherwise. A one-element list is
the same check as `json_path` given that value as expected, and a
string value scored the same way agrees with `one_of` on the bare
string — both consistency checks are pinned in the tests.

The `json_path_not_one_of` scorer is the not-one-of counterpart of
`json_path_one_of`: where that scorer checks that the value at a
path equals any of a listed set, `json_path_not_one_of` checks that
it equals none of them — an agent that must not return a forbidden
status, a verdict outside a banned vocabulary, a choice off a
denylist. It uses the same path language, so `$.result.status` and
`items[0].state` both work, and the same failure modes: an output
that is not valid JSON fails with a score of 0.0, and a missing key
or index fails the same way. The comparison is the same equality
`json_path` uses — numbers compare within an optional `tolerance`,
and a bool is never equal to an int — so a value of `42` matches a
listed `42` or `42.0`, but a value of `true` never matches a listed
`1`, and any JSON value can be a member, including `null`, a list,
or an object. An empty `values` list passes vacuously, like
`not_contains` and `not_regex`: there is nothing forbidden to
match. A missing `path`, a missing or non-list `values`, a malformed
path, or a bad `tolerance` is a scorer error. The score is
all-or-nothing like `json_path_one_of`: 1.0 when the value is none
of the listed values, 0.0 otherwise. The same value passes exactly
when `json_path_one_of` with the same values fails, a
one-element list is the same check as `json_path` given that value
as expected, negated, and a string value scored the same way
agrees with `not_one_of` on the bare string — all three
consistency checks are pinned in the tests.

The `json_path_starts_with` scorer is the starts-with counterpart
of `json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_starts_with` checks that a
string at a path opens with a fixed lead-in — an agent that has to
return a message starting with `The answer is`, a status field that
must open with `ok:`, a summary that must lead with a term. It
compares the stripped value against the stripped prefix, like
`starts_with`, so leading whitespace in the value does not fail
the case. It uses the same path language, so `$.message` and
`items[0].name` both work, and the same failure modes: an output
that is not valid JSON fails with a score of 0.0, a missing key or
index fails the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too, because
only a string has text to match, so a number `42` does not start
with `"4"` even though its string form would. It accepts an
optional `"ignore_case": true`, case-folding both the prefix and
the value like `starts_with`. It gives partial credit like
`starts_with`: the score is the fraction of the prefix the value
matches from the start, so a value that gets the first few words
right still earns part of its weight, and an empty prefix passes
vacuously, because every string starts with it. A missing `path`
or `prefix`, a non-string `prefix`, a malformed path, or a
non-boolean `ignore_case` is a scorer error. The same string
scored the same way agrees with `starts_with` on the bare string
— and a prefix that is the whole value agrees with `json_path`
given that value as expected — both consistency checks are pinned
in the tests.

The `json_path_starts_with_any` scorer is the starts-with-any
counterpart of `json_path` and the JSON-path counterpart of
`starts_with_any`: where `json_path_starts_with` checks that a
string at a path opens with one fixed lead-in,
`json_path_starts_with_any` checks that it opens with any of a
few accepted lead-ins — an agent that has to return a message
starting with `The answer is` or `Answer:`, a greeting field
that may open `Hello` or `Hi`, a status field that may lead
with `ok:` or `done:`. It delegates to `starts_with_any` on the
extracted string, so surrounding whitespace is ignored on both
sides, like `starts_with`, and an empty (or whitespace-only)
prefix in the list passes vacuously, because every string
starts with it. An empty `prefixes` list fails, because no
listed prefix can match, like `starts_with_any` on an empty
list. It uses the same path language, so `$.message` and
`items[0].name` both work, and the same failure modes as
`json_path_starts_with`: an output that is not valid JSON
fails with a score of 0.0, a missing key or index fails the
same way, and a value at the path that is not a string — a
number, a bool, null, an object — fails too, because only a
string has text to match, so a number `42` does not start
with `"4"` even though its string form would. It accepts an
optional `"ignore_case": true`, case-folding both the
prefixes and the value like `starts_with_any`; the detail
still shows the prefixes as written in the spec. It gives
partial credit like `starts_with_any`: the score is the best
prefix match fraction, the largest fraction of a listed
prefix the value matches from the start, so a value that
nearly opens with one of the accepted lead-ins still earns
part of its weight, and a case only counts as passed when
some prefix matches in full. A missing `path`, a missing,
non-list, or non-string-entry `prefixes`, a malformed path,
or a non-boolean `ignore_case` is a scorer error, so a suite
that passes a number where a prefix belongs is rejected
instead of silently matching its string form. The same
string scored the same way agrees with `starts_with_any` on
the bare string, and on a single prefix it agrees with
`json_path_starts_with`, verdict and partial-credit score —
both consistency checks are pinned in the tests.

The `json_path_ends_with` scorer is the ends-with counterpart
of `json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_ends_with` checks that a
string at a path closes with a fixed sign-off — an agent that has
to return a message ending with `is 42`, a status field that
must close with `: ok`, a summary that must end with a term. It
compares the stripped value against the stripped suffix, like
`ends_with`, so trailing whitespace in the value does not fail
the case. It uses the same path language, so `$.message` and
`items[0].name` both work, and the same failure modes: an output
that is not valid JSON fails with a score of 0.0, a missing key or
index fails the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too, because
only a string has text to match, so a number `42` does not end
with `"2"` even though its string form would. It accepts an
optional `"ignore_case": true`, case-folding both the suffix and
the value like `ends_with`. It gives partial credit like
`ends_with`: the score is the fraction of the suffix the value
matches from the end, so a value that gets the last few words
right still earns part of its weight, and an empty suffix passes
vacuously, because every string ends with it. A missing `path`
or `suffix`, a non-string `suffix`, a malformed path, or a
non-boolean `ignore_case` is a scorer error. The same string
scored the same way agrees with `ends_with` on the bare string
— and a suffix that is the whole value agrees with `json_path`
given that value as expected — both consistency checks are pinned
in the tests.

The `json_path_ends_with_any` scorer is the ends-with-any
counterpart of `json_path` and the JSON-path counterpart of
`ends_with_any` and the mirror of `json_path_starts_with_any`:
where `json_path_ends_with` checks that a string at a path
closes with one fixed sign-off, `json_path_ends_with_any`
checks that it closes with any of a few accepted sign-offs —
an agent that has to return a message ending with `is 42` or
`Thank you`, a farewell field that may close `goodbye` or
`bye`, a status field that may end `: ok` or `: done`. It
delegates to `ends_with_any` on the extracted string, so
surrounding whitespace is ignored on both sides, like
`ends_with`, and an empty (or whitespace-only) suffix in the
list passes vacuously, because every string ends with it. An
empty `suffixes` list fails, because no listed suffix can
match, like `ends_with_any` on an empty list. It uses the same
path language, so `$.message` and `items[0].name` both work,
and the same failure modes as `json_path_ends_with`: an output
that is not valid JSON fails with a score of 0.0, a missing key
or index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails too,
because only a string has text to match, so a number `42` does
not end with `"2"` even though its string form would. It
accepts an optional `"ignore_case": true`, case-folding both
the suffixes and the value like `ends_with_any`; the detail
still shows the suffixes as written in the spec. It gives
partial credit like `ends_with_any`: the score is the best
suffix match fraction, the largest fraction of a listed suffix
the value matches from the end, so a value that nearly closes
with one of the accepted sign-offs still earns part of its
weight, and a case only counts as passed when some suffix
matches in full. A missing `path`, a missing, non-list, or
non-string-entry `suffixes`, a malformed path, or a
non-boolean `ignore_case` is a scorer error, so a suite that
passes a number where a suffix belongs is rejected instead of
silently matching its string form. The same string scored the
same way agrees with `ends_with_any` on the bare string, and
on a single suffix it agrees with `json_path_ends_with`,
verdict and partial-credit score — both consistency checks are
pinned in the tests.

The `json_path_fuzzy` scorer is the fuzzy counterpart of
`json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_fuzzy` checks that a string
at a path is similar enough to an expected string — an agent that
has to return a message rephrasing `hello world`, a summary that
should read close to a reference answer, a title that may differ
by a word. Similarity is `difflib`'s SequenceMatcher ratio on the
stripped strings, like `fuzzy`, so a rephrased answer, a typo, or
an extra word still scores highly, and the case passes when the
ratio reaches `threshold` (default 0.8, must be in [0, 1]). It
uses the same path language, so `$.message` and `items[0].name`
both work, and the same failure modes: an output that is not
valid JSON fails with a score of 0.0, a missing key or index
fails the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too, because
only a string has text to compare, so a number `42` is not
similar to `"42"` even though its string form would be. It
accepts an optional `"ignore_case": true`, case-folding both the
expected string and the value like `fuzzy`. It gives partial
credit like `fuzzy`: the score is the ratio itself, so a near
miss still earns most of its weight, and an exact match is a
ratio of 1.0, while an empty `expected` only matches an empty
value at the path. A missing `path` or `expected`, a non-string
`expected`, a non-numeric `threshold`, a `threshold` outside
[0, 1], a malformed path, or a non-boolean `ignore_case` is a
scorer error. The same string scored the same way agrees with
`fuzzy` on the bare string — and an exact match agrees with
`json_path` given that value as expected — both consistency
checks are pinned in the tests.

The `json_path_levenshtein` scorer is the levenshtein counterpart
of `json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_levenshtein` checks that a
string at a path is close enough to an expected string by edit
distance — an agent that has to return a code snippet with at most
a one-character typo, a command with a misspelled flag, a short
answer where a single wrong letter should hurt more than it would
in a paragraph. Similarity is `1 - distance / max_len`, where
`distance` is the Levenshtein edit distance and `max_len` is the
longer of the two stripped strings, like `levenshtein`, so the
same one-character typo costs 1/5 of a five-letter answer but only
1/11 of an eleven-letter one, and the case passes when the
similarity reaches `threshold` (default 0.8, must be in [0, 1]).
It uses the same path language, so `$.message` and
`items[0].name` both work, and the same failure modes: an output
that is not valid JSON fails with a score of 0.0, a missing key
or index fails the same way, and a value at the path that is not
a string — a number, a bool, null, an object — fails too, because
only a string has text to compare, so a number `42` is not close
to `"42"` even though its string form would be. It accepts an
optional `"ignore_case": true`, case-folding both the expected
string and the value like `levenshtein`. It gives partial credit
like `levenshtein`: the score is the similarity itself, so a near
miss still earns most of its weight, and an exact match is a
similarity of 1.0, while two empty strings match at 1.0 and an
empty string against a non-empty one scores 0.0. A missing `path`
or `expected`, a non-string `expected`, a non-numeric `threshold`,
a `threshold` outside [0, 1], a malformed path, or a non-boolean
`ignore_case` is a scorer error. The same string scored the same
way agrees with `levenshtein` on the bare string — and an exact
match agrees with `json_path` given that value as expected — both
consistency checks are pinned in the tests.

The `json_path_word_count` scorer is the word-count counterpart
of `json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_word_count` checks that a
string at a path has a bounded number of words — an agent that
has to return a summary of 10 to 50 words, a title that must stay
under 12 words, a reply that must be at least a sentence. Words
are the whitespace-separated tokens of the stripped value, like
`word_count`, so punctuation stays attached to its word and runs
of whitespace count as one separator. It passes when the count
falls in `[min, max]`; at least one bound is required, and a
missing bound is unbounded on that side, so `{"min": 10}` only
sets a floor and `{"max": 50}` only sets a ceiling. It uses the
same path language, so `$.summary` and `items[0].title` both work,
and the same failure modes: an output that is not valid JSON fails
with a score of 0.0, a missing key or index fails the same way,
and a value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string has words to
count, so a number `42` has no word count even though its string
form would be one word. It gives partial credit like
`word_count`: below the minimum the score is `n / min` (0 when
the value has no words), above the maximum it falls linearly to 0
at twice the maximum, so a value just outside the range still
earns most of its weight and one wildly outside earns nothing; a
maximum of 0 gives no partial credit above it, so any word scores
0.0. Case is irrelevant to counting words, so there is no
`"ignore_case"` option, like `word_count`. A non-integer or
negative bound, `min` above `max`, neither bound given, or a
malformed path is a scorer error. The same string scored the same
way agrees with `word_count` on the bare string — that
consistency check is pinned in the tests.

The `json_path_not_word_count` scorer is the
outside-the-bounds counterpart of `json_path_word_count`:
where that scorer checks that a string at a path has a bounded
number of words, this one checks that it does not — a summary
that must come in either terse or thorough rather than
mid-length, a title that must not settle into a set word-count
band, a reply that must fall under or over a word range rather
than inside it. Words are counted the same way
`json_path_word_count` counts them: the whitespace-separated
tokens of the stripped value, so punctuation stays attached to
its word and runs of whitespace count as one separator. It
passes when the count falls outside `[min, max]` — below `min`
or above `max`; at least one bound is required, and a missing
bound is unbounded on that side, so `{"min": 10}` passes only
below ten words and `{"max": 50}` passes only above fifty. A
`min` of 0 always fails on a string value, because
`json_path_word_count` passes it for every word count: no word
count can fall below zero. It uses the same path language, so
`$.summary` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with a
score of 0.0 rather than passing, a missing key or index fails
the same way, and a value at the path that is not a string — a
number, a bool, null, an object — fails too, because only a
string has words to count, so a number `42` has no word count
even though its string form would be one word; on those inputs
this is not a bare negation of `json_path_word_count`, which
also fails them. The score is all-or-nothing, complementing
`json_path_word_count` on a string value: 1.0 when the count
falls outside the band, 0.0 when it falls inside, where
`json_path_word_count` gives partial credit on the approach to
the band. Case is irrelevant to counting words, so there is no
`"ignore_case"` option, like `json_path_word_count`. A missing
`path`, a malformed path, a non-integer or negative bound,
`min` above `max`, or neither bound given is a scorer error.
On a string value the pass verdict negates
`json_path_word_count` on the same path and bounds, and the
same string scored the same way agrees with `not_word_count`
on the bare string — both consistency checks are pinned in
the tests.

The `json_path_unique_words` scorer is the unique-words
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_unique_words` checks that a string at a path uses a
bounded vocabulary — an agent that has to return a summary of at
least five different terms, a list of tags that must not repeat
itself, a reply that must stay lexically varied. Words are the
whitespace-separated tokens of the stripped value, like
`unique_words`, so punctuation stays attached to its word and
runs of whitespace count as one separator, and distinctness is by
exact token, so `"hello,"` and `"hello"` are different words. It
passes when the distinct-word count falls in `[min, max]`; at
least one bound is required, and a missing bound is unbounded on
that side, so `{"min": 5}` only sets a floor and `{"max": 20}`
only sets a ceiling. It uses the same path language, so
`$.summary` and `items[0].title` both work, and the same failure
modes: an output that is not valid JSON fails with a score of
0.0, a missing key or index fails the same way, and a value at
the path that is not a string — a number, a bool, null, an object
— fails too, because only a string has words to count, so a
number `42` has no distinct-word count even though its string
form would be one word. It gives partial credit like
`unique_words`: below the minimum the score is `n / min` (0 when
the value has no words), above the maximum it falls linearly to 0
at twice the maximum, so a value just outside the range still
earns most of its weight and one wildly outside earns nothing; a
maximum of 0 gives no partial credit above it, so any word scores
0.0. With `"ignore_case": true`, words are case-folded before
deduping, so `"The"` and `"the"` count as one word. A
non-integer or negative bound, `min` above `max`, neither bound
given, or a malformed path is a scorer error. The same string
scored the same way agrees with `unique_words` on the bare
string — that consistency check is pinned in the tests.

The `json_path_not_unique_words` scorer is the
outside-the-bounds counterpart of
`json_path_unique_words`: where that scorer checks that a
string at a path uses a bounded vocabulary, this one checks
that it does not — a summary that must stay either terse in
vocabulary or richly varied rather than settle into a set
band, a list of tags that must not use a middling number of
different terms, a reply that must fall under or over a
distinct-word range rather than inside it. Words are counted
the same way `json_path_unique_words` counts them: the
whitespace-separated tokens of the stripped value,
distinctness by exact token, so `"hello,"` and `"hello"` are
different words and repeats count once. It passes when the
distinct-word count falls outside `[min, max]` — below `min`
or above `max`; at least one bound is required, and a missing
bound is unbounded on that side, so `{"min": 5}` passes only
below five distinct words and `{"max": 20}` passes only above
twenty. A `min` of 0 always fails on a string value, because
`json_path_unique_words` passes it for every distinct-word
count: no count can fall below zero. It uses the same path
language, so `$.summary` and `items[0].title` both work, and
the same failure modes: an output that is not valid JSON
fails with a score of 0.0 rather than passing, a missing key
or index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails too,
because only a string has words to count, so a number `42`
has no distinct-word count even though its string form would
be one word; on those inputs this is not a bare negation of
`json_path_unique_words`, which also fails them. The score is
all-or-nothing, complementing `json_path_unique_words` on a
string value: 1.0 when the count falls outside the band, 0.0
when it falls inside, where `json_path_unique_words` gives
partial credit on the approach to the band. With
`"ignore_case": true`, words are case-folded before deduping
like `json_path_unique_words`, so `"The"` and `"the"` count
as one word. A missing `path`, a malformed path, a
non-integer or negative bound, `min` above `max`, neither
bound given, or a non-boolean `ignore_case` is a scorer
error. On a string value the pass verdict negates
`json_path_unique_words` on the same path, bounds, and
`ignore_case`, and the same string scored the same way agrees
with `not_unique_words` on the bare string — both consistency
checks are pinned in the tests.

The `json_path_sentence_count` scorer is the sentence-count
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_sentence_count` checks that a string at a path has a
bounded number of sentences — an agent that has to return a
summary of at least two sentences, a reply that must fit in one
sentence, an answer that must not ramble on for a paragraph.
Sentences are the non-empty segments of the stripped value split
on runs of terminal punctuation (`.`, `!`, `?`), like
`sentence_count`, so an unterminated trailing sentence still
counts — `"Hello world"` is one sentence, `"Hello. World."` is
two — and repeated punctuation (`"Wait... Really?"`) is one
terminator, not three. The split is deliberately naive: it knows
nothing about abbreviations, so `"Mr. Smith went home."` counts
as two sentences. It passes when the sentence count falls in
`[min, max]`; at least one bound is required, and a missing bound
is unbounded on that side, so `{"min": 2}` only sets a floor and
`{"max": 5}` only sets a ceiling. It uses the same path language,
so `$.summary` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with a score
of 0.0, a missing key or index fails the same way, and a value at
the path that is not a string — a number, a bool, null, an object
— fails too, because only a string has sentences to count, so a
number `42` has no sentence count even though its string form
would be one word. It gives partial credit like
`sentence_count`: below the minimum the score is `n / min` (0
when the value has no sentences), above the maximum it falls
linearly to 0 at twice the maximum, so a value just outside the
range still earns most of its weight and one wildly outside earns
nothing; a maximum of 0 gives no partial credit above it, so any
sentence scores 0.0. Case is irrelevant to counting sentences,
so there is no `"ignore_case"` option, like `sentence_count`. A
non-integer or negative bound, `min` above `max`, neither bound
given, or a malformed path is a scorer error. The same string
scored the same way agrees with `sentence_count` on the bare
string — that consistency check is pinned in the tests.

The `json_path_not_sentence_count` scorer is the
outside-the-bounds counterpart of
`json_path_sentence_count`: where that scorer checks that a
string at a path has a bounded number of sentences, this one
checks that it does not — a summary that must come in either
a single sentence or a fuller explanation rather than a set
sentence-count band, a reply that must not settle into a
middling number of sentences, an answer that must fall under
or over a sentence range rather than inside it. Sentences
are counted the same way `json_path_sentence_count` counts
them: the non-empty segments of the stripped value split on
runs of terminal punctuation (`.`, `!`, `?`), so an
unterminated trailing sentence still counts — `"Hello world"`
is one sentence, `"Hello. World."` is two — and repeated
punctuation (`"Wait... Really?"`) is one terminator, not
three. The split is deliberately naive: it knows nothing
about abbreviations, so `"Mr. Smith went home."` counts as
two sentences. It passes when the sentence count falls
outside `[min, max]` — below `min` or above `max`; at least
one bound is required, and a missing bound is unbounded on
that side, so `{"min": 2}` passes only below two sentences
and `{"max": 5}` passes only above five. A `min` of 0 always
fails on a string value, because `json_path_sentence_count`
passes it for every sentence count: no count can fall below
zero. It uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0
rather than passing, a missing key or index fails the same
way, and a value at the path that is not a string — a
number, a bool, null, an object — fails too, because only a
string has sentences to count, so a number `42` has no
sentence count even though its string form would be one
word; on those inputs this is not a bare negation of
`json_path_sentence_count`, which also fails them. The score
is all-or-nothing, complementing
`json_path_sentence_count` on a string value: 1.0 when the
count falls outside the band, 0.0 when it falls inside,
where `json_path_sentence_count` gives partial credit on the
approach to the band. Case is irrelevant to counting
sentences, so there is no `"ignore_case"` option, like
`json_path_sentence_count`. A missing `path`, a malformed
path, a non-integer or negative bound, `min` above `max`, or
neither bound given is a scorer error. On a string value the
pass verdict negates `json_path_sentence_count` on the same
path and bounds, and the same string scored the same way
agrees with `not_sentence_count` on the bare string — both
consistency checks are pinned in the tests.

The `json_path_avg_sentence_length` scorer is the average-length
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_avg_sentence_length` checks that a string at a path has
sentences of a bounded average length — an agent that has to
return a summary whose sentences stay short and punchy, a reply
that must not ramble in long sentences, an answer that must read
at a steady pace. Sentences are split exactly like
`sentence_count` (non-empty segments split on runs of terminal
punctuation, so an unterminated trailing sentence still counts
and repeated punctuation is one terminator), and words are the
whitespace-separated tokens of each sentence, counted the same way
`word_count` counts words — so a token glued to its neighbour by
punctuation with no space between them still counts inside its own
sentence (`"one...two"` is two one-word sentences, not one word in
two sentences). The split is deliberately naive about
abbreviations, so `"Mr. Smith went home."` counts as two sentences
— the same limit `sentence_count` has, inherited unchanged. It
passes when the average falls in `[min, max]`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 8}` only sets a floor and `{"max": 25}` only sets a
ceiling. It uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes: an output
that is not valid JSON fails with a score of 0.0, a missing key or
index fails the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too, because
only a string has sentences to measure, so a number `42` has no
average sentence length even though its string form would be one
word. It gives partial credit like `avg_sentence_length`: below the
minimum the score is `avg / min`, above the maximum it falls
linearly to 0 at twice the maximum, so a value just outside the
range still earns most of its weight and one wildly outside earns
nothing; a maximum of 0 gives no partial credit above it, so any
sentence scores 0.0. A value with no sentences has no average to
measure: it scores 0.0 unless the minimum is 0 (or there is no
minimum), in which case an average of 0 is in range and it passes.
Case is irrelevant to counting words and sentences, so there is no
`"ignore_case"` option, like `avg_sentence_length`. A non-integer
or negative bound, `min` above `max`, neither bound given, or a
malformed path is a scorer error. The same string scored the same
way agrees with `avg_sentence_length` on the bare string — that
consistency check is pinned in the tests.

The `json_path_not_avg_sentence_length` scorer is the
outside-the-bounds counterpart of
`json_path_avg_sentence_length`: where that scorer checks
that a string at a path has sentences of a bounded average
length, this one checks that it does not — a summary that
must read either in short punches or in long flowing
sentences rather than settle into a middling pace, a reply
that must fall under or over an average-length band rather
than inside it. The average is measured the same way
`json_path_avg_sentence_length` measures it: sentences are
split exactly like `sentence_count` (non-empty segments
split on runs of terminal punctuation, so an unterminated
trailing sentence still counts and repeated punctuation is
one terminator), and words are the whitespace-separated
tokens of each sentence, counted the same way `word_count`
counts words — so a token glued to its neighbour by
punctuation with no space between them still counts inside
its own sentence (`"one...two"` is two one-word sentences,
not one word in two sentences). The split is deliberately
naive about abbreviations, so `"Mr. Smith went home."`
counts as two sentences — the same limit `sentence_count`
has, inherited unchanged. It passes when the average falls
outside `[min, max]` — below `min` or above `max`; at
least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 8}` passes only below
that average and `{"max": 25}` passes only above it. A
`min` of 0 with no `max` always fails on a string value,
because `json_path_avg_sentence_length` passes it for
every average: no average can fall below zero. A value
with no sentences has an average of 0 for this check, so
it passes only when that falls below a positive `min`,
negating `json_path_avg_sentence_length` there too. It
uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0
rather than passing, a missing key or index fails the same
way, and a value at the path that is not a string — a
number, a bool, null, an object — fails too, because only
a string has sentences to measure, so a number `42` has no
average sentence length even though its string form would
be one word; on those inputs this is not a bare negation
of `json_path_avg_sentence_length`, which also fails
them. The score is all-or-nothing, complementing
`json_path_avg_sentence_length` on a string value: 1.0
when the average falls outside the band, 0.0 when it falls
inside, where `json_path_avg_sentence_length` gives
partial credit on the approach to the band. Case is
irrelevant to counting words and sentences, so there is
no `"ignore_case"` option, like
`json_path_avg_sentence_length`. A missing `path`, a
malformed path, a non-integer or negative bound, `min`
above `max`, or neither bound given is a scorer error. On
a string value the pass verdict negates
`json_path_avg_sentence_length` on the same path and
bounds, and the same string scored the same way agrees
with `not_avg_sentence_length` on the bare string — both
consistency checks are pinned in the tests.

The `json_path_sentence_length_variance` scorer is the variance
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_sentence_length_variance` checks that a string at a path
has sentences whose lengths vary by a bounded amount — an agent
that has to return a summary whose sentences stay a steady length,
a reply that must mix short punches with longer ones, an answer
that must not drone on at one fixed length. The variance is the
population variance of the per-sentence word counts, like
`sentence_length_variance`, so a single sentence always has a
variance of 0 and two sentences of 2 and 4 words have a variance of
1.0. Sentences are split exactly like `sentence_count` (non-empty
segments split on runs of terminal punctuation, so an unterminated
trailing sentence still counts and repeated punctuation is one
terminator), and words are the whitespace-separated tokens of each
sentence, counted the same way `word_count` counts words — so a
token glued to its neighbour by punctuation with no space between
them still counts inside its own sentence (`"one...two"` is two
one-word sentences, not one word in two sentences). The split is
deliberately naive about abbreviations, so `"Mr. Smith went
home."` counts as two sentences — the same limit `sentence_count`
has, inherited unchanged. It passes when the variance falls in
`[min, max]`; at least one bound is required, and a missing bound
is unbounded on that side, so `{"min": 1}` only sets a floor and
`{"max": 4}` only sets a ceiling, and bounds are non-negative
numbers — a variance is a squared word count, so it can be
fractional and is never negative. It uses the same path language,
so `$.summary` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with a score
of 0.0, a missing key or index fails the same way, and a value at
the path that is not a string — a number, a bool, null, an object —
fails too, because only a string has sentences to measure, so a
number `42` has no sentence-length variance even though its string
form would be one word. It gives partial credit like
`sentence_length_variance`: below the minimum the score is
`variance / min`, above the maximum it falls linearly to 0 at
twice the maximum, so a value just outside the range still earns
most of its weight and one wildly outside earns nothing; a maximum
of 0 gives no partial credit above it, so any variation in sentence
length scores 0.0 — though a single sentence, whose variance is 0,
still passes. A value with no sentences has no variance to
measure: it scores 0.0 unless the minimum is 0 (or there is no
minimum), in which case a variance of 0 is in range and it passes.
Case is irrelevant to counting words and sentences, so there is no
`"ignore_case"` option, like `sentence_length_variance`. A
non-number or negative bound, `min` above `max`, neither bound
given, or a malformed path is a scorer error. The same string
scored the same way agrees with `sentence_length_variance` on the
bare string — that consistency check is pinned in the tests.

The `json_path_not_sentence_length_variance` scorer is the
outside-the-bounds counterpart of
`json_path_sentence_length_variance`: where that scorer
checks that a string at a path has sentences whose lengths
vary by a bounded amount, this one checks that it does not
— a summary that must read either at a steady length or
with wide swings rather than settle into a middling
spread, a reply that must fall under or over a variance
band rather than inside it. The variance is measured the
same way `json_path_sentence_length_variance` measures
it: the population variance of the per-sentence word
counts, so a single sentence always has a variance of 0
and two sentences of 2 and 4 words have a variance of
1.0. Sentences are split exactly like `sentence_count`
(non-empty segments split on runs of terminal
punctuation, so an unterminated trailing sentence still
counts and repeated punctuation is one terminator), and
words are the whitespace-separated tokens of each
sentence, counted the same way `word_count` counts words
— so a token glued to its neighbour by punctuation with
no space between them still counts inside its own
sentence (`"one...two"` is two one-word sentences, not
one word in two sentences). The split is deliberately
naive about abbreviations, so `"Mr. Smith went home."`
counts as two sentences — the same limit `sentence_count`
has, inherited unchanged. It passes when the variance
falls outside `[min, max]` — below `min` or above `max`;
at least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 1}` passes only below
that variance and `{"max": 4}` passes only above it, and
bounds are non-negative numbers — a variance is a squared
word count, so it can be fractional and is never
negative. A `min` of 0 with no `max` always fails on a
string value, because
`json_path_sentence_length_variance` passes it for every
variance: no variance can fall below zero. A value with
no sentences has a variance of 0 for this check, so it
passes only when that falls below a positive `min`,
negating `json_path_sentence_length_variance` there too.
It uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes:
an output that is not valid JSON fails with a score of
0.0 rather than passing, a missing key or index fails
the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too,
because only a string has sentences to measure, so a
number `42` has no sentence-length variance even though
its string form would be one word; on those inputs this
is not a bare negation of
`json_path_sentence_length_variance`, which also fails
them. The score is all-or-nothing, complementing
`json_path_sentence_length_variance` on a string value:
1.0 when the variance falls outside the band, 0.0 when it
falls inside, where
`json_path_sentence_length_variance` gives partial credit
on the approach to the band. Case is irrelevant to
counting words and sentences, so there is no
`"ignore_case"` option, like
`json_path_sentence_length_variance`. A missing `path`, a
malformed path, a non-numeric, non-finite, boolean, or
negative bound, `min` above `max`, or neither bound
given is a scorer error. On a string value the pass
verdict negates `json_path_sentence_length_variance` on
the same path and bounds, and the same string scored the
same way agrees with `not_sentence_length_variance` on
the bare string — both consistency checks are pinned in
the tests.

The `json_path_avg_word_length` scorer is the average-word-length
counterpart of `json_path`: where that scorer checks that the value
at a path equals an expected value, `json_path_avg_word_length`
checks that a string at a path has words of a bounded average
length — an agent that has to return a summary whose words stay
short and plain, a reply that must not lean on long jargon, an
answer that must not read like a thesaurus. Words are the
whitespace-separated tokens of the stripped value, counted the same
way `word_count` counts words, and a word's length is its character
count with punctuation attached, like `avg_word_length`, so
`"hello,"` is 6 characters, not 5 — the tokenization is
deliberately naive, it knows nothing about punctuation, the same
limit `unique_words` has. The average is the total character count
divided by the word count, so `"hello world"` averages 5.0. It
passes when the average falls in `[min, max]`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 4}` only sets a floor and `{"max": 8}` only sets a
ceiling, and bounds are non-negative numbers — an average word
length is a mean of character counts, so it can be fractional and
is never negative. It uses the same path language, so `$.summary`
and `items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0, a missing
key or index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails too,
because only a string has words to measure, so a number `42` has
no average word length even though its string form would be one
word. It gives partial credit like `avg_word_length`: below the
minimum the score is `avg / min`, above the maximum it falls
linearly to 0 at twice the maximum, so a value just outside the
range still earns most of its weight and one wildly outside earns
nothing; a maximum of 0 gives no partial credit above it, so any
word scores 0.0. A value with no words has no average to measure:
it scores 0.0 unless the minimum is 0 (or there is no minimum), in
which case an average of 0 is in range and it passes. Case is
irrelevant to counting word lengths, so there is no
`"ignore_case"` option, like `avg_word_length`. A non-number or
negative bound, `min` above `max`, neither bound given, or a
malformed path is a scorer error. The same string scored the same
way agrees with `avg_word_length` on the bare string — that
consistency check is pinned in the tests.

The `json_path_not_avg_word_length` scorer is the
outside-the-bounds counterpart of
`json_path_avg_word_length`: where that scorer checks that a
string at a path has words of a bounded average length, this
one checks that it does not — a summary that must read either
short and plain or long and technical rather than settle into
a middling length, a reply that must fall under or over an
average-length band rather than inside it. The average is
measured the same way `json_path_avg_word_length` measures
it: words are the whitespace-separated tokens of the stripped
value, counted the same way `word_count` counts words, and a
word's length is its character count with punctuation
attached, like `avg_word_length`, so `"hello,"` is 6
characters, not 5 — the tokenization is deliberately naive, it
knows nothing about punctuation, the same limit
`unique_words` has. The average is the total character count
divided by the word count, so `"hello world"` averages 5.0.
It passes when the average falls outside `[min, max]` — below
`min` or above `max`; at least one bound is required, and a
missing bound is unbounded on that side, so `{"min": 4}`
passes only below that average and `{"max": 8}` passes only
above it, and bounds are non-negative numbers — an average
word length is a mean of character counts, so it can be
fractional and is never negative. A `min` of 0 with no `max`
always fails on a string value, because
`json_path_avg_word_length` passes it for every average: no
average can fall below zero. A value with no words has an
average of 0 for this check, so it passes only when that
falls below a positive `min`, negating
`json_path_avg_word_length` there too. It uses the same path
language, so `$.summary` and `items[0].title` both work, and
the same failure modes: an output that is not valid JSON
fails with a score of 0.0 rather than passing, a missing key
or index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails
too, because only a string has words to measure, so a number
`42` has no average word length even though its string form
would be one word; on those inputs this is not a bare
negation of `json_path_avg_word_length`, which also fails
them. The score is all-or-nothing, complementing
`json_path_avg_word_length` on a string value: 1.0 when the
average falls outside the band, 0.0 when it falls inside,
where `json_path_avg_word_length` gives partial credit on
the approach to the band. Case is irrelevant to counting word
lengths, so there is no `"ignore_case"` option, like
`json_path_avg_word_length`. A missing `path`, a malformed
path, a non-numeric, non-finite, boolean, or negative bound,
`min` above `max`, or neither bound given is a scorer error.
On a string value the pass verdict negates
`json_path_avg_word_length` on the same path and bounds, and
the same string scored the same way agrees with
`not_avg_word_length` on the bare string — both consistency
checks are pinned in the tests.

The `json_path_word_length_variance` scorer is the
word-length-variance counterpart of `json_path`: where that scorer
checks that the value at a path equals an expected value,
`json_path_word_length_variance` checks that a string at a path
has word lengths that vary by a bounded amount — an agent that has
to return a summary whose words stay a steady length, a reply that
must mix short words with longer ones, an answer that must not
drone on in words of one fixed length. The variance is the
population variance of the per-word character counts (the mean of
the squared deviations from the mean length), like
`word_length_variance`, so a single word always has a variance of
0 and words of 1 and 3 characters have a variance of 1.0. Words
are the whitespace-separated tokens of the stripped value, counted
the same way `word_count` counts words, and a word's length is its
character count with punctuation attached, like
`word_length_variance`, so `"hello,"` is 6 characters, not 5 — the
tokenization is deliberately naive, it knows nothing about
punctuation, the same limit `unique_words` has. It passes when the
variance falls in `[min, max]`; at least one bound is required,
and a missing bound is unbounded on that side, so `{"min": 1}`
only sets a floor and `{"max": 9}` only sets a ceiling, and bounds
are non-negative numbers — a variance is a squared character
count, so it can be fractional and is never negative. It uses the
same path language, so `$.summary` and `items[0].title` both work,
and the same failure modes: an output that is not valid JSON fails
with a score of 0.0, a missing key or index fails the same way, and
a value at the path that is not a string — a number, a bool, null,
an object — fails too, because only a string has words to measure,
so a number `42` has no word-length variance even though its
string form would be one word. It gives partial credit like
`word_length_variance`: below the minimum the score is
`variance / min`, above the maximum it falls linearly to 0 at
twice the maximum, so a value just outside the range still earns
most of its weight and one wildly outside earns nothing; a maximum
of 0 gives no partial credit above it, so any variation in word
length scores 0.0 — though a single word, whose variance is 0,
still passes. A value with no words has no variance to measure: it
scores 0.0 unless the minimum is 0 (or there is no minimum), in
which case a variance of 0 is in range and it passes. Case is
irrelevant to counting word lengths, so there is no
`"ignore_case"` option, like `word_length_variance`. A non-number
or negative bound, `min` above `max`, neither bound given, or a
malformed path is a scorer error. The same string scored the same
way agrees with `word_length_variance` on the bare string — that
consistency check is pinned in the tests.

The `json_path_not_word_length_variance` scorer is the
outside-the-bounds counterpart of
`json_path_word_length_variance`: where that scorer checks that a
string at a path has word lengths that vary by a bounded amount,
this one checks that it does not — a summary that must read
either at a steady word length or with wide swings rather than
settle into a middling spread, a reply that must fall under or
over a variance band rather than inside it. The variance is
measured the same way `json_path_word_length_variance` measures
it: the population variance of the per-word character counts
(the mean of the squared deviations from the mean length), like
`word_length_variance`, so a single word always has a variance
of 0 and words of 1 and 3 characters have a variance of 1.0.
Words are the whitespace-separated tokens of the stripped value,
counted the same way `word_count` counts words, and a word's
length is its character count with punctuation attached, like
`word_length_variance`, so `"hello,"` is 6 characters, not 5 —
the tokenization is deliberately naive, it knows nothing about
punctuation, the same limit `unique_words` has. It passes when
the variance falls outside `[min, max]` — below `min` or above
`max`; at least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 1}` passes only below that
variance and `{"max": 9}` passes only above it, and bounds are
non-negative numbers — a variance is a squared character count,
so it can be fractional and is never negative. A `min` of 0 with
no `max` always fails on a string value, because
`json_path_word_length_variance` passes it for every variance:
no variance can fall below zero. A value with no words has a
variance of 0 for this check, so it passes only when that falls
below a positive `min`, negating
`json_path_word_length_variance` there too. It uses the same
path language, so `$.summary` and `items[0].title` both work,
and the same failure modes: an output that is not valid JSON
fails with a score of 0.0 rather than passing, a missing key or
index fails the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too, because
only a string has words to measure, so a number `42` has no
word-length variance even though its string form would be one
word; on those inputs this is not a bare negation of
`json_path_word_length_variance`, which also fails them. The
score is all-or-nothing, complementing
`json_path_word_length_variance` on a string value: 1.0 when the
variance falls outside the band, 0.0 when it falls inside, where
`json_path_word_length_variance` gives partial credit on the
approach to the band. Case is irrelevant to counting word
lengths, so there is no `"ignore_case"` option, like
`json_path_word_length_variance`. A missing `path`, a malformed
path, a non-numeric, non-finite, boolean, or negative bound,
`min` above `max`, or neither bound given is a scorer error. On
a string value the pass verdict negates
`json_path_word_length_variance` on the same path and bounds,
and the same string scored the same way agrees with
`not_word_length_variance` on the bare string — both
consistency checks are pinned in the tests.

The `json_path_readability` scorer is the readability counterpart
of `json_path`: where that scorer checks that the value at a path
equals an expected value, `json_path_readability` checks that a
string at a path reads at a bounded level — an agent that has to
return a summary that stays plain and readable, a reply that must
not read like a legal contract, an answer that has to read at a
school level. Reading ease is the Flesch formula, like
`readability`, so it can fall below 0 for dense text or above 100
for very simple text, and the bounds are plain numbers, not
confined to [0, 100] — a negative minimum is allowed, so a dense
passage can sit in a negative band. Sentences are split exactly
like `sentence_count`, words are the whitespace-separated tokens
of each sentence, and syllables are counted by the naive heuristic,
like `readability`, so the same naive abbreviation behaviour is
inherited and `"Mr. Smith went home."` counts as two sentences.
It passes when the reading ease falls in `[min, max]`; at least
one bound is required, and a missing bound is unbounded on that
side, so `{"min": 60}` only sets a floor and `{"max": 90}` only
sets a ceiling. It uses the same path language, so `$.summary`
and `items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0, a missing
key or index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails too,
because only a string has words to measure, so a number `42` has
no reading ease even though its string form would be one word. It
gives partial credit like `readability`: below the minimum the
score is `value / min` (clamped at 0, since a reading ease can be
negative), above the maximum it falls linearly to 0 at twice the
maximum, so a value just outside the range still earns most of its
weight and one wildly outside earns nothing; a maximum of 0 gives
no partial credit above it, so any readable text scores 0.0 —
though a value with no words, whose ease is 0, still passes, and
a minimum at or below 0 gives no partial credit below it either.
A value with no words has no readability to measure: it scores
0.0 unless the minimum is 0 (or there is no minimum), in which
case an ease of 0 is in range and it passes. Case is irrelevant to
counting words, sentences, and syllables, so there is no
`"ignore_case"` option, like `readability`. A non-number or
non-finite bound, `min` above `max`, neither bound given, or a
malformed path is a scorer error. The same string scored the same
way agrees with `readability` on the bare string — that
consistency check is pinned in the tests.

The `json_path_not_readability` scorer is the
outside-the-bounds counterpart of `json_path_readability`:
where that scorer checks that a string at a path reads at a
bounded level, this one checks that it does not — a summary
that must read either very plainly or very densely rather
than settle into a middling register, a reply that must fall
under or over a reading-ease band rather than inside it.
Reading ease is measured the same way
`json_path_readability` measures it: the Flesch formula
`206.835 - 1.015 * (words / sentences) - 84.6 * (syllables /
words)`, like `readability`, higher is easier, and it can
fall below 0 for dense text or above 100 for very simple
text, so the bounds are plain numbers, not confined to
[0, 100], and may be negative. Sentences are split exactly
like `sentence_count`, words are the whitespace-separated
tokens of each sentence, and syllables are counted by the
naive heuristic, like `readability`, so the same naive
abbreviation behaviour is inherited and
`"Mr. Smith went home."` counts as two sentences. It passes
when the reading ease falls outside `[min, max]` — below
`min` or above `max`; at least one bound is required, and a
missing bound is unbounded on that side, so `{"min": 60}`
passes only below that reading ease and `{"max": 90}` passes
only above it. A value with no words has a reading ease of
0 for this check, so it passes exactly when 0 falls outside
the band, negating `json_path_readability` there too. It
uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0
rather than passing, a missing key or index fails the same
way, and a value at the path that is not a string — a
number, a bool, null, an object — fails too, because only a
string has words to measure, so a number `42` has no
reading ease even though its string form would be one word;
on those inputs this is not a bare negation of
`json_path_readability`, which also fails them. The score is
all-or-nothing, complementing `json_path_readability` on a
string value: 1.0 when the reading ease falls outside the
band, 0.0 when it falls inside, where
`json_path_readability` gives partial credit on the
approach to the band. Case is irrelevant to counting words,
sentences, and syllables, so there is no `"ignore_case"`
option, like `json_path_readability`. A missing `path`, a
malformed path, a non-numeric, non-finite, or boolean
bound, `min` above `max`, or neither bound given is a
scorer error. On a string value the pass verdict negates
`json_path_readability` on the same path and bounds, and
the same string scored the same way agrees with
`not_readability` on the bare string — both consistency
checks are pinned in the tests.

The `json_path_syllable_count` scorer is the syllable-count
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_syllable_count` checks that a string at a path has a
bounded number of syllables — an agent that has to return a
summary of a spoken length, a reply that must fit in a breath,
an answer that must not drone on in long words. Syllables are
counted with the same naive heuristic `syllable_count` uses: a
syllable is a run of vowel letters, a silent trailing `e` does
not count unless it is the word's only vowel, and a trailing
`le` after a consonant is its own syllable, so `"cake"` is one
syllable, `"table"` is two, and `"beautiful"` is three, and a
token with no letters at all (`"42"`) has no syllables. It
passes when the count falls in `[min, max]`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 5}` only sets a floor and `{"max": 20}` only sets a
ceiling, and bounds are non-negative integers because a syllable
count is a whole number. It uses the same path language, so
`$.summary` and `items[0].title` both work, and the same failure
modes: an output that is not valid JSON fails with a score of
0.0, a missing key or index fails the same way, and a value at
the path that is not a string — a number, a bool, null, an
object — fails too, because only a string has syllables to
count, so a number `42` has no syllable count even though its
string form would be one word. It gives partial credit like
`syllable_count`: below the minimum the score is `n / min` (0
when the value has no syllables), above the maximum it falls
linearly to 0 at twice the maximum, so a value just outside the
range still earns most of its weight and one wildly outside earns
nothing; a maximum of 0 gives no partial credit above it, so any
syllable scores 0.0. Case is irrelevant to counting syllables,
so there is no `"ignore_case"` option, like `syllable_count`. A
non-integer or negative bound, `min` above `max`, neither bound
given, or a malformed path is a scorer error. The same string
scored the same way agrees with `syllable_count` on the bare
string — that consistency check is pinned in the tests.

The `json_path_not_syllable_count` scorer is the
outside-the-bounds counterpart of `json_path_syllable_count`:
where that scorer checks that a string at a path has a bounded
syllable count, this one checks that it does not — a summary
that must come in either terse or thorough in spoken length
rather than mid-length, a reply that must not settle into a set
syllable-count band, an answer that must fall under or over a
syllable range rather than inside it. Syllables are counted
the same way `json_path_syllable_count` counts them, with the
same naive heuristic `syllable_count` uses: a syllable is a run
of vowel letters, a silent trailing `e` does not count unless
it is the word's only vowel, and a trailing `le` after a
consonant is its own syllable, so `"cake"` is one syllable,
`"table"` is two, and `"beautiful"` is three, and a token with
no letters at all (`"42"`) has no syllables. It passes when
the count falls outside `[min, max]` — below `min` or above
`max`; at least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 5}` passes only below five
syllables and `{"max": 20}` passes only above twenty, and
bounds are non-negative integers because a syllable count is a
whole number. A `min` of 0 always fails, because
`json_path_syllable_count` passes it for every string value:
no syllable count can fall below zero. A value with no words
has no syllables, so it passes exactly when 0 falls outside
the band, negating `json_path_syllable_count` there too. It
uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0 rather
than passing, a missing key or index fails the same way, and a
value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string has
syllables to count, so a number `42` has no syllable count
even though its string form would be one word; on those inputs
this is not a bare negation of `json_path_syllable_count`,
which also fails them. The score is all-or-nothing,
complementing `json_path_syllable_count` on a string value:
1.0 when the count falls outside the band, 0.0 when it falls
inside, where `json_path_syllable_count` gives partial credit
on the approach to the band. Case is irrelevant to counting
syllables, so there is no `"ignore_case"` option, like
`json_path_syllable_count`. A missing `path`, a malformed
path, a non-integer, negative, or boolean bound, `min` above
`max`, or neither bound given is a scorer error. On a string
value the pass verdict negates `json_path_syllable_count` on
the same path and bounds, and the same string scored the same
way agrees with `not_syllable_count` on the bare string — both
consistency checks are pinned in the tests.

The `json_path_type_token_ratio` scorer is the type-token-ratio
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_type_token_ratio` checks that a string at a path stays
lexically varied — an agent that has to return a summary that
does not loop on one phrase, a reply that must keep its
vocabulary fresh, an answer that must not repeat the same few
words. The ratio is the distinct-word count divided by the total
word count, like `type_token_ratio`, so 1.0 means every word is
different and a low ratio means the value repeats itself, and
words are the whitespace-separated tokens of the stripped value
with distinctness by exact token, so `"hello,"` and `"hello"`
are different words. It passes when the ratio falls in
`[min, max]`; at least one bound is required, and a missing
bound is unbounded on that side, so `{"min": 0.5}` only sets a
floor and `{"max": 0.9}` only sets a ceiling, and bounds must
lie in [0, 1] because a ratio is a fraction of the value's
words. It uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0, a
missing key or index fails the same way, and a value at the path
that is not a string — a number, a bool, null, an object —
fails too, because only a string has words to measure, so a
number `42` has no type-token ratio even though its string form
would be one word. It gives partial credit like
`type_token_ratio`: below the minimum the score is
`ratio / min`, above the maximum it falls linearly to 0 at twice
the maximum, so a value just outside the range still earns most
of its weight and one wildly outside earns nothing; a maximum of
0 gives no partial credit above it, so any word scores 0.0. A
value with no words has no ratio to measure: it scores 0.0
unless the minimum is 0 (or there is no minimum), in which case
a ratio of 0 is in range and it passes. With `"ignore_case"`,
words are case-folded before deduping, so `"The"` and `"the"`
count as one word; the detail still names the ratio, not the
folded words. A non-number bound, a bound outside [0, 1], `min`
above `max`, neither bound given, or a malformed path is a
scorer error. The same string scored the same way agrees with
`type_token_ratio` on the bare string — that consistency check
is pinned in the tests.

The `json_path_not_type_token_ratio` scorer is the
outside-the-bounds counterpart of
`json_path_type_token_ratio`: where that scorer checks that a
string at a path stays lexically varied within a bounded
range, this one checks that it does not — a summary that must
either repeat a tight vocabulary or range widely rather than
settle into a middling diversity, a reply that must fall
under or over a type-token-ratio band rather than inside it.
The ratio is measured the same way
`json_path_type_token_ratio` measures it, like
`type_token_ratio`: the distinct-word count divided by the
total word count, so 1.0 means every word is different and a
low ratio means the value repeats itself, and words are the
whitespace-separated tokens of the stripped value with
distinctness by exact token, so `"hello,"` and `"hello"` are
different words. It passes when the ratio falls outside
`[min, max]` — below `min` or above `max`; at least one
bound is required, and a missing bound is unbounded on that
side, so `{"min": 0.5}` passes only below that ratio and
`{"max": 0.9}` passes only above it, and bounds must lie in
[0, 1] because a ratio is a fraction of the value's words. A
`min` of 0 with no `max`, or a `max` of 1 with no `min`,
always fails, because `json_path_type_token_ratio` passes it
for every string value: no ratio can fall below zero or
above one. A value with no words has a ratio of 0 for this
check, so it passes only when that falls below a positive
`min`, negating `json_path_type_token_ratio` there too. It
uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0
rather than passing, a missing key or index fails the same
way, and a value at the path that is not a string — a
number, a bool, null, an object — fails too, because only a
string has words to measure, so a number `42` has no
type-token ratio even though its string form would be one
word; on those inputs this is not a bare negation of
`json_path_type_token_ratio`, which also fails them. The
score is all-or-nothing, complementing
`json_path_type_token_ratio` on a string value: 1.0 when the
ratio falls outside the band, 0.0 when it falls inside,
where `json_path_type_token_ratio` gives partial credit on
the approach to the band. With `"ignore_case"`, words are
case-folded before deduping, so `"The"` and `"the"` count as
one word, like `json_path_type_token_ratio`; the detail
still names the ratio, not the folded words. A missing
`path`, a malformed path, a non-numeric, non-finite, or
boolean bound, a bound outside [0, 1], `min` above `max`,
neither bound given, or a non-boolean `"ignore_case"` is a
scorer error. On a string value the pass verdict negates
`json_path_type_token_ratio` on the same path and bounds,
and the same string scored the same way agrees with
`not_type_token_ratio` on the bare string — both consistency
checks are pinned in the tests.

The `json_path_hapax_ratio` scorer is the hapax-ratio
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_hapax_ratio` checks that a string at a path does not
lean on a few words over and over — an agent that has to return
a summary that keeps saying something new, a reply that must
not loop on one phrase, an answer that must not repeat the same
few words. The ratio is the count of words used exactly once
divided by the total word count, like `hapax_ratio`, so 1.0
means no word is repeated and a low ratio means the value leans
on a few words, and words are the whitespace-separated tokens
of the stripped value with distinctness by exact token, so
`"hello,"` and `"hello"` are different words. It passes when
the ratio falls in `[min, max]`; at least one bound is required,
and a missing bound is unbounded on that side, so `{"min": 0.5}`
only sets a floor and `{"max": 0.9}` only sets a ceiling, and
bounds must lie in [0, 1] because a ratio is a fraction of the
value's words. It uses the same path language, so `$.summary`
and `items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0, a
missing key or index fails the same way, and a value at the path
that is not a string — a number, a bool, null, an object —
fails too, because only a string has words to measure, so a
number `42` has no hapax ratio even though its string form
would be one word. It gives partial credit like
`hapax_ratio`: below the minimum the score is `ratio / min`,
above the maximum it falls linearly to 0 at twice the maximum,
so a value just outside the range still earns most of its weight
and one wildly outside earns nothing; a maximum of 0 gives no
partial credit above it, so any word scores 0.0. A value with
no words has no ratio to measure: it scores 0.0 unless the
minimum is 0 (or there is no minimum), in which case a ratio of
0 is in range and it passes. With `"ignore_case"`, words are
case-folded before counting, so `"The"` and `"the"` count as one
word used twice, not two words used once; the detail still names
the ratio, not the folded words. A non-number bound, a bound
outside [0, 1], `min` above `max`, neither bound given, or a
malformed path is a scorer error. The same string scored the
same way agrees with `hapax_ratio` on the bare string — that
consistency check is pinned in the tests.

The `json_path_not_hapax_ratio` scorer is the
outside-the-bounds counterpart of
`json_path_hapax_ratio`: where that scorer checks that a
string at a path does not lean on a few words over and over
within a bounded range, this one checks that it does not
stay in that range — a summary that must either lean on a
tight repeated vocabulary or use almost every word once
rather than settle into a middling hapax share, a reply
that must fall under or over a hapax-ratio band rather
than inside it. The ratio is measured the same way
`json_path_hapax_ratio` measures it, like `hapax_ratio`:
the count of words used exactly once divided by the total
word count, so 1.0 means no word is repeated and a low
ratio means the value leans on a few words, and words are
the whitespace-separated tokens of the stripped value with
distinctness by exact token, so `"hello,"` and `"hello"`
are different words. It passes when the ratio falls
outside `[min, max]` — below `min` or above `max`; at
least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 0.5}` passes only
below that ratio and `{"max": 0.9}` passes only above it,
and bounds must lie in [0, 1] because a ratio is a
fraction of the value's words. A `min` of 0 with no
`max`, or a `max` of 1 with no `min`, always fails,
because `json_path_hapax_ratio` passes it for every
string value: no ratio can fall below zero or above one.
A value with no words has a ratio of 0 for this check, so
it passes only when that falls below a positive `min`,
negating `json_path_hapax_ratio` there too. It uses the
same path language, so `$.summary` and `items[0].title`
both work, and the same failure modes: an output that is
not valid JSON fails with a score of 0.0 rather than
passing, a missing key or index fails the same way, and a
value at the path that is not a string — a number, a
bool, null, an object — fails too, because only a string
has words to measure, so a number `42` has no hapax ratio
even though its string form would be one word; on those
inputs this is not a bare negation of
`json_path_hapax_ratio`, which also fails them. The score
is all-or-nothing, complementing
`json_path_hapax_ratio` on a string value: 1.0 when the
ratio falls outside the band, 0.0 when it falls inside,
where `json_path_hapax_ratio` gives partial credit on the
approach to the band. With `"ignore_case"`, words are
case-folded before counting, so `"The"` and `"the"` count
as one word used twice, not two words used once, like
`json_path_hapax_ratio`; the detail still names the
ratio, not the folded words. A missing `path`, a
malformed path, a non-numeric, non-finite, or boolean
bound, a bound outside [0, 1], `min` above `max`, neither
bound given, or a non-boolean `"ignore_case"` is a scorer
error. On a string value the pass verdict negates
`json_path_hapax_ratio` on the same path and bounds, and
the same string scored the same way agrees with
`not_hapax_ratio` on the bare string — both consistency
checks are pinned in the tests.

The `json_path_stopword_ratio` scorer is the stopword-ratio
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_stopword_ratio` checks that a string at a path stays
information-dense — an agent that has to return a summary that
must not be padded with function words, a reply that must read
like natural language rather than a keyword list, an answer
whose filler must stay under a ceiling. The ratio is the count
of words in the built-in English stopword list divided by the
total word count, like `stopword_ratio`, so 1.0 means the value
is nothing but function words and a low ratio means it is dense
with content words, and words are the whitespace-separated
tokens of the stripped value with a stopword by exact token, so
`"the,"` and `"the"` are different words and only the second is
a stopword. The list itself is lowercase, so without
`"ignore_case"` a capitalised `"The"` at the start of a
sentence is not a stopword; with it, words are case-folded
before comparing, so it is. It passes when the ratio falls in
`[min, max]`; at least one bound is required, and a missing
bound is unbounded on that side, so `{"min": 0.1}` only sets a
floor and `{"max": 0.4}` only sets a ceiling, and bounds must
lie in [0, 1] because a ratio is a fraction of the value's
words. It uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0, a
missing key or index fails the same way, and a value at the path
that is not a string — a number, a bool, null, an object —
fails too, because only a string has words to measure, so a
number `42` has no stopword ratio even though its string form
would be one word. It gives partial credit like
`stopword_ratio`: below the minimum the score is `ratio / min`,
above the maximum it falls linearly to 0 at twice the maximum,
so a value just outside the range still earns most of its weight
and one wildly outside earns nothing; a maximum of 0 gives no
partial credit above it, so any stopword scores 0.0. A value with
no words has no ratio to measure: it scores 0.0 unless the
minimum is 0 (or there is no minimum), in which case a ratio of
0 is in range and it passes. A non-number bound, a bound
outside [0, 1], `min` above `max`, neither bound given, or a
malformed path is a scorer error. The same string scored the
same way agrees with `stopword_ratio` on the bare string — that
consistency check is pinned in the tests.

The `json_path_not_stopword_ratio` scorer is the
outside-the-bounds counterpart of
`json_path_stopword_ratio`: where that scorer checks that a
string at a path stays information-dense within a bounded
range, this one checks that it does not stay in that range —
a summary that must either stay information-dense with
almost no filler or read naturally with plenty of function
words rather than settle into a middling stopword share, a
reply that must fall under or over a stopword-ratio band
rather than inside it. The ratio is measured the same way
`json_path_stopword_ratio` measures it, like
`stopword_ratio`: the count of words in the built-in English
stopword list divided by the total word count, so 1.0 means
the value is nothing but function words and a low ratio
means it is dense with content words, and words are the
whitespace-separated tokens of the stripped value with a
stopword by exact token, so `"the,"` and `"the"` are
different words and only the second is a stopword. The list
itself is lowercase, so without `"ignore_case"` a
capitalised `"The"` at the start of a sentence is not a
stopword; with it, words are case-folded before comparing,
so it is, like `json_path_stopword_ratio`; the detail still
names the ratio, not the folded words. It passes when the
ratio falls outside `[min, max]` — below `min` or above
`max`; at least one bound is required, and a missing bound
is unbounded on that side, so `{"min": 0.1}` passes only
below that ratio and `{"max": 0.4}` passes only above it,
and bounds must lie in [0, 1] because a ratio is a fraction
of the value's words. A `min` of 0 with no `max`, or a
`max` of 1 with no `min`, always fails, because
`json_path_stopword_ratio` passes it for every string
value: no ratio can fall below zero or above one. A value
with no words has a ratio of 0 for this check, so it passes
only when that falls below a positive `min`, negating
`json_path_stopword_ratio` there too. It uses the same path
language, so `$.summary` and `items[0].title` both work,
and the same failure modes: an output that is not valid
JSON fails with a score of 0.0 rather than passing, a
missing key or index fails the same way, and a value at the
path that is not a string — a number, a bool, null, an
object — fails too, because only a string has words to
measure, so a number `42` has no stopword ratio even though
its string form would be one word; on those inputs this is
not a bare negation of `json_path_stopword_ratio`, which
also fails them. The score is all-or-nothing,
complementing `json_path_stopword_ratio` on a string value:
1.0 when the ratio falls outside the band, 0.0 when it
falls inside, where `json_path_stopword_ratio` gives
partial credit on the approach to the band. A missing
`path`, a malformed path, a non-numeric, non-finite, or
boolean bound, a bound outside [0, 1], `min` above `max`,
neither bound given, or a non-boolean `"ignore_case"` is a
scorer error. On a string value the pass verdict negates
`json_path_stopword_ratio` on the same path and bounds, and
the same string scored the same way agrees with
`not_stopword_ratio` on the bare string — both consistency
checks are pinned in the tests.

The `json_path_content_word_ratio` scorer is the
content-word-ratio counterpart of `json_path`: where that scorer
checks that the value at a path equals an expected value,
`json_path_content_word_ratio` checks that a string at a path
stays information-dense — an agent that has to return a summary
that must not be padded with function words, a reply that must
read like natural language rather than a keyword list, an answer
whose content must clear a floor. The ratio is the count of
words not in the built-in English stopword list divided by the
total word count, like `content_word_ratio`, so 1.0 means the
value is nothing but content words and a low ratio means it is
padded with function words — the same fraction as
`1 - stopword_ratio` — and words are the whitespace-separated
tokens of the stripped value with a content word by exact token,
so `"the,"` and `"the"` are different words and the first is a
content word even though the second is a stopword. The list
itself is lowercase, so without `"ignore_case"` a capitalised
`"The"` at the start of a sentence is a content word; with it,
words are case-folded before comparing, so it is a stopword. It
passes when the ratio falls in `[min, max]`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 0.6}` only sets a floor and `{"max": 0.9}` only sets a
ceiling, and bounds must lie in [0, 1] because a ratio is a
fraction of the value's words. It uses the same path language,
so `$.summary` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with a
score of 0.0, a missing key or index fails the same way, and a
value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string has words to
measure, so a number `42` has no content word ratio even though
its string form would be one word. It gives partial credit like
`content_word_ratio`: below the minimum the score is
`ratio / min`, above the maximum it falls linearly to 0 at
twice the maximum, so a value just outside the range still
earns most of its weight and one wildly outside earns nothing;
a maximum of 0 gives no partial credit above it, so any content
word scores 0.0. A value with no words has no ratio to measure:
it scores 0.0 unless the minimum is 0 (or there is no minimum),
in which case a ratio of 0 is in range and it passes. A
non-number bound, a bound outside [0, 1], `min` above `max`,
neither bound given, or a malformed path is a scorer error. The
same string scored the same way agrees with
`content_word_ratio` on the bare string — that consistency
check is pinned in the tests.

The `json_path_not_content_word_ratio` scorer is the
outside-the-bounds counterpart of
`json_path_content_word_ratio`: where that scorer checks that
a string at a path stays information-dense within a bounded
range, this one checks that it does not stay in that range —
a summary that must either stay padded with function words
or read as dense content rather than settle into a middling
content-word share, a reply that must fall under or over a
content-word-ratio band rather than inside it. The ratio is
measured the same way `json_path_content_word_ratio`
measures it, like `content_word_ratio`: the count of words
not in the built-in English stopword list divided by the
total word count, so 1.0 means the value is nothing but
content words and a low ratio means it is padded with
function words — the same fraction as `1 - stopword_ratio`.
Words are the whitespace-separated tokens of the stripped
value with a content word by exact token, so `"the,"` and
`"the"` are different words and the first is a content word
even though the second is a stopword. The list itself is
lowercase, so without `"ignore_case"` a capitalised `"The"`
at the start of a sentence is a content word; with it,
words are case-folded before comparing, so it is a
stopword, like `json_path_content_word_ratio`; the detail
still names the ratio, not the folded words. It passes when
the ratio falls outside `[min, max]` — below `min` or above
`max`; at least one bound is required, and a missing bound
is unbounded on that side, so `{"min": 0.6}` passes only
below that ratio and `{"max": 0.9}` passes only above it,
and bounds must lie in [0, 1] because a ratio is a fraction
of the value's words. A `min` of 0 with no `max`, or a
`max` of 1 with no `min`, always fails, because
`json_path_content_word_ratio` passes it for every string
value: no ratio can fall below zero or above one. A value
with no words has a ratio of 0 for this check, so it passes
only when that falls below a positive `min`, negating
`json_path_content_word_ratio` there too. It uses the same
path language, so `$.summary` and `items[0].title` both
work, and the same failure modes: an output that is not
valid JSON fails with a score of 0.0 rather than passing, a
missing key or index fails the same way, and a value at the
path that is not a string — a number, a bool, null, an
object — fails too, because only a string has words to
measure, so a number `42` has no content word ratio even
though its string form would be one word; on those inputs
this is not a bare negation of
`json_path_content_word_ratio`, which also fails them. The
score is all-or-nothing, complementing
`json_path_content_word_ratio` on a string value: 1.0 when
the ratio falls outside the band, 0.0 when it falls
inside, where `json_path_content_word_ratio` gives partial
credit on the approach to the band. A missing `path`, a
malformed path, a non-numeric, non-finite, or boolean
bound, a bound outside [0, 1], `min` above `max`, neither
bound given, or a non-boolean `"ignore_case"` is a scorer
error. On a string value the pass verdict negates
`json_path_content_word_ratio` on the same path and bounds,
and the same string scored the same way agrees with
`not_content_word_ratio` on the bare string — both
consistency checks are pinned in the tests.

The `json_path_keyword_density` scorer is the keyword-density
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_keyword_density` checks that a string at a path names
its terms often enough without stuffing them — an agent that has
to return a summary that stays on topic, a reply whose keywords
must appear in about one word in ten, an answer that must not
repeat the same term. Density is keyword occurrences divided by
the total word count, like `keyword_density`, where words are
the whitespace-separated tokens of the stripped value and an
occurrence is a token that equals one of the `keywords` exactly,
so `"step,"` is not `"step"` and `"stepping"` is not `"step"` —
the tokenization is deliberately naive, it knows nothing about
punctuation. The `keywords` list must be present, non-empty, and
hold only single whitespace-free words, the same requirement
`keyword_density` makes: an empty list would make every density
0, and a keyword with a space in it could never match a
whitespace-split word. Without `"ignore_case"` a capitalised
`"Step"` does not match `"step"`; with it, keywords and words
are case-folded before comparing, so it does. It passes when
the density falls in `[min, max]`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 0.02}` only sets a floor and `{"max": 0.10}` only sets
a ceiling, and bounds must lie in [0, 1] because a density is a
fraction of the value's words. It uses the same path language,
so `$.summary` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with a
score of 0.0, a missing key or index fails the same way, and a
value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string has words to
measure, so a number `42` has no keyword density even though
its string form would be one word. It gives partial credit
like `keyword_density`: below the minimum the score is
`density / min`, above the maximum it falls linearly to 0 at
twice the maximum, so a value just outside the range still
earns most of its weight and one wildly outside earns nothing;
a maximum of 0 gives no partial credit above it, so any keyword
occurrence scores 0.0. A value with no words has no density to
measure: it scores 0.0 unless the minimum is 0 (or there is no
minimum), in which case a density of 0 is in range and it
passes. A missing or empty `keywords` list, a non-string or
multi-word keyword, a non-number bound, a bound outside [0, 1],
`min` above `max`, neither bound given, or a malformed path is
a scorer error. The same string scored the same way agrees
with `keyword_density` on the bare string — that consistency
check is pinned in the tests.

The `json_path_not_keyword_density` scorer is the
outside-the-bounds counterpart of
`json_path_keyword_density`: where that scorer checks that
a string at a path names its terms often enough without
stuffing them, this one checks that it does not settle
into that range — a summary that must either barely name
a term or lean on it heavily rather than sit at a
middling density, a reply that must fall under or over a
keyword-density band rather than inside it. Density is
measured the same way `json_path_keyword_density`
measures it, like `keyword_density`: keyword occurrences
divided by the total word count, where words are the
whitespace-separated tokens of the stripped value and an
occurrence is a token that equals one of the `keywords`
exactly, so `"step,"` is not `"step"` and `"stepping"` is
not `"step"` — the tokenization is deliberately naive, it
knows nothing about punctuation. The `keywords` list must
be present, non-empty, and hold only single
whitespace-free words, the same requirement
`json_path_keyword_density` makes: an empty list would
make every density 0, and a keyword with a space in it
could never match a whitespace-split word. Without
`"ignore_case"` a capitalised `"Step"` does not match
`"step"`; with it, keywords and words are case-folded
before comparing, so it does, like
`json_path_keyword_density`; the detail still names the
density, not the folded words. It passes when the density
falls outside `[min, max]` — below `min` or above `max`;
at least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 0.02}` passes only
below that density and `{"max": 0.10}` passes only above
it, and bounds must lie in [0, 1] because a density is a
fraction of the value's words. A `min` of 0 with no
`max`, or a `max` of 1 with no `min`, always fails,
because `json_path_keyword_density` passes it for every
string value: no density can fall below zero or above
one. A value with no words has a density of 0 for this
check, so it passes only when that falls below a
positive `min`, negating `json_path_keyword_density`
there too. It uses the same path language, so
`$.summary` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails
with a score of 0.0 rather than passing, a missing key
or index fails the same way, and a value at the path
that is not a string — a number, a bool, null, an
object — fails too, because only a string has words to
measure, so a number `42` has no keyword density even
though its string form would be one word; on those
inputs this is not a bare negation of
`json_path_keyword_density`, which also fails them. The
score is all-or-nothing, complementing
`json_path_keyword_density` on a string value: 1.0 when
the density falls outside the band, 0.0 when it falls
inside, where `json_path_keyword_density` gives partial
credit on the approach to the band. A missing `path`, a
malformed path, a missing or empty `keywords` list, a
non-string or multi-word keyword, a non-numeric,
non-finite, or boolean bound, a bound outside [0, 1],
`min` above `max`, neither bound given, or a
non-boolean `"ignore_case"` is a scorer error. On a
string value the pass verdict negates
`json_path_keyword_density` on the same path, keywords,
and bounds, and the same string scored the same way
agrees with `not_keyword_density` on the bare string —
both consistency checks are pinned in the tests.

The `json_path_keyword_order` scorer is the keyword-order
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_keyword_order` checks that a string at a path names
its steps in sequence — an agent that has to return a summary
covering gather, then verify, then submit, a plan field that
must not jump to the conclusion before the reasoning. It
delegates to `keyword_order` on the extracted string, so each
keyword must appear after the previous one ends and a repeated
keyword needs a second occurrence to satisfy a second slot. An
empty `keywords` list passes vacuously: there is nothing
required to be present. It uses the same path language, so
`$.summary` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with a
score of 0.0, a missing key or index fails the same way, and a
value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string can contain
keywords in order, so a number `42` has no keyword order even
though its string form might. It gives partial credit like
`keyword_order`: the score is the fraction of keywords found
in order, counting the longest ordered prefix, so a value that
gets the first two of three steps in sequence still earns most
of its weight. It accepts an optional `"ignore_case": true`,
which case-folds both the keywords and the value before
comparing. A missing or non-list `keywords`, a non-boolean
`ignore_case`, or a malformed path is a scorer error. The same
string scored the same way agrees with `keyword_order` on the
bare string — that consistency check is pinned in the tests.


The `json_path_not_keyword_order` scorer is the not-in-order
counterpart of `json_path_keyword_order`: where that scorer
checks that a string at a path names its steps in sequence,
this one checks that it does not — an agent whose summary must
not recite a procedure in sequence, a plan field that must
leave at least one step out or name them out of sequence. It
is all-or-nothing where `json_path_keyword_order` gives partial
credit for the longest ordered prefix: here a value that gets
every keyword in order scores 0.0, and one that misses or
misorders any of them scores 1.0, however long the ordered
prefix was. Each keyword must appear after the previous one
ends, like `json_path_keyword_order`, so a repeated keyword
needs a second occurrence, and an empty keyword is present at
every position. An empty `keywords` list fails, because
`json_path_keyword_order` passes it vacuously: there is no
listed keyword the value can be missing or misordering. It
uses the same path language, so `$.summary` and
`items[0].title` both work, and the same failure modes as
`json_path_keyword_order`: an output that is not valid JSON
fails with a score of 0.0 rather than passing, a missing key
or index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails too,
because only a string can contain keywords in order, so a
number `42` is not cleared of naming `"4"` before `"2"` even
though its string form would; on those inputs this is not a
bare negation of `json_path_keyword_order`, which also fails
them. The score is all-or-nothing, complementing
`json_path_keyword_order` on a string value: 1.0 when the
keywords do not all appear in order, 0.0 when they do. A
non-string keyword is a scorer error (where
`json_path_keyword_order` would coerce it to a string),
checked over the whole list up front, so a bad element is an
error even when an earlier keyword is already missing or out
of order. It accepts an optional `"ignore_case": true`,
case-folding both the keywords and the value like
`json_path_keyword_order`. A missing `path`, a missing or
non-list `keywords`, a non-boolean `ignore_case`, or a
malformed path is a scorer error. On a string value the pass
verdict negates `json_path_keyword_order` (empty list
included), and the same string scored the same way agrees with
`not_keyword_order` on the bare string — those consistency
checks are pinned in the tests.

The `json_path_contains_all` scorer is the contains-all
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_contains_all` checks that a string at a path names
every required term — an agent that has to return a summary
mentioning both `hello` and `world`, a message that must name a
term and a date, a plan field that must cover each topic. It
delegates to `contains_all` on the extracted string, so the
substrings match anywhere in the value and an empty
`substrings` list passes vacuously: there is nothing required
to be present. It uses the same path language, so `$.summary`
and `items[0].title` both work, and the same failure modes: an
output that is not valid JSON fails with a score of 0.0, a
missing key or index fails the same way, and a value at the
path that is not a string — a number, a bool, null, an
object — fails too, because only a string can contain
substrings, so a number `42` does not contain `"42"` even
though its string form would. It gives partial credit like
`contains_all`: the score is the fraction of listed substrings
found, so a value that names two of three required terms still
earns most of its weight. It accepts an optional
`"ignore_case": true`, which case-folds both the substrings
and the value before comparing. A missing or non-list
`substrings`, a non-string element of it, a non-boolean
`ignore_case`, or a malformed path is a scorer error. The same
string scored the same way agrees with `contains_all` on the
bare string — that consistency check is pinned in the tests,
along with a single substring agreeing with
`json_path_contains` and the score complementing
`json_path_not_contains` on the same list.

The `json_path_not_contains_all` scorer is the not-all
counterpart of `json_path_contains_all`: where that scorer
checks that a string at a path names every required term,
`json_path_not_contains_all` checks that it does not name them
all — an agent whose summary must not recite every item on a
list, a message that must not combine every forbidden phrase, a
plan field that must leave at least one topic out. It is weaker
than `json_path_not_contains`, which requires every listed
substring to be absent: here a value naming some but not all of
them still passes. It delegates to `contains_all` on the
extracted string and negates the verdict, so the substrings
match anywhere in the value, and an empty `substrings` list
fails, because `contains_all` passes it vacuously — there is
no listed substring the value can be missing. It uses the same
path language, so `$.summary` and `items[0].title` both work,
and the same failure modes as `json_path_contains_all`: an
output that is not valid JSON fails with a score of 0.0 rather
than passing, a missing key or index fails the same way, and a
value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string can
contain substrings, so a number `42` is not cleared of
containing `"42"` even though its string form would; on those
inputs this is not a bare negation of
`json_path_contains_all`, which also fails them. It is
all-or-nothing: 1.0 when at least one listed substring is
missing, 0.0 when every one is present, with no partial credit
mirroring the fraction `json_path_contains_all` found. It
accepts an optional `"ignore_case": true`, which case-folds
both the substrings and the value before comparing. A missing
or non-list `substrings`, a non-string element of it, a
non-boolean `ignore_case`, or a malformed path is a scorer
error. On a string value the pass verdict negates
`json_path_contains_all` — that consistency check is pinned
in the tests.

The `json_path_contains_any` scorer is the contains-any
counterpart of `json_path`: where that scorer checks that the
value at a path equals an expected value,
`json_path_contains_any` checks that a string at a path names
at least one accepted term — an agent that has to return a
summary greeting with `hello` or `hi`, a status message that
must mention one of a set of outcomes, a plan field that must
name any one of several topics. It delegates to `contains_any`
on the extracted string, so the substrings match anywhere in
the value and an empty `substrings` list fails: no listed
substring can be present. It uses the same path language, so
`$.summary` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with a
score of 0.0, a missing key or index fails the same way, and a
value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string can contain
substrings, so a number `42` does not contain `"42"` even
though its string form would. It is all-or-nothing like
`contains_any`: 1.0 when at least one listed substring is
present, 0.0 otherwise, with no partial credit for naming
several. It accepts an optional `"ignore_case": true`, which
case-folds both the substrings and the value before comparing.
A missing or non-list `substrings`, a non-string element of
it, a non-boolean `ignore_case`, or a malformed path is a
scorer error. The same string scored the same way agrees with
`contains_any` on the bare string — that consistency check is
pinned in the tests, along with a single substring agreeing
with `json_path_contains` and the pass verdict negating
`json_path_not_contains` on the same list.

The `json_path_not_contains_any` scorer is the not-any
counterpart of `json_path_contains_any`: where that scorer
checks that a string at a path names at least one accepted
term, `json_path_not_contains_any` checks that it names none
of them — an agent whose summary must not mention any of a
set of forbidden terms, a status message that must not name
any failure outcome, a plan field that must avoid every
listed topic. It delegates to `contains_any` on the extracted
string and negates the verdict, so the substrings match
anywhere in the value, and an empty `substrings` list passes,
because `contains_any` fails it — no listed substring can be
present, so none of them is. It uses the same path language,
so `$.summary` and `items[0].title` both work, and the same
failure modes as `json_path_contains_any`: an output that is
not valid JSON fails with a score of 0.0 rather than passing,
a missing key or index fails the same way, and a value at the
path that is not a string — a number, a bool, null, an
object — fails too, because only a string can contain
substrings, so a number `42` is not cleared of containing
`"42"` even though its string form would; on those inputs
this is not a bare negation of `json_path_contains_any`,
which also fails them. It is all-or-nothing, complementing
`json_path_contains_any` on a string value: 1.0 when no
listed substring is present, 0.0 when at least one is, where
`json_path_not_contains` on the same list gives partial
credit for the fraction absent. It accepts an optional
`"ignore_case": true`, which case-folds both the substrings
and the value before comparing. A missing or non-list
`substrings`, a non-string element of it, a non-boolean
`ignore_case`, or a malformed path is a scorer error. On a
string value the pass verdict negates
`json_path_contains_any` and the score complements it — that
consistency check is pinned in the tests.

The `json_path_contains_regex` scorer is the JSON-path
counterpart of `contains_regex`: where that scorer checks
that the whole output contains a match for a regex pattern,
this one checks that a string at a path does — an agent
that has to return a message mentioning an order number, a
summary that must cite a date, a status field that must
contain a code shaped like `USR-1234` somewhere in it. It
delegates to `contains_regex` on the extracted string, so
the pattern matches anywhere in the value (`re.search`):
`\d+` only needs digits somewhere in it, while
`^USR-\d+$` anchors the whole value — on a string value
that is the same match `json_path_regex` makes, and the
consistency check against it is pinned in the tests. The
`pattern` must be a string, like `contains_regex`, so a
suite that passes a number where a pattern belongs is a
scorer error instead of silently matching the stringified
value, and an invalid regex is a scorer error too; both
are checked before the output is parsed, like
`json_path_regex`. It uses the same path language, so
`$.message` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with
a score of 0.0, a missing key or index fails the same way,
and a value at the path that is not a string — a number,
a bool, null, an object — fails too, because only a
string has text to search, so a number `42` does not
contain a match for `\d+` even though its string form
would. It accepts an optional `"ignore_case": true`,
matching with `re.IGNORECASE` like `contains_regex`; the
detail still names the pattern as written in the spec.
The score is all-or-nothing, like `contains_regex`: 1.0
on a match, 0.0 otherwise, and an empty pattern passes
vacuously on any string value, because it matches
everywhere. A missing `path`, a malformed path, a missing
or non-string `pattern`, an invalid regex, or a
non-boolean `ignore_case` is a scorer error. The same
string scored the same way agrees with `contains_regex`
on the bare string — that consistency check is pinned in
the tests.

The `json_path_not_contains_regex` scorer is the not-contains
counterpart of `json_path_contains_regex`: where that scorer
checks that a string at a path mentions something shaped like
a pattern, this one checks that it does not — an agent whose
message must not leak a phone number or an order code, a
summary that must not cite a date, a status field that must
contain no digits at all. It delegates to `contains_regex`
on the extracted string and negates the verdict, so the
pattern matches anywhere in the value (`re.search`): `\d+`
fails on digits anywhere in it, while `^USR-\d+$` only
fails when the whole value is such a code. The `pattern`
must be a string, like `contains_regex`, so a suite that
passes a number where a pattern belongs is a scorer error
instead of silently matching the stringified value, and an
invalid regex is a scorer error too; both are checked
before the output is parsed, like
`json_path_contains_regex`. It uses the same path language,
so `$.message` and `items[0].title` both work, and the same
failure modes: an output that is not valid JSON fails with
a score of 0.0 rather than passing, a missing key or index
fails the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too,
because only a string has text to search, so a number `42`
is not cleared of containing a match for `\d+` even though
its string form would; on those inputs this is not a bare
negation of `json_path_contains_regex`, which also fails
them. It accepts an optional `"ignore_case": true`,
matching with `re.IGNORECASE` like `contains_regex`; the
detail still names the pattern as written in the spec. The
score is all-or-nothing, complementing
`json_path_contains_regex` on a string value: 1.0 when the
pattern matches nowhere, 0.0 when it matches anywhere, and
an empty pattern fails on any string value, because it
matches everywhere. A missing `path`, a malformed path, a
missing or non-string `pattern`, an invalid regex, or a
non-boolean `ignore_case` is a scorer error. On a string
value the pass verdict negates `json_path_contains_regex`
and the score complements it — that consistency check is
pinned in the tests.

The `json_path_regex_count` scorer is the JSON-path
counterpart of `regex_count`: where that scorer counts
matches in the whole output, this one counts them in a
string at a path — a message that must cite a date at
least twice, a summary whose numbered items must number
at least three, a status field that must not repeat a
code more than once. It delegates to `regex_count` on
the extracted string, so matches are counted
non-overlapping (`re.finditer` advances past each match,
so `"aa"` matches once in `"aaa"`, not twice), a pattern
with capturing groups still counts matches, not groups,
and an empty pattern matches at every position. At least
one bound is required, and a missing bound is unbounded
on that side, so `{"min": 2}` only sets a floor and
`{"max": 1}` only sets a ceiling. Partial credit mirrors
`regex_count`: below the minimum the score is `n / min`,
above the maximum it falls linearly to 0 at twice the
maximum, and a maximum of 0 gives no partial credit
above it. The `pattern` must be a string, like
`regex_count`, so a suite that passes a number where a
pattern belongs is a scorer error instead of silently
matching the stringified value, and an invalid regex is
a scorer error too; both are checked before the output
is parsed, like `json_path_contains_regex`. It uses the
same path language, so `$.message` and `items[0].title`
both work, and the same failure modes: an output that
is not valid JSON fails with a score of 0.0, a missing
key or index fails the same way, and a value at the path
that is not a string — a number, a bool, null, an
object — fails too, because only a string has text to
search, so a number `42` has no matches for `\d+` even
though its string form would. It accepts an optional
`"ignore_case": true`, matching with `re.IGNORECASE`
like `regex_count`; the detail still names the pattern
as written in the spec. A missing `path`, a malformed
path, a missing or non-string `pattern`, an invalid
regex, a non-integer or negative bound, `min` above
`max`, neither bound given, or a non-boolean
`ignore_case` is a scorer error. The same string scored
the same way agrees with `regex_count` on the bare
string, partial credit included — that consistency
check is pinned in the tests.

The `json_path_not_regex_count` scorer is the
outside-the-bounds counterpart of `json_path_regex_count`:
where that scorer checks that a regex matches at least
`min` times and at most `max` times in a string at a path,
this one checks that it does not — a message that must not
cite a set number of dates, a summary that either barely
numbers its items or numbers far too many, a status field
whose code count must come in under or over a band rather
than inside it. It delegates to `not_regex_count` on the
extracted string, so matches are counted non-overlapping
(`re.finditer` advances past each match, so `"aa"` matches
once in `"aaa"`, not twice), a pattern with capturing
groups still counts matches, not groups, and an empty
pattern matches at every position. At least one bound is
required, and a missing bound is unbounded on that side,
so `{"min": 2}` passes only below two matches and
`{"max": 1}` passes only above one, and a `min` of 0
always fails on a string value, because no match count
can fall below zero. The score is all-or-nothing,
complementing `json_path_regex_count` on a string value:
1.0 when the match count falls outside the band, 0.0 when
it falls inside, where `json_path_regex_count` gives
partial credit on the approach to the band. The `pattern`
must be a string, like `json_path_regex_count`, so a suite
that passes a number where a pattern belongs is a scorer
error instead of silently matching the stringified value,
and an invalid regex is a scorer error too; both are
checked before the output is parsed, like
`json_path_regex_count`. It uses the same path language,
so `$.message` and `items[0].title` both work, and the
same failure modes: an output that is not valid JSON fails
with a score of 0.0 rather than passing, a missing key or
index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails
too, because only a string has text to search, so a
number `42` is not cleared of matching `\d+` a bounded
number of times even though its string form would; on
those inputs this is not a bare negation of
`json_path_regex_count`, which also fails them. It accepts
an optional `"ignore_case": true`, matching with
`re.IGNORECASE` like `json_path_regex_count`; the detail
still names the pattern as written in the spec. A missing
`path`, a malformed path, a missing or non-string
`pattern`, an invalid regex, a non-integer or negative
bound, `min` above `max`, neither bound given, or a
non-boolean `ignore_case` is a scorer error. On a string
value the pass verdict negates `json_path_regex_count` on
the same path, pattern, and bounds, and the same string
scored the same way agrees with `not_regex_count` on the
bare string — both consistency checks are pinned in the
tests.

The `json_path_substring_count` scorer is the JSON-path
counterpart of `count`: where that scorer counts occurrences
of a literal substring in the whole output, this one counts
them in a string at a path — a message that must name a term
at least twice, a summary whose steps must number at least
three, a status field that must not repeat a phrase more
than once. (`json_path_count` counts the items of a list or
object at a path instead.) It delegates to `count` on the
extracted string, so occurrences are counted
non-overlapping (`str.count`), like `count` — `"aaa"`
contains `"aa"` once, not twice — and the substring is
literal, not a regex, so `"."` counts full stops, not any
character. At least one bound is required, and a missing
bound is unbounded on that side, so `{"min": 2}` only sets
a floor and `{"max": 1}` only sets a ceiling. Partial
credit mirrors `count`: below the minimum the score is
`n / min`, above the maximum it falls linearly to 0 at
twice the maximum, and a maximum of 0 gives no partial
credit above it. The `substring` must be a non-empty
string, like `count`, so a suite that passes a number
where a substring belongs, or an empty substring (which
`str.count` would count at every position), is a scorer
error instead of silently matching the stringified value;
it is checked before the output is parsed, like
`json_path_regex_count` checks its `pattern`. It uses the
same path language, so `$.message` and `items[0].title`
both work, and the same failure modes: an output that is
not valid JSON fails with a score of 0.0, a missing key or
index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails
too, because only a string has text to search, so a number
`42` contains no occurrences of `"42"` even though its
string form would. It accepts an optional
`"ignore_case": true`, case-folding both the substring and
the value like `count`; the detail still names the
substring as written in the spec. A missing `path`, a
malformed path, a missing, empty, or non-string
`substring`, a non-integer or negative bound, `min` above
`max`, neither bound given, or a non-boolean `ignore_case`
is a scorer error. The same string scored the same way
agrees with `count` on the bare string, partial credit
included — that consistency check is pinned in the tests.

The `json_path_not_substring_count` scorer is the
outside-the-bounds counterpart of
`json_path_substring_count`: where that scorer checks that a
literal substring occurs at least `min` times and at most
`max` times in a string at a path, this one checks that it
does not — a message that must not name a term a set number
of times, a summary that either barely mentions a phrase or
leans on it heavily, a status field whose step count must
come in under or over a band rather than inside it. It
delegates to `not_count` on the extracted string, so
occurrences are counted non-overlapping (`str.count`), like
`json_path_substring_count` — `"aaa"` contains `"aa"` once,
not twice — and the substring is literal, not a regex, so
`"."` counts full stops, not any character. At least one
bound is required, and a missing bound is unbounded on that
side, so `{"min": 2}` passes only below two occurrences and
`{"max": 1}` passes only above one, and a `min` of 0 always
fails on a string value, because no occurrence count can
fall below zero. The score is all-or-nothing, complementing
`json_path_substring_count` on a string value: 1.0 when the
occurrence count falls outside the band, 0.0 when it falls
inside, where `json_path_substring_count` gives partial
credit on the approach to the band. The `substring` must be
a non-empty string, like `json_path_substring_count`, so a
suite that passes a number where a substring belongs, or an
empty substring (which `str.count` would count at every
position), is a scorer error instead of silently matching
the stringified value; it is checked before the output is
parsed, like `json_path_substring_count`. It uses the same
path language, so `$.message` and `items[0].title` both
work, and the same failure modes: an output that is not
valid JSON fails with a score of 0.0 rather than passing, a
missing key or index fails the same way, and a value at the
path that is not a string — a number, a bool, null, an
object — fails too, because only a string has text to
search, so a number `42` is not cleared of containing `"42"`
a bounded number of times even though its string form
would; on those inputs this is not a bare negation of
`json_path_substring_count`, which also fails them. It
accepts an optional `"ignore_case": true`, case-folding
both the substring and the value like
`json_path_substring_count`; the detail still names the
substring as written in the spec. A missing `path`, a
malformed path, a missing, empty, or non-string
`substring`, a non-integer or negative bound, `min` above
`max`, neither bound given, or a non-boolean `ignore_case`
is a scorer error. On a string value the pass verdict
negates `json_path_substring_count` on the same path,
substring, and bounds, and the same string scored the same
way agrees with `not_count` on the bare string — both
consistency checks are pinned in the tests.

The `json_path_not_starts_with` scorer is the not-starts-with
counterpart of `json_path_starts_with`: where that scorer checks
that a string at a path opens with a fixed lead-in,
`json_path_not_starts_with` checks that it does not — an agent
that has to return a message that must not open with `Sorry`, a
status field that must not lead with `error:`, a summary that
must not begin with a boilerplate term. It delegates to
`starts_with` on the extracted string and negates it (the
bare `not_starts_with` scorer does the same to the whole
output): the stripped value is
compared against the stripped prefix, so leading whitespace in
the value does not hide a forbidden lead-in. It uses the same
path language, so `$.message` and `items[0].name` both work, and
the same failure modes as `json_path_starts_with`: an output
that is not valid JSON fails with a score of 0.0, a missing key
or index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails too,
because only a string has text to match, so a number `42` is
not cleared of starting with `"4"` even though its string form
would. It accepts an optional `"ignore_case": true`,
case-folding both the prefix and the value like `starts_with`.
The score complements `json_path_starts_with` on the same
value: `1` minus the fraction of the prefix the value matches
from the start, so a value that shares no opening characters
scores 1.0, one that nearly opens with the forbidden prefix
still passes but earns little, and one that does open with it
fails at 0.0. An empty (or whitespace-only) prefix fails,
because every string starts with it, so no string can avoid
it. A missing `path` or `prefix`, a non-string `prefix`, a
malformed path, or a non-boolean `ignore_case` is a scorer
error. For a valid string value the pass verdict negates
`json_path_starts_with` and the score complements it, and
against the bare string it agrees with `not_starts_with` the
same way — both consistency checks are pinned in the tests.

The `json_path_not_starts_with_any` scorer is the
not-any-of counterpart of `json_path_starts_with_any` and
the JSON-path counterpart of `not_starts_with_any`: where
`json_path_starts_with_any` checks that a string at a path
opens with any of a few accepted lead-ins,
`json_path_not_starts_with_any` checks that it opens with
none of a few forbidden ones — an agent that has to return
a message that must not open with `Sorry` or `As an AI`, a
status field that must not lead with `error:` or
`failed:`, a summary that must not begin with
boilerplate. It delegates to `not_starts_with_any` on the
extracted string, so surrounding whitespace is ignored on
both sides, like `starts_with_any`, and leading whitespace
in the value does not hide a forbidden lead-in. It uses
the same path language, so `$.message` and
`items[0].name` both work, and the same failure modes as
`json_path_starts_with_any`: an output that is not valid
JSON fails with a score of 0.0, a missing key or index
fails the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too,
because only a string has text to match, so a number `42`
is not cleared of starting with `"4"` even though its
string form would. An empty `prefixes` list passes,
because it forbids nothing; an empty (or whitespace-only)
prefix in the list fails, because every string starts
with it. It accepts an optional `"ignore_case": true`,
case-folding both the prefixes and the value like
`not_starts_with_any`; the detail still shows the
prefixes as written in the spec. The score complements
`json_path_starts_with_any`: `1` minus the best prefix
match fraction, so a value sharing no opening characters
with any listed prefix scores 1.0, one that nearly opens
with a forbidden prefix still passes but earns little,
and one that does open with a listed prefix fails at 0.0.
A missing `path`, a missing, non-list, or
non-string-entry `prefixes`, a malformed path, or a
non-boolean `ignore_case` is a scorer error. For a valid
string value the pass verdict negates
`json_path_starts_with_any` and the score complements it,
on a single prefix it agrees with
`json_path_not_starts_with`, and against the bare string
it agrees with `not_starts_with_any` the same way — those
consistency checks are pinned in the tests.

The `json_path_not_ends_with` scorer is the not-ends-with
counterpart of `json_path_ends_with`: where that scorer checks
that a string at a path closes with a fixed sign-off,
`json_path_not_ends_with` checks that it does not — an agent
that has to return a message that must not trail off with
`etc.`, a status field that must not close with `: error`, a
summary that must not end with a boilerplate term. It delegates
to `ends_with` on the extracted string and negates it (the
bare `not_ends_with` scorer does the same to the whole
output): the stripped value is
compared against the stripped suffix, so trailing whitespace in
the value does not hide a forbidden sign-off. It uses the same
path language, so `$.message` and `items[0].name` both work, and
the same failure modes as `json_path_ends_with`: an output
that is not valid JSON fails with a score of 0.0, a missing key
or index fails the same way, and a value at the path that is
not a string — a number, a bool, null, an object — fails too,
because only a string has text to match, so a number `42` is
not cleared of ending with `"2"` even though its string form
would. It accepts an optional `"ignore_case": true`,
case-folding both the suffix and the value like `ends_with`.
The score complements `json_path_ends_with` on the same
value: `1` minus the fraction of the suffix the value matches
from the end, so a value that shares no closing characters
scores 1.0, one that nearly closes with the forbidden suffix
still passes but earns little, and one that does close with it
fails at 0.0. An empty (or whitespace-only) suffix fails,
because every string ends with it, so no string can avoid
it. A missing `path` or `suffix`, a non-string `suffix`, a
malformed path, or a non-boolean `ignore_case` is a scorer
error. For a valid string value the pass verdict negates
`json_path_ends_with` and the score complements it, and
against the bare string it agrees with `not_ends_with` the
same way — both consistency checks are pinned in the tests.


The `json_path_not_ends_with_any` scorer is the
not-any-of counterpart of `json_path_ends_with_any` and
the JSON-path counterpart of `not_ends_with_any`: where
`json_path_ends_with_any` checks that a string at a path
closes with any of a few accepted sign-offs,
`json_path_not_ends_with_any` checks that it closes with
none of a few forbidden ones — an agent that has to return
a message that must not trail off with `etc.` or
`and so on`, a status field that must not end `: error`
or `: failed`, a summary that must not finish with
boilerplate. It delegates to `not_ends_with_any` on the
extracted string, so surrounding whitespace is ignored on
both sides, like `ends_with_any`, and trailing whitespace
in the value does not hide a forbidden sign-off. It uses
the same path language, so `$.message` and
`items[0].name` both work, and the same failure modes as
`json_path_ends_with_any`: an output that is not valid
JSON fails with a score of 0.0, a missing key or index
fails the same way, and a value at the path that is not a
string — a number, a bool, null, an object — fails too,
because only a string has text to match, so a number `42`
is not cleared of ending with `"2"` even though its
string form would. An empty `suffixes` list passes,
because it forbids nothing; an empty (or whitespace-only)
suffix in the list fails, because every string ends
with it. It accepts an optional `"ignore_case": true`,
case-folding both the suffixes and the value like
`not_ends_with_any`; the detail still shows the
suffixes as written in the spec. The score complements
`json_path_ends_with_any`: `1` minus the best suffix
match fraction, so a value sharing no closing characters
with any listed suffix scores 1.0, one that nearly closes
with a forbidden suffix still passes but earns little,
and one that does close with a listed suffix fails at 0.0.
A missing `path`, a missing, non-list, or
non-string-entry `suffixes`, a malformed path, or a
non-boolean `ignore_case` is a scorer error. For a valid
string value the pass verdict negates
`json_path_ends_with_any` and the score complements it,
on a single suffix it agrees with
`json_path_not_ends_with`, and against the bare string
it agrees with `not_ends_with_any` the same way — those
consistency checks are pinned in the tests.

The `json_path_not_fuzzy` scorer is the not-fuzzy counterpart
of `json_path_fuzzy`: where that scorer checks that a string at
a path is similar enough to an expected string,
`json_path_not_fuzzy` checks that it is not — an agent that has
to return a fresh message that must not read like a canned
`hello world`, a summary that must not echo the reference
answer, a title that must differ from a forbidden one by more
than a word. It delegates to `fuzzy` on the extracted string
and negates it (the bare `not_fuzzy` scorer does the same to
the whole output):
similarity is `difflib`'s SequenceMatcher ratio on the stripped
strings, like `fuzzy`, and the case passes when the ratio falls
below `threshold` (default 0.8, must be in [0, 1]). It uses the
same path language, so `$.message` and `items[0].name` both
work, and the same failure modes as `json_path_fuzzy`: an
output that is not valid JSON fails with a score of 0.0, a
missing key or index fails the same way, and a value at the
path that is not a string — a number, a bool, null, an object
— fails too, because only a string has text to compare, so a
number `42` is not cleared of resembling `"42"` even though its
string form would. It accepts an optional `"ignore_case":
true`, case-folding both the expected string and the value
like `fuzzy`. The score complements `json_path_fuzzy` on the
same value: `1` minus the similarity ratio, so a wholly
dissimilar value scores 1.0, one that nearly reaches the
threshold still passes but earns little, and an exact match
fails at 0.0. A `threshold` of 0 fails every string value,
because every ratio reaches it, and an empty `expected` fails
only an empty value at the path, the one string similar to it.
A missing `path` or `expected`, a non-string `expected`, a
non-numeric `threshold`, a `threshold` outside [0, 1], a
malformed path, or a non-boolean `ignore_case` is a scorer
error. For a valid string value the pass verdict negates
`json_path_fuzzy` and the score complements it, and against
the bare string it negates `fuzzy` the same way — both
consistency checks are pinned in the tests.

The `json_path_not_levenshtein` scorer is the not-levenshtein
counterpart of `json_path_levenshtein`: where that scorer checks
that a string at a path is close enough to an expected string by
edit distance, `json_path_not_levenshtein` checks that it is not
— an agent that has to return a fresh code snippet that must not
be a one-character edit of a forbidden one, a command that must
differ from a canned command by more than a misspelled flag, a
short answer that must not be within a letter or two of a leaked
one. It delegates to `levenshtein` on the extracted string
and negates it (the bare `not_levenshtein` scorer does the
same to the whole output):
similarity is `1 - distance / max_len`, where `distance` is the
Levenshtein edit distance and `max_len` is the longer of the two
stripped strings, like `levenshtein`, and the case passes when
the similarity falls below `threshold` (default 0.8, must be in
[0, 1]). It uses the same path language, so `$.message` and
`items[0].name` both work, and the same failure modes as
`json_path_levenshtein`: an output that is not valid JSON fails
with a score of 0.0, a missing key or index fails the same way,
and a value at the path that is not a string — a number, a bool,
null, an object — fails too, because only a string has text to
compare, so a number `42` is not cleared of being close to
`"42"` even though its string form would be. It accepts an
optional `"ignore_case": true`, case-folding both the expected
string and the value like `levenshtein`. The score complements
`json_path_levenshtein` on the same value: `1` minus the
similarity, so a wholly dissimilar value scores 1.0, one that
nearly reaches the threshold still passes but earns little, and
an exact match fails at 0.0. A `threshold` of 0 fails every
string value, because every similarity reaches it, and an empty
`expected` fails only an empty value at the path, the one string
close to it. A missing `path` or `expected`, a non-string
`expected`, a non-numeric `threshold`, a `threshold` outside
[0, 1], a malformed path, or a non-boolean `ignore_case` is a
scorer error. For a valid string value the pass verdict negates
`json_path_levenshtein` and the score complements it, and
against the bare string it agrees with `not_levenshtein` the
same way — both consistency checks are pinned in the tests.

The JSON-subset scorer checks several fields at once where
`json_path` checks one: `expected` is an object, and every field it
names must be present in the output JSON with a matching value,
recursively, while extra fields in the output are ignored — the
check is a subset match, not a full equality. That is the shape of
an agent that returns JSON with fields you did not ask for: a
request id, a timestamp, debug metadata. A dict inside the expected
object is itself a subset match, and a list matches pairwise by
position with the same length (a dict inside a list is a subset
too, so an expected list item only pins the fields it names).
Numbers compare with an optional `tolerance`; `bool` is never
accepted as `int`. It gives partial credit like `contains_all`:
the score is the fraction of expected leaf values that matched, so
a case that gets most of the fields right still earns most of its
weight. An empty `expected` object passes vacuously; a non-object
`expected` is a scorer error.

The `json_not_subset` scorer is the not-subset counterpart of
`json_subset`: where that scorer checks that the output JSON
contains every field of an expected object with a matching value,
this one checks that it does not — a response that must not carry
a forbidden status/total pair, a payload that must not echo a
canned error shape, a result that must not contain a known-bad
combination of fields even alongside extra ones. The comparison
is the same subset match `json_subset` uses: nested objects match
by subset recursively, lists match pairwise by position with the
same length (a dict inside a list is itself a subset match),
extra keys in the output do not stop the subset from matching,
numbers compare numerically, so `1` equals `1.0`, or within an
optional `"tolerance"`, recursively, and `bool` is never accepted
as `int`, so `true` does not match `1`. An empty `expected`
object matches any output object, so it fails there, while a
non-object output cannot contain the subset and passes. An output
that is not valid JSON fails rather than passing: unparseable
output is not evidence the forbidden fields are absent, so this
is not a bare negation of `json_subset` on that input. A missing
or non-object `expected`, an `expected` value that is not valid
strict JSON (not serialisable, or containing NaN/Infinity), or a
non-numeric, negative, NaN, or infinite `tolerance` is a scorer
error. The score is all-or-nothing, unlike the partial credit
`json_subset` gives: 1.0 when the subset does not match, 0.0 when
it does, so on valid JSON the verdict negates `json_subset` —
that consistency check is pinned in the tests.

The `json_equals` scorer is the strict counterpart of `json_subset`:
it passes when the output JSON is deeply equal to the expected value
— every key must match and extra keys fail the case, so an agent that
returns a request id or debug metadata alongside the answer does not
pass. Object key order does not matter, and lists must match pairwise
by position unless `"ignore_order": true` is set, in which case
arrays compare as multisets (duplicates still have to match, and the
option applies to nested arrays too). Numbers compare numerically, so
`1` equals `1.0`; with an optional `"tolerance"` they compare within
that tolerance instead, recursively, so a float answer that is close
but not exact still passes — `tolerance` composes with
`ignore_order`, which then matches array elements pairwise rather
than by canonical encoding. `bool` is never accepted as `int`, so
`true` does not equal `1` and `1` does not equal `"1"`. An output
that is not valid JSON scores 0.0, and an `expected` value that is
not valid strict JSON (not serialisable, or containing NaN/Infinity)
is a scorer error, as is a missing `expected`, a non-boolean
`ignore_order`, or a non-numeric or negative `tolerance`.
The score is all-or-nothing, like `exact`: 1.0 on a pass, 0.0 on a
fail.

The `json_not_equals` scorer is the not-equality counterpart of
`json_equals`: where that scorer checks that the whole output JSON
equals an expected value, this one checks that it does not — a
response that must not be exactly a canned error object, a payload
that must not echo a forbidden placeholder verbatim, a result that
must differ from a known-bad answer. The comparison is the same
deep equality `json_equals` uses: object key order does not
matter, extra keys make the values differ, lists compare pairwise
by position unless `"ignore_order": true` compares them as
multisets (nested arrays too, duplicates included), numbers
compare numerically, so `1` equals `1.0`, or within an optional
`"tolerance"`, recursively, and `bool` is never accepted as
`int`, so `true` does not equal `1` and `1` does not equal `"1"`.
An output that is not valid JSON fails rather than passing:
unparseable output is not evidence it differs from the forbidden
value, so this is not a bare negation of `json_equals` on that
input. A missing `expected`, an `expected` value that is not
valid strict JSON (not serialisable, or containing NaN/Infinity),
a non-boolean `ignore_order`, or a non-numeric, negative, NaN, or
infinite `tolerance` is a scorer error. The score is
all-or-nothing like `json_equals`: 1.0 when the values differ,
0.0 otherwise, so on valid JSON the verdict negates `json_equals`
and the score complements it — that consistency check is pinned
in the tests.

The `fuzzy` scorer is for output that should be close to an
expected string without matching it exactly — a rephrased answer,
a typo, an extra word. Similarity is `difflib`'s SequenceMatcher
ratio on the stripped strings (deterministic, standard library
only, no model): the case passes when the ratio reaches
`threshold` (default 0.8, must be in [0, 1]). It gives partial
credit like `contains_all`: the score is the ratio itself, so a
near miss still earns most of its weight. An exact match is a
ratio of 1.0; an empty `expected` only matches an empty output.

The `not_fuzzy` scorer is the not-fuzzy counterpart of `fuzzy`:
where that scorer checks that the whole output is similar
enough to an expected string, `not_fuzzy` checks that it is
not — an agent that has to write a fresh greeting that must
not read like a canned `hello world`, a summary that must not
echo the reference answer, a title that must differ from a
forbidden one by more than a word. It delegates to `fuzzy` and
negates it: similarity is `difflib`'s SequenceMatcher ratio on
the stripped strings, like `fuzzy`, and the case passes when
the ratio falls below `threshold` (default 0.8, must be in
[0, 1]). It accepts an optional `"ignore_case": true`,
case-folding both the expected string and the output like
`fuzzy`. The score complements `fuzzy` on the same output: `1`
minus the similarity ratio, so a wholly dissimilar output
scores 1.0, one that nearly reaches the threshold still passes
but earns little, and an exact match fails at 0.0. A
`threshold` of 0 fails every output, because every ratio
reaches it, and an empty `expected` fails only an empty
output, the one string similar to it. A missing `expected`, a
non-numeric `threshold`, a `threshold` outside [0, 1], or a
non-boolean `ignore_case` is a scorer error. The pass verdict
negates `fuzzy` and the score complements it, and against the
string at a JSON path it agrees with `json_path_not_fuzzy`
the same way — both consistency checks are pinned in the
tests.

The `levenshtein` scorer is the edit-distance cousin of `fuzzy`,
for output that should be close to an expected string where the
cost of being wrong is counted in edits, not in matching blocks —
a code snippet with a one-character typo, a command with a
misspelled flag, a short answer where a single wrong letter
should hurt more than it would in a paragraph. Similarity is
`1 - distance / max_len`, where `distance` is the Levenshtein
edit distance (insertions, deletions, substitutions) and
`max_len` is the longer of the two stripped strings, so the same
one-character typo costs 1/5 of a five-letter answer but only
1/11 of an eleven-letter one. The case passes when the similarity
reaches `threshold` (default 0.8, must be in [0, 1]). It gives
partial credit like `fuzzy`: the score is the similarity itself,
so a near miss still earns most of its weight. An exact match is
a similarity of 1.0; two empty strings match at 1.0, and an empty
string against a non-empty one scores 0.0. The detail names the
distance and the similarity, e.g. `levenshtein distance 1,
similarity 0.91 >= threshold 0.80`.

The `not_levenshtein` scorer is the not-levenshtein
counterpart of `levenshtein`: where that scorer checks that
the whole output is close enough to an expected string by
edit distance, `not_levenshtein` checks that it is not — an
agent that has to write a fresh code snippet that must not be
a one-character edit of a forbidden one, a command that must
differ from a canned command by more than a misspelled flag, a
short answer that must not be within a letter or two of a
leaked one. It delegates to `levenshtein` and negates it:
similarity is `1 - distance / max_len`, where `distance` is
the Levenshtein edit distance and `max_len` is the longer of
the two stripped strings, like `levenshtein`, and the case
passes when the similarity falls below `threshold` (default
0.8, must be in [0, 1]). It accepts an optional
`"ignore_case": true`, case-folding both the expected string
and the output like `levenshtein`. The score complements
`levenshtein` on the same output: `1` minus the similarity,
so a wholly dissimilar output scores 1.0, one that nearly
reaches the threshold still passes but earns little, and an
exact match fails at 0.0. A `threshold` of 0 fails every
output, because every similarity reaches it, and an empty
`expected` fails only an empty output, the one string close
to it. A missing `expected`, a non-numeric `threshold`, a
`threshold` outside [0, 1], or a non-boolean `ignore_case`
is a scorer error. The pass verdict negates `levenshtein`
and the score complements it, and against the string at a
JSON path it agrees with `json_path_not_levenshtein` the
same way — both consistency checks are pinned in the tests.

The `starts_with` scorer is for output that must open with a fixed
lead-in — an answer that has to start with "The answer is", a JSON
blob that has to start with `{"status"`, a greeting that has to
start with "Hello". It compares the stripped output against the
stripped prefix, so leading whitespace in the output does not fail
the case. It gives partial credit like `fuzzy`: the score is the
fraction of the prefix the output matches from the start, so an
output that gets the first few words right still earns part of its
weight. An empty `prefix` passes vacuously: every string starts
with it.

The `not_starts_with` scorer is the not-starts-with counterpart
of `starts_with`: where that scorer checks that the whole output
opens with a fixed lead-in, `not_starts_with` checks that it
does not — an agent that has to answer without opening with
"Sorry", a status line that must not lead with "error:", a
summary that must not begin with a boilerplate term. It
delegates to `starts_with` and negates it: the stripped output
is compared against the stripped prefix, so leading whitespace
in the output does not hide a forbidden lead-in. It accepts an
optional `"ignore_case": true`, case-folding both the prefix
and the output like `starts_with`. The score complements
`starts_with` on the same output: `1` minus the fraction of
the prefix the output matches from the start, so an output
that shares no opening characters scores 1.0, one that nearly
opens with the forbidden prefix still passes but earns little,
and one that does open with it fails at 0.0. An empty (or
whitespace-only) prefix fails, because every string starts
with it, so no string can avoid it. A missing `prefix` or a
non-boolean `ignore_case` is a scorer error. The pass verdict
negates `starts_with` and the score complements it, and
against the string at a JSON path it agrees with
`json_path_not_starts_with` the same way — both consistency
checks are pinned in the tests.

The `starts_with_any` scorer is the any-of counterpart of
`starts_with`: where that scorer checks that the whole output
opens with one fixed lead-in, `starts_with_any` checks that it
opens with any of a few accepted lead-ins — an answer that may
begin "The answer is" or "Answer:", a greeting that may open
"Hello" or "Hi", a status line that may lead with "ok:" or
"done:". It delegates to `starts_with` for each prefix, so
surrounding whitespace is ignored on both sides, like
`starts_with`, and an empty (or whitespace-only) prefix in the
list passes vacuously, because every string starts with it.
An empty `prefixes` list fails, because no listed prefix can
match, like `contains_any` on an empty list. It gives partial
credit like `starts_with`: the score is the best prefix match
fraction, the largest fraction of a listed prefix the output
matches from the start, so an output that nearly opens with
one of the accepted lead-ins still earns part of its weight,
and a case only counts as passed when some prefix matches in
full. It accepts an optional `"ignore_case": true`,
case-folding both the prefixes and the output like
`starts_with`; the detail still shows the prefixes as written
in the spec. A missing or non-list `prefixes`, a non-string
entry, or a non-boolean `ignore_case` is a scorer error, so a
suite that passes a number where a prefix belongs is rejected
instead of silently matching its string form. On a single
prefix it agrees with `starts_with`, verdict and
partial-credit score, and where the whole output equals a
listed prefix it also agrees with `one_of` on the same list,
while an output that merely opens with a listed prefix passes
here and fails `one_of` — both consistency checks are pinned
in the tests.

The `not_starts_with_any` scorer is the not-any-of
counterpart of `starts_with_any`: where that scorer checks
that the output opens with any of a few accepted lead-ins,
`not_starts_with_any` checks that it opens with none of a
few forbidden ones — an agent that must not open with
"Sorry" or "As an AI", a status line that must not lead
with "error:" or "failed:", a summary that must not begin
with boilerplate. It delegates to `starts_with_any` and
negates it, so surrounding whitespace is ignored on both
sides, like `starts_with_any`, and leading whitespace does
not hide a forbidden lead-in. An empty `prefixes` list
passes, because it forbids nothing; an empty (or
whitespace-only) prefix in the list fails, because every
string starts with it. The score complements
`starts_with_any`: `1` minus the best prefix match
fraction, so an output sharing no opening characters with
any listed prefix scores 1.0, one that nearly opens with a
forbidden prefix still passes but earns little, and one
that does open with a listed prefix fails at 0.0. It
accepts an optional `"ignore_case": true`, case-folding
both the prefixes and the output like `starts_with_any`;
the detail still shows the prefixes as written in the
spec. A missing or non-list `prefixes`, a non-string
entry, or a non-boolean `ignore_case` is a scorer error.
The pass verdict negates `starts_with_any` and the score
complements it, and on a single prefix it agrees with
`not_starts_with` — both consistency checks are pinned in
the tests.

The `ends_with` scorer is the mirror of `starts_with`, for output
that must close with a fixed sign-off — an answer that has to end
with "is 42", a JSON blob that has to end with `}`, a closing line
that has to end with "Thank you". It compares the stripped output
against the stripped suffix, so trailing whitespace in the output
does not fail the case. It gives partial credit like `fuzzy`: the
score is the fraction of the suffix the output matches from the
end, so an output that gets the last few words right still earns
part of its weight. An empty `suffix` passes vacuously: every
string ends with it.

The `not_ends_with` scorer is the not-ends-with counterpart
of `ends_with`: where that scorer checks that the whole output
closes with a fixed sign-off, `not_ends_with` checks that it
does not — an agent that has to answer without trailing off
with "etc.", a status line that must not close with ": error",
a summary that must not end with a boilerplate term. It
delegates to `ends_with` and negates it: the stripped output
is compared against the stripped suffix, so trailing
whitespace in the output does not hide a forbidden sign-off.
It accepts an optional `"ignore_case": true`, case-folding
both the suffix and the output like `ends_with`. The score
complements `ends_with` on the same output: `1` minus the
fraction of the suffix the output matches from the end, so an
output that shares no closing characters scores 1.0, one that
nearly closes with the forbidden suffix still passes but
earns little, and one that does close with it fails at 0.0.
An empty (or whitespace-only) suffix fails, because every
string ends with it, so no string can avoid it. A missing
`suffix` or a non-boolean `ignore_case` is a scorer error.
The pass verdict negates `ends_with` and the score
complements it, and against the string at a JSON path it
agrees with `json_path_not_ends_with` the same way — both
consistency checks are pinned in the tests.

The `ends_with_any` scorer is the any-of counterpart of
`ends_with` and the mirror of `starts_with_any`: where that
scorer checks that the whole output closes with one fixed
sign-off, `ends_with_any` checks that it closes with any of a
few accepted sign-offs — an answer that may end "is 42" or
"Thank you", a farewell that may close "goodbye" or "bye", a
status line that may end ": ok" or ": done". It delegates to
`ends_with` for each suffix, so surrounding whitespace is
ignored on both sides, like `ends_with`, and an empty (or
whitespace-only) suffix in the list passes vacuously, because
every string ends with it. An empty `suffixes` list fails,
because no listed suffix can match, like `contains_any` on an
empty list. It gives partial credit like `ends_with`: the
score is the best suffix match fraction, the largest fraction
of a listed suffix the output matches from the end, so an
output that nearly closes with one of the accepted sign-offs
still earns part of its weight, and a case only counts as
passed when some suffix matches in full. It accepts an
optional `"ignore_case": true`, case-folding both the
suffixes and the output like `ends_with`; the detail still
shows the suffixes as written in the spec. A missing or
non-list `suffixes`, a non-string entry, or a non-boolean
`ignore_case` is a scorer error, so a suite that passes a
number where a suffix belongs is rejected instead of silently
matching its string form. On a single suffix it agrees with
`ends_with`, verdict and partial-credit score, and where the
whole output equals a listed suffix it also agrees with
`one_of` on the same list, while an output that merely closes
with a listed suffix passes here and fails `one_of` — both
consistency checks are pinned in the tests.

The `not_ends_with_any` scorer is the not-any-of
counterpart of `ends_with_any` and the mirror of
`not_starts_with_any`: where `ends_with_any` checks that
the output closes with any of a few accepted sign-offs,
`not_ends_with_any` checks that it closes with none of a
few forbidden ones — an agent that must not trail off
with "etc." or "and so on", a status line that must not
end ": error" or ": failed", a summary that must not
finish with boilerplate. It delegates to `ends_with_any`
and negates it, so surrounding whitespace is ignored on
both sides, like `ends_with_any`, and trailing whitespace
does not hide a forbidden sign-off. An empty `suffixes`
list passes, because it forbids nothing; an empty (or
whitespace-only) suffix in the list fails, because every
string ends with it. The score complements
`ends_with_any`: `1` minus the best suffix match
fraction, so an output sharing no closing characters with
any listed suffix scores 1.0, one that nearly closes with
a forbidden suffix still passes but earns little, and one
that does close with a listed suffix fails at 0.0. It
accepts an optional `"ignore_case": true`, case-folding
both the suffixes and the output like `ends_with_any`;
the detail still shows the suffixes as written in the
spec. A missing or non-list `suffixes`, a non-string
entry, or a non-boolean `ignore_case` is a scorer error.
The pass verdict negates `ends_with_any` and the score
complements it, and on a single suffix it agrees with
`not_ends_with` — both consistency checks are pinned in
the tests.

The `one_of` scorer is for output that must be one of a fixed set
of allowed values — a classification answer that has to be "yes",
"no", or "maybe", a verdict from a fixed vocabulary, a choice from
a menu. It passes when the stripped output equals one of the listed
`values`, whole-output equality like `exact`, not containment: "yes
please" is not "yes". It is all-or-nothing like `exact`: 1.0 on a
pass, 0.0 on a fail. It accepts an optional `"ignore_case": true`,
which case-folds both the values and the output before comparing.
A missing `values`, a non-list `values`, or an empty list is a
scorer error: a set of allowed values with nothing in it can never
pass, so the suite is wrong, not the agent.

The `not_one_of` scorer is the not-one-of counterpart of
`one_of`: where that scorer checks that the whole output equals
any of a listed set, `not_one_of` checks that it equals none of
them — an agent that must not answer with a forbidden label, a
verdict outside a banned vocabulary, a choice off a denylist. It
delegates to `one_of` and negates it: the output is stripped
before comparing, like `one_of` and `exact`, so surrounding
whitespace does not hide a forbidden value, and it is
whole-output equality, not containment, so "failed please" is
not "failed". It is all-or-nothing like `one_of`: 1.0 when the
output is none of the listed values, 0.0 otherwise. An empty
`values` list passes vacuously, like `not_contains` and
`json_path_not_one_of`: there is nothing forbidden to equal. It
accepts an optional `"ignore_case": true`, case-folding both the
values and the output like `one_of`. A missing or non-list
`values`, or a non-boolean `ignore_case`, is a scorer error.
The pass verdict negates `one_of` and the score complements it,
and against the string at a JSON path it agrees with
`json_path_not_one_of` the same way — both consistency checks
are pinned in the tests.

The `not_contains` scorer is the mirror of `contains_all`, for
output that must not contain certain phrases — an answer that must
not say "as an AI", a reply that must not apologise, a summary that
must not leak a forbidden token. It passes when none of the listed
substrings appears in the output. It gives partial credit like
`contains_all`: the score is the fraction of listed substrings that
are absent, so an output that slips in one of four forbidden phrases
still earns most of its weight. An empty `substrings` list passes
vacuously: there is nothing forbidden to find.

The `not_contains_all` scorer is the not-all counterpart of
`contains_all` on the bare output, mirroring
`json_path_not_contains_all` on the whole output: where
`contains_all` checks that every listed substring appears,
this one checks that they do not all appear — an answer that
must not recite every item on a list, a summary that must not
combine every forbidden phrase, a reply that must leave at
least one topic out. It is weaker than `not_contains`, which
requires every listed substring to be absent: here an output
naming some but not all of them still passes, with a full
score. The substrings match anywhere in the output, like
`contains_all`, and an empty substring is present in every
output. An empty `substrings` list fails, because
`contains_all` passes it vacuously: there is no listed
substring the output can be missing. The score is
all-or-nothing: 1.0 when at least one listed substring is
missing, 0.0 when every one is present, with no partial
credit mirroring the fraction `contains_all` found. A
non-string substring is a scorer error, like
`json_path_not_contains_all` (where `contains_all` would
coerce it to a string), checked over the whole list up front,
so a bad element is an error even when an earlier substring
is already missing. It accepts an optional
`"ignore_case": true`, case-folding both the substrings and
the output like `contains_all`. A missing `substrings`, a
non-list `substrings`, or a non-boolean `ignore_case` is a
scorer error. The pass verdict negates `contains_all` on the
same substrings (empty list included), a single substring
negates `contains`, and against the string at a JSON path it
agrees with `json_path_not_contains_all` — those consistency
checks are pinned in the tests.

The `not_contains_any` scorer is the not-any counterpart of
`contains_any` on the bare output, mirroring
`json_path_not_contains_any` on the whole output: where
`contains_any` checks that at least one listed substring
appears, this one checks that none of them does — an answer
that must not mention any of a set of forbidden terms, a
status message that must not name any failure outcome, a
reply that must avoid every listed topic. It reaches the same
verdict as `not_contains` but is all-or-nothing where that
scorer gives partial credit for the fraction absent: here a
single listed substring present scores 0.0, however many
others are absent. The substrings match anywhere in the
output, like `contains_any`, and an empty substring is present
in every output. An empty `substrings` list passes, because
`contains_any` fails it: no listed substring can be present,
so none of them is. The score is all-or-nothing,
complementing `contains_any`: 1.0 when no listed substring is
present, 0.0 when at least one is. A non-string substring is
a scorer error, like `json_path_not_contains_any` (where
`contains_any` would coerce it to a string), checked over the
whole list up front, so a bad element is an error even when
an earlier substring is already present. It accepts an
optional `"ignore_case": true`, case-folding both the
substrings and the output like `contains_any`. A missing
`substrings`, a non-list `substrings`, or a non-boolean
`ignore_case` is a scorer error. The pass verdict negates
`contains_any` on the same substrings (empty list included)
and the score complements it, a single substring negates
`contains`, and against the string at a JSON path it agrees
with `json_path_not_contains_any` — those consistency checks
are pinned in the tests.

The `keyword_order` scorer is the ordered counterpart of
`contains_all`, for output that must name things in sequence — a
procedure that has to name its steps in order ("gather", "verify",
"submit"), a summary that has to cover topics in order, a reply that
must not jump to the conclusion before the reasoning. It passes when
every listed keyword appears in the output in the given order, each
after the previous one ends, so a repeated keyword needs a second
occurrence to satisfy a second slot. It gives partial credit like
`contains_all`: the score is the fraction of keywords found in
order, counting the longest ordered prefix, so an output that gets
the first two of three steps in sequence still earns most of its
weight. An empty `keywords` list passes vacuously: there is nothing
required to be present. It accepts an optional `"ignore_case":
true`, which case-folds both the keywords and the output before
comparing. A missing `keywords`, a non-list `keywords`, or a
non-boolean `ignore_case` is a scorer error. When the keywords
appear in order it agrees exactly with `contains_all`, and an
output with every keyword present but out of sequence passes
`contains_all` and fails `keyword_order` — both consistency checks
are pinned in the tests.

The `not_keyword_order` scorer is the not-in-order counterpart
of `keyword_order` on the bare output: where `keyword_order`
checks that every listed keyword appears in the given order,
this one checks that they do not — a reply that must not
recite a procedure in sequence, a summary that must not cover
topics in a set order, an answer that must leave at least one
step out or name them out of sequence. It is all-or-nothing
where `keyword_order` gives partial credit for the longest
ordered prefix: here an output that gets every keyword in
order scores 0.0, and one that misses or misorders any of
them scores 1.0, however long the ordered prefix was. Each
keyword must appear after the previous one ends, like
`keyword_order`, so a repeated keyword needs a second
occurrence, and an empty keyword is present at every
position. An empty `keywords` list fails, because
`keyword_order` passes it vacuously: there is no listed
keyword the output can be missing or misordering. The score
is all-or-nothing, complementing `keyword_order`: 1.0 when
the keywords do not all appear in order, 0.0 when they do. A
non-string keyword is a scorer error (where `keyword_order`
would coerce it to a string), checked over the whole list up
front, so a bad element is an error even when an earlier
keyword is already missing or out of order. It accepts an
optional `"ignore_case": true`, case-folding both the
keywords and the output like `keyword_order`. A missing
`keywords`, a non-list `keywords`, or a non-boolean
`ignore_case` is a scorer error. The pass verdict negates
`keyword_order` on the same keywords (empty list included),
and a single keyword negates `contains` — those consistency
checks are pinned in the tests.

The `count` scorer is for output that must mention something a
bounded number of times — an answer that has to name a term at
least twice, a list that has to have at least three items, a reply
that must not repeat a phrase more than once. It passes when the
output contains the `substring` at least `min` times and at most
`max` times; at least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 2}` only sets a floor and
`{"max": 1}` only sets a ceiling. Occurrences are counted
non-overlapping (`str.count`), so `"aaa"` contains `"aa"` once, not
twice. It gives partial credit like `length`: below the minimum the
score is `n / min` (0 when the substring never appears), above the
maximum it falls linearly to 0 at twice the maximum, so an output
just outside the range still earns most of its weight and one wildly
outside earns nothing; a maximum of 0 gives no partial credit above
it, so any occurrence scores 0.0. A missing `substring`, an empty
one, a non-string one, a non-integer or negative bound, `min`
above `max`, or neither bound given is a scorer error. It accepts
an optional `"ignore_case": true` like the other string scorers.

The `not_count` scorer is the outside-the-bounds counterpart
of `count` on the bare output: where `count` checks that the
output contains the `substring` at least `min` times and at
most `max` times, this one checks that it does not — an answer
that must not settle into repeating a term a set number of
times, a reply that either barely mentions a phrase or leans
on it heavily, a list that must come in under or over a size
band rather than inside it. Occurrences are counted
non-overlapping (`str.count`), like `count`, so `"aaa"`
contains `"aa"` once, not twice, and a missing bound is
unbounded on that side, so `{"min": 2}` passes only below two
occurrences and `{"max": 1}` passes only above one. A `min`
of 0 always fails, because `count` passes it for every
output: no count can fall below zero. The score is
all-or-nothing, complementing `count`: 1.0 when the count
falls outside the band, 0.0 when it falls inside, where
`count` gives partial credit on the approach to the band. A
missing `substring`, an empty one, a non-string one, a
non-integer or negative bound, `min` above `max`, or neither
bound given is a scorer error. It accepts an optional
`"ignore_case": true`, case-folding both the substring and
the output like `count`; a non-boolean `ignore_case` is a
scorer error. The pass verdict negates `count` on the same
substring and bounds — that consistency check is pinned in
the tests.

The `regex_count` scorer is the regex counterpart of `count`: it
passes when a regex matches a bounded number of times — an answer
that has to cite a date at least twice, a numbered list that has to
have at least three items, a reply that must not repeat a
boilerplate phrase more than once. It passes when the pattern
matches at least `min` times and at most `max` times; at least one
bound is required, and a missing bound is unbounded on that side,
so `{"min": 2}` only sets a floor and `{"max": 1}` only sets a
ceiling. Matches are counted non-overlapping (`re.finditer`
advances past each match, so `"aa"` matches once in `"aaa"`, not
twice), and a pattern with capturing groups still counts matches,
not groups, so `(ab)+` matches `"abab"` once. It gives partial
credit like `count`: below the minimum the score is `n / min` (0
when the pattern never matches), above the maximum it falls
linearly to 0 at twice the maximum, so an output just outside the
range still earns most of its weight and one wildly outside earns
nothing; a maximum of 0 gives no partial credit above it, so any
match scores 0.0. A missing `pattern`, a non-string one, an
invalid regex, a non-integer or negative bound, `min` above
`max`, or neither bound given is a scorer error. It accepts an
optional `"ignore_case": true`, matching with `re.IGNORECASE` like
`regex` and `contains_regex`.

The `not_regex_count` scorer is the outside-the-bounds
counterpart of `regex_count` on the bare output: where
`regex_count` checks that the pattern matches at least `min`
times and at most `max` times, this one checks that it does
not — an answer that must not cite a set number of dates, a
reply that either barely numbers its items or numbers far too
many, a summary that must come in under or over a match-count
band rather than inside it. Matches are counted
non-overlapping (`re.finditer` advances past each match), like
`regex_count`, so `"aa"` matches once in `"aaa"`, not twice, a
pattern with capturing groups still counts matches, not
groups, and an empty pattern matches at every position. A
missing bound is unbounded on that side, so `{"min": 2}`
passes only below two matches and `{"max": 1}` passes only
above one. A `min` of 0 always fails, because `regex_count`
passes it for every output: no match count can fall below
zero. The score is all-or-nothing, complementing
`regex_count`: 1.0 when the match count falls outside the
band, 0.0 when it falls inside, where `regex_count` gives
partial credit on the approach to the band. A missing
`pattern`, a non-string one, an invalid regex, a non-integer
or negative bound, `min` above `max`, or neither bound given
is a scorer error. It accepts an optional `"ignore_case":
true`, matching with `re.IGNORECASE` like `regex_count`; a
non-boolean `ignore_case` is a scorer error. The pass verdict
negates `regex_count` on the same pattern and bounds — that
consistency check is pinned in the tests.

The `regex_any` scorer is the regex counterpart of `contains_any`:
where that scorer requires one of several literal substrings to
appear, this one requires one of several patterns to match anywhere
in the output — an answer that may give a date as `2027-01-09` or
as `Jan 9`, a verdict that may be `yes` or `no`, a code snippet that
may use either of two spellings. It passes when at least one listed
pattern matches, so a single pattern is the same check as `regex`.
It is all-or-nothing like `contains_any`: 1.0 on a match, 0.0
otherwise, and an empty `patterns` list fails, because no listed
pattern can match. Every pattern is compiled up front, so an
invalid regex is a scorer error even when an earlier pattern
already matched, and a non-string pattern is one too, like
`contains_regex`. It accepts an optional `"ignore_case": true`,
matching with `re.IGNORECASE` like `regex`, `contains_regex`, and
`regex_count`. A missing `patterns`, a non-list `patterns`, or a
non-boolean `ignore_case` is a scorer error. The same output
scored the same way agrees with `contains_any` when the patterns
are literal substrings, and with `regex` on a single pattern —
both consistency checks are pinned in the tests.

The `regex_all` scorer is the regex counterpart of `contains_all`:
where that scorer requires every listed literal substring to
appear, this one requires every listed pattern to match anywhere
in the output — an answer that has to give both a date and a
verdict, a code snippet that has to use a required import and a
required call, a reply that must name a term and cite a number. It
passes when every listed pattern matches, so a single pattern is
the same check as `regex`. It gives partial credit like
`contains_all`: the score is the fraction of listed patterns that
matched, so an output that matches two of three patterns still
earns most of its weight, and an empty `patterns` list passes
vacuously, because there is nothing required to be present. Every
pattern is compiled up front, so an invalid regex is a scorer
error even when an earlier pattern already failed to match, and a
non-string pattern is one too, like `contains_regex`. It accepts
an optional `"ignore_case": true`, matching with `re.IGNORECASE`
like `regex`, `contains_regex`, and `regex_count`. A missing
`patterns`, a non-list `patterns`, or a non-boolean `ignore_case`
is a scorer error. The same output scored the same way agrees with
`contains_all` when the patterns are literal substrings, and with
`regex` on a single pattern — both consistency checks are pinned in
the tests.

The `not_regex` scorer is the bare not-regex counterpart of
`regex`, mirroring `json_path_not_regex` on the whole output:
where `regex` checks that a pattern matches, this one checks
that none of several patterns does — an answer that must not
look like an error code, a status that must not read `fail` or
`error`, a summary that must not contain a forbidden token
shape. The patterns match anywhere in the output, like
`regex_all`, so `^USR-\d+$` anchors the whole output while
`\d+` only needs digits somewhere in it, and an empty pattern
matches everywhere, so it always fails. It gives partial credit
like `not_contains`: the score is the fraction of listed
patterns that did not match, so an output that trips one of
four forbidden patterns still earns most of its weight, and a
case only counts as passed when no listed pattern matched
(score 1.0). An empty `patterns` list passes vacuously, like
`regex_all` and `not_contains`: there is nothing forbidden to
find. Every pattern is compiled up front, so an invalid regex
is a scorer error even when an earlier pattern already matched,
and a non-string pattern is one too, like `contains_regex`. It
accepts an optional `"ignore_case": true`, matching with
`re.IGNORECASE` like `regex`. A missing `patterns`, a non-list
`patterns`, or a non-boolean `ignore_case` is a scorer error.
The pass verdict negates `regex_any` on the same patterns
(empty list included), the score complements `regex_all`, a
single pattern negates `regex`, and against the string at a
JSON path it agrees with `json_path_not_regex` — those
consistency checks are pinned in the tests.

The `not_regex_all` scorer is the not-all counterpart of
`regex_all` on the bare output, mirroring
`json_path_not_regex_all` on the whole output: where
`regex_all` checks that every listed pattern matches, this one
checks that they do not all match — an answer that must not
combine every forbidden shape, a summary that must not carry
both a date and a verdict pattern, a reply that must not use
both a required import and a required call. It is weaker than
`not_regex`, which requires none of the listed patterns to
match and gives partial credit for the fraction not matched:
here an output matching some but not all of them still passes,
with a full score. The patterns match anywhere in the output,
like `regex_all`, so `^USR-\d+$` anchors the whole output
while `\d+` only needs digits somewhere in it, and an empty
pattern matches everywhere. An empty `patterns` list fails,
because `regex_all` passes it vacuously: there is no listed
pattern the output can fail to match. The score is
all-or-nothing: 1.0 when at least one listed pattern does not
match, 0.0 when every one does, with no partial credit
mirroring the fraction `regex_all` matched. Every pattern is
compiled up front, so an invalid regex is a scorer error even
when an earlier pattern already failed to match, and a
non-string pattern is one too, like `contains_regex`. It
accepts an optional `"ignore_case": true`, matching with
`re.IGNORECASE` like `regex`. A missing `patterns`, a non-list
`patterns`, or a non-boolean `ignore_case` is a scorer error.
The pass verdict negates `regex_all` on the same patterns
(empty list included), a single pattern negates `regex`, and
against the string at a JSON path it agrees with
`json_path_not_regex_all` — those consistency checks are
pinned in the tests.

The `not_regex_any` scorer is the not-any counterpart of
`regex_any` on the bare output, mirroring
`json_path_not_regex_any` on the whole output: where
`regex_any` checks that at least one listed pattern matches,
this one checks that none of them does — an answer that must
not carry any forbidden shape, a status that must not read
as an error code or a retry marker, a summary that must not
cite a date or a verdict pattern. It is stricter than
`not_regex_all`, which only requires that not every pattern
matches: here an output matching even one of them fails,
with a zero score. The patterns match anywhere in the
output, like `regex_any`, so `^USR-\d+$` anchors the whole
output while `\d+` only needs digits somewhere in it, and
an empty pattern matches everywhere. An empty `patterns`
list passes vacuously, because `regex_any` fails it: there
is no listed pattern the output can match. The score is
all-or-nothing: 1.0 when no listed pattern matches, 0.0
when at least one does, with no partial credit for the
fraction not matched the way `not_regex` gives. Every
pattern is compiled up front, so an invalid regex is a
scorer error even when an earlier pattern already matched,
and a non-string pattern is one too, like `contains_regex`.
It accepts an optional `"ignore_case": true`, matching with
`re.IGNORECASE` like `regex`. A missing `patterns`, a
non-list `patterns`, or a non-boolean `ignore_case` is a
scorer error. The pass verdict negates `regex_any` on the
same patterns (empty list included) and the score
complements it, a single pattern negates `regex`, and
against the string at a JSON path it agrees with
`json_path_not_regex_any` — those consistency checks are
pinned in the tests.

The `word_count` scorer is the word-count counterpart of `length`
with `"unit": "words"`: it passes when the output has a bounded
number of words — an answer that has to be at least a paragraph, a
summary that has to fit in a tweet, a reply that must not ramble.
Words are the whitespace-separated tokens of the stripped output,
the same word count `length` uses, so punctuation stays attached
to its word and runs of whitespace count as one separator. It
passes when the count falls in `[min, max]`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 10}` only sets a floor and `{"max": 50}` only sets a
ceiling. It gives partial credit like `count`: below the minimum
the score is `n / min` (0 when the output has no words), above the
maximum it falls linearly to 0 at twice the maximum, so an output
just outside the range still earns most of its weight and one
wildly outside earns nothing; a maximum of 0 gives no partial
credit above it, so any word scores 0.0. Case is irrelevant to
counting words, so there is no `"ignore_case"` option. A
non-integer or negative bound, `min` above `max`, or neither bound
given is a scorer error.

The `not_word_count` scorer is the outside-the-bounds
counterpart of `word_count`: where that scorer checks that the
output has a bounded number of words, this one checks that it
does not — an answer that must come in either terse or
thorough rather than mid-length, a summary that must not
settle into a set word-count band, a reply that must fall
under or over a word range rather than inside it. Words are
counted the same way `word_count` counts them: the
whitespace-separated tokens of the stripped output, so
punctuation stays attached to its word and runs of whitespace
count as one separator. It passes when the count falls below
`min` or above `max`; at least one bound is required, and a
missing bound is unbounded on that side, so `{"min": 10}`
passes only below ten words and `{"max": 50}` passes only
above fifty. A `min` of 0 always fails, because `word_count`
passes it for every output: no word count can fall below
zero. The score is all-or-nothing, complementing
`word_count`: 1.0 when the count falls outside the band, 0.0
when it falls inside, where `word_count` gives partial
credit on the approach to the band. Case is irrelevant to
counting words, so there is no `"ignore_case"` option, like
`word_count`. A non-integer or negative bound, `min` above
`max`, or neither bound given is a scorer error. The pass
verdict negates `word_count` on the same bounds, and the same
bounds agree with `not_length` with `"unit": "words"` — both
consistency checks are pinned in the tests.

The `unique_words` scorer is the vocabulary counterpart of
`word_count`: it passes when the output has a bounded number of
distinct words — an answer that has to use at least five different
terms, a summary that must not repeat the same word over and over,
a reply that must stay lexically varied. Words are the
whitespace-separated tokens of the stripped output, and
distinctness is by exact token, so `"hello,"` and `"hello"` are
different words. It passes when the distinct count falls in `[min,
max]`; at least one bound is required, and a missing bound is
unbounded on that side. It gives partial credit like `count`, and
a maximum of 0 gives no partial credit above it, so any word
scores 0.0. It accepts an optional `"ignore_case": true`, which
case-folds words before deduping, so `"The"` and `"the"` count as
one word. A non-integer or negative bound, `min` above `max`, or
neither bound given is a scorer error, and a non-boolean
`ignore_case` is one too.

The `not_unique_words` scorer is the outside-the-bounds
counterpart of `unique_words`: where that scorer checks that
the output has a bounded number of distinct words, this one
checks that it does not — an answer that must stay either
terse in vocabulary or richly varied rather than settle into
a set band, a summary that must not use a middling number of
different terms, a reply that must fall under or over a
distinct-word range rather than inside it. Words are counted
the same way `unique_words` counts them: the
whitespace-separated tokens of the stripped output,
distinctness by exact token, so `"hello,"` and `"hello"` are
different words and repeats count once. It passes when the
distinct count falls below `min` or above `max`; at least
one bound is required, and a missing bound is unbounded on
that side, so `{"min": 5}` passes only below five distinct
words and `{"max": 20}` passes only above twenty. A `min` of
0 always fails, because `unique_words` passes it for every
output: no distinct word count can fall below zero. The
score is all-or-nothing, complementing `unique_words`: 1.0
when the count falls outside the band, 0.0 when it falls
inside, where `unique_words` gives partial credit on the
approach to the band. It accepts an optional
`"ignore_case": true`, which case-folds words before
deduping like `unique_words`, so `"The"` and `"the"` count
as one word. A non-integer or negative bound, `min` above
`max`, neither bound given, or a non-boolean `ignore_case`
is a scorer error. The pass verdict negates `unique_words`
on the same bounds (and the same `ignore_case`) — that
consistency check is pinned in the tests.

The `sentence_count` scorer is the sentence-count counterpart of
`word_count`: it passes when the output has a bounded number of
sentences — an answer that has to be at least two sentences, a
summary that has to fit in one sentence, a reply that must not
ramble on for a paragraph. Sentences are the non-empty segments
of the stripped output split on runs of terminal punctuation
(`.`, `!`, `?`), so an unterminated trailing sentence still
counts — `"Hello world"` is one sentence, `"Hello. World."` is
two — and repeated punctuation (`"Wait... Really?"`) is one
terminator, not three. The split is deliberately naive: it knows
nothing about abbreviations, so `"Mr. Smith went home."` counts
as two sentences. It passes when the sentence count falls in
`[min, max]`; at least one bound is required, and a missing bound
is unbounded on that side. It gives partial credit like `count`,
and a maximum of 0 gives no partial credit above it, so any
sentence scores 0.0. Case is irrelevant to counting sentences,
so there is no `"ignore_case"` option. A non-integer or negative
bound, `min` above `max`, or neither bound given is a scorer
error.


The `not_sentence_count` scorer is the outside-the-bounds
counterpart of `sentence_count`: where that scorer checks that
the output has a bounded number of sentences, this one checks
that it does not — an answer that must come in either a single
sentence or a fuller explanation rather than a set
sentence-count band, a summary that must not settle into a
middling number of sentences, a reply that must fall under or
over a sentence range rather than inside it. Sentences are
counted the same way `sentence_count` counts them: the
non-empty segments of the stripped output split on runs of
terminal punctuation (`.`, `!`, `?`), so an unterminated
trailing sentence still counts — `"Hello world"` is one
sentence, `"Hello. World."` is two — and repeated punctuation
(`"Wait... Really?"`) is one terminator, not three. The split
is deliberately naive: it knows nothing about abbreviations,
so `"Mr. Smith went home."` counts as two sentences. It
passes when the sentence count falls below `min` or above
`max`; at least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 2}` passes only below two
sentences and `{"max": 5}` passes only above five. A `min` of
0 always fails, because `sentence_count` passes it for every
output: no sentence count can fall below zero. The score is
all-or-nothing, complementing `sentence_count`: 1.0 when the
count falls outside the band, 0.0 when it falls inside, where
`sentence_count` gives partial credit on the approach to the
band. Case is irrelevant to counting sentences, so there is
no `"ignore_case"` option, like `sentence_count`. A
non-integer or negative bound, `min` above `max`, or neither
bound given is a scorer error. The pass verdict negates
`sentence_count` on the same bounds — that consistency check
is pinned in the tests.

The `keyword_density` scorer is the density counterpart of
`word_count`: it passes when the output's keyword density falls in
`[min, max]` — an answer that has to name a term in about one word
in ten, a summary that must not stuff a keyword, a reply that must
stay on topic without repeating the same word. Density is keyword
occurrences divided by total words, where words are the
whitespace-separated tokens of the stripped output, the same word
count `length` uses with `"unit": "words"`, and an occurrence is a
token that equals one of the keywords exactly, so `"step,"` is not
`"step"` and `"stepping"` is not `"step"`. It passes when the
density falls in `[min, max]`; at least one bound is required, and
a missing bound is unbounded on that side, so `{"min": 0.02}` only
sets a floor and `{"max": 0.10}` only sets a ceiling, and bounds
must lie in [0, 1] because a density is a fraction of the output's
words. It gives partial credit like `count`: below the minimum the
score is `density / min` (0 when no keyword appears), above the
maximum it falls linearly to 0 at twice the maximum, so an output
just outside the range still earns most of its weight and one
wildly outside earns nothing; a maximum of 0 gives no partial
credit above it, so any keyword occurrence scores 0.0. An output
with no words has no density to measure: it scores 0.0 unless the
minimum is 0 (or there is no minimum), in which case a density of
0 is in range and it passes. It accepts an optional
`"ignore_case": true`, which case-folds words and keywords before
comparing, so `"Step"` matches `"step"`. An empty or missing
`keywords` list, a non-string or multi-word keyword, a
non-numeric bound, a bound outside [0, 1], `min` above `max`, or
neither bound given is a scorer error, and a non-boolean
`ignore_case` is one too.

The `not_keyword_density` scorer is the outside-the-bounds
counterpart of `keyword_density`: where that scorer checks
that the output's keyword density falls in a bounded range,
this one checks that it does not — an answer that must
either barely name a term or lean on it heavily rather than
settle into a middling density, a summary that must fall
under or over a keyword-density band rather than inside it.
Density is measured the same way `keyword_density` measures
it: keyword occurrences divided by total words, where words
are the whitespace-separated tokens of the stripped output
and an occurrence is a token that equals one of the
keywords exactly, so `"step,"` is not `"step"` and
`"stepping"` is not `"step"`. It passes when the density
falls below `min` or above `max`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 0.02}` passes only below that density and
`{"max": 0.10}` passes only above it, and bounds must lie
in [0, 1] because a density is a fraction of the output's
words. A `min` of 0 with no `max`, or a `max` of 1 with no
`min`, always fails, because `keyword_density` passes it
for every output: no density can fall below zero or above
one. An output with no words has a density of 0 for this
check, so it passes only when that falls below a positive
`min`, negating `keyword_density` there too. The score is
all-or-nothing, complementing `keyword_density`: 1.0 when
the density falls outside the band, 0.0 when it falls
inside, where `keyword_density` gives partial credit on the
approach to the band. It accepts an optional
`"ignore_case": true`, which case-folds words and keywords
before comparing, so `"Step"` matches `"step"`, like
`keyword_density`. An empty or missing `keywords` list, a
non-string or multi-word keyword, a non-numeric bound, a
bound outside [0, 1], `min` above `max`, neither bound
given, or a non-boolean `ignore_case` is a scorer error.
The pass verdict negates `keyword_density` on the same
keywords and bounds — that consistency check is pinned in
the tests.

The `avg_sentence_length` scorer is the average-length counterpart
of `sentence_count`: it passes when the output's average words per
sentence falls in `[min, max]` — an answer whose sentences have to
stay short and punchy, a summary that must not ramble in long
sentences, a reply that must read at a steady pace. Sentences are
split exactly like `sentence_count` (non-empty segments split on
runs of terminal punctuation, so an unterminated trailing sentence
still counts and repeated punctuation is one terminator), and
words are the whitespace-separated tokens of each sentence,
counted the same way `word_count` counts words — so a token glued
to its neighbour by punctuation with no space between them still
counts inside its own sentence (`"one...two"` is two one-word
sentences, not one word in two sentences). The split is
deliberately naive about abbreviations, so `"Mr. Smith went
home."` counts as two sentences — the same limit `sentence_count`
has, inherited unchanged. It passes when the average falls in
`[min, max]`; at least one bound is required, and a missing bound
is unbounded on that side, so `{"min": 8}` only sets a floor and
`{"max": 25}` only sets a ceiling. It gives partial credit like
`count`: below the minimum the score is `avg / min`, above the
maximum it falls linearly to 0 at twice the maximum, so an output
just outside the range still earns most of its weight and one
wildly outside earns nothing; a maximum of 0 gives no partial
credit above it, so any sentence scores 0.0. An output with no
sentences has no average to measure: it scores 0.0 unless the
minimum is 0 (or there is no minimum), in which case an average
of 0 is in range and it passes. Case is irrelevant to counting
words and sentences, so there is no `"ignore_case"` option. A
non-integer or negative bound, `min` above `max`, or neither
bound given is a scorer error.

The `not_avg_sentence_length` scorer is the outside-the-bounds
counterpart of `avg_sentence_length`: where that scorer checks
that the output's average words per sentence falls in a bounded
range, this one checks that it does not — an answer that must
read either in short punches or in long flowing sentences
rather than settle into a middling pace, a summary that must
fall under or over an average-length band rather than inside
it. The average is measured the same way `avg_sentence_length`
measures it: sentences are split exactly like `sentence_count`
(non-empty segments split on runs of terminal punctuation, so
an unterminated trailing sentence still counts and repeated
punctuation is one terminator), and words are the
whitespace-separated tokens of each sentence, counted the same
way `word_count` counts words — so a token glued to its
neighbour by punctuation with no space between them still
counts inside its own sentence (`"one...two"` is two one-word
sentences, not one word in two sentences). The split is
deliberately naive about abbreviations, so `"Mr. Smith went
home."` counts as two sentences — the same limit
`sentence_count` has, inherited unchanged. It passes when the
average falls below `min` or above `max`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 8}` passes only below that average and `{"max": 25}`
passes only above it. A `min` of 0 with no `max` always fails,
because `avg_sentence_length` passes it for every output: no
average can fall below zero. An output with no sentences has
an average of 0 for this check, so it passes only when that
falls below a positive `min`, negating `avg_sentence_length`
there too. The score is all-or-nothing, complementing
`avg_sentence_length`: 1.0 when the average falls outside the
band, 0.0 when it falls inside, where `avg_sentence_length`
gives partial credit on the approach to the band. Case is
irrelevant to counting words and sentences, so there is no
`"ignore_case"` option, like `avg_sentence_length`. A
non-integer or negative bound, `min` above `max`, or neither
bound given is a scorer error. The pass verdict negates
`avg_sentence_length` on the same bounds — that consistency
check is pinned in the tests.

The `sentence_length_variance` scorer is the variance counterpart
of `avg_sentence_length`: where the average says how long the
output's sentences are, the variance says how much their lengths
vary — an answer whose sentences have to stay a steady length, a
summary that must mix short punches with longer ones, a reply that
must not drone on at one fixed length. The variance is the
population variance of the per-sentence word counts (the mean of
the squared deviations from the mean length), so a single sentence
always has a variance of 0 and two sentences of 2 and 4 words have
a variance of 1.0. Sentences are split exactly like
`sentence_count` (non-empty segments split on runs of terminal
punctuation, so an unterminated trailing sentence still counts and
repeated punctuation is one terminator), and words are the
whitespace-separated tokens of each sentence, counted the same way
`word_count` counts words. The split is deliberately naive about
abbreviations, so `"Mr. Smith went home."` counts as two sentences
— the same limit `sentence_count` has, inherited unchanged. It
passes when the variance falls in `[min, max]`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 1}` only sets a floor and `{"max": 4}` only sets a ceiling.
Bounds are non-negative numbers — a variance is a squared word
count, so it can be fractional and is never negative. It gives
partial credit like `count`: below the minimum the score is
`variance / min`, above the maximum it falls linearly to 0 at
twice the maximum, so an output just outside the range still earns
most of its weight and one wildly outside earns nothing; a maximum
of 0 gives no partial credit above it, so any variation in sentence
length scores 0.0. An output with no sentences has no variance to
measure: it scores 0.0 unless the minimum is 0 (or there is no
minimum), in which case a variance of 0 is in range and it passes.
Case is irrelevant to counting words and sentences, so there is no
`"ignore_case"` option. A non-numeric, non-finite, or boolean
bound, a negative bound, `min` above `max`, or neither bound given
is a scorer error. The same output scored the same way agrees with
`avg_sentence_length` on the mean — sentences of 2 and 4 words
average 3.0 and vary by 1.0 — and the two scorers can disagree: an
output whose sentences average 3.5 but vary by 6.25 passes the
average band and fails a tight variance band, so a case that pins
the variance catches uneven pacing where an average case would
pass it — both consistency checks are pinned in the tests.

The `not_sentence_length_variance` scorer is the
outside-the-bounds counterpart of `sentence_length_variance`:
where that scorer checks that the output's sentence-length
variance falls in a bounded range, this one checks that it does
not — an answer whose sentences must read either at a steady
length or with wide swings rather than settle into a middling
spread, a summary that must fall under or over a variance band
rather than inside it. The variance is measured the same way
`sentence_length_variance` measures it: the population variance
of the per-sentence word counts (the mean of the squared
deviations from the mean length), so a single sentence always
has a variance of 0 and two sentences of 2 and 4 words have a
variance of 1.0. Sentences are split exactly like
`sentence_count` (non-empty segments split on runs of terminal
punctuation, so an unterminated trailing sentence still counts
and repeated punctuation is one terminator), and words are the
whitespace-separated tokens of each sentence, counted the same
way `word_count` counts words. The split is deliberately naive
about abbreviations, so `"Mr. Smith went home."` counts as two
sentences — the same limit `sentence_count` has, inherited
unchanged. It passes when the variance falls below `min` or
above `max`; at least one bound is required, and a missing
bound is unbounded on that side, so `{"min": 1}` passes only
below that variance and `{"max": 4}` passes only above it.
Bounds are non-negative numbers — a variance is a squared word
count, so it can be fractional and is never negative. A `min`
of 0 with no `max` always fails, because
`sentence_length_variance` passes it for every output: no
variance can fall below zero. An output with no sentences has
a variance of 0 for this check, so it passes only when that
falls below a positive `min`, negating
`sentence_length_variance` there too. The score is
all-or-nothing, complementing `sentence_length_variance`: 1.0
when the variance falls outside the band, 0.0 when it falls
inside, where `sentence_length_variance` gives partial credit
on the approach to the band. Case is irrelevant to counting
words and sentences, so there is no `"ignore_case"` option,
like `sentence_length_variance`. A non-numeric, non-finite,
boolean, or negative bound, `min` above `max`, or neither
bound given is a scorer error. The pass verdict negates
`sentence_length_variance` on the same bounds — that
consistency check is pinned in the tests.

The `avg_word_length` scorer is the average-length counterpart of
`avg_sentence_length`, measured in characters per word instead of
words per sentence: it passes when the output's average word length
falls in `[min, max]` — an answer whose words have to stay short and
plain, a summary that must not lean on long jargon, a reply that must
not read like a thesaurus. Words are the whitespace-separated tokens
of the stripped output, counted the same way `word_count` counts
words, and a word's length is its character count with punctuation
attached, so `"hello,"` is 6 characters, not 5 — the tokenization is
deliberately naive, it knows nothing about punctuation, the same
limit `unique_words` has. The average is the total character count
divided by the word count, so `"hello world"` averages 5.0. It
passes when the average falls in `[min, max]`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 4}` only sets a floor and `{"max": 8}` only sets a ceiling.
Bounds are non-negative numbers — an average word length is a mean
of character counts, so it can be fractional and is never negative.
It gives partial credit like `count`: below the minimum the score is
`avg / min`, above the maximum it falls linearly to 0 at twice the
maximum, so an output just outside the range still earns most of its
weight and one wildly outside earns nothing; a maximum of 0 gives no
partial credit above it, so any word scores 0.0. An output with no
words has no average to measure: it scores 0.0 unless the minimum is
0 (or there is no minimum), in which case an average of 0 is in range
and it passes. Case is irrelevant to counting word lengths, so there
is no `"ignore_case"` option. The same output scored the same way
agrees with `word_count` on the word count — `"hello world"` is 2
words averaging 5.0 characters, 10 characters in total — and the
consistency check is pinned in the tests.

The `not_avg_word_length` scorer is the outside-the-bounds
counterpart of `avg_word_length`: where that scorer checks
that the output's average word length falls in a bounded
range, this one checks that it does not — an answer whose
words must read either short and plain or long and
technical rather than settle into a middling length, a
summary that must fall under or over an average-length
band rather than inside it. The average is measured the
same way `avg_word_length` measures it: words are the
whitespace-separated tokens of the stripped output,
counted the same way `word_count` counts words, and a
word's length is its character count with punctuation
attached, so `"hello,"` is 6 characters, not 5 — the
tokenization is deliberately naive, it knows nothing
about punctuation, the same limit `unique_words` has.
The average is the total character count divided by the
word count, so `"hello world"` averages 5.0. It passes
when the average falls below `min` or above `max`; at
least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 4}` passes only below
that average and `{"max": 8}` passes only above it.
Bounds are non-negative numbers — an average word length
is a mean of character counts, so it can be fractional
and is never negative. A `min` of 0 with no `max` always
fails, because `avg_word_length` passes it for every
output: no average can fall below zero. An output with
no words has an average of 0 for this check, so it
passes only when that falls below a positive `min`,
negating `avg_word_length` there too. The score is
all-or-nothing, complementing `avg_word_length`: 1.0 when
the average falls outside the band, 0.0 when it falls
inside, where `avg_word_length` gives partial credit on
the approach to the band. Case is irrelevant to counting
word lengths, so there is no `"ignore_case"` option,
like `avg_word_length`. A non-numeric, non-finite,
boolean, or negative bound, `min` above `max`, or
neither bound given is a scorer error. The pass verdict
negates `avg_word_length` on the same bounds — that
consistency check is pinned in the tests.

The `word_length_variance` scorer is the variance counterpart of
`avg_word_length`: where the average says how long the output's words
are, the variance says how much their lengths vary — an answer whose
words have to stay a steady length, a summary that must mix short
words with longer ones, a reply that must not drone on in words of
one fixed length. The variance is the population variance of the
per-word character counts (the mean of the squared deviations from
the mean length), so a single word always has a variance of 0 and
words of 1 and 3 characters have a variance of 1.0. Words are the
whitespace-separated tokens of the stripped output, counted the same
way `word_count` counts words, and a word's length is its character
count with punctuation attached, so `"hello,"` is 6 characters, not
5 — the tokenization is deliberately naive, it knows nothing about
punctuation, the same limit `unique_words` has. It passes when the
variance falls in `[min, max]`; at least one bound is required, and
a missing bound is unbounded on that side, so `{"min": 1}` only sets
a floor and `{"max": 9}` only sets a ceiling. Bounds are non-negative
numbers — a variance is a squared character count, so it can be
fractional and is never negative. It gives partial credit like
`count`: below the minimum the score is `variance / min`, above the
maximum it falls linearly to 0 at twice the maximum, so an output
just outside the range still earns most of its weight and one wildly
outside earns nothing; a maximum of 0 gives no partial credit above
it, so any variation in word length scores 0.0. An output with no
words has no variance to measure: it scores 0.0 unless the minimum is
0 (or there is no minimum), in which case a variance of 0 is in range
and it passes. Case is irrelevant to counting word lengths, so there
is no `"ignore_case"` option. The same output scored the same way
agrees with `avg_word_length` on the mean — words of 1 and 6
characters average 3.5 and vary by 6.25 — and the two scorers can
disagree: an output whose words average 3.5 but vary by 6.25 passes
the average band and fails a tight variance band, so a case that pins
the variance catches uneven word lengths where an average case would
pass it — both consistency checks are pinned in the tests.

The `not_word_length_variance` scorer is the
outside-the-bounds counterpart of `word_length_variance`:
where that scorer checks that the output's word-length
variance falls in a bounded range, this one checks that
it does not — an answer whose words must read either at
a steady length or with wide swings rather than settle
into a middling spread, a summary that must fall under
or over a variance band rather than inside it. The
variance is measured the same way `word_length_variance`
measures it: the population variance of the per-word
character counts (the mean of the squared deviations
from the mean length), so a single word always has a
variance of 0 and words of 1 and 3 characters have a
variance of 1.0. Words are the whitespace-separated
tokens of the stripped output, counted the same way
`word_count` counts words, and a word's length is its
character count with punctuation attached, so
`"hello,"` is 6 characters, not 5 — the tokenization is
deliberately naive, it knows nothing about punctuation,
the same limit `unique_words` has. It passes when the
variance falls below `min` or above `max`; at least one
bound is required, and a missing bound is unbounded on
that side, so `{"min": 1}` passes only below that
variance and `{"max": 9}` passes only above it. Bounds
are non-negative numbers — a variance is a squared
character count, so it can be fractional and is never
negative. A `min` of 0 with no `max` always fails,
because `word_length_variance` passes it for every
output: no variance can fall below zero. An output with
no words has a variance of 0 for this check, so it
passes only when that falls below a positive `min`,
negating `word_length_variance` there too. The score is
all-or-nothing, complementing `word_length_variance`:
1.0 when the variance falls outside the band, 0.0 when
it falls inside, where `word_length_variance` gives
partial credit on the approach to the band. Case is
irrelevant to counting word lengths, so there is no
`"ignore_case"` option, like `word_length_variance`. A
non-numeric, non-finite, boolean, or negative bound,
`min` above `max`, or neither bound given is a scorer
error. The pass verdict negates `word_length_variance`
on the same bounds — that consistency check is pinned
in the tests.

The `readability` scorer is the reading-ease counterpart of
`avg_sentence_length`: it passes when the output's Flesch reading
ease falls in `[min, max]` — an answer that has to read at a
school level, a summary that must stay plain and readable, a reply
that must not read like a legal contract. Reading ease is the
Flesch formula `206.835 - 1.015 * (words / sentences) - 84.6 *
(syllables / words)` — higher is easier to read (90-100 is very
easy, 60-70 is plain English, 0-30 is very difficult), and it can
fall below 0 for dense text or above 100 for very simple text, so
the bounds are plain numbers, not confined to [0, 100]. Sentences
are split exactly like `sentence_count` (non-empty segments split
on runs of terminal punctuation, so an unterminated trailing
sentence still counts and repeated punctuation is one terminator),
words are the whitespace-separated tokens of each sentence, and
syllables are counted by a naive heuristic: a syllable is a run of
vowel letters (`a`, `e`, `i`, `o`, `u`, `y`), a silent trailing
`e` does not count unless it is the word's only vowel, and a
trailing `le` after a consonant is its own syllable — so `"cake"`
is one syllable, `"table"` is two, and `"beautiful"` is three.
The split is deliberately naive about abbreviations, so `"Mr.
Smith went home."` counts as two sentences — the same limit
`sentence_count` has, inherited unchanged. It passes when the
reading ease falls in `[min, max]`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 60}` only sets a floor and `{"max": 90}` only sets a
ceiling. It gives partial credit like `count`: below the minimum
the score is `value / min` (clamped at 0, since a reading ease can
be negative), above the maximum it falls linearly to 0 at twice
the maximum, so an output just outside the range still earns most
of its weight and one wildly outside earns nothing; a maximum of 0
gives no partial credit above it, so any readable text scores 0.0,
and a minimum at or below 0 gives no partial credit below it
either. An output with no words has no readability to measure: it
scores as 0.0, so it passes exactly when 0 is in range (the
minimum is 0 or there is no minimum) and fails with 0.0
otherwise. Case is irrelevant to counting words, sentences, and
syllables, so there is no `"ignore_case"` option. A non-numeric,
non-finite, or boolean bound, `min` above `max`, or neither bound
given is a scorer error.

The `not_readability` scorer is the
outside-the-bounds counterpart of `readability`: where
that scorer checks that the output's Flesch reading ease
falls in a bounded range, this one checks that it does
not — an answer that must read either very plainly or
very densely rather than settle into a middling
register, a summary that must fall under or over a
reading-ease band rather than inside it. Reading ease
is measured the same way `readability` measures it: the
Flesch formula `206.835 - 1.015 * (words / sentences) -
84.6 * (syllables / words)`, higher is easier, and it
can fall below 0 for dense text or above 100 for very
simple text, so the bounds are plain numbers, not
confined to [0, 100], and may be negative. Sentences
are split exactly like `sentence_count`, words are the
whitespace-separated tokens of each sentence, and
syllables are counted by the same naive heuristic, so
`"Mr. Smith went home."` counts as two sentences. It
passes when the reading ease falls below `min` or
above `max`; at least one bound is required, and a
missing bound is unbounded on that side, so
`{"min": 60}` passes only below that reading ease and
`{"max": 90}` passes only above it. An output with no
words has a reading ease of 0 for this check, so it
passes exactly when 0 falls outside the band, negating
`readability` there too. The score is all-or-nothing,
complementing `readability`: 1.0 when the reading ease
falls outside the band, 0.0 when it falls inside,
where `readability` gives partial credit on the
approach to the band. Case is irrelevant to counting
words, sentences, and syllables, so there is no
`"ignore_case"` option, like `readability`. A
non-numeric, non-finite, or boolean bound, `min` above
`max`, or neither bound given is a scorer error. The
pass verdict negates `readability` on the same bounds
— that consistency check is pinned in the tests.

The `syllable_count` scorer is the syllable-count counterpart of
`word_count`: it passes when the output has a bounded number of
syllables — an answer that has to be at least a paragraph of
spoken length, a summary that has to fit in a breath, a reply
that must not drone on in long words. Syllables are counted with
the same naive heuristic `readability` uses: a syllable is a run
of vowel letters (`a`, `e`, `i`, `o`, `u`, `y`), a silent
trailing `e` does not count unless it is the word's only vowel,
and a trailing `le` after a consonant is its own syllable — so
`"cake"` is one syllable, `"table"` is two, and `"beautiful"` is
three. Words are the whitespace-separated tokens of the stripped
output, counted the same way `word_count` counts words, and a
token with no letters at all (`"42"`) has no syllables, so a
number-heavy output can have fewer syllables than words. It
passes when the count falls in `[min, max]`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 5}` only sets a floor and `{"max": 20}` only sets a
ceiling. It gives partial credit like `count`: below the minimum
the score is `n / min` (0 when the output has no syllables),
above the maximum it falls linearly to 0 at twice the maximum, so
an output just outside the range still earns most of its weight
and one wildly outside earns nothing; a maximum of 0 gives no
partial credit above it, so any syllable scores 0.0. An output
with no words has no syllables to count: it scores 0.0 unless the
minimum is 0 (or there is no minimum), in which case a count of 0
is in range and it passes. Case is irrelevant to counting
syllables, so there is no `"ignore_case"` option. A non-integer,
negative, or boolean bound, `min` above `max`, or neither bound
given is a scorer error. The same output scored the same way
agrees with `readability` on the syllable total — the two scorers
share the heuristic — and it can disagree with `word_count`:
`"hello world"` is 2 words but 3 syllables, so a case that pins
the syllable count catches long words where a word-count case
would pass it — both consistency checks are pinned in the tests.

The `not_syllable_count` scorer is the
outside-the-bounds counterpart of `syllable_count`:
where that scorer checks that the output has a bounded
number of syllables, this one checks that it does not
— an answer that must come in either terse or thorough
in spoken length rather than mid-length, a summary
that must not settle into a set syllable-count band, a
reply that must fall under or over a syllable range
rather than inside it. Syllables are counted the same
way `syllable_count` counts them, with the same naive
heuristic `readability` uses: a syllable is a run of
vowel letters (`a`, `e`, `i`, `o`, `u`, `y`), a silent
trailing `e` does not count unless it is the word's
only vowel, and a trailing `le` after a consonant is
its own syllable — so `"cake"` is one syllable,
`"table"` is two, and `"beautiful"` is three. Words
are the whitespace-separated tokens of the stripped
output, counted the same way `word_count` counts
words, and a token with no letters at all (`"42"`) has
no syllables, so a number-heavy output can have fewer
syllables than words. It passes when the count falls
below `min` or above `max`; at least one bound is
required, and a missing bound is unbounded on that
side, so `{"min": 5}` passes only below five syllables
and `{"max": 20}` passes only above twenty. A `min`
of 0 always fails, because `syllable_count` passes it
for every output: no syllable count can fall below
zero. An output with no words has no syllables, so it
passes exactly when 0 falls outside the band,
negating `syllable_count` there too. The score is
all-or-nothing, complementing `syllable_count`: 1.0
when the count falls outside the band, 0.0 when it
falls inside, where `syllable_count` gives partial
credit on the approach to the band. Case is irrelevant
to counting syllables, so there is no `"ignore_case"`
option, like `syllable_count`. A non-integer,
negative, or boolean bound, `min` above `max`, or
neither bound given is a scorer error. The pass
verdict negates `syllable_count` on the same bounds
— that consistency check is pinned in the tests.

The `type_token_ratio` scorer is the lexical-diversity counterpart
of `unique_words`: it passes when the output's type-token ratio
falls in `[min, max]` — an answer that has to stay varied instead
of repeating the same few words, a summary that must not loop on
one phrase, a reply that must keep its vocabulary fresh. The ratio
is the distinct-word count divided by the total word count, so 1.0
means every word is different and a low ratio means the output
repeats itself — a ratio of 0.5 on ten words is five distinct words
used twice each. Words are the whitespace-separated tokens of the
stripped output, counted the same way `word_count` counts words,
and distinctness is by exact token like `unique_words`, so
`"hello,"` and `"hello"` are different words — the tokenization is
deliberately naive, it knows nothing about punctuation. It passes
when the ratio falls in `[min, max]`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 0.5}` only sets a floor and `{"max": 0.9}` only sets a
ceiling, and bounds must lie in [0, 1] because a ratio is a fraction
of the output's words. It gives partial credit like `count`: below
the minimum the score is `ratio / min`, above the maximum it falls
linearly to 0 at twice the maximum, so an output just outside the
range still earns most of its weight and one wildly outside earns
nothing; a maximum of 0 gives no partial credit above it, so any
word scores 0.0. An output with no words has no ratio to measure:
it scores 0.0 unless the minimum is 0 (or there is no minimum), in
which case a ratio of 0 is in range and it passes. It accepts an
optional `"ignore_case": true`, which case-folds words before
deduping, so `"The"` and `"the"` count as one word. A non-numeric,
non-finite, or boolean bound, a bound outside [0, 1], `min` above
`max`, or neither bound given is a scorer error, and a non-boolean
`ignore_case` is one too.

The `not_type_token_ratio` scorer is the
outside-the-bounds counterpart of `type_token_ratio`:
where that scorer checks that the output's lexical
diversity falls in a bounded range, this one checks
that it does not — an answer that must either repeat
a tight vocabulary or range widely rather than settle
into a middling diversity, a summary that must fall
under or over a type-token-ratio band rather than
inside it. The ratio is measured the same way
`type_token_ratio` measures it: the distinct-word
count divided by the total word count, where words
are the whitespace-separated tokens of the stripped
output and distinctness is by exact token like
`unique_words`, so `"hello,"` and `"hello"` are
different words — the tokenization is deliberately
naive, it knows nothing about punctuation. It passes
when the ratio falls below `min` or above `max`; at
least one bound is required, and a missing bound is
unbounded on that side, so `{"min": 0.5}` passes only
below that ratio and `{"max": 0.9}` passes only above
it, and bounds must lie in [0, 1] because a ratio is
a fraction of the output's words. A `min` of 0 with
no `max`, or a `max` of 1 with no `min`, always
fails, because `type_token_ratio` passes it for every
output: no ratio can fall below zero or above one.
An output with no words has a ratio of 0 for this
check, so it passes only when that falls below a
positive `min`, negating `type_token_ratio` there
too. The score is all-or-nothing, complementing
`type_token_ratio`: 1.0 when the ratio falls outside
the band, 0.0 when it falls inside, where
`type_token_ratio` gives partial credit on the
approach to the band. It accepts an optional
`"ignore_case": true`, which case-folds words before
deduping, so `"The"` and `"the"` count as one word,
like `type_token_ratio`. A non-numeric, non-finite,
or boolean bound, a bound outside [0, 1], `min`
above `max`, neither bound given, or a non-boolean
`ignore_case` is a scorer error. The pass verdict
negates `type_token_ratio` on the same bounds — that
consistency check is pinned in the tests.

The `hapax_ratio` scorer is the hapax counterpart of
`type_token_ratio`: where the type-token ratio counts distinct
words, the hapax ratio counts words used exactly once — the hapax
legomena — divided by the total word count, so 1.0 means no word
is repeated and a low ratio means the output leans on a few words
over and over. The two measures differ whenever a word repeats:
`"one two one"` has a type-token ratio of 2/3 (two distinct
words) but a hapax ratio of 1/3 (only `"two"` is used once), so a
case that pins the hapax ratio catches an answer that repeats one
word twice and uses five others once, where a type-token case
would pass it. Words are the whitespace-separated tokens of the
stripped output, counted the same way `word_count` counts words,
and distinctness is by exact token like `unique_words`, so
`"hello,"` and `"hello"` are different words — the tokenization is
deliberately naive, it knows nothing about punctuation. It passes
when the ratio falls in `[min, max]`; at least one bound is
required, and a missing bound is unbounded on that side, so
`{"min": 0.5}` only sets a floor and `{"max": 0.9}` only sets a
ceiling, and bounds must lie in [0, 1] because a ratio is a fraction
of the output's words. It gives partial credit like `count`: below
the minimum the score is `ratio / min`, above the maximum it falls
linearly to 0 at twice the maximum, so an output just outside the
range still earns most of its weight and one wildly outside earns
nothing; a maximum of 0 gives no partial credit above it, so any
word scores 0.0. An output with no words has no ratio to measure:
it scores 0.0 unless the minimum is 0 (or there is no minimum), in
which case a ratio of 0 is in range and it passes. It accepts an
optional `"ignore_case": true`, which case-folds words before
counting, so `"The"` and `"the"` count as one word used twice, not
two words used once. A non-numeric, non-finite, or boolean bound,
a bound outside [0, 1], `min` above `max`, or neither bound given
is a scorer error, and a non-boolean `ignore_case` is one too.

The `not_hapax_ratio` scorer is the
outside-the-bounds counterpart of `hapax_ratio`:
where that scorer checks that the share of words used
exactly once falls in a bounded range, this one checks
that it does not — an answer that must either lean on
a tight repeated vocabulary or use almost every word
once rather than settle into a middling hapax share, a
summary that must fall under or over a hapax-ratio
band rather than inside it. The ratio is measured the
same way `hapax_ratio` measures it: the count of words
used exactly once — the hapax legomena — divided by
the total word count, where words are the
whitespace-separated tokens of the stripped output and
distinctness is by exact token like `unique_words`, so
`"hello,"` and `"hello"` are different words — the
tokenization is deliberately naive, it knows nothing
about punctuation. It passes when the ratio falls
below `min` or above `max`; at least one bound is
required, and a missing bound is unbounded on that
side, so `{"min": 0.5}` passes only below that ratio
and `{"max": 0.9}` passes only above it, and bounds
must lie in [0, 1] because a ratio is a fraction of
the output's words. A `min` of 0 with no `max`, or a
`max` of 1 with no `min`, always fails, because
`hapax_ratio` passes it for every output: no ratio can
fall below zero or above one. An output with no words
has a ratio of 0 for this check, so it passes only
when that falls below a positive `min`, negating
`hapax_ratio` there too. The score is all-or-nothing,
complementing `hapax_ratio`: 1.0 when the ratio falls
outside the band, 0.0 when it falls inside, where
`hapax_ratio` gives partial credit on the approach to
the band. It accepts an optional `"ignore_case": true`,
which case-folds words before counting, so `"The"` and
`"the"` count as one word used twice, not two words
used once, like `hapax_ratio`. A non-numeric,
non-finite, or boolean bound, a bound outside [0, 1],
`min` above `max`, neither bound given, or a
non-boolean `ignore_case` is a scorer error. The pass
verdict negates `hapax_ratio` on the same bounds —
that consistency check is pinned in the tests.

The `stopword_ratio` scorer is the stopword counterpart of
`hapax_ratio`: where the hapax ratio counts words used exactly
once, the stopword ratio counts words that are in the built-in
English stopword list — a small, fixed list of function words
(articles, pronouns, prepositions, conjunctions, auxiliary
verbs) — divided by the total word count, so 1.0 means the output
is nothing but function words and a low ratio means it is dense
with content words. A summary that must stay information-dense
pins a low ceiling; a natural reply that must not read like a
keyword list pins a floor. Words are the whitespace-separated
tokens of the stripped output, counted the same way `word_count`
counts words, and a word is a stopword by exact token like
`unique_words`, so `"the,"` and `"the"` are different words and
only the second is a stopword — the tokenization is deliberately
naive, it knows nothing about punctuation. The list itself is
lowercase, so without `"ignore_case"` a capitalised `"The"` at
the start of a sentence is not a stopword; with `"ignore_case":
true` words are case-folded before comparing, so it is. It
passes when the ratio falls in `[min, max]`; at least one bound
is required, and a missing bound is unbounded on that side, so
`{"min": 0.1}` only sets a floor and `{"max": 0.4}` only sets a
ceiling, and bounds must lie in [0, 1] because a ratio is a
fraction of the output's words. It gives partial credit like
`count`: below the minimum the score is `ratio / min`, above the
maximum it falls linearly to 0 at twice the maximum, so an output
just outside the range still earns most of its weight and one
wildly outside earns nothing; a maximum of 0 gives no partial
credit above it, so any stopword scores 0.0. An output with no
words has no ratio to measure: it scores 0.0 unless the minimum
is 0 (or there is no minimum), in which case a ratio of 0 is in
range and it passes. A non-numeric, non-finite, or boolean bound,
a bound outside [0, 1], `min` above `max`, or neither bound given
is a scorer error, and a non-boolean `ignore_case` is one too.

The `not_stopword_ratio` scorer is the
outside-the-bounds counterpart of `stopword_ratio`:
where that scorer checks that the share of words in
the built-in English stopword list falls in a bounded
range, this one checks that it does not — an answer
that must either stay information-dense with almost
no filler or read naturally with plenty of function
words rather than settle into a middling stopword
share, a summary that must fall under or over a
stopword-ratio band rather than inside it. The ratio
is measured the same way `stopword_ratio` measures it:
the count of words in the built-in English stopword
list divided by the total word count, where words are
the whitespace-separated tokens of the stripped
output and a word is a stopword by exact token like
`unique_words`, so `"the,"` and `"the"` are different
words and only the second is a stopword — the
tokenization is deliberately naive, it knows nothing
about punctuation. The list itself is lowercase, so
without `"ignore_case"` a capitalised `"The"` is not
a stopword; with `"ignore_case": true` words are
case-folded before comparing, so it is, like
`stopword_ratio`. It passes when the ratio falls
below `min` or above `max`; at least one bound is
required, and a missing bound is unbounded on that
side, so `{"min": 0.1}` passes only below that ratio
and `{"max": 0.4}` passes only above it, and bounds
must lie in [0, 1] because a ratio is a fraction of
the output's words. A `min` of 0 with no `max`, or a
`max` of 1 with no `min`, always fails, because
`stopword_ratio` passes it for every output: no ratio
can fall below zero or above one. An output with no
words has a ratio of 0 for this check, so it passes
only when that falls below a positive `min`, negating
`stopword_ratio` there too. The score is
all-or-nothing, complementing `stopword_ratio`: 1.0
when the ratio falls outside the band, 0.0 when it
falls inside, where `stopword_ratio` gives partial
credit on the approach to the band. A non-numeric,
non-finite, or boolean bound, a bound outside [0, 1],
`min` above `max`, neither bound given, or a
non-boolean `ignore_case` is a scorer error. The pass
verdict negates `stopword_ratio` on the same bounds —
that consistency check is pinned in the tests.

The `content_word_ratio` scorer is the complement of
`stopword_ratio`: where the stopword ratio counts words in the
built-in English stopword list, the content word ratio counts the
words that are not in that list — divided by the total word count,
so 1.0 means the output is nothing but content words and a low
ratio means it is padded with function words, the same fraction
as `1 - stopword_ratio`. A summary that must stay
information-dense pins a floor directly, instead of capping
filler with a `stopword_ratio` ceiling; a natural reply that must
not read like a keyword list pins a ceiling. Words are the
whitespace-separated tokens of the stripped output, counted the
same way `word_count` counts words, and a word is a content word
by exact token like `unique_words`, so `"the,"` and `"the"` are
different words and the first is a content word even though the
second is a stopword — the tokenization is deliberately naive,
it knows nothing about punctuation. The list itself is
lowercase, so without `"ignore_case"` a capitalised `"The"` at
the start of a sentence is a content word; with `"ignore_case":
true` words are case-folded before comparing, so it is a
stopword. It passes when the ratio falls in `[min, max]`; at
least one bound is required, and a missing bound is unbounded on
that side, so `{"min": 0.6}` only sets a floor and `{"max": 0.9}`
only sets a ceiling, and bounds must lie in [0, 1] because a
ratio is a fraction of the output's words. It gives partial
credit like `count`: below the minimum the score is `ratio /
min`, above the maximum it falls linearly to 0 at twice the
maximum, so an output just outside the range still earns most of
its weight and one wildly outside earns nothing; a maximum of 0
gives no partial credit above it, so any content word scores
0.0. An output with no words has no ratio to measure: it scores
0.0 unless the minimum is 0 (or there is no minimum), in which
case a ratio of 0 is in range and it passes. A non-numeric,
non-finite, or boolean bound, a bound outside [0, 1], `min`
above `max`, or neither bound given is a scorer error, and a
non-boolean `ignore_case` is one too.

The `not_content_word_ratio` scorer is the
outside-the-bounds counterpart of `content_word_ratio`:
where that scorer checks that the share of words not in
the built-in English stopword list falls in a bounded
range, this one checks that it does not — an answer
that must either stay padded with function words or
read as dense content rather than settle into a
middling content-word share, a summary that must fall
under or over a content-word-ratio band rather than
inside it. The ratio is measured the same way
`content_word_ratio` measures it: the count of words
not in the built-in English stopword list divided by
the total word count, where words are the
whitespace-separated tokens of the stripped output
and a word is a content word by exact token like
`unique_words`, so `"the,"` and `"the"` are different
words and the first is a content word even though the
second is a stopword — the tokenization is deliberately
naive, it knows nothing about punctuation. The list
itself is lowercase, so without `"ignore_case"` a
capitalised `"The"` is a content word; with
`"ignore_case": true` words are case-folded before
comparing, so it is a stopword, like
`content_word_ratio`. It passes when the ratio falls
below `min` or above `max`; at least one bound is
required, and a missing bound is unbounded on that
side, so `{"min": 0.6}` passes only below that ratio
and `{"max": 0.9}` passes only above it, and bounds
must lie in [0, 1] because a ratio is a fraction of
the output's words. A `min` of 0 with no `max`, or a
`max` of 1 with no `min`, always fails, because
`content_word_ratio` passes it for every output: no
ratio can fall below zero or above one. An output with
no words has a ratio of 0 for this check, so it passes
only when that falls below a positive `min`, negating
`content_word_ratio` there too. The score is
all-or-nothing, complementing `content_word_ratio`:
1.0 when the ratio falls outside the band, 0.0 when it
falls inside, where `content_word_ratio` gives partial
credit on the approach to the band. A non-numeric,
non-finite, or boolean bound, a bound outside [0, 1],
`min` above `max`, neither bound given, or a
non-boolean `ignore_case` is a scorer error. The pass
verdict negates `content_word_ratio` on the same
bounds — that consistency check is pinned in the tests.

The `length` scorer is for output that must be a certain size — a
summary that has to fit in a tweet, an answer that has to be at least
a paragraph, a code snippet that must not ramble. It passes when the
output's length falls in `[min_length, max_length]`; at least one
bound is required, and a missing bound is unbounded on that side, so
`{"min_length": 10}` only sets a floor and `{"max_length": 100}`
only sets a ceiling. Length is measured in characters by default
(the stripped output, like the other string scorers) or in words
with `"unit": "words"` (whitespace-split word count). It gives
partial credit: the score falls linearly from 1.0 at the bound to
0.0 at a length of 0 (too short: the score is `n / min_length`) or
at twice the maximum (too long: the score is
`max(0, (2 * max_length - n) / max_length)`), so an output just
outside the range still earns most of its weight and one wildly
outside earns nothing. A bound that is not a non-negative integer,
`min_length` above `max_length`, or a `unit` other than
`"characters"` or `"words"` is a scorer error.

The `not_length` scorer is the outside-the-bounds counterpart of
`length`: where that scorer checks that the output is a certain
size, this one checks that it is not — an answer that must come
in either terse or thorough rather than mid-length, a summary
that must not settle into a set size band, a reply that must
fall under or over a length range rather than inside it. It
passes when the output's length falls below `min_length` or
above `max_length`; at least one bound is required, and a
missing bound is unbounded on that side, so
`{"min_length": 10}` passes only below ten and
`{"max_length": 100}` passes only above a hundred. Length is
measured the same way `length` measures it: in characters by
default (the stripped output, like the other string scorers)
or in words with `"unit": "words"` (whitespace-split word
count), so surrounding whitespace never counts. A
`min_length` of 0 always fails, because `length` passes it for
every output: no length can fall below zero. The score is
all-or-nothing, complementing `length`: 1.0 when the length
falls outside the band, 0.0 when it falls inside, where
`length` gives partial credit on the approach to the band. A
bound that is not a non-negative integer, `min_length` above
`max_length`, neither bound given, or a `unit` other than
`"characters"` or `"words"` is a scorer error. The pass
verdict negates `length` on the same bounds and unit, and the
same length scored the same way agrees with
`json_path_not_length` on that string at a path — both
consistency checks are pinned in the tests.

The `range` scorer is the numeric mirror of `length`: it passes
when the first number in the output falls in `[min, max]` — a score
that has to land between 0 and 100, a temperature that has to stay
in a safe band, a probability that has to stay in [0, 1]. At least
one bound is required, and a missing bound is unbounded on that
side, so `{"min": 0}` only sets a floor and `{"max": 100}` only
sets a ceiling; bounds may be negative, and may be integers or
floats. The number is parsed the same way as the `numeric` scorer
(the first number in the output, which may be embedded in
surrounding text), and an output with no number fails with a score
of 0.0. An optional `tolerance` widens the accepted band by that
amount on each bounded side, so `{"min": 0, "max": 100,
"tolerance": 10}` accepts any value in [-10, 110] — a float answer
that is close but just outside the range still passes. It gives
partial credit like `length`: the score falls linearly from 1.0 at
the widened bound to 0.0 one scale away, where the scale is the
widened range width when both bounds are present (`max - min`
plus twice the tolerance) or the magnitude of the single widened
bound otherwise, so a value just outside the widened range still
earns most of its weight and one a full scale outside earns
nothing. A zero scale (`min == max` with no tolerance, or a lone
bound of 0 with no tolerance) gives no partial credit: any value
outside the range scores 0.0. A non-numeric bound, `min` above
`max`, or a non-numeric, negative, NaN, or infinite `tolerance`
is a scorer error, and a tolerance of 0 keeps the old behaviour
exactly.

The `not_range` scorer is the outside-the-bounds counterpart of
`range`: where that scorer checks that a value lands in a band,
this one checks that it does not — a score that must not settle
in the mid-range, a temperature that must fall under or over a
safe band rather than inside it, a probability that must escape
[0, 1] to flag a broken answer. It passes when the first number
in the output falls below `min` or above `max`; at least one
bound is required, and a missing bound is unbounded on that
side, so `{"min": 0}` passes only below zero and
`{"max": 100}` passes only above a hundred; bounds may be
negative, and may be integers or floats. The number is parsed
the same way `range` parses it (the first number in the output,
which may be embedded in surrounding text), and an output with
no number fails with 0.0 rather than passing: there is no value
to place outside the band. An optional `tolerance` widens the
band the same way it does for `range`, so `{"min": 0, "max":
100, "tolerance": 10}` passes only outside [-10, 110] — a float
answer close to the range still fails here, exactly where
`range` passes it. The score is all-or-nothing, complementing
`range`: 1.0 when the value falls outside the widened band, 0.0
when it falls inside, where `range` gives partial credit on the
approach to the band. A non-numeric bound, `min` above `max`,
neither bound given, or a non-numeric, negative, NaN, or
infinite `tolerance` is a scorer error. The pass verdict
negates `range` on the same bounds and tolerance whenever the
output carries a number — that consistency check is pinned in
the tests.

The `not_numeric` scorer is the outside-the-tolerance
counterpart of `numeric`: where that scorer checks that a value
lands within a tolerance of an expected number, this one checks
that it does not — a measurement that must differ from a
forbidden zero, a score that must move away from a stale value, a
probability that must not sit at the coin-flip point. It passes
when the first number in the output differs from `expected` by
more than `tolerance` (default 0, so every number except
`expected` itself passes); a value exactly `tolerance` away
fails, exactly where `numeric` passes it. The number is parsed
the same way `numeric` parses it (the first number in the
output, which may be embedded in surrounding text), and an
output with no number fails with 0.0 rather than passing: there
is no value to place outside the tolerance. The score is
all-or-nothing, like `numeric`, so it complements `numeric` on
the same output: 1.0 when the difference exceeds the tolerance,
0.0 when it does not. A missing or non-numeric `expected` (a
bool, a string, NaN, or infinity included), or a non-numeric,
negative, NaN, or infinite `tolerance`, is a scorer error. The
pass verdict negates `numeric` on the same expected value and
tolerance whenever the output carries a number — that
consistency check is pinned in the tests.

The `contains_regex` scorer is the strict counterpart of
`regex`: it passes when the regex matches anywhere in the output,
like `regex`, but the `pattern` must be a string — a non-string
pattern is a scorer error instead of being stringified, so a suite
that passes a number where a pattern belongs fails loudly instead
of matching the digits of that number. An invalid regex is a scorer
error too. It is all-or-nothing: 1.0 on a match, 0.0 otherwise.

The `not_contains_regex` scorer is the not-contains
counterpart of `contains_regex`: where that scorer checks
that the whole output mentions something shaped like a
pattern, this one checks that it does not — an answer that
must not leak a phone number or an order code, a summary
that must not cite a date, a reply that must contain no
digits at all. It delegates to `contains_regex` and negates
the verdict, so the pattern matches anywhere in the output
(`re.search`): `\d+` fails on digits anywhere in it, while
`^USR-\d+$` only fails when the whole output is such a
code. The `pattern` must be a string, like
`contains_regex`, so a suite that passes a number where a
pattern belongs is a scorer error instead of silently
matching the stringified value, and an invalid regex is a
scorer error too. It accepts an optional
`"ignore_case": true`, matching with `re.IGNORECASE` like
`contains_regex`; the detail still names the pattern as
written in the spec. The score is all-or-nothing,
complementing `contains_regex`: 1.0 when the pattern
matches nowhere, 0.0 when it matches anywhere, and an
empty pattern fails on any output, because it matches
everywhere. A missing or non-string `pattern`, an invalid
regex, or a non-boolean `ignore_case` is a scorer error.
The pass verdict negates `contains_regex` and the score
complements it, a single-pattern `not_regex` agrees the
same way, and against the string at a JSON path it agrees
with `json_path_not_contains_regex` — those consistency
checks are pinned in the tests.

The `not_exact` scorer is the bare not-exact counterpart of
`exact`: where `exact` checks that the whole output equals an
expected string, this one checks that it does not — an answer
that must not be a canned refusal, a status that must not read
exactly `failed`, a summary that must not echo a forbidden
placeholder verbatim. It delegates to `exact` and negates it:
surrounding whitespace is ignored on both sides, like `exact`,
so whitespace does not hide a forbidden answer, and it is
whole-output equality, not containment, so `"failed please"`
is not `"failed"`. It is all-or-nothing like `exact`: 1.0 when
the output differs from `expected`, 0.0 when it equals it, so
the score complements `exact`. An empty (or whitespace-only)
`expected` fails only an empty output, the one string equal to
it. It accepts an optional `"ignore_case": true`, case-folding
both strings like `exact`. A missing `expected` or a
non-boolean `ignore_case` is a scorer error. The pass verdict
negates `exact` and the score complements it, it agrees with a
single-value `not_one_of`, and a literal anchored
single-pattern `not_regex` agrees the same way — those
consistency checks are pinned in the tests.

The `exact` and `not_exact` scorers and the eighteen string scorers — `contains`, `contains_all`,
`contains_any`, `not_contains`, `not_contains_all`, `not_contains_any`, `not_keyword_order`, `count`, `not_count`, `starts_with`, `not_starts_with`, `starts_with_any`, `not_starts_with_any`, `ends_with`, `not_ends_with`, `ends_with_any`, `not_ends_with_any`, `one_of`, `not_one_of` — and the
`fuzzy`, `not_fuzzy`, `levenshtein`, `not_levenshtein`, `regex`, `regex_count`, `not_regex_count`, `regex_any`, `regex_all`, `not_regex`, `not_regex_all`, `not_regex_any`, `unique_words`, `not_unique_words`, `keyword_density`, `not_keyword_density`, `type_token_ratio`, `not_type_token_ratio`, `hapax_ratio`, `not_hapax_ratio`, `stopword_ratio`, `not_stopword_ratio`, `content_word_ratio`, `not_content_word_ratio`, `json_path_not_regex_all`, `json_path_not_regex_any`, `json_path_keyword_order`, `json_path_not_keyword_order`, `json_path_contains_all`, `json_path_not_contains_all`, `json_path_contains_any`, `json_path_not_contains_any`, `json_path_contains_regex`, `json_path_not_contains_regex`, `json_path_regex_count`, `json_path_not_regex_count`, `json_path_substring_count`, `json_path_not_substring_count`, `json_path_not_starts_with`, `json_path_not_starts_with_any`, `json_path_not_ends_with`, `json_path_not_ends_with_any`, `json_path_not_fuzzy`, `json_path_not_levenshtein`, `json_path_starts_with_any`, `json_path_ends_with_any`, `contains_regex`, and `not_contains_regex` scorers all accept an optional `"ignore_case": true`
in the spec, e.g.
`{"type": "exact", "expected": "Hello", "ignore_case": true}`.
When set, the expected strings and the output are case-folded
(`str.casefold`, so non-ASCII case pairs compare equal too) before
comparing — `regex`, `contains_regex`, `not_contains_regex`, `regex_count`, `not_regex_count`, `regex_any`, `regex_all`, `not_regex`, `not_regex_all`, and `not_regex_any` match with `re.IGNORECASE` instead — so `"Hello"`
matches `"hello"` and a forbidden phrase
fails `not_contains` in any casing. Scores and partial credit are
unchanged — a `contains_all` case that finds 3 of 4 substrings in
the wrong case still earns 0.75, and `exact` and `not_exact` stay all-or-nothing —
and the detail still names the substrings as written in the spec. The option defaults to off, so
existing suites behave exactly as before, and a non-boolean value
is a scorer error.

## LLM-as-judge scorer

Free-form output — an explanation, a summary, a support answer — cannot
be checked with substrings. The `judge` scorer sends the prompt, the
output, and a rubric to a judge and records its verdict:

```json
{"type": "judge", "judge": "stub", "rubric": {
  "criteria": [
    {"name": "names the refund window",
     "must_mention": ["30 days", "refund"]},
    {"name": "offers the next step",
     "must_mention": ["Contact support"]}
  ],
  "must_not_mention": ["as an AI"],
  "pass_threshold": 1.0
}}
```

A judge is a callable `judge(prompt, output, rubric)` returning a
verdict: `passed` (bool), `score` (0–1), and a `rationale` string. The
verdict's score earns partial credit like `contains_all` does — a case
that meets half the rubric's weighted criteria earns half its weight —
and the rationale lands in the report's detail, so a human can see why
the output scored the way it did. A judge that raises, or returns
something that is not a verdict, is a scorer error: the case fails and
the run continues.

Three ways to get a judge:

- **Built-in stub** (`"stub"`, the default when the spec omits
  `"judge"`): deterministic, offline, no model. Each criterion lists
  substrings the output must mention (a `weight` per criterion is
  optional, default 1.0); the score is the weighted fraction of
  criteria met. The case passes when the score reaches
  `pass_threshold` (default 1.0) and no `must_not_mention` substring
  appears — a forbidden substring always fails the case. Use it in
  tests and demos, and as the reference for a real judge.
- **Your own callable**: pass a registry to `run_suite` —
  `run_suite(suite, agent, judges={"my-judge": my_judge})` — and name
  it in the spec (`"judge": "my-judge"`). The CLI takes
  `--judge module:attribute` and registers it as `"custom"`.
- **An HTTP endpoint**: `make_http_judge("https://...")` returns a
  judge callable that POSTs `{"prompt", "output", "rubric"}` and
  expects `{"passed", "score", "rationale"}` back, so you can point
  the harness at any LLM-judge service you run — a wrapper around an
  LLM API, a local model server — without the harness holding API
  keys. The CLI takes `--judge-url URL` and registers it as `"http"`.

```bash
python -m agent_evals.cli --suite examples/support.json \
    --agent examples.support_agent:agent
```

Judge cases work with the rest of the harness: weights, latency
budgets, timeouts, parallel runs (the judge must be thread-safe for
`--workers` above 1), repeated runs, and run comparison all apply.
A judge that calls a remote model is nondeterministic by nature, so a
`--repeat` run is the honest way to check whether its verdicts are
stable — a case the judge passes sometimes and fails other times shows
up as flaky, same as any other.

## Suite files

A suite is JSON: `{"name": ..., "cases": [{"id", "prompt", "scorer"}]}`.
See `examples/calculator.json` and `examples/kv_store.json`. A suite
may also carry an optional `"version"` label, e.g. `"version": "1.1"`,
recorded in run reports alongside the set's content fingerprint (see
"Eval-set versioning").

A case may also carry an optional `timeout` in seconds, e.g.
`{"id": "slow", "prompt": "...", "scorer": {...}, "timeout": 5}`. If the
agent takes longer than that, the case fails as timed out (reported as
`"timed_out": true` in the JSON report and `TIMEOUT` in the summary) and
the run continues with the next case. The timeout is enforced on a
daemon thread, so a hung agent cannot stall the run; the thread itself
cannot be killed, so it keeps running in the background until it returns
on its own. Non-positive or non-numeric timeouts are rejected when the
suite loads.

## Weights and partial credit

A case may also carry an optional `weight`, a positive number that
defaults to 1.0, e.g. `{"id": "core", ..., "weight": 2}`. The case is
worth that many points out of the suite's total weight. Each case earns
`score * weight` points, where `score` is in [0, 1]: 1.0 on a pass,
0.0 on a fail. The `contains_all` scorer gives partial credit: a case
that finds 3 of 4 required substrings earns a score of 0.75, so it
still earns most of its weight even though it does not count as passed.
Non-positive or non-numeric weights are rejected when the suite loads.

The run summary reports the weighted score alongside the pass count,
e.g. `Weighted score: 2.00/3 (66.7%)`, and the JSON report carries
`total_weight`, `earned_weight`, and `weighted_score`, plus a `score`
and `weight` per result. The CLI exit code is unchanged: 0 only when
every case passes, even if the weighted score is high.

## Per-case pass thresholds

A case may also carry an optional `threshold` in [0, 1], e.g.
`{"id": "mostly", ..., "threshold": 0.75}`. By default a case passes
only on a full score, but a case with a threshold passes when its
scorer's score reaches it — so a `contains_all` case that finds 3 of
4 substrings (score 0.75) passes at a threshold of 0.75, and a case
whose scorer passes it on a low score can still fail at a higher
threshold. The case keeps the scorer's score either way, so it earns
its partial weight; the detail records why the verdict changed, e.g.
`missing substrings: 'date'; score 0.75 meets threshold 0.75`. The
threshold is part of the case, so setting or changing it changes the
case fingerprint, and the JSON report carries the threshold per
result. A timeout, an agent error, or a scorer error still fails the
case whatever the threshold is — the threshold only applies to a
score the scorer actually produced.

A non-numeric threshold, a boolean, or a value outside [0, 1] is
rejected when the suite loads, the same way a bad weight or timeout
is.

## Score gate

Pass `--fail-on-score THRESHOLD` (in [0, 1]) to make the CLI run fail
when a case passes its checks but scores below the threshold, e.g.
to gate a CI step on answer quality rather than just pass/fail:

```bash
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --fail-on-score 0.9
```

A case that passes only on partial credit is what trips it: a
`contains_all` case with a per-case threshold of 0.75 that finds 3
of 4 substrings (score 0.75) passes the run by default, but fails it
with `--fail-on-score 0.9`, and a `fuzzy` case that passes at a
similarity of 0.85 does the same. A score exactly at the threshold
passes, the same as a per-case threshold. The gate only covers cases
that passed: a case that fails its checks, times out, or errors
already fails the run, and a budget or cost violation is not a scored
result (its score was reset to 0.0 when it became a violation), so
neither trips the gate. It composes with `--fail-on-budget` and
`--fail-on-cost` — any of the gates can fail the run — and a threshold
outside [0, 1], or NaN or infinity, is rejected as a CLI error.

## Latency budgets

A case may also carry an optional `max_latency_ms` budget, e.g.
`{"id": "fast", ..., "max_latency_ms": 200}`. If the agent's answer
passes its checks but took longer than the budget, the case is reported
as a budget violation instead of a pass: `passed` is false,
`budget_violated` is true, the score is 0, and the detail records the
latency and the budget, e.g. `exact match; exceeded latency budget
243.1 ms > 200 ms`. The JSON report carries the budget per result
(`max_latency_ms`, `budget_violated`) and a `budget_violations` count
for the run, and the summary marks such cases `BUDGET`. A case that
fails its checks is never also a budget violation, and neither is a
timed-out case. A case with no budget behaves exactly as before.

By default a budget violation does not fail the CLI run — the answer
was right, just slow — so the exit code stays 0 when every case
passed its checks. Pass `--fail-on-budget` to make budget violations
fail the run as well, e.g. to gate a CI step on latency:

```bash
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --fail-on-budget
```

Non-positive or non-numeric budgets are rejected when the suite loads.

## Token budgets

A case may also carry an optional `max_tokens` budget, e.g.
`{"id": "terse", ..., "max_tokens": 100}`. If the agent's answer
passes its checks but the agent reported more tokens than the budget,
the case is reported as a cost violation instead of a pass: `passed`
is false, `cost_violated` is true, the score is 0, and the detail
records the token count and the budget, e.g. `exact match; exceeded
token budget 250 tokens > 100 tokens`. The JSON report carries the
budget per result (`max_tokens`, `cost_violated`) and a
`cost_violations` count for the run, and the summary marks such cases
`COST`. A case that fails its checks is never also a cost violation,
and neither is a timed-out case; a case over both its latency and
token budgets is a latency violation only, so one case gets one
reason. The budget only applies when the agent reports a token count
(a `(output, tokens)` tuple or a dict with a `"tokens"` key): an
agent that returns a plain string reports no tokens, so its cases
can never trip the budget.

By default a cost violation does not fail the CLI run — the answer
was right, just expensive — so the exit code stays 0 when every case
passed its checks. Pass `--fail-on-cost` to make cost violations
fail the run as well, e.g. to gate a CI step on token spend:

```bash
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --fail-on-cost
```

The flag only bites when the agent reports a token count: the
example agents return plain strings, so they never trip a token
budget. An agent that returns `(output, tokens)` or a dict with a
`"tokens"` key is what a token budget measures.

`max_tokens` must be a positive integer; anything else is rejected
when the suite loads. It is part of a case's fingerprint, so adding
or changing a token budget changes the case — a run diff attributes
the movement to the eval set, not the agent.

## Case tags

A case may also carry an optional `tags` list, e.g.
`{"id": "add", ..., "tags": ["arithmetic", "smoke"]}`. Tags are labels
for selecting cases: run only the smoke cases with `--tag smoke`, or
only the cases carrying both tags with `--tag smoke --tag fast
--tag-mode all`:

```bash
# OR: any case carrying at least one of the tags (the default)
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --tag smoke --tag fast
# AND: only a case carrying every tag
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --tag smoke --tag fast --tag-mode all
```

Or from Python: `suite.select(["smoke"])` returns a new suite with
only the matching cases (the original is unchanged), and
`suite.select(["smoke", "fast"], match="all")` is the AND form. An
empty tag list selects the whole suite. A tag filter that matches
no cases exits 2 with a message naming the tags and the mode, so a
typo fails loudly instead of silently passing an empty run. Tags
also work with `--repeat` and `--workers`.

To skip cases instead of selecting them, `--exclude-tag slow` drops
every case carrying `slow` (repeatable), and it combines with
`--tag`: select first, then exclude, so `--tag smoke --exclude-tag
slow` runs the smoke cases that are not slow. From Python,
`suite.exclude(["slow"])` returns the suite without the slow cases.
An excluded tag that matches no case in the suite is the same clean
error as an unmatched `--tag` — a typo that would otherwise silently
exclude nothing — and excluding every case exits 2 as well.

Tags are recorded per result in the JSON report (`"tags"`) and shown
in the summary after the detail, e.g. `exact match  [arithmetic,
smoke]`. Tags are part of a case's fingerprint, so retagging a case
changes it — but only the set of tags matters, not their order, and
duplicates are dropped when the suite loads. A non-list `tags`, or a
tag that is not a non-empty string, is rejected when the suite loads.

To see which tags a suite uses before running it, `--list-tags`
prints every tag with its case count and exits without running the
agent (`--agent` is not needed for it), and it applies `--tag` and
`--exclude-tag` first, so it lists the tags of the selected set:

```bash
python -m agent_evals.cli --suite examples/calculator.json --list-tags
# Tags in examples/calculator.json:
#   arithmetic  5 cases
#   negative    1 case
#   smoke       2 cases
```

Or from Python: `suite.tag_counts()` returns the same list of
`(tag, count)` pairs, sorted by tag.

A run report also carries a per-tag pass-rate breakdown, so a tag
that keeps failing is visible without digging through the rows: the
JSON report has a `tag_breakdown` object mapping each tag to its
case count, pass count, pass rate, and weighted score, and the text
summary ends with a `Per-tag pass rates:` section. A case carrying
several tags counts under each of them; untagged cases appear under
no tag.

## Parallel execution

`run_suite(suite, agent, workers=N)` runs cases concurrently on a
thread pool of N workers, and the CLI takes `--workers N`. Results are
always reported in suite order, whatever order the cases finished in,
and per-case timeouts are still enforced per case — a hung case fails
on its own timeout while the other workers carry on. A suite of slow
cases finishes in roughly the time of its slowest case instead of the
sum of all of them. Parallel mode needs a thread-safe agent: a stateful
agent whose cases depend on each other's order (a SET in one case and
a GET in a later one, like the `kv_store` example) can give different
verdicts when cases run at the same time, so leave `workers` at 1 for
those suites.

## Comparing two runs

Save a baseline report, change the agent, run again, and compare:

```bash
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --report reports/baseline.json
# ... change the agent ...
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --report reports/current.json
python -m agent_evals.compare --baseline reports/baseline.json \
    --current reports/current.json
```

Or from Python:

```python
from agent_evals import compare_reports, format_comparison, load_report

comp = compare_reports(load_report("reports/baseline.json"),
                       load_report("reports/current.json"))
print(format_comparison(comp))
```

The comparison classifies every case by how it moved: **regression**
(passed, now failed — including a pass that became a timeout),
**fix** (failed, now passed), **score change** (failed in both runs
but earned a different partial score), **new**, **removed**, or
unchanged. It also reports the pass-rate delta, the weighted-score
delta, the total latency delta, and the total token delta, names an
overall **winner** (weighted score, then pass rate, then lowest total
latency, then lowest total tokens — a tie has no winner), and prints
every case side by side in one table — baseline vs current score,
latency, and tokens with their deltas — so a run that passes
everything but got much slower or more expensive is visible too.
Cases are matched by `case_id`; a suite-name mismatch is noted but
does not stop the comparison. The CLI exits 1 when at least one case
regressed, 0 otherwise, so it can gate a CI step. `--json` writes the
comparison as JSON. Fixes, new cases, and score improvements never
fail the comparison — only a regression does.

The comparison also counts **case wins** per run: a shared case is
won by the run with the higher score, with a tie on score broken by
the lowest latency — the same rule the per-model comparison uses.
A case both runs scored 0 on has no winner, and neither does an
exact tie or a case present in only one run. The text summary prints
`Case wins: baseline N, current M` and the JSON carries a
`case_wins` count per run. The wins are also broken down per tag —
which run won how many cases under each tag, with the cases no run
won recorded as ties — so a tag one run keeps losing on is visible
at a glance, the same breakdown the per-model comparison carries.
The text summary prints a `Case wins by tag:` section and the JSON
carries `case_wins_by_tag`. A case's tags come from the current
run's report when it is in it, else the baseline's; a case carrying
several tags counts under each of them, and untagged cases appear
under no tag. `--fail-on-lose-per-case` turns the count
into a gate: it exits 1 when the baseline run won strictly more
individual cases than the current run (a tie in case wins is not a
loss), so a current run that loses case by case still fails CI even
if it wins the aggregate — for example when it wins the weighted
score on one heavy case but loses several lighter ones on partial
credit. The gate is independent of the regression rule: either one
failing exits 1.

### Was it the agent or the eval set?

A score delta between two runs can come from the agent changing, or
from the eval set changing underneath it. Run reports record the set
each run was measured against — a human version label and a content
fingerprint — plus a fingerprint per case, so the diff attributes
the movement:

- **Eval set changed**: the two runs' suite fingerprints differ
  (different cases), so score deltas may come from the set, not the
  agent. The diff prints both sets, e.g. `v1.0 (sha f2a43e864e07) ->
  v1.1 (sha 5ea6c4a5e807)`.
- **Changed cases**: shared cases whose own definition changed
  (prompt, scorer, timeout, weight, or budget). A regression or fix
  on a changed case is annotated `(case changed — may be the set,
  not the agent)` and listed in its own section; a regression on an
  unchanged case is an agent regression.
- **Added / removed cases** are the set changing too: a case only in
  the current run is new, one only in the baseline is removed.

A regression still fails the diff (exit 1) even when its case
changed — a case that now fails still fails the gate — but the
annotation says where to look first. Reports written before v0.6.0
carry no fingerprints: the diff falls back to comparing version
labels for the set, and reports per-case change as unknown rather
than guessing.

## Comparing models on one suite

A two-run diff compares one agent against its own past. To compare
several agents (or several models) against each other, run the same
suite against each of them and get one comparison view:

```bash
python -m agent_evals.model_compare --suite examples/calculator.json \
    --agent fast=examples.calculator_agent:agent \
    --agent slow=my_agents:slow_calc
```

Or from Python:

```python
from agent_evals import compare_models, format_model_comparison

comp = compare_models(suite, {"fast": fast_agent, "slow": slow_agent})
print(format_model_comparison(comp))
```

The view shows an overall ranking (weighted score, then pass rate,
then lowest total latency), per-case and aggregate scores, latency,
and token totals side by side, a winner per case (highest score,
ties broken by lowest latency — a case every agent failed has no
winner), a case-wins count per agent, and a case-wins breakdown per
tag (which agent won how many cases under each tag, with the cases
no agent won recorded as ties), so a tag one agent keeps losing on
is visible without digging through the per-case table. A case
carrying several tags counts under each of them; untagged cases
appear under no tag. `--json` writes the comparison as JSON
(`case_wins_by_tag` in the JSON, with each case's `tags` in its
per-case row). At least two `--agent name=module:attribute`
specs are required. The comparison exits 0 by default: it reports
which agent won, it does not gate CI. `--fail-on-lose BASELINE`
turns it into a gate: it exits 1 when the named baseline agent
beats any other agent (higher weighted score, then higher pass
rate, then lower total latency — an exact tie on all three is not
a loss), so a candidate agent that regresses against the baseline
fails CI. `--fail-on-lose-per-case BASELINE` is the per-case
variant: it exits 1 when the baseline won strictly more
individual cases than any other agent (a tie in case wins is not
a loss), so a candidate that loses case by case still fails CI
even if it wins the aggregate. Use the two-run compare to gate on regressions between
two runs of the same agent.

## Comparing across a reports directory

A two-run diff says what changed between yesterday and today. A
directory of reports says how the agent has been trending:

```bash
python -m agent_evals.trends --reports-dir reports/
python -m agent_evals.trends --reports-dir reports/ --json trends.json
```

Or from Python:

```python
from agent_evals import compare_history, format_trend, load_reports_dir

trend = compare_history(load_reports_dir("reports/"))
print(format_trend(trend))
```

The trend report shows a per-run table (pass rate and weighted score
per run, plus the headline trend from the first run to the latest),
per-case pass rates over the whole history with first-to-last score
movement, the cases that newly failed or newly passed in the latest
run, the flaky cases across the history, and the worst regressions —
cases that passed at least once and are failing in their latest run,
ranked by how reliably they used to pass, so a case that passed 9
of 10 runs and now fails outranks one that was already failing half
the time. It also breaks case wins down per tag — which run won how
many cases under each tag, with the cases no run won recorded as
ties (a case wins the run with its highest score, ties broken by
lowest latency; a case every run scored 0 on, an exact tie, or a
case present in only one run has no winner) — so a tag one run
keeps losing on is visible at a glance, the same breakdown the
two-run comparison carries, keyed by run. A case carrying several
tags counts under each of them; untagged cases appear under no tag,
and a case's tags are the ones it carried in the latest run that
contained it. Reports load in `started_at` order; a case added or removed
mid-history gets no verdict for the runs it was not part of, so it
does not skew the other cases' pass rates. A file in the directory
that is not a run report is skipped with a warning, not an error.
The CLI exits 1 when at least one case newly failed in the latest
run, 0 otherwise, so it can gate a CI step the same way the two-run
comparison does. `--json` writes the trend as JSON.

### Per-case latency trends

Pass rates say whether the agent still works; latency says whether
it is quietly getting slower. The trend report carries a latency
history per case and summarises it:

- **first / last / mean / min / max** latency in ms, plus the
  first-to-last change in ms and as a percent;
- a **least-squares slope** in ms per run, fitted against run index
  (so a case absent from a run keeps its spacing), which uses every
  sample instead of just the endpoints;
- a **trend label** — `slowing`, `improving`, or `flat` — from the
  slope relative to the case's mean latency: a slope bigger than
  10% of the mean per run counts as slowing (or improving, when
  negative). Latency is noisy, so the label is a signal to look at
  the case, not a verdict.

The trend lists the **slowest growing** cases — the ones trending
slower, ranked by slope relative to their mean latency — so a case
that keeps passing but creeps from 50 ms to 200 ms shows up before
it starts tripping its latency budget. A case with fewer than two
latency samples has no slope and no trend. The per-case table shows
each case's first-to-last latency alongside its pass rate and score
movement, and the JSON trend carries the full latency history per
case.

### Latency-trend CI gate

A trend report is a warning until it can fail a build. Two flags
turn the latency slope into a gate:

```bash
# Fail when any case's latency slope exceeds +2 ms per run
python -m agent_evals.trends --reports-dir reports/ --fail-on-trend 2.0

# Fail when any case is labelled "slowing" at all
python -m agent_evals.trends --reports-dir reports/ --fail-on-slowing
```

`--fail-on-trend N` fails (exit 1) when any case's least-squares
latency slope exceeds N ms per run. The comparison is strict — a
slope exactly at the threshold passes — so the threshold is a
budget, not a tripwire, and a case with fewer than two latency
samples has no slope and never trips the gate. `--fail-on-slowing`
fails when any case carries the `slowing` label (slope bigger than
10% of its mean latency per run), which catches slow creep on fast
cases whose absolute slope is too small for `--fail-on-trend` to
notice. Either flag combines with the existing newly-failing rule:
the exit code is 1 when a case newly failed, the slope gate tripped,
or a case is slowing, and 0 otherwise. The text report names the
cases that tripped the gate with their slope and mean latency, and
the JSON output carries `latency_gate_threshold_ms_per_run`,
`latency_gate_failures`, and `latency_gate_passed` (plus
`slowing_cases` with `--fail-on-slowing`), so CI can report exactly
which cases are getting slower and by how much. From Python,
`TrendReport.latency_gate_failures(threshold)` returns the tripping
cases worst first, and `latency_gate_passed(threshold)` is the
boolean form.

### Per-case token-cost trends

Latency says whether the agent is getting slower; token counts say
whether it is getting more expensive. The same trend machinery
applies to the token counts agents report: the trend report carries
a token-cost history per case and summarises it:

- **first / last / mean / min / max** tokens per run, plus the
  first-to-last change in tokens and as a percent;
- a **least-squares slope** in tokens per run, fitted against run
  index (so a case absent from a run — or a run where the agent
  reported no tokens — keeps its spacing);
- a **trend label** — `rising`, `falling`, or `flat` — from the
  slope relative to the case's mean token count: a slope bigger than
  10% of the mean per run counts as rising (or falling, when
  negative).

The trend lists the **most expensive cases** — ranked by mean token
count, so the cases that dominate the bill are visible at a glance —
and the **costliest growing** cases — the ones trending more
expensive, ranked by slope relative to their mean — so a case that
keeps passing but creeps from 100 tokens to 300 shows up before it
starts tripping its token budget. The per-run table carries each
run's total token count, and the per-case table shows each case's
first-to-last token count alongside its pass rate and latency. The
JSON trend carries the full token history per case, plus
`most_expensive` and `costliest_growing`.

Token trends only cover cases whose agent reported a token count:
an agent that returns a plain string reports no tokens, so its
cases have no token history and never appear in the cost sections —
a run with no token counts at all shows `-` in the tokens column.
A case with fewer than two token samples has no slope and no trend.

### Token-cost trend CI gate

Two flags turn the token slope into a gate, mirroring the latency
gate:

```bash
# Fail when any case's token slope exceeds +10 tokens per run
python -m agent_evals.trends --reports-dir reports/ --fail-on-cost-trend 10

# Fail when any case is labelled "rising" at all
python -m agent_evals.trends --reports-dir reports/ --fail-on-rising-cost
```

`--fail-on-cost-trend N` fails (exit 1) when any case's
least-squares token slope exceeds N tokens per run. The comparison
is strict — a slope exactly at the threshold passes — so the
threshold is a budget, not a tripwire, and a case with fewer than
two token samples has no slope and never trips the gate.
`--fail-on-rising-cost` fails when any case carries the `rising`
label (slope bigger than 10% of its mean token count per run),
which catches cost creep on cheap cases whose absolute slope is too
small for `--fail-on-cost-trend` to notice. Either flag combines
with the existing newly-failing, latency-gate, and slowing rules:
the exit code is 1 when any of them trips, and 0 otherwise. The
text report names the cases that tripped the gate with their slope
and mean token count, and the JSON output carries
`cost_gate_threshold_tokens_per_run`, `cost_gate_failures`, and
`cost_gate_passed` (plus `rising_cost_cases` with
`--fail-on-rising-cost`). From Python,
`TrendReport.cost_gate_failures(threshold)` returns the tripping
cases worst first, and `cost_gate_passed(threshold)` is the boolean
form.

### Per-tag case-wins CI gate

A run can win the aggregate while losing a whole tag case by case —
the tag one run keeps losing on is visible in the `Case wins by
tag:` breakdown, and `--fail-on-lose-per-tag RUN` turns it into a
gate:

```bash
python -m agent_evals.trends --reports-dir reports/ \
    --fail-on-lose-per-tag baseline.json
```

It fails (exit 1) when the named baseline run won strictly more
cases under any tag than any other run in the history (a tie in wins
under a tag is not a loss), mirroring the `--fail-on-lose-per-case`
gate on the two-run comparison but per tag, using the
`case_wins_by_tag` breakdown. The run is named by its path, the
same identifier the per-run table uses (usually the report
filename); naming a run that is not in the history is a clean
error. It combines with the existing newly-failing, latency-gate,
slowing, cost-gate, and rising-cost rules: the exit code is 1 when
any of them trips, and 0 otherwise. The text report names the tags
and runs that tripped the gate with their win counts, and the JSON
output carries `per_tag_gate_baseline`, `per_tag_gate_failures`,
and `per_tag_gate_passed`. From Python,
`TrendReport.per_tag_losers_to(baseline)` returns the tripping
(tag, run) pairs, and `per_tag_gate_passed(baseline)` is the
boolean form.

## JUnit XML export

Most CI systems understand JUnit XML even though they know nothing
about eval harnesses. `--junit results.xml` writes the same run as
one `<testsuite>` (named after the suite), with one `<testcase>` per
case and the latency in seconds:

```bash
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --junit results.xml
```

Or from Python:

```python
from agent_evals import to_junit_xml

xml = to_junit_xml(report)
report.save_junit("results.xml")
```

A case that failed its checks becomes a `<failure>` whose message is
the result's detail; a case that could not be scored at all — a
timeout, an agent crash, or a scorer error — becomes an `<error>`
instead, because the failure was in the harness or the agent, not in
the answer. A budget violation is a `<failure>`: the answer was
right but too slow, and the detail says by how much. The suite
version, fingerprint, and weighted score ride along as
`<properties>`, so a CI job can tell which eval set a run was
measured against. Agent output can contain control characters that
are illegal in XML 1.0, so details are sanitised before they are
written (anything below U+0020 other than tab, newline, and carriage
return becomes U+FFFD). `--junit` is not supported with `--repeat`,
which reports stability across runs rather than a single run.

## Eval-set versioning

A suite file may carry an optional `"version"` label, e.g.
`{"name": "calculator", "version": "1.1", "cases": [...]}`. The label
is a human marker only — what identifies a set is its fingerprint,
a short SHA-256 of the suite's name and cases. Relabelling a version
without touching a case keeps the same fingerprint; changing any
case changes it even if the label was not bumped. Every run report
records `suite_version`, `suite_fingerprint`, and a
`case_fingerprint` per result, so any two reports can be diffed for
both verdict movement and set movement (see above).

## Output diffs on failures

When an `exact` case fails, the report carries a unified diff of the
expected output vs the actual output, so a regression is visible at a
glance instead of requiring two blobs to be compared by eye. The diff
is in the JSON report as `"diff"` on the failing result, and printed
under the failing row in the text summary (capped at 30 lines there;
the JSON report keeps it whole):

```
bad-1                  FAIL      0.00      0.1       -  expected 'alpha\nbeta', got 'alpha\ngamma'
    --- expected
    +++ actual
    @@ -1,2 +1,2 @@
     alpha
    -beta
    +gamma
```

Only `exact` cases carry a diff: other scorers have no expected text
to diff against — `contains` checks for a substring, `numeric` and
`json_path` compare values, and the judge scorer's rationale is already
in the detail. A passing case has `"diff": null`.

## Repeated runs and flaky cases

A single run cannot tell a genuinely broken case from a flaky one:
an agent that answers nondeterministically passes a case sometimes
and fails it other times. Run the suite N times and aggregate:

```bash
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --repeat 5
```

Or from Python:

```python
from agent_evals import repeat_suite, format_stability

stability = repeat_suite(suite, agent, repetitions=5)
print(format_stability(stability))
```

Each case gets a pass rate over the N runs plus its mean latency and
mean score. Each case also carries its min/max latency and min/max
score across the repetitions, with the spread between them
(`"min_latency_ms"`, `"max_latency_ms"`, `"latency_spread_ms"`,
`"min_score"`, `"max_score"`, `"score_spread"` in the JSON, and
`latency ms` / `score` range columns in the text table, e.g.
`0.0-3.4` and `0.50-1.00`), so a case whose mean looks steady but
whose slowest run was far above its fastest — or whose score wobbled
while still passing — is visible instead of averaged away: a case
with a wide latency spread is one slow run away from tripping its
budget, and a case with a wide score spread is answering
inconsistently even when it passed every time. A case is **flaky** when its pass rate is strictly between
0 and 1: it passed at least once and failed at least once, so the
verdict is not reproducible. That is the signal to look at the agent
(nondeterminism, a race, a timeout that is too tight) or at the case
(a scorer too brittle for the agent's output), rather than treating
the run as a clean pass or a clean fail. The CLI exits 0 only when
every case passed every time; `--report` writes the stability report
as JSON. In the JSON report each case carries its run count, passes,
fails, and flakiness flag (`"runs"`, `"passes"`, `"fails"`,
`"flaky"`), and the text summary lists the flaky cases by name with
their pass counts. Passes are threshold-aware: a case's pass
threshold decides the verdict in every run, so a case that passes
its checks on a low score still fails when the score is below its
threshold, and a partial-credit case passes when its score reaches
it. The report carries the threshold per case — `"threshold"` in the
JSON (null when the case has none), a `threshold` column in the text
table (`>=0.75`, or `-` with no threshold) — plus a
`"below_threshold"` flag per case, and the text summary lists the
cases whose mean score does not reach their threshold, so a case
that fails on its threshold instead of its scorer says so. A
threshold change is already part of the case fingerprint, so
changing a threshold changes the case a stability report is
measuring, not just its verdict. `repetitions` must be a positive integer. Tag filters apply
to repeated runs too: `--tag smoke --repeat 5` repeats only the
smoke cases, and the stability report records the filter that was
applied — `tag_filter` in the JSON report (null when no filter was
given) and a `Tags: ...` line in the text summary — so a report
says which subset of the suite it covers. From Python,
`repeat_suite(suite, agent, 5, tags=["smoke"])` is the same run,
with `tag_mode="all"` and `exclude_tags=["slow"]` available.

The stability report also carries a per-tag pass-rate breakdown,
the same shape as a single run's `tag_breakdown` but aggregated
over repetitions: `tag_breakdown` in JSON maps each tag to its case
count, total passes, total case-runs, pass rate, mean score, and
how many cases under the tag were flaky, and the text summary ends
with a `Per-tag pass rates:` section. A case carrying several tags
counts under each of them; untagged cases appear under no tag.

The stability report also captures each case's actual output, so a
flaky or changed case can be inspected without re-running the
suite: each case carries `"output"` — a bounded excerpt of the
output from the last repetition — plus `"distinct_outputs"`, every
distinct output seen across the repetitions in first-seen order,
and `"distinct_output_count"`; the text summary has a `Case
outputs (last run):` section listing every case's last output,
with the other answers a flaky case gave under `also saw:`. A case
whose last run produced no output — a timeout or an agent error —
has `"output": null` and an empty distinct list. Excerpts are
capped at 500 characters (a longer output is cut with a marker
naming how much was cut) and at most 5 distinct outputs are kept
per case, so a case that answers differently every run stays
bounded. Outputs are redacted before capture: API-key-shaped
strings (`sk-…`), GitHub and Slack tokens, `Bearer` tokens, and
labelled secrets (`api_key=…`, `password: …`, `token=…`) are
replaced with `[REDACTED]`. That is a shape check, not a
guarantee — a secret in an unusual shape still lands in the
report — so do not put real secrets in prompts you eval, and
treat stability reports as potentially containing agent output.

Pass `--repeat N --fail-on-output-change` to fail the run when a
case's output changed across the repetitions, even when it passed
every time:

```bash
python -m agent_evals.cli --suite examples/calculator.json \
    --agent examples.calculator_agent:agent --repeat 5 \
    --fail-on-output-change
```

A case trips the gate when it produced more than one distinct
output across the repetitions (`"distinct_output_count" > 1` in
the JSON report — `"output_changed"` per case, and an
`"output_changed"` list of case ids on the report), whatever its
verdict: a case that failed every run with a different wrong answer
each time changed its output too. The gate only changes the exit
code when the run would otherwise pass — a flaky or always-failing
case already fails it — so in practice it bites when a case passed
every time but answered differently, which a lenient scorer
(`contains`, `fuzzy`, a judge) would otherwise let through: the
verdict is reproducible, the output is not. Distinctness is on the
redacted, truncated excerpts the report keeps, not the raw outputs,
so two raw outputs that redact to the same excerpt count as one
answer. With one repetition a case has only one output, so the flag
requires `--repeat N` with N > 1 and is a CLI error without it.
The text summary lists the changed cases with their distinct-output
counts in an `Output changed across repetitions:` section, and the
`Case outputs` section lists the other answers a changed case gave
under `also saw:`.

When a case answered differently, the report also carries a unified
diff of each later distinct answer against the first one seen, so
what changed is visible at a glance instead of two blobs to compare
by eye — a one-word change in a multi-line answer shows just the
changed lines:

```json
"output_diffs": [
  {"from_index": 0, "to_index": 1, "diff":
   "--- first output\n+++ output 2\n@@ -1,3 +1,3 @@\n alpha\n-beta\n+delta\n gamma"}
]
```

`output_diffs` is per case in the JSON report (one entry per later
distinct output, empty for a stable case or one with no output),
and the text summary has an `Output diffs (vs first answer):`
section under the changed cases, capped at 30 lines per diff with a
marker naming how many lines were cut — the JSON keeps the whole
diff. The diffs are on the same redacted, truncated excerpts as the
distinct outputs, so a change past the 500-character excerpt cap
stays hidden, and a case whose answers were capped at 5 distinct
outputs gets diffs only for the answers the report kept.

### Flaky-case history across stability reports

One stability report says which cases flipped in a single burst of
repeated runs. A directory of stability reports says which cases
*keep* flipping — a case that is flaky in every report is a
different problem from one that flipped once and has been stable
since:

```bash
python -m agent_evals.flaky_history --reports-dir stability/
python -m agent_evals.flaky_history --reports-dir stability/ \
    --json flaky-history.json
```

Or from Python:

```python
from agent_evals import compare_flaky_history, format_flaky_history
from agent_evals import load_stability_reports_dir

history = compare_flaky_history(
    load_stability_reports_dir("stability/"))
print(format_flaky_history(history))
```

The history shows, per case, its pass-rate history and flaky
history across the reports, and groups cases into **persistently
flaky** (flaky in at least two reports), **flaky in the latest
report** (the live signal), **newly flaky** (stable in every earlier
report, flaky in the latest one), and **stopped flaky** (flaky
before, stable now). A case that first appears flaky in the latest
report was never stable before, so it counts as flaky in the latest
report but not as newly flaky; a case added or removed mid-history
gets no verdict for the reports it was not part of, so it does not
skew the other cases' histories. The history is threshold-aware:
each case carries the pass threshold in effect per report
(`threshold_history` in the JSON, null when the case has none or
was absent) alongside its mean score, and when a case moves
between the flaky and stable groups the history says why — a
transition is flagged threshold-explained when the threshold
changed between the two reports bracketing the move while the mean
score stayed the same, so a case that only started flipping
because its bar moved is not mistaken for an agent regression; a
move with a genuine score change reads as score movement instead.
The text summary annotates both kinds in the newly and stopped
sections and lists the threshold-explained transitions as their
own section. The JSON history carries the same
groups plus per-case totals (`total_runs`, `total_passes`,
`total_fails`, `flaky_reports`) and the pass-rate history, so CI
can track a case's reliability over time. The CLI exits 1 while any
case is flaky in the latest stability report, 0 otherwise, so it
can gate a CI step on current flakiness — a case that stopped
flipping passes the gate, whatever its history says. `--fail-on-newly-flaky`
narrows that gate to fresh instability only: it exits 1 when a case
just started flipping (stable in every earlier report, flaky in the
latest one) and 0 otherwise, so a case that was already known-flaky
does not block the run — only a new regression fails CI. A case that
first appears flaky in the latest report was never stable before, so
it is not newly flaky and passes the narrow gate. `--fail-on-persistent-flaky N`
is the other narrow gate: it exits 1 only when a case has been flaky
in each of the last N consecutive stability reports — a genuinely
stuck-flaky case — and 0 otherwise, so a case that just started
flipping, one that first appeared flaky in the latest report, and
one whose flakiness was interrupted by a stable report all pass it;
the streak has to be unbroken, so a case that flips on and off does
not count however many reports it was flaky in. From Python,
`CaseFlakyHistory.flaky_streak` is the trailing run of flaky
reports and `FlakyHistoryReport.stuck_flaky_cases(N)` lists the
cases at or past it, longest streak first, and the per-case JSON
carries `"flaky_streak"` alongside `"flaky_reports"`; the text
summary adds a `Stuck flaky` section when the flag is given. N must
be at least 2: one flaky report is a single burst, not a stuck case.
The two narrow gates combine — either one tripping fails the run —
and with either given the default gate (any case flaky in the latest
report) does not apply. Files in the
directory that are not stability reports (single-run reports, bad
JSON) are skipped with a warning, not an error.

## Report format

```json
{
  "suite": "kv-store",
  "suite_version": "1.1",
  "suite_fingerprint": "f2a43e864e07",
  "started_at": "2026-11-21T20:52:00+00:00",
  "ended_at": "2026-11-21T20:52:00+00:00",
  "total": 8,
  "passed": 8,
  "pass_rate": 1.0,
  "total_weight": 9,
  "earned_weight": 9.0,
  "weighted_score": 1.0,
  "budget_violations": 0,
  "cost_violations": 0,
  "tag_breakdown": {
    "smoke": {"cases": 2, "passed": 2, "pass_rate": 1.0,
              "weighted_score": 1.0}
  },
  "total_latency_ms": 1.234,
  "total_tokens": null,
  "results": [
    {"case_id": "set-a", "passed": true, "detail": "exact match",
     "latency_ms": 0.123, "tokens": null, "output": "OK",
     "timed_out": false, "score": 1.0, "weight": 1.0,
     "max_latency_ms": null, "budget_violated": false,
     "case_fingerprint": "a1b2c3d4e5f6", "diff": null,
     "tags": ["smoke"]}
  ]
}
```

## Examples

- `examples/calculator_agent.py` — evaluates arithmetic in the prompt
  with a safe AST walk (no `eval()`), returns the result as a string.
- `examples/kv_agent.py` — a stateful in-memory key-value store speaking
  `SET` / `GET` / `DEL` / `EXISTS`, so a suite can SET in one case and
  GET in a later one.
- `examples/support_agent.py` — a canned support agent answering refund
  questions, so `examples/support.json` can show the judge scorer:
  one case passes outright, one earns partial credit against its
  rubric.

## Tests

```bash
make test    # python3 -m unittest discover -s tests -v
make demo    # run both example suites through the CLI
```

## Roadmap

- ~~Per-case timeouts, so a hung agent fails the case instead of the run.~~ (done in v0.1.3)
- ~~Weighted cases and partial credit.~~ (done in v0.1.4)
- ~~Parallel case execution for slow agents.~~ (done in v0.1.5)
- ~~Comparing two run reports to catch regressions.~~ (done in v0.2.0)
- ~~Latency budgets per case, so a case that passes but gets too slow fails.~~ (done in v0.3.0)
- ~~Repeated runs that flag flaky cases by per-case pass rate.~~ (done in v0.4.0)
- ~~Judge / LLM-as-judge scorer: a pluggable judge that scores free-form
  output against a rubric, with a deterministic built-in stub judge
  and an HTTP judge for real LLM endpoints.~~ (done in v0.5.0)
- ~~Eval-set versioning with run diffing: versioned eval sets (hash +
  version id in run reports) and a diff that flags cases
  added/removed/changed and attributes score deltas to set changes
  vs agent changes.~~ (done in v0.6.0)
- ~~Per-case output diffs: when an exact-match case fails, the report
  carries a unified diff of the expected output vs the actual output
  (in JSON and in the text summary), so a regression is visible at a
  glance.~~ (done in v0.7.0)
- ~~Compare across a reports directory: per-case pass rates over time,
  score trends, newly failing / newly passing cases, and the worst
  regressions in the history (not just between two runs).~~ (done in
  v0.8.0)
- ~~Per-case latency trends: first/last/mean/min/max latency, a
  least-squares slope per run, and a slowest-growing list, so a case
  that keeps passing but gets steadily slower is visible before it
  trips its latency budget.~~ (done in v0.9.0)
- ~~Latency-trend CI gate: `--fail-on-trend N` fails the trend run
  when any case's latency slope exceeds N ms per run, and
  `--fail-on-slowing` fails it when any case is labelled slowing,
  so latency creep can gate CI before a case trips its latency
  budget.~~ (done in v0.10.0)
- ~~JUnit XML export: `--junit results.xml` writes a run as JUnit
  XML — check failures as `<failure>`, timeouts, agent crashes,
  and scorer errors as `<error>`, budget violations as
  `<failure>` — so CI systems can ingest eval results.~~ (done in
  v0.11.0)
- ~~Case tags with `--tag` filtering: cases carry a `tags` list, and
  `--tag smoke` runs only the matching cases (`--tag-mode all`
  requires every tag), with tags recorded per result in the JSON
  report and shown in the summary.~~ (done in v0.12.0)
- ~~`--exclude-tag` filtering: skip the cases carrying a tag
  (`--exclude-tag slow`), repeatable, combining with `--tag`
  (select first, then exclude); an excluded tag that matches no
  case is a clean error, same as an unmatched `--tag`.~~ (done in
  v0.13.0)
- ~~`--list-tags` and per-tag pass rates: `--list-tags` lists every
  tag in the suite with its case count and exits without running
  the agent, and a run report carries a per-tag pass-rate
  breakdown (`tag_breakdown` in JSON, a `Per-tag pass rates:`
  section in the text summary), so a tag that keeps failing is
  visible at a glance.~~ (done in v0.14.0)
- ~~Per-tag filtering for `--repeat` stability reports: the `--tag`
  / `--exclude-tag` filters apply to repeated runs too, and the
  stability report records which tag filter was applied
  (`tag_filter` in JSON, a `Tags: ...` line in the text summary),
  so a stability report says which subset of the suite it covers.~~
  (done in v0.15.0)
- ~~Per-tag pass-rate breakdowns in `--repeat` stability reports:
  the stability report carries a `tag_breakdown` (JSON) and a
  `Per-tag pass rates:` section (text summary), aggregated over
  repetitions with a flaky count per tag, so a tag that keeps
  failing or flipping is visible at a glance.~~ (done in v0.16.0)
- ~~Flaky-case history across stability reports: per-case
  pass/fail history across a directory of `--repeat` reports —
  persistently flaky, newly flaky, and stopped-flaky cases, with a
  `fails` count and a flaky-case list in each stability report —
  so a case that keeps flipping is visible as a history, not a
  single burst, and the CLI gates on flakiness in the latest
  report.~~ (done in v0.17.0)
- ~~Per-case token budgets: a case may carry a `max_tokens`
  budget, and a case that passes its checks but whose agent
  reported more tokens than the budget is a cost violation
  instead of a pass (reported as `COST`, with a
  `cost_violations` count in the JSON report), and
  `--fail-on-cost` makes cost violations fail the CLI run, so
  token spend can gate CI the same way latency budgets do. The
  budget only applies when the agent reports a token count.~~
  (done in v0.18.0)
- ~~Cost-aware trend reports: per-case token-cost trends across a
  reports directory — first/last/mean/min/max tokens, a
  least-squares token slope per run, and a rising/falling/flat
  label — plus a most-expensive ranking and a costliest-growing
  list, with `--fail-on-cost-trend N` and `--fail-on-rising-cost`
  CI gates, so a case that keeps passing but gets steadily more
  expensive is visible before it trips its token budget. Token
  trends only cover cases whose agent reports a token count.~~
  (done in v0.19.0)
- ~~Per-model comparison view: run the same suite against several
  agents (or models) and get one comparison view — per-case and
  aggregate scores, latency, and token/cost totals side by side,
  with a winner per case and an overall ranking — as a CLI entry
  (`python -m agent_evals.model_compare --agent name=module:attr
  ...`) and from Python (`compare_models` /
  `format_model_comparison`).~~ (done in v0.20.0)
- ~~Compare saved reports side by side: a two-run diff shows
  per-case score, latency, and token/cost deltas in one table,
  names an overall winner (weighted score, then pass rate, then
  lowest latency, then lowest tokens), and carries the total token
  delta in the headline and in the JSON output, so a run that
  passes everything but got slower or more expensive is visible
  at a glance.~~ (done in v0.21.0)
- ~~`--fail-on-lose` CI gate for the per-model comparison:
  `python -m agent_evals.model_compare ... --fail-on-lose
  BASELINE` exits 1 when the named baseline agent beats any
  other agent in the comparison (weighted score, then pass rate,
  then lowest total latency — an exact tie is not a loss), so a
  candidate agent that regresses against the baseline fails CI
  instead of just losing a row in the table.~~ (done in v0.22.0)
- ~~Per-case variant of the `--fail-on-lose` gate:
  `--fail-on-lose-per-case BASELINE` exits 1 when the named
  baseline agent won strictly more individual cases than any
  other agent (a tie in case wins is not a loss), so a candidate
  that loses case by case fails CI even if it wins the aggregate;
  the comparison JSON also carries a `case_wins` count per
  agent.~~ (done in v0.23.0)
- ~~Per-case-wins gate for the two-run comparison: the diff counts
  case wins per run (higher score wins a shared case, ties broken
  by lowest latency; a case both runs scored 0 on, an exact tie,
  or a new/removed case counts for nobody), prints them and
  carries them in the JSON, and `--fail-on-lose-per-case` exits 1
  when the baseline run won strictly more individual cases than
  the current run (a tie is not a loss), so a run that loses case
  by case fails CI even if it wins the aggregate.~~ (done in
  v0.24.0)
- ~~Per-tag case wins in the per-model comparison: the multi-agent
  comparison view breaks case wins down per tag — which agent won
  how many cases under each tag, with the cases no agent won
  recorded as ties and not counted as wins — in the text summary
  (`Case wins by tag:`) and in the JSON (`case_wins_by_tag`), with
  each case's tags in its per-case row, so a tag one agent keeps
  losing on is visible at a glance.~~ (done in v0.25.0)
- ~~Per-tag case wins in the two-run comparison: the two-run diff
  breaks case wins down per tag the same way — which run won how
  many cases under each tag, with the cases no run won recorded
  as ties — in the text summary (`Case wins by tag:`) and in the
  JSON (`case_wins_by_tag`), with each case's tags in its per-case
  row, so a tag one run keeps losing on is visible at a glance.~~
  (done in v0.26.0)
- ~~Per-tag case wins in the trend report: the trend across a
  reports directory breaks case wins down per tag the same way —
  which run won how many cases under each tag, with the cases no
  run won recorded as ties — in the text summary (`Case wins by
  tag:`) and in the JSON (`case_wins_by_tag`), with each case's
  tags in its per-case row, so a tag one run keeps losing on is
  visible at a glance. A case wins the run with its highest score
  over the history, ties broken by lowest latency; a case every
  run scored 0 on, an exact tie, or a case present in only one run
  has no winner.~~ (done in v0.27.0)
- ~~Per-tag case-wins CI gate for the trend report:
  `--fail-on-lose-per-tag RUN` exits 1 when the named baseline run
  won strictly more cases under any tag than any other run in the
  history (a tie in wins under a tag is not a loss), so a run that
  loses a whole tag case by case fails CI even if it wins the
  aggregate — the per-tag variant of the `--fail-on-lose-per-case`
  gate, using the `case_wins_by_tag` breakdown.~~ (done in v0.28.0)
- ~~JSON-subset scorer: `json_subset` checks that the output JSON
  contains every expected field with a matching value, recursively,
  while extra fields are ignored — a subset match, not a full
  equality — with partial credit per matched leaf value, so an agent
  that returns JSON with fields you did not ask for can still be
  scored on the fields you did.~~ (done in v0.29.0)
- ~~Fuzzy similarity scorer: `fuzzy` passes when the output is
  close enough to an expected string — a `difflib` SequenceMatcher
  ratio at or above a `threshold` (default 0.8) — with partial
  credit equal to the ratio, so a rephrased answer, a typo, or an
  extra word can still pass without an exact match.~~ (done in
  v0.30.0)
- ~~`starts_with` scorer: `starts_with` passes when the output
  starts with a fixed prefix, with partial credit equal to the
  fraction of the prefix matched from the start, so an output that
  gets the first few words right still earns part of its weight.~~
  (done in v0.31.0)
- ~~`ends_with` scorer: `ends_with` passes when the output
  ends with a fixed suffix, with partial credit equal to the
  fraction of the suffix matched from the end, so an output that
  gets the last few words right still earns part of its weight.~~
  (done in v0.32.0)
- ~~`not_contains` scorer: `not_contains` passes when the output
  contains none of the listed substrings — the mirror of
  `contains_all` — with partial credit equal to the fraction of
  listed substrings absent, so an output that slips in one
  forbidden phrase still earns most of its weight.~~
  (done in v0.33.0)
- ~~Case-insensitive string scorers: the six string scorers
  (`contains`, `contains_all`, `contains_any`, `not_contains`,
  `starts_with`, `ends_with`) accept an optional
  `"ignore_case": true`, which case-folds both the expected strings
  and the output before comparing, so `"Hello"` matches `"hello"`
  and a forbidden phrase fails `not_contains` in any casing —
  with scores and partial credit unchanged, details still naming
  the substrings as written, and a non-boolean value rejected as a
  scorer error.~~ (done in v0.34.0)
- ~~`ignore_case` for the `exact` scorer: `exact` accepts an optional
  `"ignore_case": true`, which case-folds both the expected string
  and the output before comparing, so `"Hello"` matches `"hello"` —
  with the score still all-or-nothing, the option defaulting to off,
  and a non-boolean value rejected as a scorer error.~~ (done in v0.35.0)
- ~~`ignore_case` for the `fuzzy` and `regex` scorers: `fuzzy` accepts
  an optional `"ignore_case": true`, which case-folds both strings
  before the SequenceMatcher ratio, and `regex` accepts an optional
  `"ignore_case": true`, which matches with `re.IGNORECASE` — with
  scores and partial credit unchanged, the option defaulting to off,
  and a non-boolean value rejected as a scorer error.~~ (done in v0.36.0)
- ~~`length` scorer: `length` passes when the output's length falls in
  `[min_length, max_length]` — at least one bound required, a missing
  bound unbounded on that side — measured in characters by default or
  in words with `"unit": "words"`, with linear partial credit falling
  to 0 at a length of 0 (too short) or twice the maximum (too long),
  and non-integer, negative, or inverted bounds rejected as scorer
  errors.~~ (done in v0.37.0)
- ~~`range` scorer: `range` passes when the first number in the output
  falls in `[min, max]` — at least one bound required, a missing bound
  unbounded on that side — with linear partial credit falling to 0 one
  range width outside the bound (or one bound magnitude with a single
  bound), an output with no number scoring 0, and non-numeric or
  inverted bounds rejected as scorer errors.~~ (done in v0.38.0)
- ~~`json_equals` scorer: `json_equals` passes when the output JSON is
  deeply equal to the expected value — full equality, not a subset,
  so extra keys fail — with numbers compared numerically (`1` equals
  `1.0`), `bool` never accepted as `int`, an optional `ignore_order`
  that compares arrays as multisets, an invalid-JSON output scoring
  0.0, and a non-serialisable `expected` rejected as a scorer
  error.~~ (done in v0.39.0)
- ~~`tolerance` for the `json_equals` scorer: an optional `tolerance`
  compares numbers within that tolerance instead of requiring exact
  numeric equality, recursively — deep equality otherwise unchanged,
  `bool` still never accepted as `int`, invalid-JSON output still
  scoring 0.0, `ignore_order` still comparing arrays as multisets
  (matched pairwise under tolerance), and a non-numeric or negative
  `tolerance` rejected as a scorer error.~~ (done in v0.40.0)
- ~~`tolerance` for the `range` scorer: an optional `tolerance`
  widens the accepted band by that amount on each bounded side —
  the value passes when it falls in `[min - tolerance,
  max + tolerance]` — with the partial-credit falloff computed
  from the widened band, so a float answer that is close but just
  outside the range still passes; validated the same way as the
  `json_equals` tolerance (non-numeric, negative, NaN, or infinite
  rejected as a scorer error), and a tolerance of 0 keeps the old
  behaviour exactly.~~ (done in v0.41.0)
- ~~`contains_regex` scorer: `contains_regex` passes when the regex
  matches anywhere in the output — the strict counterpart of
  `regex`, so a non-string `pattern` is a scorer error instead of
  being stringified — with an invalid regex also a scorer error,
  `ignore_case` composing through `re.IGNORECASE`, and the scorer
  flowing through suite JSON like the other scorers.~~ (done in v0.42.0)
- ~~Per-case pass thresholds: a case may carry a `threshold` in [0, 1]
  and passes when its scorer's score reaches it — so a partial-credit
  case can pass without a full score, and a case its scorer passes on
  a low score can still fail — with the threshold in the case
  fingerprint and per result in the JSON report, the verdict reason
  in the detail, and timeouts, agent errors, and scorer errors still
  failing whatever the threshold is; a non-numeric or out-of-range
  threshold is rejected when the suite loads.~~ (done in v0.43.0)
- ~~Threshold-aware stability reports: a `--repeat` report carries
  each case's pass threshold (`"threshold"` in the JSON, null when
  the case has none; a `threshold` column in the text summary) and
  a `"below_threshold"` flag, and the text summary lists the cases
  whose mean score does not reach their threshold — so a case that
  passes on raw score but fails its threshold reads as failing
  with the reason visible, and a partial-credit case that only
  passes because of its threshold says so; the pass counts were
  already threshold-aware, and changing a threshold already
  changes the case fingerprint.~~ (done in v0.44.0)
- ~~Threshold-aware flaky history: a flaky-history report records
  each case's pass threshold in effect per report
  (`"threshold_history"` in the JSON, null when the case has none
  or was absent) alongside its mean score, and when a case moves
  between the flaky and stable groups the history says why — a
  transition is flagged threshold-explained when the threshold
  changed between the two reports bracketing the move while the
  mean score stayed the same, so a case that only started flipping
  because its bar moved is not mistaken for an agent regression,
  and a move with a genuine score change reads as score movement
  instead; the text summary annotates both kinds in the newly and
  stopped sections and lists the threshold-explained transitions
  as their own section.~~ (done in v0.45.0)
- ~~`one_of` scorer: `one_of` passes when the stripped output
  equals one of a listed set of allowed values — the scorer for
  classification-style evals, an answer that has to be "yes", "no",
  or "maybe" — with whole-output equality like `exact` (not
  containment), all-or-nothing scoring, an optional
  `"ignore_case": true`, and a missing, non-list, or empty
  `values` rejected as a scorer error.~~ (done in v0.46.0)
- ~~`--fail-on-newly-flaky` CI gate for the flaky-history CLI:
  `python -m agent_evals.flaky_history --reports-dir stability/
  --fail-on-newly-flaky` exits 1 only when a case just started
  flipping — stable in every earlier report, flaky in the latest
  one — and 0 otherwise, so a case that was already known-flaky
  does not block the run and only fresh instability fails CI; a
  case that first appears flaky in the latest report was never
  stable before, so it is not newly flaky and passes the narrow
  gate, while the default gate (any case flaky in the latest
  report) is unchanged without the flag.~~ (done in v0.47.0)
- ~~`--fail-on-persistent-flaky` CI gate for the flaky-history CLI:
  `python -m agent_evals.flaky_history --reports-dir stability/
  --fail-on-persistent-flaky 3` exits 1 only when a case has been
  flaky in each of the last 3 consecutive stability reports — a
  genuinely stuck-flaky case — and 0 otherwise, so a case that
  just started flipping, one that first appeared flaky in the
  latest report, and one whose flakiness was interrupted by a
  stable report all pass the gate; the streak has to be unbroken,
  and N must be at least 2. From Python,
  `CaseFlakyHistory.flaky_streak` is the trailing run of flaky
  reports, `FlakyHistoryReport.stuck_flaky_cases(N)` lists the
  cases at or past it longest streak first, and the per-case JSON
  carries `"flaky_streak"`; the text summary adds a `Stuck flaky`
  section when the flag is given, and the two narrow gates
  combine, while the default gate (any case flaky in the latest
  report) is unchanged without the flags.~~ (done in v0.48.0)
- ~~`levenshtein` scorer: an edit-distance similarity scorer —
  `{"type": "levenshtein", "expected": "hello world",
  "threshold": 0.8}` passes when `1 - distance / max_len` reaches
  the threshold (default 0.8, must be in [0, 1]), where the
  distance is the Levenshtein edit distance (insertions,
  deletions, substitutions) on the stripped strings, so a
  one-character typo costs more in a short answer than in a long
  one; the score is the similarity itself, so a near miss still
  earns partial credit, and the detail names the distance and the
  similarity. It accepts an optional `"ignore_case": true` like
  `fuzzy`, and a missing `expected`, a threshold outside [0, 1],
  or a non-boolean `ignore_case` is a scorer error.~~ (done in
  v0.49.0)
- ~~`--fail-on-score` CI gate for the run CLI:
  `python -m agent_evals.cli --suite ... --agent ... --fail-on-score
  0.9` exits 1 when a case passes its checks but scores below 0.9 —
  a partial-credit pass at a per-case threshold, or a `fuzzy` /
  `levenshtein` pass at a similarity under the bar — and 0
  otherwise, so answer quality can gate CI, not just pass/fail; a
  score exactly at the threshold passes, a case that fails its
  checks, times out, or errors already fails the run, and a budget
  or cost violation is not a scored result, so neither trips the
  gate; it composes with `--fail-on-budget` and `--fail-on-cost`,
  and a threshold outside [0, 1] is rejected as a CLI error.~~
  (done in v0.50.0)
- ~~Per-case output capture in `--repeat` stability reports: each
  case carries its actual output — `"output"` is a bounded excerpt
  of the last run's answer and `"distinct_outputs"` lists every
  distinct answer seen across the repetitions, so a flaky case's
  flipping answers can be inspected without re-running the suite —
  in the JSON report and in a `Case outputs (last run):` section of
  the text summary, with a case that produced no output shown as
  `(no output)`; excerpts are capped at 500 characters and at most
  5 distinct outputs are kept per case, and secret-shaped text
  (API keys, `Bearer` and GitHub/Slack tokens, labelled
  `api_key=`/`password=`/`token=` values) is redacted to
  `[REDACTED]` before capture, with the handling documented in the
  README.~~ (done in v0.51.0)
- ~~`--fail-on-output-change` CI gate for the run CLI:
  `python -m agent_evals.cli --suite ... --agent ... --repeat 5
  --fail-on-output-change` exits 1 when a case produced more than
  one distinct output across the repetitions, even when it passed
  every time — a case that failed or flipped already fails the run,
  so the gate only bites on a case that passed on a lenient scorer
  while answering differently — with `"output_changed"` per case
  and an `"output_changed"` list on the stability report, and a
  CLI error when the flag is given without `--repeat N` with N >
  1; distinctness is on the redacted, truncated excerpts the
  report keeps.~~ (done in v0.52.0)
- ~~Per-case output diffs across repetitions: when a case answered
  differently across the repetitions, the stability report carries
  a unified diff of each later distinct answer against the first
  one seen (`"output_diffs"` per case in the JSON, one entry per
  later output with `from_index`/`to_index`/`diff`), so what
  changed between the answers is visible at a glance instead of
  two blobs to compare by eye — a one-word change in a multi-line
  answer shows just the changed lines — with an `Output diffs (vs
  first answer):` section in the text summary capped at 30 lines
  per diff; a stable case, or one with no output, has no diffs,
  and the diffs are on the same redacted, truncated excerpts as
  the distinct outputs.~~ (done in v0.53.0)
- ~~`count` scorer: `count` passes when the output contains a
  substring a bounded number of times — `{"type": "count",
  "substring": "step", "min": 2, "max": 3}` — with at least one
  of `min`/`max` required, non-overlapping occurrences, partial
  credit like `length` (below the minimum the score is `n / min`,
  above the maximum it falls linearly to 0 at twice the maximum),
  a maximum of 0 forbidding any occurrence, an optional
  `"ignore_case": true`, and a missing, empty, or non-string
  `substring`, a non-integer or negative bound, `min` above `max`,
  or neither bound given rejected as a scorer error.~~ (done in
  v0.54.0)
- ~~`regex_count` scorer: `regex_count` passes when a regex matches
  a bounded number of times — `{"type": "regex_count",
  "pattern": "\\d+", "min": 2, "max": 3}` — with at least one
  of `min`/`max` required, non-overlapping matches counted with
  `re.finditer` (a pattern with capturing groups counts matches,
  not groups), partial credit like `count` (below the minimum the
  score is `n / min`, above the maximum it falls linearly to 0 at
  twice the maximum), a maximum of 0 forbidding any match, an
  optional `"ignore_case": true` matching with `re.IGNORECASE`,
  and a missing or non-string `pattern`, an invalid regex, a
  non-integer or negative bound, `min` above `max`, or neither
  bound given rejected as a scorer error.~~ (done in v0.55.0)
- ~~`word_count` scorer: `word_count` passes when the output has a
  bounded number of words — `{"type": "word_count", "min": 10,
  "max": 50}` — with at least one of `min`/`max` required, words
  counted as the whitespace-separated tokens of the stripped
  output (the same word count `length` uses with `"unit":
  "words"`), partial credit like `count` (below the minimum the
  score is `n / min`, above the maximum it falls linearly to 0 at
  twice the maximum), a maximum of 0 forbidding any word, and a
  non-integer or negative bound, `min` above `max`, or neither
  bound given rejected as a scorer error. Case is irrelevant to
  counting words, so there is no `ignore_case` option.~~ (done in
  v0.56.0)
- ~~`unique_words` scorer: `unique_words` passes when the output
  has a bounded number of distinct words — `{"type":
  "unique_words", "min": 5, "max": 20}` — with at least one of
  `min`/`max` required, words counted as the whitespace-separated
  tokens of the stripped output with distinctness by exact token
  (so `"hello,"` and `"hello"` are different words), partial
  credit like `count`, a maximum of 0 forbidding any word, an
  optional `"ignore_case": true` that case-folds words before
  deduping (so `"The"` and `"the"` count as one word), and a
  non-integer or negative bound, `min` above `max`, or neither
  bound given rejected as a scorer error.~~ (done in v0.56.0)
- ~~`sentence_count` scorer: `sentence_count` passes when the
  output has a bounded number of sentences — `{"type":
  "sentence_count", "min": 2, "max": 5}` — with at least one of
  `min`/`max` required, sentences counted as the non-empty
  segments of the stripped output split on runs of terminal
  punctuation (`.`, `!`, `?`), so an unterminated trailing
  sentence still counts and repeated punctuation is one
  terminator, partial credit like `count` (below the minimum the
  score is `n / min`, above the maximum it falls linearly to 0 at
  twice the maximum), a maximum of 0 forbidding any sentence, and
  a non-integer or negative bound, `min` above `max`, or neither
  bound given rejected as a scorer error. Case is irrelevant to
  counting sentences, so there is no `ignore_case` option, and
  the split is deliberately naive about abbreviations.~~ (done in
  v0.57.0)
- ~~`keyword_density` scorer: `keyword_density` passes when the
  output's keyword density falls in `[min, max]` — `{"type":
  "keyword_density", "keywords": ["step", "verify"], "min": 0.02,
  "max": 0.10}` — with density as keyword occurrences divided by
  total words, words counted as the whitespace-separated tokens of
  the stripped output (the same word count `length` uses with
  `"unit": "words"`) and an occurrence a token that equals one of
  the keywords exactly (so `"step,"` and `"stepping"` are not
  `"step"`), at least one of `min`/`max` required, bounds in [0,
  1], partial credit like `count` (below the minimum the score is
  `density / min`, above the maximum it falls linearly to 0 at
  twice the maximum), a maximum of 0 forbidding any keyword
  occurrence, an output with no words scoring 0.0 unless the
  minimum is 0, an optional `"ignore_case": true` that case-folds
  words and keywords before comparing, and an empty or missing
  `keywords` list, a non-string or multi-word keyword, a
  non-numeric bound, a bound outside [0, 1], `min` above `max`, or
  neither bound given rejected as a scorer error.~~ (done in
  v0.58.0)
- ~~`avg_sentence_length` scorer: `avg_sentence_length` passes when
  the output's average words per sentence falls in `[min, max]` —
  `{"type": "avg_sentence_length", "min": 8, "max": 25}` — with
  sentences split like `sentence_count` and words counted like
  `word_count`, partial credit like `count`, and a non-integer or
  negative bound, `min` above `max`, or neither bound given
  rejected as a scorer error.~~ (done in v0.59.0)
- ~~Per-case min/max latency and score spread in stability reports:
  each case in a `--repeat` report carries its min/max latency and
  min/max score across the repetitions, with the spread between them
  (`"min_latency_ms"`, `"max_latency_ms"`, `"latency_spread_ms"`,
  `"min_score"`, `"max_score"`, `"score_spread"` in the JSON, and
  `latency ms` / `score` range columns in the text summary), so a
  case whose mean looks steady but whose slowest run was far above
  its fastest — or whose score wobbled while still passing — is
  visible instead of averaged away.~~ (done in v0.60.0)
- ~~`readability` scorer: `readability` passes when the output's
  Flesch reading ease falls in `[min, max]` — `{"type":
  "readability", "min": 60, "max": 90}` — with sentences split
  like `sentence_count`, words counted like `word_count`, and
  syllables counted by a naive vowel-run heuristic (a silent
  trailing `e` does not count, a trailing `le` after a consonant
  is its own syllable), partial credit like `count`, a maximum of
  0 forbidding any readable text, an output with no words scoring
  as 0.0, and a non-numeric, non-finite, or boolean bound, `min`
  above `max`, or neither bound given rejected as a scorer
  error.~~ (done in v0.61.0)
- ~~`type_token_ratio` scorer: `type_token_ratio` passes when the
  output's type-token ratio (distinct words / total words) falls
  in `[min, max]` — `{"type": "type_token_ratio", "min": 0.5,
  "max": 0.9}` — with words counted like `word_count` and
  distinctness by exact token like `unique_words`, so `"hello,"`
  and `"hello"` are different words, partial credit like `count`,
  a maximum of 0 forbidding any word, an output with no words
  scoring 0.0 unless the minimum is 0, an optional
  `"ignore_case": true` that case-folds words before deduping,
  and a non-numeric, non-finite, or boolean bound, a bound
  outside [0, 1], `min` above `max`, or neither bound given
  rejected as a scorer error.~~ (done in v0.62.0)
- ~~`hapax_ratio` scorer: `hapax_ratio` passes when the
  output's hapax ratio (words used exactly once / total words)
  falls in `[min, max]` — `{"type": "hapax_ratio", "min": 0.5,
  "max": 0.9}` — the hapax counterpart of `type_token_ratio`,
  so it catches an answer that repeats one word twice and uses
  five others once where a type-token case would pass it, with
  words counted like `word_count` and distinctness by exact token
  like `unique_words`, partial credit like `count`, a maximum of
  0 forbidding any word, an output with no words scoring 0.0
  unless the minimum is 0, an optional `"ignore_case": true`
  that case-folds words before counting, and a non-numeric,
  non-finite, or boolean bound, a bound outside [0, 1], `min`
  above `max`, or neither bound given rejected as a scorer
  error.~~ (done in v0.63.0)
- ~~`stopword_ratio` scorer: `stopword_ratio` passes when the
  output's stopword ratio (words in a small built-in English
  stopword list / total words) falls in `[min, max]` — `{"type":
  "stopword_ratio", "min": 0.1, "max": 0.4}` — the stopword
  counterpart of `hapax_ratio`, so it catches a summary padded
  with function words where a hapax case would pass it, with
  words counted like `word_count` and stopwords matched by exact
  token like `unique_words`, so `"the,"` is not `"the"`, partial
  credit like `count`, a maximum of 0 forbidding any stopword,
  an output with no words scoring 0.0 unless the minimum is 0,
  an optional `"ignore_case": true` that case-folds words before
  comparing against the lowercase list, and a non-numeric,
  non-finite, or boolean bound, a bound outside [0, 1], `min`
  above `max`, or neither bound given rejected as a scorer
  error.~~ (done in v0.64.0)
- ~~`content_word_ratio` scorer: the complement of `stopword_ratio`
  — content words (words not in the stopword list) / total words
  — for cases that pin information density directly instead of
  capping filler, with words counted like `word_count` and
  content words matched by exact token like `unique_words`, so
  `"the,"` is a content word even though `"the"` is a stopword,
  partial credit like `count`, a maximum of 0 forbidding any
  content word, an output with no words scoring 0.0 unless the
  minimum is 0, an optional `"ignore_case": true` that
  case-folds words before comparing against the lowercase list,
  and a non-numeric, non-finite, or boolean bound, a bound
  outside [0, 1], `min` above `max`, or neither bound given
  rejected as a scorer error.~~ (done in v0.65.0)
- ~~`json_path_numeric` scorer: the numeric counterpart of
  `json_path` — it checks that a number at a JSON path falls in
  `[min, max]`, e.g. a `{"result": {"score": 87}}` scored against a
  band of 80 to 100, using the same path language (`$.result.score`,
  `items[0].price`), with at least one of `min`/`max` required, an
  optional `tolerance` that widens the band like `range`, partial
  credit like `range` (the `count`/`length` convention for numbers),
  a maximum of 0 forbidding any positive value, invalid JSON or a
  missing key failing with 0.0, a non-numeric value at the path
  failing too (a bool is never a number), and a malformed path, a
  non-numeric bound, `min` above `max`, or a bad tolerance rejected
  as a scorer error. A band collapsed to one value with a tolerance
  agrees with `json_path`, and the same number agrees with `range`
  — both consistency checks pinned in tests.~~ (done in v0.66.0)
- ~~`sentence_length_variance` scorer: the variance counterpart of
  `avg_sentence_length` — it checks that the population variance
  of the output's per-sentence word counts falls in `[min, max]`,
  e.g. two sentences of 2 and 4 words have a variance of 1.0,
  using the same naive sentence split as `sentence_count`, with
  at least one of `min`/`max` required, non-negative fractional
  bounds allowed, partial credit like `count`, a maximum of 0
  forbidding any variation in sentence length, an output with no
  sentences scoring 0.0 unless the minimum is 0, and a
  non-numeric, non-finite, or boolean bound, a negative bound,
  `min` above `max`, or neither bound given rejected as a scorer
  error. The same output agrees with `avg_sentence_length` on
  the mean, and the two scorers can disagree — both consistency
  checks pinned in tests.~~ (done in v0.67.0)
- ~~`avg_word_length` scorer: the average-length counterpart of
  `avg_sentence_length`, measured in characters per word — it checks
  that the output's average word length falls in `[min, max]`, e.g.
  `"hello world"` averages 5.0 characters, with words counted like
  `word_count` and a word's length its character count with
  punctuation attached, so `"hello,"` is 6 characters, with at
  least one of `min`/`max` required, non-negative fractional bounds
  allowed, partial credit like `count`, a maximum of 0 forbidding
  any word, an output with no words scoring 0.0 unless the minimum
  is 0, and a non-numeric, non-finite, or boolean bound, a negative
  bound, `min` above `max`, or neither bound given rejected as a
  scorer error. The same output agrees with `word_count` on the
  word count — the consistency check pinned in tests.~~ (done in
  v0.68.0)
- ~~`--list-scorers`: the roadmap is exhausted, so the next real
  thing is a listing flag — `--list-scorers` prints every scorer
  with an example spec and a one-line description and exits
  without a suite or an agent, so a suite file can be written
  without opening the README. The list comes from a `SCORER_TYPES`
  registry in `agent_evals/evals.py` in the same order as the
  README table, whose example specs are real specs accepted by
  `score_case`, so the listing and the dispatcher cannot drift
  apart, and `format_scorer_list()` returns the same text from
  Python. `--suite` is no longer required by argparse when the
  flag is given, and `--agent` is not needed for it either, the
  same as `--list-tags`.~~ (done in v0.69.0)
- ~~`word_length_variance` scorer: the variance counterpart of
  `avg_word_length` — it checks that the population variance of
  the output's per-word character counts falls in `[min, max]`, e.g.
  words of 1 and 3 characters have a variance of 1.0, with words
  counted like `word_count` and a word's length its character count
  with punctuation attached, so `"hello,"` is 6 characters, with at
  least one of `min`/`max` required, non-negative fractional bounds
  allowed, partial credit like `count`, a maximum of 0 forbidding
  any variation in word length, an output with no words scoring 0.0
  unless the minimum is 0, and a non-numeric, non-finite, or boolean
  bound, a negative bound, `min` above `max`, or neither bound given
  rejected as a scorer error. The same output agrees with
  `avg_word_length` on the mean, and the two scorers can disagree —
  both consistency checks pinned in tests.~~ (done in v0.70.0)
- ~~`json_path_count` scorer: the count counterpart of
  `json_path_numeric` — it checks that the number of items at a
  JSON path falls in `[min, max]`, e.g. an `{"items": [...]}` scored
  against a band of 2 to 5 results, with the count the array length
  for a list or the key count for an object, using the same path
  language (`$.items`, `result.tags`), with at least one of
  `min`/`max` required, non-negative integer bounds, partial credit
  like `count` (below the minimum the score is `n / min`, above the
  maximum it falls linearly to 0 at twice the maximum), a maximum of
  0 forbidding any item, invalid JSON or a missing key failing with
  0.0, a scalar at the path failing too, and a malformed path, a
  non-integer or negative bound, `min` above `max`, or neither bound
  given rejected as a scorer error. The same count agrees with
  `count`, and a list and a dict with the same size agree with each
  other — both consistency checks pinned in tests.~~ (done in
  v0.71.0)
- ~~`json_path_exists` scorer: the existence counterpart of
  `json_path` — it checks only that the value at a path exists,
  e.g. an agent that has to return a `result.id` at all, with any
  value counting as existing including falsy ones (`0`, `false`,
  `""`, an empty list, and `null`, because presence is not
  truthiness), using the same path language (`$.result.id`,
  `items[0].name`), with an optional `"non_null": true` that
  requires the value not be null, invalid JSON or a missing key
  failing with 0.0, a missing or malformed path or a non-boolean
  `non_null` rejected as a scorer error, and an all-or-nothing
  score like `exact`. Existence passes exactly when `json_path`,
  given the value actually at the path as its expected value,
  passes — the consistency check pinned in tests.~~ (done in
  v0.72.0)
- ~~`keyword_order` scorer: the ordered counterpart of
  `contains_all` — it checks that every listed keyword appears in
  the output in the given order, each after the previous one ends,
  e.g. a procedure that has to name its steps in sequence, with
  partial credit like `contains_all` (the fraction of keywords
  found in order, counting the longest ordered prefix), an empty
  list passing vacuously, a repeated keyword needing a second
  occurrence, an optional `"ignore_case": true`, and a missing or
  non-list `keywords` rejected as a scorer error. When the
  keywords appear in order it agrees exactly with `contains_all`,
  and an output with every keyword present but out of sequence
  passes `contains_all` and fails `keyword_order` — both
  consistency checks pinned in tests.~~ (done in
  v0.73.0)
- ~~`syllable_count` scorer: the syllable-count counterpart of
  `word_count` — it checks that the output has a bounded number of
  syllables, e.g. `"hello world"` is 3 syllables, using the same
  naive syllable heuristic `readability` uses (a vowel run is a
  syllable, a silent trailing `e` does not count, a trailing `le`
  after a consonant is its own syllable), with at least one of
  `min`/`max` required, non-negative integer bounds, partial credit
  like `count` (below the minimum the score is `n / min`, above
  the maximum it falls linearly to 0 at twice the maximum), a
  maximum of 0 forbidding any syllable, an output with no words
  scoring 0.0 unless the minimum is 0, a token with no letters
  (`"42"`) counting no syllables, and a non-integer, negative, or
  boolean bound, `min` above `max`, or neither bound given rejected
  as a scorer error. The same output agrees with `readability` on
  the syllable total, and it can disagree with `word_count` — both
  consistency checks pinned in tests.~~ (done in v0.74.0)
- ~~`json_path_length` scorer: the length counterpart of
  `json_path_count` — it checks that the length of the value at a
  JSON path falls in `[min, max]`, the character count for a
  string, the item count for a list, the key count for an object,
  e.g. a summary that has to run 20 to 200 characters or a title
  that must stay under 60, using the same path language
  (`$.message`, `results[0].title`), with at least one of
  `min`/`max` required, non-negative integer bounds, partial credit
  like `count` (below the minimum the score is `n / min`, above
  the maximum it falls linearly to 0 at twice the maximum), a
  maximum of 0 forbidding any non-empty value, an output that is
  not valid JSON or a missing key scoring 0.0, a number, bool, or
  null at the path failing because a scalar has no length, and a
  non-integer, negative, or boolean bound, `min` above `max`, or
  neither bound given rejected as a scorer error. The same length
  agrees with `json_path_count` on a list and with `length` on a
  bare string — both consistency checks pinned in tests.~~ (done in
  v0.75.0)
- ~~`regex_any` scorer: the regex counterpart of `contains_any` —
  it checks that at least one of several listed patterns matches
  anywhere in the output, e.g. a date that may be `2027-01-09` or
  `Jan 9`, a verdict that may be `yes` or `no`, with an empty list
  failing, an optional `"ignore_case": true`, and a missing or
  non-list `patterns`, a non-string pattern, or an invalid regex
  rejected as a scorer error. It agrees with `contains_any` on
  literal patterns and with `regex` on a single pattern — both
  consistency checks pinned in tests.~~ (done in v0.76.0)
- ~~`regex_all` scorer: the regex counterpart of `contains_all` —
  it checks that every listed pattern matches anywhere in the
  output, e.g. an answer that has to give both a date and a
  verdict, a code snippet that has to use a required import and a
  required call, with an empty list passing vacuously, partial
  credit like `contains_all` (the fraction of patterns matched),
  an optional `"ignore_case": true`, and a missing or non-list
  `patterns`, a non-string pattern, or an invalid regex rejected
  as a scorer error. It agrees with `contains_all` on literal
  patterns and with `regex` on a single pattern — both
  consistency checks pinned in tests.~~ (done in v0.77.0)
- ~~`json_path_regex` scorer: the regex counterpart of
  `json_path` — it checks that a string at a JSON path matches a
  pattern, e.g. an id shaped like `USR-1234` or a status that
  must read `ok` or `done`, with the pattern matching anywhere in
  the string like `regex` (`^USR-\d+$` anchors the whole value),
  using the same path language (`$.result.id`, `items[0].name`),
  with an optional `"ignore_case": true`, invalid JSON or a
  missing key failing with 0.0, a non-string value at the path
  failing too (a number `42` does not match `^\d+$`), an
  all-or-nothing score like `regex`, and a missing or non-string
  `pattern`, an invalid regex, or a malformed path rejected as a
  scorer error. The same string agrees with `regex` on the bare
  string, and a literal pattern matching the whole value agrees
  with `json_path` — both consistency checks pinned in tests.~~
  (done in v0.78.0)
- ~~`json_path_contains` scorer: the substring counterpart of
  `json_path` — it checks that a string at a JSON path contains a
  substring, e.g. a message that must mention `hello` or a status
  that must contain `ok`, with the substring matching anywhere in
  the string like `contains`, using the same path language
  (`$.message`, `items[0].name`), with an optional
  `"ignore_case": true`, invalid JSON or a missing key failing
  with 0.0, a non-string value at the path failing too (a number
  `42` does not contain `"42"`), an all-or-nothing score like
  `contains`, an empty substring passing vacuously, and a missing
  or non-string `substring` or a malformed path rejected as a
  scorer error. The same string agrees with `contains` on the bare
  string, and a substring that is the whole value agrees with
  `json_path` — both consistency checks pinned in tests.~~
  (done in v0.79.0)
- ~~`json_path_regex_any` scorer: the regex-any counterpart of
  `json_path_regex` — it checks that at least one of several listed
  patterns matches anywhere in the string at a JSON path, e.g. a
  status that may read `ok` or `done` or a date field that may be
  `2027-01-09` or `Jan 9`, with the patterns matching anywhere in
  the string like `regex_any`, using the same path language
  (`$.message`, `items[0].name`), with an optional
  `"ignore_case": true`, invalid JSON or a missing key failing
  with 0.0, a non-string value at the path failing too (a number
  `42` does not match `^\d+$`), an all-or-nothing score like
  `regex_any`, an empty `patterns` list failing, and a missing or
  non-list `patterns`, a non-string pattern, an invalid regex, or
  a malformed path rejected as a scorer error. The same string
  agrees with `regex_any` on the bare string, a single pattern is
  the same check as `json_path_regex`, and a literal pattern
  matching the whole value agrees with `json_path` — all three
  consistency checks pinned in tests.~~ (done in v0.80.0)
- ~~`json_path_regex_all` scorer: the regex-all counterpart of
  `json_path_regex` — it checks that every listed pattern matches
  anywhere in the string at a JSON path, e.g. a status that must
  read `ok` and carry a date or a summary that must name a term
  and cite a number, with the patterns matching anywhere in the
  string like `regex_all`, using the same path language
  (`$.message`, `items[0].name`), with an optional
  `"ignore_case": true`, invalid JSON or a missing key failing
  with 0.0, a non-string value at the path failing too (a number
  `42` does not match `^\d+$`), partial credit like `regex_all`
  (the fraction of patterns matched), an empty `patterns` list
  passing vacuously, and a missing or non-list `patterns`, a
  non-string pattern, an invalid regex, or a malformed path
  rejected as a scorer error. The same string agrees with
  `regex_all` on the bare string, a single pattern is the same
  check as `json_path_regex`, and a literal pattern matching the
  whole value agrees with `json_path` — all three consistency
  checks pinned in tests.~~ (done in v0.80.0)
- ~~`json_path_not_contains` scorer: the not-contains counterpart of
  `json_path_contains` — it checks that a string at a JSON path
  contains none of the listed substrings, e.g. a message that must
  not say `as an AI` or apologise, with the substrings matching
  anywhere in the string like `not_contains`, using the same path
  language (`$.message`, `items[0].name`), with an optional
  `"ignore_case": true`, invalid JSON or a missing key failing
  with 0.0, a non-string value at the path failing too (a number
  `42` does not contain `"42"`), partial credit like `not_contains`
  (the fraction of listed substrings absent), an empty `substrings`
  list passing vacuously, and a missing or non-list `substrings`,
  a non-string element of it, or a malformed path rejected as a
  scorer error. The same string agrees with `not_contains` on the
  bare string, and a single forbidden substring passes exactly
  when `json_path_contains` with the same substring fails — both
  consistency checks pinned in tests.~~ (done in v0.81.0)
- ~~`json_path_not_regex` scorer: the not-regex counterpart of
  `json_path_regex` — it checks that a string at a JSON path matches
  no pattern, e.g. a message that must not look like an error code
  or a status field that must not read `fail` or `error`, with the
  pattern matching anywhere in the string like `regex`, using the
  same path language (`$.message`, `items[0].name`), with an
  optional `"ignore_case": true`, invalid JSON or a missing key
  failing with 0.0, a non-string value at the path failing too (a
  number `42` does not match `^\d+$`), the score all-or-nothing
  like `regex` (1.0 when the pattern does not match, 0.0 when it
  does), and a missing `path` or `pattern`, a non-string `pattern`,
  an invalid regex, or a malformed path rejected as a scorer error.
  The same string passes exactly when `json_path_regex` with the
  same pattern fails, and a literal pattern matching the whole value
  passes exactly when `json_path` given that value as expected
  fails — both consistency checks pinned in tests.~~ (done in
  v0.82.0)
- ~~`json_path_not_regex` now takes a `patterns` list instead of a
  single `pattern`: it passes when the string at the path matches
  none of the listed regexes, with partial credit as the fraction
  not matched and an empty list passing vacuously, like
  `not_contains`.~~ (done in v0.83.0)
- ~~`json_path_one_of` scorer: the one-of counterpart of `json_path`
  — it checks that the value at a JSON path equals one of a listed
  set of values, e.g. a status that must read `ok`, `done`, or
  `pending`, using the same path language, with invalid JSON or a
  missing key failing with 0.0, and a missing or non-list `values`
  rejected as a scorer error.~~ (done in v0.84.0)
- ~~`json_path_not_one_of` scorer: the not-one-of counterpart of
  `json_path_one_of` — it checks that the value at a JSON path
  equals none of a listed set of values, e.g. a status that must
  not read `failed` or `error`, using the same path language, with
  invalid JSON or a missing key failing with 0.0, an empty `values`
  list passing vacuously like `not_contains`, and a missing or
  non-list `values` rejected as a scorer error. The same value
  passes exactly when `json_path_one_of` with the same values
  fails — the consistency check pinned in tests.~~ (done in
  v0.85.0)
- ~~`json_path_starts_with` scorer: the starts-with counterpart of
  `json_path` — it checks that a string at a JSON path starts with
  a prefix, e.g. a message that must open with `The answer is`,
  using the same path language, with invalid JSON or a missing key
  failing with 0.0, a non-string value at the path failing too, an
  optional `"ignore_case": true`, partial credit like
  `starts_with` (the fraction of the prefix matched from the
  start), an empty prefix passing vacuously, and a missing or
  non-string `prefix` rejected as a scorer error. The same string
  agrees with `starts_with` on the bare string, and a prefix that
  is the whole value agrees with `json_path` — both consistency
  checks pinned in tests.~~ (done in v0.86.0)
- ~~`json_path_ends_with` scorer: the ends-with counterpart of
  `json_path` — it checks that a string at a JSON path ends with
  a suffix, e.g. a message that must close with `is 42`, using
  the same path language, with invalid JSON or a missing key
  failing with 0.0, a non-string value at the path failing too, an
  optional `"ignore_case": true`, partial credit like
  `ends_with` (the fraction of the suffix matched from the
  end), an empty suffix passing vacuously, and a missing or
  non-string `suffix` rejected as a scorer error. The same string
  agrees with `ends_with` on the bare string, and a suffix that
  is the whole value agrees with `json_path` — both consistency
  checks pinned in tests.~~ (done in v0.87.0)
- ~~`json_path_fuzzy` scorer: the fuzzy counterpart of `json_path`
  — it checks that a string at a JSON path is similar enough to an
  expected string, e.g. a message rephrasing `hello world`, using
  the same path language, with invalid JSON or a missing key
  failing with 0.0, a non-string value at the path failing too, an
  optional `"threshold"` (default 0.8) and `"ignore_case": true`,
  partial credit like `fuzzy` (the score is the similarity ratio
  itself), an empty `expected` only matching an empty value, and a
  missing or non-string `expected` or a `threshold` outside [0, 1]
  rejected as a scorer error. The same string agrees with `fuzzy`
  on the bare string, and an exact match agrees with `json_path`
  — both consistency checks pinned in tests.~~ (done in v0.88.0)
- ~~`json_path_levenshtein` scorer: the levenshtein counterpart of
  `json_path` — it checks that a string at a JSON path is close
  enough to an expected string by edit distance, e.g. a code
  snippet with at most a one-character typo, using the same path
  language, with invalid JSON or a missing key failing with 0.0,
  a non-string value at the path failing too, an optional
  `"threshold"` (default 0.8) and `"ignore_case": true`, partial
  credit like `levenshtein` (the score is the similarity itself),
  two empty strings matching at 1.0 and an empty string against a
  non-empty one scoring 0.0, and a missing or non-string
  `expected` or a `threshold` outside [0, 1] rejected as a scorer
  error. The same string agrees with `levenshtein` on the bare
  string, and an exact match agrees with `json_path` — both
  consistency checks pinned in tests.~~ (done in v0.89.0)
- ~~`json_path_word_count` scorer: the word-count counterpart of
  `json_path` — it checks that a string at a JSON path has a
  bounded number of words, e.g. a summary of 10 to 50 words,
  using the same path language, with invalid JSON or a missing key
  failing with 0.0, a non-string value at the path failing too (a
  number `42` has no word count), partial credit like `word_count`
  (below the minimum the score is `n / min`, above the maximum it
  falls linearly to 0 at twice the maximum), a maximum of 0
  forbidding any word, and a non-integer or negative bound, `min`
  above `max`, neither bound given, or a malformed path rejected
  as a scorer error. The same string agrees with `word_count` on
  the bare string — the consistency check pinned in tests.~~
  (done in v0.90.0)
- ~~`json_path_unique_words` scorer: the unique-words counterpart
  of `json_path` — it checks that a string at a JSON path has a
  bounded number of distinct words, e.g. a summary of at least
  five different terms, using the same path language, with invalid
  JSON or a missing key failing with 0.0, a non-string value at the
  path failing too (a number `42` has no distinct-word count), an
  optional `"ignore_case": true`, partial credit like
  `unique_words` (below the minimum the score is `n / min`, above
  the maximum it falls linearly to 0 at twice the maximum), a
  maximum of 0 forbidding any word, and a non-integer or negative
  bound, `min` above `max`, neither bound given, or a malformed
  path rejected as a scorer error. The same string agrees with
  `unique_words` on the bare string — the consistency check pinned
  in tests.~~ (done in v0.91.0)
- ~~`json_path_sentence_count` scorer: the sentence-count
  counterpart of `json_path` — it checks that a string at a JSON
  path has a bounded number of sentences, e.g. a summary of at
  least two sentences or a reply that must fit in one sentence,
  with sentences split like `sentence_count` (non-empty segments
  split on runs of terminal punctuation, so an unterminated
  trailing sentence still counts and repeated punctuation is one
  terminator), using the same path language, with invalid JSON or
  a missing key failing with 0.0, a non-string value at the path
  failing too (a number `42` has no sentence count), partial
  credit like `sentence_count` (below the minimum the score is
  `n / min`, above the maximum it falls linearly to 0 at twice
  the maximum), a maximum of 0 forbidding any sentence, and a
  missing or non-integer or negative bound, `min` above `max`,
  neither bound given, or a malformed path rejected as a scorer
  error. The same string agrees with `sentence_count` on the bare
  string — the consistency check pinned in tests.~~ (done in
  v0.92.0)
- ~~`json_path_avg_sentence_length` scorer: the average-length
  counterpart of `json_path` — it checks that a string at a JSON
  path has sentences of a bounded average length, e.g. a summary
  whose sentences stay short and punchy, using the same path
  language, with invalid JSON or a missing key failing with 0.0,
  a non-string value at the path failing too (a number `42` has no
  average sentence length), partial credit like
  `avg_sentence_length` (below the minimum the score is `avg /
  min`, above the maximum it falls linearly to 0 at twice the
  maximum), a maximum of 0 forbidding any sentence, a value with
  no sentences scoring 0.0 unless the minimum is 0 (or there is no
  minimum), and a missing or non-integer or negative bound, `min`
  above `max`, neither bound given, or a malformed path rejected
  as a scorer error. The same string agrees with
  `avg_sentence_length` on the bare string — the consistency check
  pinned in tests.~~ (done in v0.93.0)
- ~~`json_path_sentence_length_variance` scorer: the variance
  counterpart of `json_path` — it checks that a string at a JSON
  path has sentences whose lengths vary by a bounded amount, e.g.
  a summary whose sentences stay a steady length, using the same
  path language, with invalid JSON or a missing key failing with
  0.0, a non-string value at the path failing too (a number `42`
  has no sentence-length variance), fractional non-negative bounds,
  partial credit like `sentence_length_variance` (below the
  minimum the score is `variance / min`, above the maximum it
  falls linearly to 0 at twice the maximum), a maximum of 0
  forbidding any variation while a single sentence still passes, a
  value with no sentences scoring 0.0 unless the minimum is 0 (or
  there is no minimum), and a non-number or negative bound, `min`
  above `max`, neither bound given, or a malformed path rejected
  as a scorer error. The same string agrees with
  `sentence_length_variance` on the bare string — the consistency
  check pinned in tests.~~ (done in v0.94.0)
- ~~`json_path_avg_word_length` scorer: the average-word-length
  counterpart of `json_path` — it checks that a string at a JSON
  path has words of a bounded average length, e.g. a summary whose
  words stay short and plain, using the same path language, with
  invalid JSON or a missing key failing with 0.0, a non-string
  value at the path failing too (a number `42` has no average word
  length), fractional non-negative bounds, partial credit like
  `avg_word_length` (below the minimum the score is `avg / min`,
  above the maximum it falls linearly to 0 at twice the maximum),
  a maximum of 0 forbidding any word, a value with no words scoring
  0.0 unless the minimum is 0 (or there is no minimum), and a
  non-number or negative bound, `min` above `max`, neither bound
  given, or a malformed path rejected as a scorer error. The same
  string agrees with `avg_word_length` on the bare string — the
  consistency check pinned in tests.~~ (done in v0.95.0)
- ~~`json_path_word_length_variance` scorer: the word-length-variance
  counterpart of `json_path` — it checks that a string at a JSON
  path has word lengths that vary by a bounded amount, e.g. a summary
  whose words stay a steady length, using the same path language,
  with invalid JSON or a missing key failing with 0.0, a non-string
  value at the path failing too (a number `42` has no word-length
  variance), fractional non-negative bounds, partial credit like
  `word_length_variance` (below the minimum the score is
  `variance / min`, above the maximum it falls linearly to 0 at
  twice the maximum), a maximum of 0 forbidding any variation in word
  length, a value with no words scoring 0.0 unless the minimum is 0
  (or there is no minimum), and a non-number or negative bound, `min`
  above `max`, neither bound given, or a malformed path rejected
  as a scorer error. The same string agrees with
  `word_length_variance` on the bare string — the consistency
  check pinned in tests.~~ (done in v0.96.0)
- ~~`json_path_readability` scorer: the readability counterpart
  of `json_path` — it checks that a string at a JSON path reads
  at a bounded Flesch reading ease, e.g. a summary that must stay
  plain and readable, using the same path language, with invalid
  JSON or a missing key failing with 0.0, a non-string value at
  the path failing too (a number `42` has no reading ease),
  plain-number bounds not confined to [0, 100] so a negative
  minimum is allowed, partial credit like `readability` (below
  the minimum the score is `value / min` clamped at 0, above the
  maximum it falls linearly to 0 at twice the maximum), a maximum
  of 0 forbidding any readable text, a value with no words
  scoring 0.0 unless the minimum is 0 (or there is no minimum),
  and a non-number or non-finite bound, `min` above `max`,
  neither bound given, or a malformed path rejected as a scorer
  error. The same string agrees with `readability` on the bare
  string — the consistency check pinned in tests.~~ (done in
  v0.97.0)
- ~~`json_path_syllable_count` scorer: the syllable-count
  counterpart of `json_path` — it checks that a string at a JSON
  path has a bounded number of syllables, e.g. a summary of a
  spoken length, using the same path language, with invalid JSON
  or a missing key failing with 0.0, a non-string value at the
  path failing too (a number `42` has no syllable count),
  non-negative integer bounds, partial credit like
  `syllable_count` (below the minimum the score is `n / min`,
  above the maximum it falls linearly to 0 at twice the maximum),
  a maximum of 0 forbidding any syllable, a value with no
  syllables scoring 0.0, and a non-integer or negative bound,
  `min` above `max`, neither bound given, or a malformed path
  rejected as a scorer error. The same string agrees with
  `syllable_count` on the bare string — the consistency check
  pinned in tests.~~ (done in v0.98.0)
- ~~`json_path_type_token_ratio` scorer: the type-token-ratio
  counterpart of `json_path` — it checks that a string at a JSON
  path has a type-token ratio in a bounded range, e.g. a summary
  that must stay lexically varied, using the same path language,
  with invalid JSON or a missing key failing with 0.0, a
  non-string value at the path failing too (a number `42` has no
  type-token ratio), bounds in [0, 1], partial credit like
  `type_token_ratio` (below the minimum the score is
  `ratio / min`, above the maximum it falls linearly to 0 at
  twice the maximum), a maximum of 0 forbidding any word, a value
  with no words scoring 0.0, an optional `"ignore_case"` that
  folds words before deduping, and a non-number bound, a bound
  outside [0, 1], `min` above `max`, neither bound given, or a
  malformed path rejected as a scorer error. The same string
  agrees with `type_token_ratio` on the bare string — the
  consistency check pinned in tests.~~ (done in v0.99.0)
- ~~`json_path_hapax_ratio` scorer: the hapax-ratio counterpart
  of `json_path` — it checks that a string at a JSON path has a
  hapax ratio in a bounded range, e.g. a summary that must keep
  saying something new, using the same path language, with
  invalid JSON or a missing key failing with 0.0, a non-string
  value at the path failing too (a number `42` has no hapax
  ratio), bounds in [0, 1], partial credit like `hapax_ratio`
  (below the minimum the score is `ratio / min`, above the
  maximum it falls linearly to 0 at twice the maximum), a
  maximum of 0 forbidding any word, a value with no words
  scoring 0.0, an optional `"ignore_case"` that folds words
  before counting, and a non-number bound, a bound outside
  [0, 1], `min` above `max`, neither bound given, or a malformed
  path rejected as a scorer error. The same string agrees with
  `hapax_ratio` on the bare string — the consistency check
  pinned in tests.~~ (done in v1.0.0)
- ~~`json_path_stopword_ratio` scorer: the stopword-ratio
  counterpart of `json_path` — it checks that a string at a JSON
  path has a stopword ratio in a bounded range, e.g. a summary
  that must stay information-dense, using the same path language,
  with invalid JSON or a missing key failing with 0.0, a
  non-string value at the path failing too (a number `42` has no
  stopword ratio), bounds in [0, 1], partial credit like
  `stopword_ratio` (below the minimum the score is
  `ratio / min`, above the maximum it falls linearly to 0 at
  twice the maximum), a maximum of 0 forbidding any stopword, a
  value with no words scoring 0.0, an optional `"ignore_case"`
  that folds words before comparing, and a non-number bound, a
  bound outside [0, 1], `min` above `max`, neither bound given,
  or a malformed path rejected as a scorer error. The same string
  agrees with `stopword_ratio` on the bare string — the
  consistency check pinned in tests.~~ (done in v1.1.0)
- ~~`json_path_content_word_ratio` scorer: the
  content-word-ratio counterpart of `json_path` — it checks that
  a string at a JSON path has a content word ratio in a bounded
  range, e.g. a summary that must stay information-dense, using
  the same path language, with invalid JSON or a missing key
  failing with 0.0, a non-string value at the path failing too
  (a number `42` has no content word ratio), bounds in [0, 1],
  partial credit like `content_word_ratio` (below the minimum
  the score is `ratio / min`, above the maximum it falls
  linearly to 0 at twice the maximum), a maximum of 0 forbidding
  any content word, a value with no words scoring 0.0, an
  optional `"ignore_case"` that folds words before comparing,
  and a non-number bound, a bound outside [0, 1], `min` above
  `max`, neither bound given, or a malformed path rejected as a
  scorer error. The same string agrees with
  `content_word_ratio` on the bare string — the consistency
  check pinned in tests.~~ (done in v1.2.0)
- ~~`json_path_keyword_density` scorer: the keyword-density
  counterpart of `json_path` — it checks that a string at a JSON
  path has a keyword density in a bounded range, e.g. a summary
  that must stay on topic without stuffing its terms, using the
  same path language, with invalid JSON or a missing key failing
  with 0.0, a non-string value at the path failing too (a number
  `42` has no keyword density), a required non-empty `keywords`
  list of single whitespace-free words, bounds in [0, 1],
  partial credit like `keyword_density` (below the minimum the
  score is `density / min`, above the maximum it falls linearly
  to 0 at twice the maximum), a maximum of 0 forbidding any
  keyword occurrence, a value with no words scoring 0.0 unless
  the minimum is 0 (or there is no minimum), an optional
  `"ignore_case"` that folds keywords and words before
  comparing, and a missing or empty `keywords` list, a
  non-string or multi-word keyword, a non-number bound, a bound
  outside [0, 1], `min` above `max`, neither bound given, or a
  malformed path rejected as a scorer error. The same string
  agrees with `keyword_density` on the bare string — the
  consistency check pinned in tests.~~ (done in v1.3.0)
- ~~`json_path_keyword_order` scorer: the keyword-order
  counterpart of `json_path` — it checks that a string at a JSON
  path contains the keywords in the given order, using the same
  path language, with invalid JSON or a missing key failing
  with 0.0, a non-string value at the path failing too (a
  number `42` has no keyword order), an empty `keywords` list
  passing vacuously, a repeated keyword needing a second
  occurrence, partial credit like `keyword_order` (the fraction
  of keywords found in order, counting the longest ordered
  prefix), an optional `"ignore_case"` that folds keywords and
  value before comparing, and a missing or non-list
  `keywords`, a non-boolean `ignore_case`, or a malformed path
  rejected as a scorer error. The same string agrees with
  `keyword_order` on the bare string — the consistency check
  pinned in tests.~~ (done in v1.4.0)
- ~~`json_path_contains_all` scorer: the contains-all
  counterpart of `json_path` — it checks that a string at a
  JSON path contains every listed substring, using the same
  path language, with invalid JSON or a missing key failing
  with 0.0, a non-string value at the path failing too (a
  number `42` does not contain `"42"`), an empty `substrings`
  list passing vacuously, partial credit like `contains_all`
  (the fraction of listed substrings found), an optional
  `"ignore_case"` that folds substrings and value before
  comparing, and a missing or non-list `substrings`, a
  non-string element of it, a non-boolean `ignore_case`, or a
  malformed path rejected as a scorer error. The same string
  agrees with `contains_all` on the bare string, a single
  substring agrees with `json_path_contains`, and the score
  complements `json_path_not_contains` on the same list — the
  consistency checks pinned in tests.~~ (done in v1.5.0)
- ~~`json_path_contains_any` scorer: the contains-any
  counterpart of `json_path` — it checks that a string at a
  JSON path contains at least one listed substring, using the
  same path language, with invalid JSON or a missing key
  failing with 0.0, a non-string value at the path failing too
  (a number `42` does not contain `"42"`), an empty
  `substrings` list failing, all-or-nothing like
  `contains_any` (1.0 when at least one listed substring is
  present, 0.0 otherwise), an optional `"ignore_case"` that
  folds substrings and value before comparing, and a missing
  or non-list `substrings`, a non-string element of it, a
  non-boolean `ignore_case`, or a malformed path rejected as
  a scorer error. The same string agrees with `contains_any`
  on the bare string, a single substring agrees with
  `json_path_contains`, and the pass verdict negates
  `json_path_not_contains` on the same list — the consistency
  checks pinned in tests.~~ (done in v1.6.0)
- ~~`json_path_not_starts_with` scorer: the not-starts-with
  counterpart of `json_path_starts_with` — it checks that a
  string at a JSON path does not start with a listed prefix,
  using the same path language, with the same failure modes as
  `json_path_starts_with`, an empty prefix failing because
  every string starts with it, the score complementing
  `json_path_starts_with` (`1` minus the fraction of the
  prefix matched from the start), an optional `"ignore_case"`
  that folds prefix and value before comparing, and a missing
  `path` or `prefix`, a non-string `prefix`, a non-boolean
  `ignore_case`, or a malformed path rejected as a scorer
  error. There is no bare `not_starts_with` scorer, so the
  verdict negates `starts_with` on the bare string and
  `json_path_starts_with` at the path, with the score
  complementing both — the consistency checks pinned in
  tests.~~ (done in v1.7.0)
- ~~`json_path_not_ends_with` scorer: the not-ends-with
  counterpart of `json_path_ends_with` — it checks that a
  string at a JSON path does not end with a listed suffix,
  using the same path language, with the same failure modes
  as `json_path_ends_with`, an empty suffix failing because
  every string ends with it, the score complementing
  `json_path_ends_with` (`1` minus the fraction of the
  suffix matched from the end), an optional `"ignore_case"`
  that folds suffix and value before comparing, and a missing
  `path` or `suffix`, a non-string `suffix`, a non-boolean
  `ignore_case`, or a malformed path rejected as a scorer
  error. There is no bare `not_ends_with` scorer, so the
  verdict negates `ends_with` on the bare string and
  `json_path_ends_with` at the path, with the score
  complementing both — the consistency checks pinned in
  tests.~~ (done in v1.8.0)
- ~~`json_path_not_fuzzy` scorer: the not-fuzzy counterpart of
  `json_path_fuzzy` — it checks that a string at a JSON path
  is not similar to an expected string (similarity below the
  threshold), using the same path language, with the same
  failure modes as `json_path_fuzzy`, the score complementing
  `json_path_fuzzy` (`1` minus the similarity ratio), a
  `threshold` of 0 failing every string value, an empty
  `expected` failing only an empty value, an optional
  `"ignore_case"` that folds expected and value before
  comparing, and a missing `path` or `expected`, a non-string
  `expected`, a non-numeric or out-of-range `threshold`, a
  non-boolean `ignore_case`, or a malformed path rejected as a
  scorer error. There is no bare `not_fuzzy` scorer, so the
  verdict negates `fuzzy` on the bare string and
  `json_path_fuzzy` at the path, with the score complementing
  both — the consistency checks pinned in tests.~~ (done in
  v1.9.0)
- ~~`json_path_not_levenshtein` scorer: the not-levenshtein
  counterpart of `json_path_levenshtein` — it checks that a
  string at a JSON path is not close to an expected string by
  edit distance (similarity below the threshold), using the
  same path language, with the same failure modes as
  `json_path_levenshtein`, the score complementing
  `json_path_levenshtein` (`1` minus the similarity), a
  `threshold` of 0 failing every string value, an empty
  `expected` failing only an empty value, an optional
  `"ignore_case"` that folds expected and value before
  comparing, and a missing `path` or `expected`, a non-string
  `expected`, a non-numeric or out-of-range `threshold`, a
  non-boolean `ignore_case`, or a malformed path rejected as a
  scorer error. There is no bare `not_levenshtein` scorer, so
  the verdict negates `levenshtein` on the bare string and
  `json_path_levenshtein` at the path, with the score
  complementing both — the consistency checks pinned in
  tests.~~ (done in v1.10.0)
- ~~`not_fuzzy` scorer: the bare not-fuzzy counterpart of
  `fuzzy` — it checks that the whole output is not similar to
  an expected string (SequenceMatcher ratio below the
  threshold), with the same failure modes as `fuzzy`, the
  score complementing `fuzzy` (`1` minus the similarity
  ratio), a `threshold` of 0 failing every output, an empty
  `expected` failing only an empty output, an optional
  `"ignore_case"` that folds expected and output before
  comparing, and a missing `expected`, a non-numeric or
  out-of-range `threshold`, or a non-boolean `ignore_case`
  rejected as a scorer error. The verdict negates `fuzzy` and
  agrees with `json_path_not_fuzzy` at the path, with the
  score complementing `fuzzy` — the consistency checks pinned
  in tests.~~ (done in v1.11.0)
- ~~`not_levenshtein` scorer: the bare not-levenshtein
  counterpart of `levenshtein` — it checks that the whole
  output is not close to an expected string by edit distance
  (similarity below the threshold), with the same failure
  modes as `levenshtein`, the score complementing
  `levenshtein` (`1` minus the similarity), a `threshold` of
  0 failing every output, an empty `expected` failing only
  an empty output, an optional `"ignore_case"` that folds
  expected and output before comparing, and a missing
  `expected`, a non-numeric or out-of-range `threshold`, or
  a non-boolean `ignore_case` rejected as a scorer error.
  The verdict negates `levenshtein` and agrees with
  `json_path_not_levenshtein` at the path, with the score
  complementing `levenshtein` — the consistency checks
  pinned in tests.~~ (done in v1.12.0)
- ~~`not_starts_with` scorer: the bare not-starts-with
  counterpart of `starts_with` — it checks that the whole
  output does not start with a listed prefix, with the same
  failure modes as `starts_with`, an empty prefix failing
  because every string starts with it, the score
  complementing `starts_with` (`1` minus the fraction of
  the prefix matched from the start), an optional
  `"ignore_case"` that folds prefix and output before
  comparing, and a missing `prefix` or a non-boolean
  `ignore_case` rejected as a scorer error. The verdict
  negates `starts_with` and agrees with
  `json_path_not_starts_with` at the path, with the score
  complementing `starts_with` — the consistency checks
  pinned in tests.~~ (done in v1.13.0)
- ~~`not_ends_with` scorer: the bare not-ends-with
  counterpart of `ends_with` — it checks that the whole
  output does not end with a listed suffix, with the same
  failure modes as `ends_with`, an empty suffix failing
  because every string ends with it, the score
  complementing `ends_with` (`1` minus the fraction of
  the suffix matched from the end), an optional
  `"ignore_case"` that folds suffix and output before
  comparing, and a missing `suffix` or a non-boolean
  `ignore_case` rejected as a scorer error. The verdict
  negates `ends_with` and agrees with
  `json_path_not_ends_with` at the path, with the score
  complementing `ends_with` — the consistency checks
  pinned in tests.~~ (done in v1.14.0)
- ~~`not_one_of` scorer: the bare not-one-of counterpart of
  `one_of` — it checks that the whole output equals none of
  the listed values, with the same failure modes as
  `one_of` (a missing or non-list `values`, or a non-boolean
  `ignore_case`, rejected as a scorer error), an empty
  `values` list passing vacuously, and an optional
  `"ignore_case"` that folds values and output before
  comparing. The verdict negates `one_of` and agrees with
  `json_path_not_one_of` at the path, with the score
  complementing `one_of` — the consistency checks pinned in
  tests.~~ (done in v1.15.0)
- ~~`not_regex` scorer: the bare not-regex counterpart of
  `regex` — it checks that none of the listed `patterns`
  matches anywhere in the whole output, mirroring
  `json_path_not_regex`, with an empty `patterns` list
  passing vacuously, partial credit as the fraction of
  patterns not matched, an optional `"ignore_case"`, a
  missing or non-list `patterns` or an invalid pattern
  rejected as a scorer error, and negation and agreement
  consistency checks against `regex`/`regex_any` and
  `json_path_not_regex` pinned in tests.~~ (done in v1.16.0)
- ~~`not_exact` scorer: the bare not-exact counterpart of
  `exact` — it checks that the whole output does not equal
  the listed `expected` string, with surrounding whitespace
  ignored like `exact`, all-or-nothing scoring complementing
  `exact`, an optional `"ignore_case"`, a missing `expected`
  or a non-boolean `ignore_case` rejected as a scorer error,
  and negation and agreement consistency checks against
  `exact`, single-value `not_one_of`, and a literal
  single-pattern `not_regex` pinned in tests.~~ (done in v1.17.0)
- ~~`json_path_not_exact` scorer: the not-exact counterpart of
  `json_path` — it checks that the value at the JSON path does
  not equal the listed `expected` value, with an optional
  `tolerance` for numbers like `json_path`, all-or-nothing
  scoring complementing `json_path`, a missing `path` or
  `expected` or an invalid `tolerance` rejected as a scorer
  error, and negation and agreement consistency checks against
  `json_path`, single-value `json_path_not_one_of`, and bare
  `not_exact` on the string at the path pinned in tests.~~ (done in v1.18.0)
- ~~`json_path_not_exists` scorer: the not-existence counterpart
  of `json_path_exists` — it checks that no value is present at
  the JSON path (a present `null` still counts as present, like
  `json_path_exists` without `non_null`), all-or-nothing scoring
  complementing `json_path_exists` on valid JSON, invalid JSON
  failing rather than passing, a missing `path` or malformed
  path rejected as a scorer error, and negation consistency
  checks against `json_path_exists` pinned in tests.~~ (done in v1.19.0)
- ~~`json_not_equals` scorer: the not-equality counterpart of
  `json_equals` — it checks that the output JSON is not deeply
  equal to the listed `expected` value, with the same optional
  `ignore_order` and `tolerance` handling as `json_equals`,
  all-or-nothing scoring complementing `json_equals` on valid
  JSON, invalid JSON failing rather than passing, a missing
  `expected` or an invalid option rejected as a scorer error,
  and negation consistency checks against `json_equals` pinned
  in tests.~~ (done in v1.20.0)
- ~~`json_not_subset` scorer: the not-subset counterpart of
  `json_subset` — it checks that the output JSON does not
  contain every expected field with a matching value, with the
  same optional `tolerance` handling as `json_subset`,
  all-or-nothing scoring complementing `json_subset` on valid
  JSON, invalid JSON failing rather than passing, a missing or
  non-object `expected` or an invalid `tolerance` rejected as a
  scorer error, and negation consistency checks against
  `json_subset` pinned in tests.~~ (done in v1.21.0)
- ~~`json_not_schema` scorer: the not-shape counterpart of
  `json_schema` — it checks that the output JSON does not match
  the listed `schema` shape, all-or-nothing scoring complementing
  `json_schema` on valid JSON, invalid JSON failing rather than
  passing, a missing or malformed `schema` rejected as a scorer
  error, and negation consistency checks against `json_schema`
  pinned in tests.~~ (done in v1.22.0)
- ~~`json_path_not_contains_all` scorer: the not-all counterpart
  of `json_path_contains_all` — it checks that the string at
  the JSON path is missing at least one of the listed
  substrings, all-or-nothing scoring complementing
  `json_path_contains_all` on a string value, invalid JSON, a
  missing path, or a non-string value failing rather than
  passing, a missing `path` or `substrings`, a malformed path,
  or a non-boolean `ignore_case` rejected as a scorer error,
  and negation consistency checks against
  `json_path_contains_all` pinned in tests.~~ (done in v1.23.0)
- ~~`json_path_not_contains_any` scorer: the not-any counterpart
  of `json_path_contains_any` — it checks that the string at
  the JSON path contains none of the listed substrings,
  all-or-nothing scoring complementing
  `json_path_contains_any` on a string value (where
  `json_path_not_contains` gives partial credit for the
  fraction absent), invalid JSON, a missing path, or a
  non-string value failing rather than passing, a missing
  `path` or `substrings`, a malformed path, or a non-boolean
  `ignore_case` rejected as a scorer error, and negation
  consistency checks against `json_path_contains_any` pinned
  in tests.~~ (done in v1.24.0)
- ~~`json_path_not_regex_all` scorer: the not-all counterpart
  of `json_path_regex_all` — it checks that not every listed
  regex matches anywhere in the string at the JSON path,
  all-or-nothing scoring complementing
  `json_path_regex_all` on a string value (where
  `json_path_not_regex` requires none of them to match),
  invalid JSON, a missing path, or a non-string value failing
  rather than passing, a missing `path` or `patterns`, a
  malformed path or pattern, or a non-boolean `ignore_case`
  rejected as a scorer error, and negation consistency checks
  against `json_path_regex_all` pinned in tests.~~ (done in v1.25.0)
- ~~`json_path_not_regex_any` scorer: the not-any counterpart
  of `json_path_regex_any` — it checks that none of the listed
  regexes matches anywhere in the string at the JSON path,
  all-or-nothing scoring complementing
  `json_path_regex_any` on a string value (where
  `json_path_not_regex` gives partial credit for the fraction
  not matched), invalid JSON, a missing path, or a non-string
  value failing rather than passing, a missing `path` or
  `patterns`, a malformed path or pattern, or a non-boolean
  `ignore_case` rejected as a scorer error, and negation
  consistency checks against `json_path_regex_any` pinned
  in tests.~~ (done in v1.26.0)
- ~~`not_regex_all` scorer: the not-all counterpart of
  `regex_all` on the bare output — it checks that not every
  listed regex matches anywhere in the output, all-or-nothing
  scoring complementing `regex_all` (where `not_regex`
  requires none of them to match and gives partial credit),
  an empty `patterns` list failing because `regex_all` passes
  it vacuously, a missing or non-list `patterns`, a malformed
  pattern, or a non-boolean `ignore_case` rejected as a
  scorer error, and negation consistency checks against
  `regex_all` pinned in tests.~~ (done in v1.27.0)
- ~~`not_regex_any` scorer: the not-any counterpart of
  `regex_any` on the bare output — it checks that none of the
  listed regexes matches anywhere in the output,
  all-or-nothing scoring complementing `regex_any` (where
  `not_regex` gives partial credit for the fraction not
  matched), an empty `patterns` list passing because
  `regex_any` fails it, a missing or non-list `patterns`, a
  malformed pattern, or a non-boolean `ignore_case` rejected
  as a scorer error, and negation consistency checks against
  `regex_any` pinned in tests.~~ (done in v1.28.0)
- ~~`not_contains_all` scorer: the not-all counterpart of
  `contains_all` on the bare output — it checks that not
  every listed substring appears in the output,
  all-or-nothing scoring complementing `contains_all`
  (where `not_contains` requires none of them to appear and
  gives partial credit), an empty `substrings` list failing
  because `contains_all` passes it vacuously, a missing or
  non-list `substrings`, a non-string substring, or a
  non-boolean `ignore_case` rejected as a scorer error, and
  negation consistency checks against `contains_all` pinned
  in tests.~~ (done in v1.29.0)
- ~~`not_contains_any` scorer: the not-any counterpart of
  `contains_any` on the bare output — it checks that none of
  the listed substrings appears in the output, all-or-nothing
  scoring complementing `contains_any` (where `not_contains`
  gives partial credit for the fraction absent), an empty
  `substrings` list passing because `contains_any` fails it,
  a missing or non-list `substrings`, a non-string substring,
  or a non-boolean `ignore_case` rejected as a scorer error,
  and negation consistency checks against `contains_any`
  pinned in tests.~~ (done in v1.30.0)
- ~~`not_keyword_order` scorer: the not-in-order counterpart of
  `keyword_order` on the bare output — it checks that the
  listed keywords do not all appear in the given order,
  all-or-nothing scoring complementing `keyword_order` (where
  that scorer gives partial credit for the longest ordered
  prefix), an empty `keywords` list failing because
  `keyword_order` passes it vacuously, a missing or non-list
  `keywords`, a non-string keyword, or a non-boolean
  `ignore_case` rejected as a scorer error, and negation
  consistency checks against `keyword_order` pinned in
  tests.~~ (done in v1.31.0)
- ~~`json_path_not_keyword_order` scorer: the not-in-order
  counterpart of `json_path_keyword_order` — it checks that
  the string at a JSON path does not contain the listed
  keywords in the given order, all-or-nothing scoring
  complementing `json_path_keyword_order` (where that scorer
  gives partial credit for the longest ordered prefix), an
  empty `keywords` list failing because
  `json_path_keyword_order` passes it vacuously, invalid
  JSON, a missing path, or a non-string value failing, a
  missing or non-list `keywords`, a non-string keyword, or a
  non-boolean `ignore_case` rejected as a scorer error, and
  negation consistency checks against
  `json_path_keyword_order` and agreement with
  `not_keyword_order` on the bare string pinned in
  tests.~~ (done in v1.32.0)
- ~~`not_count` scorer: the outside-the-bounds counterpart of
  `count` on the bare output — it checks that the substring
  occurs a number of times outside the bounded range (below
  `min` or above `max`), all-or-nothing scoring complementing
  `count` (where that scorer gives partial credit inside the
  approach to the band), a missing or empty `substring`, a
  non-string one, a non-integer or negative bound, `min`
  above `max`, neither bound given, or a non-boolean
  `ignore_case` rejected as a scorer error, and negation
  consistency checks against `count` pinned in tests.~~
  (done in v1.33.0)
- ~~`not_regex_count` scorer: the outside-the-bounds counterpart
  of `regex_count` on the bare output — it checks that the
  regex matches a number of times outside the bounded range
  (below `min` or above `max`), all-or-nothing scoring
  complementing `regex_count` (where that scorer gives
  partial credit inside the approach to the band), a missing
  or non-string `pattern`, a malformed pattern, a
  non-integer or negative bound, `min` above `max`, neither
  bound given, or a non-boolean `ignore_case` rejected as a
  scorer error, and negation consistency checks against
  `regex_count` pinned in tests.~~
  (done in v1.34.0)
- ~~`json_path_not_count` scorer: the outside-the-bounds
  counterpart of `json_path_count` — it checks that the
  number of items at the JSON path (array length or object
  key count) falls outside the bounded range (below `min`
  or above `max`), all-or-nothing scoring complementing
  `json_path_count` (where that scorer gives partial credit
  inside the approach to the band), invalid JSON, a missing
  path, or a scalar value at the path failing with 0.0, a
  missing `path`, a malformed path, a non-integer or
  negative bound, `min` above `max`, or neither bound given
  rejected as a scorer error, and negation consistency
  checks against `json_path_count` pinned in tests.~~
  (done in v1.35.0)
- ~~`json_path_not_length` scorer: the outside-the-bounds
  counterpart of `json_path_length` — it checks that the
  length of the value at the JSON path (string characters,
  array length, or object key count) falls outside the
  bounded range (below `min` or above `max`), all-or-nothing
  scoring complementing `json_path_length` (where that scorer
  gives partial credit inside the approach to the band),
  invalid JSON, a missing path, or a scalar value at the path
  failing with 0.0, a missing `path`, a malformed path, a
  non-integer or negative bound, `min` above `max`, or
  neither bound given rejected as a scorer error, and
  negation consistency checks against `json_path_length`
  pinned in tests.~~
  (done in v1.36.0)
- ~~`not_length` scorer: the outside-the-bounds counterpart of
  `length` on the bare output — it checks that the output
  length (characters by default, words with `"unit": "words"`,
  like `length`) falls outside the bounded range (below
  `min_length` or above `max_length`), all-or-nothing scoring
  complementing `length` (where that scorer gives partial
  credit inside the approach to the band), a non-integer or
  negative bound, `min_length` above `max_length`, neither
  bound given, or an unknown `unit` rejected as a scorer
  error, and negation consistency checks against `length`
  pinned in tests.~~
  (done in v1.37.0)
- ~~`not_range` scorer: the outside-the-bounds counterpart of
  `range` on the bare output — it checks that the first number
  in the output falls outside the bounded range (below `min`
  or above `max`, with the same optional `tolerance` widening
  the band), all-or-nothing scoring complementing `range`
  (where that scorer gives partial credit inside the approach
  to the band), an output with no number failing with 0.0
  rather than passing, a non-numeric bound, `min` above
  `max`, neither bound given, or a non-numeric, negative,
  NaN, or infinite `tolerance` rejected as a scorer error,
  and negation consistency checks against `range` pinned in
  tests.~~
  (done in v1.38.0)
- ~~`not_numeric` scorer: the outside-the-tolerance counterpart
  of `numeric` on the bare output — it checks that the first
  number in the output falls outside `tolerance` of
  `expected`, all-or-nothing scoring complementing `numeric`
  (itself all-or-nothing, so the score complements it), an
  output with no number failing with 0.0 rather than passing,
  a missing or non-numeric
  `expected`, or a non-numeric, negative, NaN, or infinite
  `tolerance` rejected as a scorer error, and negation
  consistency checks against `numeric` pinned in tests.~~
  (done in v1.39.0)
- ~~`json_path_not_numeric` scorer: the outside-the-bounds
  counterpart of `json_path_numeric` — it checks that the
  number at the JSON path falls outside the bounded range
  (below `min` or above `max`, with the same optional
  `tolerance` widening the band), all-or-nothing scoring
  complementing `json_path_numeric` (where that scorer gives
  partial credit inside the approach to the band), invalid
  JSON, a missing path, or a non-number value at the path
  failing with 0.0, a missing `path`, a malformed path, a
  non-numeric bound, `min` above `max`, neither bound given,
  or a non-numeric, negative, NaN, or infinite `tolerance`
  rejected as a scorer error, and negation consistency
  checks against `json_path_numeric` (and agreement with
  `not_range` on the bare number) pinned in tests.~~
  (done in v1.40.0)
- ~~`not_word_count` scorer: the outside-the-bounds counterpart
  of `word_count` on the bare output — it checks that the
  output's word count falls outside the bounded range (below
  `min` or above `max`), all-or-nothing scoring complementing
  `word_count` (where that scorer gives partial credit inside
  the approach to the band), a non-integer or negative bound,
  `min` above `max`, or neither bound given rejected as a
  scorer error, and negation consistency checks against
  `word_count` pinned in tests.~~
  (done in v1.41.0)
- ~~`not_unique_words` scorer: the outside-the-bounds
  counterpart of `unique_words` on the bare output — it checks
  that the output's distinct word count falls outside the
  bounded range (below `min` or above `max`), all-or-nothing
  scoring complementing `unique_words` (where that scorer
  gives partial credit inside the approach to the band), an
  optional `"ignore_case": true` case-folding words before
  deduping like `unique_words`, a non-integer or negative
  bound, `min` above `max`, neither bound given, or a
  non-boolean `ignore_case` rejected as a scorer error, and
  negation consistency checks against `unique_words` pinned
  in tests.~~
  (done in v1.42.0)
- ~~`not_sentence_count` scorer: the outside-the-bounds
  counterpart of `sentence_count` on the bare output — it
  checks that the output's sentence count falls outside the
  bounded range (below `min` or above `max`), all-or-nothing
  scoring complementing `sentence_count` (where that scorer
  gives partial credit inside the approach to the band), a
  non-integer or negative bound, `min` above `max`, or
  neither bound given rejected as a scorer error, and
  negation consistency checks against `sentence_count`
  pinned in tests.~~
  (done in v1.43.0)
- ~~`not_keyword_density` scorer: the outside-the-bounds
  counterpart of `keyword_density` on the bare output — it
  checks that the output's keyword density falls outside the
  bounded range (below `min` or above `max`), all-or-nothing
  scoring complementing `keyword_density` (where that scorer
  gives partial credit inside the approach to the band), an
  optional `"ignore_case": true` case-folding words and
  keywords before comparing like `keyword_density`, an empty
  or missing `keywords` list, a non-string or multi-word
  keyword, a non-numeric bound, a bound outside [0, 1], `min`
  above `max`, neither bound given, or a non-boolean
  `ignore_case` rejected as a scorer error, and negation
  consistency checks against `keyword_density` pinned in
  tests.~~
  (done in v1.44.0)
- ~~`not_avg_sentence_length` scorer: the outside-the-bounds
  counterpart of `avg_sentence_length` on the bare output —
  it checks that the output's average words per sentence
  falls outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `avg_sentence_length` (where that scorer gives partial
  credit inside the approach to the band), a non-integer or
  negative bound, `min` above `max`, or neither bound given
  rejected as a scorer error, and negation consistency
  checks against `avg_sentence_length` pinned in tests.~~
  (done in v1.45.0)
- ~~`not_sentence_length_variance` scorer: the
  outside-the-bounds counterpart of
  `sentence_length_variance` on the bare output — it checks
  that the output's sentence-length variance falls outside
  the bounded range (below `min` or above `max`),
  all-or-nothing scoring complementing
  `sentence_length_variance` (where that scorer gives
  partial credit inside the approach to the band), a
  non-numeric, non-finite, boolean, or negative bound,
  `min` above `max`, or neither bound given rejected as a
  scorer error, and negation consistency checks against
  `sentence_length_variance` pinned in tests.~~
  (done in v1.46.0)
- ~~`not_avg_word_length` scorer: the outside-the-bounds
  counterpart of `avg_word_length` on the bare output — it
  checks that the output's average word length falls
  outside the bounded range (below `min` or above `max`),
  all-or-nothing scoring complementing `avg_word_length`
  (where that scorer gives partial credit inside the
  approach to the band), a non-numeric, non-finite,
  boolean, or negative bound, `min` above `max`, or
  neither bound given rejected as a scorer error, and
  negation consistency checks against `avg_word_length`
  pinned in tests.~~
  (done in v1.47.0)
- ~~`not_word_length_variance` scorer: the
  outside-the-bounds counterpart of
  `word_length_variance` on the bare output — it checks
  that the output's word-length variance falls outside
  the bounded range (below `min` or above `max`),
  all-or-nothing scoring complementing
  `word_length_variance` (where that scorer gives
  partial credit inside the approach to the band), a
  non-numeric, non-finite, boolean, or negative bound,
  `min` above `max`, or neither bound given rejected as a
  scorer error, and negation consistency checks against
  `word_length_variance` pinned in tests.~~
  (done in v1.48.0)
- ~~`not_readability` scorer: the outside-the-bounds
  counterpart of `readability` on the bare output — it
  checks that the output's Flesch reading ease falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `readability` (where that scorer gives partial credit
  inside the approach to the band), a non-numeric,
  non-finite, or boolean bound, `min` above `max`, or
  neither bound given rejected as a scorer error, and
  negation consistency checks against `readability`
  pinned in tests.~~
  (done in v1.49.0)
- ~~`not_syllable_count` scorer: the outside-the-bounds
  counterpart of `syllable_count` on the bare output —
  it checks that the output's syllable count falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `syllable_count` (where that scorer gives partial
  credit inside the approach to the band), a
  non-integer, negative, or boolean bound, `min` above
  `max`, or neither bound given rejected as a scorer
  error, and negation consistency checks against
  `syllable_count` pinned in tests.~~
  (done in v1.50.0)
- ~~`not_type_token_ratio` scorer: the outside-the-bounds
  counterpart of `type_token_ratio` on the bare output —
  it checks that the output's type-token ratio falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `type_token_ratio` (where that scorer gives partial
  credit inside the approach to the band), an optional
  `"ignore_case": true` case-folding words before
  deduping like `type_token_ratio`, a non-numeric,
  non-finite, or boolean bound, a bound outside [0, 1],
  `min` above `max`, neither bound given, or a
  non-boolean `ignore_case` rejected as a scorer error,
  and negation consistency checks against
  `type_token_ratio` pinned in tests.~~
  (done in v1.51.0)
- ~~`not_hapax_ratio` scorer: the outside-the-bounds
  counterpart of `hapax_ratio` on the bare output — it
  checks that the output's hapax ratio falls outside
  the bounded range (below `min` or above `max`),
  all-or-nothing scoring complementing `hapax_ratio`
  (where that scorer gives partial credit inside the
  approach to the band), an optional
  `"ignore_case": true` case-folding words before
  counting like `hapax_ratio`, a non-numeric,
  non-finite, or boolean bound, a bound outside [0, 1],
  `min` above `max`, neither bound given, or a
  non-boolean `ignore_case` rejected as a scorer error,
  and negation consistency checks against
  `hapax_ratio` pinned in tests.~~
  (done in v1.52.0)
- ~~`not_stopword_ratio` scorer: the outside-the-bounds
  counterpart of `stopword_ratio` on the bare output —
  it checks that the output's stopword ratio falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `stopword_ratio` (where that scorer gives partial
  credit inside the approach to the band), an optional
  `"ignore_case": true` case-folding words before
  comparing like `stopword_ratio`, a non-numeric,
  non-finite, or boolean bound, a bound outside [0, 1],
  `min` above `max`, neither bound given, or a
  non-boolean `ignore_case` rejected as a scorer error,
  and negation consistency checks against
  `stopword_ratio` pinned in tests.~~
  (done in v1.53.0)
- ~~`not_content_word_ratio` scorer: the
  outside-the-bounds counterpart of
  `content_word_ratio` on the bare output — it checks
  that the output's content word ratio falls outside
  the bounded range (below `min` or above `max`),
  all-or-nothing scoring complementing
  `content_word_ratio` (where that scorer gives partial
  credit inside the approach to the band), an optional
  `"ignore_case": true` case-folding words before
  comparing like `content_word_ratio`, a non-numeric,
  non-finite, or boolean bound, a bound outside [0, 1],
  `min` above `max`, neither bound given, or a
  non-boolean `ignore_case` rejected as a scorer error,
  and negation consistency checks against
  `content_word_ratio` pinned in tests.~~
  (done in v1.54.0)
- ~~`json_path_not_word_count` scorer: the
  outside-the-bounds counterpart of
  `json_path_word_count` — it checks that the word
  count of the string at a JSON path falls outside
  the bounded range (below `min` or above `max`),
  all-or-nothing scoring complementing
  `json_path_word_count` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  non-integer or negative bound, `min` above `max`, or
  neither bound given rejected or failing like
  `json_path_word_count`, and negation consistency
  checks against `json_path_word_count` on the bare
  string pinned in tests.~~
  (done in v1.55.0)
- ~~`json_path_not_unique_words` scorer: the
  outside-the-bounds counterpart of
  `json_path_unique_words` — it checks that the
  distinct-word count of the string at a JSON path
  falls outside the bounded range (below `min` or
  above `max`), all-or-nothing scoring complementing
  `json_path_unique_words` (where that scorer gives
  partial credit on the approach to the band), an
  optional `"ignore_case": true` case-folding words
  before deduping like `json_path_unique_words`, with
  a missing path, invalid JSON, a non-string value, a
  non-integer or negative bound, `min` above `max`,
  neither bound given, or a non-boolean `ignore_case`
  rejected or failing like `json_path_unique_words`,
  and negation consistency checks against
  `json_path_unique_words` on the bare string pinned
  in tests.~~
  (done in v1.56.0)
- ~~`json_path_not_sentence_count` scorer: the
  outside-the-bounds counterpart of
  `json_path_sentence_count` — it checks that the
  sentence count of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_sentence_count` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  non-integer or negative bound, `min` above `max`, or
  neither bound given rejected or failing like
  `json_path_sentence_count`, and negation consistency
  checks against `json_path_sentence_count` on the
  bare string pinned in tests.~~
  (done in v1.57.0)
- ~~`json_path_not_avg_sentence_length` scorer: the
  outside-the-bounds counterpart of
  `json_path_avg_sentence_length` — it checks that the
  average words per sentence of the string at a JSON
  path falls outside the bounded range (below `min` or
  above `max`), all-or-nothing scoring complementing
  `json_path_avg_sentence_length` (where that scorer
  gives partial credit on the approach to the band),
  with a missing path, invalid JSON, a non-string
  value, a non-integer or negative bound, `min` above
  `max`, or neither bound given rejected or failing
  like `json_path_avg_sentence_length`, and negation
  consistency checks against
  `json_path_avg_sentence_length` on the bare string
  pinned in tests.~~
  (done in v1.58.0)
- ~~`json_path_not_sentence_length_variance` scorer: the
  outside-the-bounds counterpart of
  `json_path_sentence_length_variance` — it checks that
  the sentence-length variance of the string at a JSON
  path falls outside the bounded range (below `min` or
  above `max`), all-or-nothing scoring complementing
  `json_path_sentence_length_variance` (where that scorer
  gives partial credit on the approach to the band),
  with a missing path, invalid JSON, a non-string
  value, a negative bound, `min` above `max`, or
  neither bound given rejected or failing like
  `json_path_sentence_length_variance`, and negation
  consistency checks against
  `json_path_sentence_length_variance` on the bare
  string pinned in tests.~~
  (done in v1.59.0)
- ~~`json_path_not_avg_word_length` scorer: the
  outside-the-bounds counterpart of
  `json_path_avg_word_length` — it checks that the
  average word length of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_avg_word_length` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  negative bound, `min` above `max`, or neither bound
  given rejected or failing like
  `json_path_avg_word_length`, and negation consistency
  checks against `json_path_avg_word_length` on the bare
  string pinned in tests.~~
  (done in v1.60.0)
- ~~`json_path_not_word_length_variance` scorer: the
  outside-the-bounds counterpart of
  `json_path_word_length_variance` — it checks that the
  word-length variance of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_word_length_variance` (where that scorer
  gives partial credit on the approach to the band),
  with a missing path, invalid JSON, a non-string
  value, a negative bound, `min` above `max`, or
  neither bound given rejected or failing like
  `json_path_word_length_variance`, and negation
  consistency checks against
  `json_path_word_length_variance` on the bare string
  pinned in tests.~~
  (done in v1.61.0)
- ~~`json_path_not_readability` scorer: the
  outside-the-bounds counterpart of
  `json_path_readability` — it checks that the Flesch
  reading ease of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_readability` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  non-finite bound, `min` above `max`, or neither bound
  given rejected or failing like
  `json_path_readability`, and negation consistency
  checks against `json_path_readability` on the bare
  string pinned in tests.~~
  (done in v1.62.0)
- ~~`json_path_not_syllable_count` scorer: the
  outside-the-bounds counterpart of
  `json_path_syllable_count` — it checks that the
  syllable count of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_syllable_count` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  negative bound, `min` above `max`, or neither bound
  given rejected or failing like
  `json_path_syllable_count`, and negation consistency
  checks against `json_path_syllable_count` on the bare
  string pinned in tests.~~
  (done in v1.63.0)
- ~~`json_path_not_type_token_ratio` scorer: the
  outside-the-bounds counterpart of
  `json_path_type_token_ratio` — it checks that the
  type-token ratio of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_type_token_ratio` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  bound outside [0, 1], `min` above `max`, or neither
  bound given rejected or failing like
  `json_path_type_token_ratio`, optional `"ignore_case"`
  like `json_path_type_token_ratio`, and negation
  consistency checks against
  `json_path_type_token_ratio` on the bare string
  pinned in tests.~~
  (done in v1.64.0)
- ~~`json_path_not_hapax_ratio` scorer: the
  outside-the-bounds counterpart of
  `json_path_hapax_ratio` — it checks that the hapax
  ratio of the string at a JSON path falls outside the
  bounded range (below `min` or above `max`),
  all-or-nothing scoring complementing
  `json_path_hapax_ratio` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  bound outside [0, 1], `min` above `max`, or neither
  bound given rejected or failing like
  `json_path_hapax_ratio`, optional `"ignore_case"`
  like `json_path_hapax_ratio`, and negation
  consistency checks against `json_path_hapax_ratio`
  on the bare string pinned in tests.~~
  (done in v1.65.0)
- ~~`json_path_not_stopword_ratio` scorer: the
  outside-the-bounds counterpart of
  `json_path_stopword_ratio` — it checks that the
  stopword ratio of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_stopword_ratio` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  bound outside [0, 1], `min` above `max`, or neither
  bound given rejected or failing like
  `json_path_stopword_ratio`, optional `"ignore_case"`
  like `json_path_stopword_ratio`, and negation
  consistency checks against
  `json_path_stopword_ratio` on the bare string
  pinned in tests.~~
  (done in v1.66.0)
- ~~`json_path_not_content_word_ratio` scorer: the
  outside-the-bounds counterpart of
  `json_path_content_word_ratio` — it checks that the
  content word ratio of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_content_word_ratio` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  bound outside [0, 1], `min` above `max`, or neither
  bound given rejected or failing like
  `json_path_content_word_ratio`, optional `"ignore_case"`
  like `json_path_content_word_ratio`, and negation
  consistency checks against
  `json_path_content_word_ratio` on the bare string
  pinned in tests.~~
  (done in v1.67.0)
- ~~`json_path_not_keyword_density` scorer: the
  outside-the-bounds counterpart of
  `json_path_keyword_density` — it checks that the
  keyword density of the string at a JSON path falls
  outside the bounded range (below `min` or above
  `max`), all-or-nothing scoring complementing
  `json_path_keyword_density` (where that scorer gives
  partial credit on the approach to the band), with a
  missing path, invalid JSON, a non-string value, a
  missing or empty `keywords` list, a bound outside
  [0, 1], `min` above `max`, or neither bound given
  rejected or failing like
  `json_path_keyword_density`, optional `"ignore_case"`
  like `json_path_keyword_density`, and negation
  consistency checks against
  `json_path_keyword_density` on the bare string
  pinned in tests.~~
  (done in v1.68.0)
- ~~`json_path_contains_regex` scorer: the JSON-path
  counterpart of `contains_regex` — it checks that the
  string at a JSON path contains a match for a regex
  pattern, with a missing path, invalid JSON, a
  non-string value, or an invalid pattern rejected or
  failing like `json_path_regex`, optional
  `"ignore_case"` like `json_path_regex`, and consistency
  checks against `contains_regex` on the bare string
  pinned in tests.~~
  (done in v1.69.0)
- ~~`json_path_not_contains_regex` scorer: the not-contains
  counterpart of `json_path_contains_regex` — it checks
  that the string at a JSON path contains no match for a
  regex pattern, all-or-nothing, with a missing path,
  invalid JSON, a non-string value, or an invalid pattern
  rejected or failing like `json_path_contains_regex`
  (so it is not a bare negation on those inputs), optional
  `"ignore_case"` like `json_path_contains_regex`, and
  negation consistency checks against
  `json_path_contains_regex` on the bare string
  pinned in tests.~~
  (done in v1.70.0)
- ~~`not_contains_regex` scorer: the not-contains
  counterpart of `contains_regex` — it checks that the
  whole output contains no match for a regex pattern,
  all-or-nothing, with a non-string or invalid pattern
  rejected like `contains_regex`, optional
  `"ignore_case"` like `contains_regex`, and negation
  consistency checks against `contains_regex` and
  `json_path_not_contains_regex` on the bare string
  pinned in tests.~~
  (done in v1.71.0)
- ~~`json_path_regex_count` scorer: the JSON-path
  counterpart of `regex_count` — it checks that a regex
  matches a bounded number of times in the string at a
  JSON path, with partial credit like `regex_count`, a
  missing path, invalid JSON, a non-string value, or an
  invalid pattern rejected or failing like
  `json_path_contains_regex`, optional `"ignore_case"`
  like `regex_count`, and consistency checks against
  `regex_count` on the bare string pinned in tests.~~
  (done in v1.72.0)
- ~~`json_path_not_regex_count` scorer: the
  outside-the-bounds counterpart of
  `json_path_regex_count` — it checks that a regex
  matches a number of times outside the bounded range
  in the string at a JSON path, all-or-nothing, with a
  missing path, invalid JSON, a non-string value, or an
  invalid pattern rejected or failing like
  `json_path_regex_count` (so it is not a bare negation
  on those inputs), optional `"ignore_case"` like
  `json_path_regex_count`, and negation consistency
  checks against `json_path_regex_count` and
  `not_regex_count` on the bare string pinned in tests.~~
  (done in v1.73.0)
- ~~`json_path_substring_count` scorer: the JSON-path
  counterpart of `count` — it checks that a literal
  substring occurs a bounded number of times in the
  string at a JSON path (`json_path_count` counts the
  items of a list or object instead), with partial
  credit like `count`, a missing path, invalid JSON, a
  non-string value, or a non-string `substring`
  rejected or failing like `json_path_regex_count`,
  optional `"ignore_case"` like `count`, and
  consistency checks against `count` on the bare string
  pinned in tests.~~
  (done in v1.74.0)
- ~~`json_path_not_substring_count` scorer: the
  outside-the-bounds counterpart of
  `json_path_substring_count` — it checks that a literal
  substring occurs a number of times outside the bounded
  range in the string at a JSON path, all-or-nothing,
  with a missing path, invalid JSON, a non-string value,
  or a non-string `substring` rejected or failing like
  `json_path_substring_count` (so it is not a bare
  negation on those inputs), optional `"ignore_case"`
  like `json_path_substring_count`, and negation
  consistency checks against
  `json_path_substring_count` and `not_count` on the bare
  string pinned in tests.~~
  (done in v1.75.0)
- ~~`starts_with_any` scorer: the any-of counterpart of
  `starts_with` — it checks that the output starts with at
  least one of a list of prefixes (an answer that may open
  with any of a few accepted lead-ins), with partial credit
  like `starts_with` (the best prefix match fraction), an
  empty list failing and an empty prefix passing like
  `starts_with`, a missing, non-list, or non-string-entry
  `prefixes` rejected like `contains_any` rejects
  `substrings`, optional `"ignore_case"` like
  `starts_with`, and consistency checks against
  `starts_with` on a single prefix and `one_of`-style
  openings pinned in tests.~~
  (done in v1.76.0)
- ~~`ends_with_any` scorer: the any-of counterpart of
  `ends_with` and the mirror of `starts_with_any` — it
  checks that the output ends with at least one of a list
  of suffixes (an answer that may close with any of a few
  accepted sign-offs), with partial credit like `ends_with`
  (the best suffix match fraction), an empty list failing
  and an empty suffix passing like `ends_with`, a missing,
  non-list, or non-string-entry `suffixes` rejected like
  `starts_with_any` rejects `prefixes`, optional
  `"ignore_case"` like `ends_with`, and consistency checks
  against `ends_with` on a single suffix and `one_of`-style
  closings pinned in tests.~~
  (done in v1.77.0)
- ~~`json_path_starts_with_any` scorer: the JSON-path
  counterpart of `starts_with_any` — it checks that the
  string at a JSON path starts with at least one of a list
  of prefixes, with partial credit like `starts_with_any`
  (the best prefix match fraction), an empty list failing
  and an empty prefix passing like `starts_with_any`, a
  missing path, invalid JSON, a non-string value, or a
  missing, non-list, or non-string-entry `prefixes`
  rejected or failing like `json_path_starts_with`,
  optional `"ignore_case"` like `starts_with_any`, and
  consistency checks against `starts_with_any` on the bare
  string pinned in tests.~~
  (done in v1.78.0)
- ~~`json_path_ends_with_any` scorer: the JSON-path
  counterpart of `ends_with_any` and the mirror of
  `json_path_starts_with_any` — it checks that the string
  at a JSON path ends with at least one of a list of
  suffixes, with partial credit like `ends_with_any` (the
  best suffix match fraction), an empty list failing and
  an empty suffix passing like `ends_with_any`, a missing
  path, invalid JSON, a non-string value, or a missing,
  non-list, or non-string-entry `suffixes` rejected or
  failing like `json_path_ends_with`, optional
  `"ignore_case"` like `ends_with_any`, and consistency
  checks against `ends_with_any` on the bare string
  pinned in tests.~~
  (done in v1.79.0)
- ~~`not_starts_with_any` scorer: the not-any-of counterpart
  of `starts_with_any` — it checks that the output starts
  with none of a list of prefixes, with the score
  complementing `starts_with_any` (one minus the best
  prefix match fraction), an empty list passing and an
  empty prefix failing, a missing, non-list, or
  non-string-entry `prefixes` rejected like
  `starts_with_any`, optional `"ignore_case"` like
  `starts_with_any`, and consistency checks against
  `starts_with_any` pinned in tests.~~
  (done in v1.80.0)
- ~~`not_ends_with_any` scorer: the not-any-of counterpart
  of `ends_with_any` and the mirror of
  `not_starts_with_any` — it checks that the output ends
  with none of a list of suffixes, with the score
  complementing `ends_with_any` (one minus the best
  suffix match fraction), an empty list passing and an
  empty suffix failing, a missing, non-list, or
  non-string-entry `suffixes` rejected like
  `ends_with_any`, optional `"ignore_case"` like
  `ends_with_any`, and consistency checks against
  `ends_with_any` pinned in tests.~~
  (done in v1.81.0)
- ~~`json_path_not_starts_with_any` scorer: the JSON-path
  not-any-of counterpart of `json_path_starts_with_any`
  and the path mirror of `not_starts_with_any` — it
  checks that the string at a JSON path starts with none
  of a list of prefixes, with the score complementing
  `json_path_starts_with_any` (one minus the best prefix
  match fraction), an empty list passing and an empty
  prefix failing, a missing, non-list, or
  non-string-entry `prefixes` rejected like
  `json_path_starts_with_any`, optional `"ignore_case"`
  like `not_starts_with_any`, and consistency checks
  against `not_starts_with_any` on the bare string pinned
  in tests.~~
  (done in v1.82.0)
- ~~`json_path_not_ends_with_any` scorer: the JSON-path
  not-any-of counterpart of `json_path_ends_with_any`
  and the path mirror of `not_ends_with_any` — it checks
  that the string at a JSON path ends with none of a
  list of suffixes, with the score complementing
  `json_path_ends_with_any` (one minus the best suffix
  match fraction), an empty list passing and an empty
  suffix failing, a missing, non-list, or
  non-string-entry `suffixes` rejected like
  `json_path_ends_with_any`, optional `"ignore_case"`
  like `not_ends_with_any`, and consistency checks
  against `not_ends_with_any` on the bare string pinned
  in tests.~~
  (done in v1.83.0)
- ~~`json_path_type` scorer: checks that the value at a
  JSON path has a named JSON type (`"str"`, `"int"`,
  `"float"`, `"bool"`, `"list"`, `"dict"`, or `"null"`)
  — the path-level counterpart of the `json_schema`
  shape check, for a field whose type matters but whose
  value varies, with a missing path failing, an unknown
  type name rejected as a scorer error, and consistency
  checks against `json_schema` on a single field pinned
  in tests.~~
  (done in v1.84.0)
- ~~`json_path_not_type` scorer: the not-type counterpart
  of `json_path_type` — it checks that the value at a
  JSON path does not have a named type, with the score
  complementing `json_path_type` on a present value, a
  missing path and invalid JSON failing rather than
  passing, an unknown type name rejected like
  `json_path_type`, and consistency checks against
  `json_path_type` pinned in tests.~~
  (done in v1.85.0)
- ~~`json_path_type_any` scorer: checks that the value at a
  JSON path has one of a list of named types (for a field
  that may legitimately be an `int` or a `float`, or a
  `str` or `null`), with an empty list failing, a missing
  path and invalid JSON failing, unknown or non-string
  type names rejected like `json_path_type`, and
  consistency checks against `json_path_type` for a
  single-name list pinned in tests.~~
  (done in v1.86.0)
- ~~`json_path_not_type_any` scorer: the not-any counterpart
  of `json_path_type_any` — it checks that the value at a
  JSON path has none of a list of named types, with the
  score complementing `json_path_type_any` on a present
  value, an empty list passing, a missing path and invalid
  JSON failing rather than passing, unknown or non-string
  type names rejected like `json_path_type_any`, and
  consistency checks against `json_path_type_any` and
  `json_path_not_type` for a single-name list pinned in
  tests.~~
  (done in v1.87.0)
- ~~`json_path_keys_all` scorer: checks that the object at a
  JSON path has every one of a list of keys (for a
  `result` object that must carry `id`, `status`, and
  `total` whatever their values), with partial credit as
  the fraction of listed keys present, an empty list
  passing, a missing path, invalid JSON, or a non-object
  value failing, a missing, non-list, or non-string-entry
  `keys` rejected as a scorer error, and consistency
  checks against `json_path_exists` for a single key
  pinned in tests.~~
  (done in v1.88.0)
- ~~`json_path_keys_any` scorer: checks that the object at a
  JSON path has at least one of a list of keys (for a
  `result` object that may carry its identifier as `id`
  or `uuid`), with an empty list failing, a missing path,
  invalid JSON, or a non-object value failing, a missing,
  non-list, or non-string-entry `keys` rejected as a
  scorer error like `json_path_keys_all`, and consistency
  checks against `json_path_keys_all` and
  `json_path_exists` for a single key pinned in tests.~~
  (done in v1.89.0)
- ~~`json_path_not_keys_any` scorer: checks that the object
  at a JSON path has none of a list of keys (for a
  `result` object that must not leak `password` or
  `token`), with the score complementing
  `json_path_keys_any` on a present object, an empty list
  passing, a missing path, invalid JSON, or a non-object
  value failing rather than passing, a missing, non-list,
  or non-string-entry `keys` rejected as a scorer error
  like `json_path_keys_any`, and consistency checks
  against `json_path_keys_any` pinned in tests.~~
  (done in v1.90.0)
- `json_path_not_keys_all` scorer: checks that the object
  at a JSON path does not have every one of a list of
  keys (for a `result` object that must not carry both
  `password` and `token` together), with the score
  complementing `json_path_keys_all` on a present object,
  an empty list failing, a missing path, invalid JSON, or
  a non-object value failing rather than passing, a
  missing, non-list, or non-string-entry `keys` rejected
  as a scorer error like `json_path_keys_all`, and
  consistency checks against `json_path_keys_all` pinned
  in tests.
