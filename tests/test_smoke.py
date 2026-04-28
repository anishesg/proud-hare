"""Local smoke tests. Designed to run with zero AWS credentials."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from bot.pr import DisclosureGuardError, assert_clean, scan_for_disclosure
from eval.fetch_bugs import default_cutoff, _split_diff


# ---------------------------------------------------------------------------
# Disclosure guard
# ---------------------------------------------------------------------------

BAD = [
    "Generated with Claude",
    "Co-Authored-By: Claude <x@y>",
    "Assisted-by: someone",
    "This fix was written by an AI.",
    "Authored by ChatGPT",
    "Thanks to Copilot for the hint",
    "Anthropic's assistant helped",
    "🤖 bot attempted the fix",
]


@pytest.mark.parametrize("s", BAD)
def test_guard_trips_on_bad(s: str) -> None:
    assert scan_for_disclosure(s), f"expected {s!r} to trip the guard"
    with pytest.raises(DisclosureGuardError):
        assert_clean(s, "test")


GOOD = [
    "Fix null pointer in render_list",
    "Closes #1234",
    "Return early when items is empty.",
    "Refactor iterator to use generator expression",
    "Handle edge case where timeout is zero",
    "Add regression test for empty payload",
]


@pytest.mark.parametrize("s", GOOD)
def test_guard_clean_on_good(s: str) -> None:
    assert not scan_for_disclosure(s), f"false positive on {s!r}"
    assert_clean(s, "test")


# ---------------------------------------------------------------------------
# Dynamic cutoff date
# ---------------------------------------------------------------------------

def test_cutoff_defaults_to_30_days_ago() -> None:
    d = default_cutoff()
    assert d == date.today() - timedelta(days=30)


def test_cutoff_caps_at_60_days() -> None:
    assert default_cutoff(9999) == date.today() - timedelta(days=60)


def test_cutoff_caps_at_min_1_day() -> None:
    assert default_cutoff(0) == date.today() - timedelta(days=1)


def test_cutoff_uses_current_date_not_hardcoded() -> None:
    """This is the contamination guard. If someone hardcodes a date here
    later the test will fail at the "what day is it?" check."""
    d = default_cutoff(30)
    today = date.today()
    delta = (today - d).days
    assert 25 <= delta <= 35, f"cutoff {d} should be ~30 days before today={today}"


# ---------------------------------------------------------------------------
# Diff splitter (critical for building the eval dataset)
# ---------------------------------------------------------------------------

SAMPLE_DIFF = """diff --git a/src/thing.py b/src/thing.py
index abc..def 100644
--- a/src/thing.py
+++ b/src/thing.py
@@ -1,3 +1,4 @@
 def thing(x):
+    if x is None: return 0
     return x + 1
diff --git a/tests/test_thing.py b/tests/test_thing.py
index aaa..bbb 100644
--- a/tests/test_thing.py
+++ b/tests/test_thing.py
@@ -10,0 +11,3 @@ def test_basic():
+def test_none():
+    assert thing(None) == 0
+
diff --git a/README.md b/README.md
index 111..222 100644
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-old
+new
"""


def test_split_diff_separates_tests_from_code() -> None:
    code, test = _split_diff(SAMPLE_DIFF)
    assert "src/thing.py" in code
    assert "README.md" in code
    assert "tests/test_thing.py" in test
    assert "tests/test_thing.py" not in code
    assert "src/thing.py" not in test


JS_DIFF = """diff --git a/packages/next/src/lib.ts b/packages/next/src/lib.ts
--- a/packages/next/src/lib.ts
+++ b/packages/next/src/lib.ts
@@ -1 +1 @@
-a
+b
diff --git a/packages/next/src/lib.test.ts b/packages/next/src/lib.test.ts
--- a/packages/next/src/lib.test.ts
+++ b/packages/next/src/lib.test.ts
@@ -1 +1 @@
-a
+b
"""


def test_split_diff_matches_dotted_test_files_across_languages() -> None:
    code, test = _split_diff(JS_DIFF)
    assert "src/lib.ts" in code
    assert "src/lib.test.ts" in test
    assert "src/lib.test.ts" not in code


GO_DIFF = """diff --git a/pkg/foo/foo.go b/pkg/foo/foo.go
--- a/pkg/foo/foo.go
+++ b/pkg/foo/foo.go
@@ -1 +1 @@
-a
+b
diff --git a/pkg/foo/foo_test.go b/pkg/foo/foo_test.go
--- a/pkg/foo/foo_test.go
+++ b/pkg/foo/foo_test.go
@@ -1 +1 @@
-a
+b
"""


def test_split_diff_handles_go_convention() -> None:
    code, test = _split_diff(GO_DIFF)
    assert "pkg/foo/foo.go" in code and "pkg/foo/foo.go" not in test
    assert "pkg/foo/foo_test.go" in test
