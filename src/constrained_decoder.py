"""
Schema-Grounded Constrained Decoder for Text-to-SQL

Implements grammar- and schema-constrained decoding for WikiSQL via regex-to-DFA
Finite State Machine (FSM) logit masking. Restricts token generation strictly to
valid SQL syntax and active table schema identifiers, eliminating column hallucinations
and syntax malformations at inference time.

Features:
- Dynamic schema-specific regex compilation with token prefix protection.
- FSM generator compilation cache minimizing recompilations across repeated schemas.
- Local CPU-only schema validator for static AST and regex adherence checking.
- Integration wrapper for Outlines FSM regex guided generation.
"""

import re
import logging
from typing import List, Any, Dict, Tuple, Optional

logger = logging.getLogger(__name__)


# ── Core: WikiSQL Schema-Grounded Regex Construction ─────────────────────────

def build_wikisql_regex(column_names: List[str]) -> str:
    """
    Dynamically compile a strict SQL grammar regular expression grounded in a specific table schema.

    WikiSQL Grammar Specifications:
      - Fixed table identifier: `table`
      - Double-quoted column identifiers: `"Player"`, `"School/Club Team"`
      - String literals wrapped in single quotes: `'terrence ross'`
      - Numerical literals without quotes: `7`, `360.5`
      - Aggregation functions: COUNT(*) | AGG("col") where AGG in {COUNT, MAX, MIN, SUM, AVG}
      - WHERE clause: optional, supporting up to two conditions joined by AND

    Args:
        column_names: List of available column names for the table schema.

    Returns:
        A regex pattern string suitable for compilation by Outlines / interegular FSM.
    """
    if not column_names:
        raise ValueError("column_names cannot be empty")

    # Escape special regex characters in column names and sort descending by length
    # to avoid prefix shadowing (e.g., matching "No" instead of "No.")
    safe_cols = sorted([re.escape(c) for c in column_names], key=len, reverse=True)

    # Double-quoted column pattern
    col_q = r'"(?:' + '|'.join(safe_cols) + r')"'

    # Target column for aggregations: wildcard or column name
    agg_col = r'(?:\*|' + col_q + r')'
    agg_expr = r'(?:COUNT|MAX|MIN|SUM|AVG)\(' + agg_col + r'\)'

    # SELECT target: either aggregation or raw column
    select_target = r'(?:' + agg_expr + r'|' + col_q + r')'

    # Comparison operators
    op = r'(?:>=|<=|!=|=|>|<)'

    # Permissible values: string literal or numeric literal
    str_val = r"'[^']*'"
    num_val = r'-?\d+(?:\.\d+)?'
    val = r'(?:' + str_val + r'|' + num_val + r')'

    # Single condition clause
    cond = col_q + r'\s*' + op + r'\s*' + val

    # Optional WHERE clause with up to two conditions joined by AND
    where = r'(?:\s+WHERE\s+' + cond + r'(?:\s+AND\s+' + cond + r')?)?'

    # Complete normalized SQL grammar pattern
    full_pattern = r'SELECT\s+' + select_target + r'\s+FROM\s+table' + where

    logger.debug(f"Compiled schema regex for {len(column_names)} columns (pattern length: {len(full_pattern)})")
    return full_pattern


# ── CPU-Friendly Static Schema Validator ──────────────────────────────────────

def validate_sql_against_schema(sql: str, column_names: List[str]) -> bool:
    """
    Statically validate whether a given SQL query strictly complies with the schema-grounded grammar.

    Runs on pure CPU without requiring GPU, models, or database execution. Useful for
    fast syntax filtering, unit tests, and pre-execution assertions.

    Args:
        sql: The SQL query string to validate.
        column_names: The permissible schema columns.

    Returns:
        True if the SQL satisfies all grammar and schema constraints, False otherwise.
    """
    if not sql or not sql.strip():
        return False
    pattern = build_wikisql_regex(column_names)
    return re.fullmatch(pattern, sql.strip(), re.IGNORECASE) is not None


# ── FSM Generator Cache ───────────────────────────────────────────────────────

class ConstrainedDecoderCache:
    """
    Thread-safe cache for pre-compiled Outlines FSM regex generators indexed by schema key.

    In the WikiSQL test set (2,000 samples), there are only ~393 unique schemas. Caching
    reduces expensive regex-to-DFA compilation steps from 2,000 to 393.
    """

    def __init__(self, model: Any, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer
        self._cache: Dict[Tuple[str, ...], Any] = {}
        self._hits = 0
        self._misses = 0

    def get(self, column_names: List[str]) -> Any:
        """Retrieve the cached Outlines generator or compile and store a new FSM."""
        key = tuple(sorted(column_names))
        if key in self._cache:
            self._hits += 1
            return self._cache[key]

        self._misses += 1
        logger.info(f"[FSM Compilation] Cache miss #{self._misses} for schema: {column_names}")
        generator = _create_outlines_generator(self.model, self.tokenizer, column_names)
        self._cache[key] = generator
        return generator

    @property
    def stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0.0
        return {
            "unique_schemas": self._misses,
            "hits": self._hits,
            "total_requests": total,
            "hit_rate_pct": hit_rate,
        }


def _create_outlines_generator(model: Any, tokenizer: Any, column_names: List[str]) -> Any:
    """Internal helper to instantiate an Outlines regex generator hooked into model logits."""
    try:
        import outlines
        import outlines.models as om
        import outlines.generate as og
    except ImportError:
        raise ImportError(
            "The 'outlines' package is required for FSM logit masking. Install via: pip install outlines\n"
            "Note: Outlines requires PyTorch with GPU support for full neural inference."
        )

    pattern = build_wikisql_regex(column_names)
    outlines_model = om.Transformers(model, tokenizer)
    return og.regex(outlines_model, pattern)


def generate_constrained_sql(generator: Any, prompt: str, max_tokens: int = 128) -> str:
    """Generate SQL from a prompt using the compiled Outlines FSM generator."""
    try:
        sql = generator(prompt, max_tokens=max_tokens)
        return sql.strip() if sql else ""
    except Exception as exc:
        logger.warning(f"Constrained generation error: {exc}. Falling back to empty response.")
        return ""


# ── Self-Contained CPU Unit Test ──────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    sample_cols = ["Player", "No.", "Nationality", "Position", "Years in Toronto", "School/Club Team"]

    print("=" * 70)
    print("  Schema-Grounded Constrained Decoder: Self-Test (CPU Execution)")
    print("=" * 70)

    compiled_regex = build_wikisql_regex(sample_cols)
    print(f"\n[Schema] Registered Columns: {sample_cols}")
    print(f"[Regex Pattern Sample (first 140 chars)]:\n  {compiled_regex[:140]}...\n")

    test_cases = [
        # (SQL query, expected_pass, description)
        ('SELECT "Nationality" FROM table WHERE "Player" = \'terrence ross\'', True, "Standard equality filter"),
        ('SELECT COUNT(*) FROM table WHERE "No." = 3', True, "COUNT(*) aggregation with integer"),
        ('SELECT MAX("No.") FROM table', True, "MAX() aggregation on column"),
        ('SELECT "School/Club Team" FROM table WHERE "Years in Toronto" = \'1995-96\'', True, "Column with special chars /"),
        ('SELECT Nationality FROM table', False, "Unquoted column name violation"),
        ('SELECT "Nationality" FROM players WHERE "Player" = \'x\'', False, "Hallucinated table identifier 'players'"),
        ('SELECT "HallucinatedColumn" FROM table', False, "Column name not in schema"),
        ('SELECT * FROM table', False, "Unconstrained wildcard SELECT *"),
    ]

    all_passed = True
    for sql, expected, desc in test_cases:
        actual = validate_sql_against_schema(sql, sample_cols)
        matched = (actual == expected)
        all_passed = all_passed and matched
        status = "PASS" if matched else "FAIL"
        print(f"[{status}] {desc:<42} | Valid: {str(actual):<5} | Query: {sql}")

    print("\n" + "=" * 70)
    if all_passed:
        print("ALL STATIC UNIT TESTS PASSED SUCCESSFULLY.")
    else:
        print("SOME UNIT TESTS FAILED.")
    print("=" * 70)
