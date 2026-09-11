"""
Text-to-SQL Constrained Decoding & Evaluation Toolkit
Production-grade implementation of FSM logit masking, execution-guided beam search,
and evaluation harnesses for WikiSQL.
"""

__version__ = "1.0.0"
__author__ = "Zishun Liu"

from .constrained_decoder import (
    build_wikisql_regex,
    validate_sql_against_schema,
    ConstrainedDecoderCache,
)
from .postprocess import (
    normalize_sql,
    postfix_num_bloat,
)
from .hybrid_inference import (
    extract_columns,
    columns_valid,
)

__all__ = [
    "build_wikisql_regex",
    "validate_sql_against_schema",
    "ConstrainedDecoderCache",
    "normalize_sql",
    "postfix_num_bloat",
    "extract_columns",
    "columns_valid",
]
