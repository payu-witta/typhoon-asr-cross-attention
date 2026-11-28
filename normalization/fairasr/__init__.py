"""fairasr: convention-fair CER for Thai ASR (canonical normalization, then one measurement)."""
from .canonical import canonical_tokens, canonical_text, STAGES  # noqa: F401
from .loanwords import LoanwordTable  # noqa: F401

__version__ = "0.1.0"
