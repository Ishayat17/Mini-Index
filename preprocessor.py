# preprocessor.py
import re
from dataclasses import dataclass
from typing import List

import nltk
from nltk.stem import WordNetLemmatizer

# Simple regex tokenizer:
# - keeps words like "word-level" and "UTF-8" as one token
# - keeps numbers like "01/01/2026", "10h", "100ms"
TOKEN_RE = re.compile(r"""
    \d{1,2}[/-]\d{1,2}[/-]\d{2,4}        # dates like 01/01/2026 or 1-1-26
  | [A-Za-z]+(?:[-'][A-Za-z0-9]+)*       # words with hyphen/apostrophe + allow UTF-8
  | \d+(?:\.\d+)?(?:[A-Za-z]+)?          # numbers/decimals with optional unit e.g. 10h 100ms 3.5kg
""", re.VERBOSE)

@dataclass
class PreprocessorConfig:
    do_casefold: bool = True
    do_lemmatize: bool = True
    keep_numbers: bool = True   # if False, drop pure numbers
    normalize_dates: bool = True

class Preprocessor:
    def __init__(self, config: PreprocessorConfig = PreprocessorConfig()):
        self.cfg = config
        self.lemmatizer = WordNetLemmatizer()

    def tokenize(self, text: str) -> List[str]:
        # Word-level tokenizer ignoring punctuation
        return TOKEN_RE.findall(text)

    def casefold(self, tokens: List[str]) -> List[str]:
        return [t.lower() for t in tokens]

    def lemmatize(self, tokens: List[str]) -> List[str]:
        # basic lemmatization (no POS tags yet)
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def _is_pure_number(self, tok: str) -> bool:
        return re.fullmatch(r"\d+(?:\.\d+)?", tok) is not None

    def _normalize_date(self, tok: str) -> str:
        # normalize dd/mm/yyyy or dd-mm-yyyy → date:YYYY-MM-DD (best-effort)
        m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})", tok)
        if not m:
            return tok
        d, mo, y = m.group(1), m.group(2), m.group(3)
        if len(y) == 2:
            y = "20" + y  # assume 20xx
        # zero-pad
        return f"date:{int(y):04d}-{int(mo):02d}-{int(d):02d}"

    def normalize(self, tokens: List[str]) -> List[str]:
        # order matters
        if self.cfg.do_casefold:
            tokens = self.casefold(tokens)

        if self.cfg.normalize_dates:
            tokens = [self._normalize_date(t) for t in tokens]

        if not self.cfg.keep_numbers:
            tokens = [t for t in tokens if not self._is_pure_number(t)]

        if self.cfg.do_lemmatize:
            tokens = self.lemmatize(tokens)

        # remove empty tokens (safety)
        tokens = [t for t in tokens if t]
        return tokens

    def preprocess(self, text: str) -> List[str]:
        tokens = self.tokenize(text)
        tokens = self.normalize(tokens)
        return tokens
