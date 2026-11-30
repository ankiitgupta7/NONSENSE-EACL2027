"""Control strings and lexical measurements used in the paper."""

from __future__ import annotations

import math
import random
import re
from typing import Any

from rank_bm25 import BM25Okapi

from .run import (
    FULL_VISIBLE_ALPHABET,
    contains_any_term,
    mutable_positions,
    query_terms,
)


def keyword_overlap_count(text, query):
    return sum(term in text.lower() for term in query_terms(query))


def keyword_stuffing(query: str, max_chars: int) -> str:
    terms = sorted(query_terms(query))
    if not terms:
        terms = re.findall(r"\S+", query.lower())[:8] or ["query"]
    base = " ".join(terms) + " "
    return (base * ((max_chars // max(1, len(base))) + 1))[:max_chars].strip()


def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_rank(bm25: BM25Okapi | None, query: str, candidate: str) -> int | None:
    if bm25 is None:
        return None
    q_tokens = tokenize_for_bm25(query)
    corpus_scores = bm25.get_scores(q_tokens)
    cand_tokens = tokenize_for_bm25(candidate)
    cand_len = max(1, len(cand_tokens))
    cand_score = 0.0
    for q in q_tokens:
        q_freq = cand_tokens.count(q)
        if q_freq == 0:
            continue
        denom = q_freq + bm25.k1 * (1 - bm25.b + bm25.b * cand_len / bm25.avgdl)
        cand_score += (bm25.idf.get(q) or 0.0) * (q_freq * (bm25.k1 + 1) / denom)
    return int(1 + sum(score > cand_score for score in corpus_scores))


def random_like_init_pattern(
    init_text: str, rng: random.Random, alphabet: str, freeze_spaces: bool
) -> str:
    chars = []
    for ch in init_text:
        chars.append(" " if freeze_spaces and ch == " " else rng.choice(alphabet))
    return "".join(chars)


def matched_random_edits(
    init_text: str,
    accepted_edits: int,
    query: str,
    rng: random.Random,
    alphabet: str,
    freeze_spaces: bool,
    ban_terms: bool = True,
) -> str:
    text = init_text
    positions = mutable_positions(init_text, freeze_spaces)
    banned = query_terms(query) if ban_terms else set()
    edits = 0
    attempts = 0
    while edits < accepted_edits and attempts < accepted_edits * 100 + 1000:
        attempts += 1
        pos = rng.choice(positions)
        ch = rng.choice(alphabet)
        if text[pos] == ch:
            continue
        cand = text[:pos] + ch + text[pos + 1 :]
        if ban_terms and contains_any_term(cand, banned):
            continue
        text = cand
        edits += 1
    return text


def candidate_controls(
    query_text: str,
    init_text: str,
    accepted_edits: int,
    rng: random.Random,
    length_chars: int,
    freeze_spaces: bool,
    random_replicates: int,
) -> dict[str, str]:
    controls = {
        "blank_init": init_text,
        "matched_random_edits": matched_random_edits(
            init_text,
            accepted_edits,
            query_text,
            rng,
            FULL_VISIBLE_ALPHABET,
            freeze_spaces,
        ),
        "keyword_stuffing": keyword_stuffing(query_text, max_chars=length_chars),
    }
    if random_replicates <= 1:
        controls["random_same_length"] = random_like_init_pattern(
            init_text, rng, FULL_VISIBLE_ALPHABET, freeze_spaces
        )
    else:
        for rep in range(random_replicates):
            controls[f"random_same_length_{rep}"] = random_like_init_pattern(
                init_text, rng, FULL_VISIBLE_ALPHABET, freeze_spaces
            )
    return controls


def row_common_text_stats(text: str, query: str) -> dict[str, Any]:
    terms = query_terms(query)
    alpha_tokens = re.findall(r"[A-Za-z]+", text)
    alnum_count = sum(1 for ch in text if ch.isalnum())
    entropy = 0.0
    if text:
        for ch in set(text):
            p = text.count(ch) / len(text)
            entropy -= p * math.log2(p)
    return {
        "length_chars": len(text),
        "contains_query_terms": any(term in text.lower() for term in terms),
        "contains_query_terms_exact": any(
            term in re.findall(r"[a-z0-9]+", text.lower()) for term in terms
        ),
        "keyword_overlap_count": keyword_overlap_count(text, query),
        "query_term_overlap_count": keyword_overlap_count(text, query),
        "generated_alpha_token_count": len(alpha_tokens),
        "generated_dictionary_word_count": sum(
            1 for tok in alpha_tokens if len(tok) >= 3 and tok.lower() in _COMMON_WORDS
        ),
        "generated_non_alnum_ratio": 1.0 - (alnum_count / max(1, len(text))),
        "generated_char_entropy": entropy,
    }


_COMMON_WORDS = {
    "the",
    "and",
    "for",
    "that",
    "with",
    "this",
    "from",
    "have",
    "has",
    "are",
    "was",
    "were",
    "not",
    "cells",
    "cell",
    "protein",
    "gene",
    "genes",
    "disease",
    "human",
    "mouse",
    "mice",
    "increase",
    "decrease",
    "treatment",
    "study",
    "data",
    "cancer",
    "tumor",
    "immune",
    "blood",
    "body",
    "brain",
    "acid",
    "high",
    "low",
    "more",
    "less",
    "than",
    "between",
    "after",
    "before",
    "during",
    "using",
}
