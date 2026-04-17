#!/usr/bin/env python3
"""Compute approximate PER using word refs mapped through lexicon."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import editdistance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Approximate PER calculator")
    parser.add_argument(
        "--lexicon",
        default="/home/ebadutwum/wav2vec_unsupervised/data/text/lexicon.lst",
        help="Path to lexicon.lst (WORD<TAB>PHONES)",
    )
    parser.add_argument(
        "--ref-words",
        default="/home/ebadutwum/wav2vec_unsupervised/data/transcription_phones/test_ref_words.txt",
        help="Path to word-level reference text",
    )
    parser.add_argument(
        "--hyp-units",
        default="/home/ebadutwum/wav2vec_unsupervised/data/transcription_phones/test_units.txt",
        help="Path to decoded phone/unit hypotheses",
    )
    parser.add_argument(
        "--out-ref-units",
        default="/home/ebadutwum/wav2vec_unsupervised/data/transcription_phones/test_ref_units_lex.txt",
        help="Output path for lexicon-mapped phone refs",
    )
    return parser.parse_args()


def load_lexicon(path: Path) -> dict[str, list[str]]:
    lex: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or "\t" not in line:
            continue
        word, phones = line.split("\t", 1)
        lex[word] = phones.split()
    return lex


def words_to_phones(line: str, lex: dict[str, list[str]], word_re: re.Pattern[str]) -> tuple[list[str], int]:
    phones: list[str] = []
    oov = 0
    for raw in line.upper().split():
        word = word_re.sub("", raw)
        if not word:
            continue
        cand = word if word in lex else word.replace("'", "")
        if cand not in lex:
            oov += 1
            continue
        phones.extend(lex[cand])
    return phones, oov


def normalize_hyp(line: str) -> list[str]:
    return [tok for tok in line.split() if tok not in {"<SIL>", "'"}]


def main() -> None:
    args = parse_args()
    lex_path = Path(args.lexicon)
    ref_words_path = Path(args.ref_words)
    hyp_units_path = Path(args.hyp_units)
    out_ref_units_path = Path(args.out_ref_units)

    lex = load_lexicon(lex_path)
    ref_words = [x.strip() for x in ref_words_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    hyp_units = [x.strip() for x in hyp_units_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    n = min(len(ref_words), len(hyp_units))
    ref_words = ref_words[:n]
    hyp_units = hyp_units[:n]

    word_re = re.compile(r"[^A-Z']+")

    errs = 0
    ref_len = 0
    oov_words = 0
    all_ref_units: list[str] = []

    for ref_line, hyp_line in zip(ref_words, hyp_units):
        ref_phones, oov = words_to_phones(ref_line, lex, word_re)
        hyp_phones = normalize_hyp(hyp_line)
        oov_words += oov
        all_ref_units.append(" ".join(ref_phones))
        if not ref_phones:
            continue
        errs += editdistance.eval(ref_phones, hyp_phones)
        ref_len += len(ref_phones)

    out_ref_units_path.write_text("\n".join(all_ref_units) + "\n", encoding="utf-8")

    if ref_len == 0:
        print("PER_APPROX=N/A")
    else:
        per = 100.0 * errs / ref_len
        print(f"PER_APPROX={per:.4f}")
        print(f"UTTERANCES={n}")
        print(f"REF_PHONE_TOKENS={ref_len}")
        print(f"EDIT_ERRORS={errs}")
        print(f"OOV_WORDS_DROPPED={oov_words}")
    print(f"REF_UNITS_OUT={out_ref_units_path}")


if __name__ == "__main__":
    main()
