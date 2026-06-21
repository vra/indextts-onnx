"""BPE tokenizer wrapping sentencepiece — mirrors IndexTTS2's TextTokenizer."""

import os
import re
import sentencepiece as spm


_CJK_RANGE_PATTERN = re.compile(
    r"([ᄀ-ᇿ⺀-꓏ꡀ-힯"
    r"豈-﫿︰-﹏･-ￜ"
    r"\U00020000-\U0002FFFF])"
)


def _tokenize_by_cjk_char(text: str) -> str:
    chars = _CJK_RANGE_PATTERN.split(text.strip())
    return " ".join(w.strip().upper() for w in chars if w.strip())


class TextTokenizer:
    def __init__(self, bpe_model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(bpe_model_path)
        self.unk_token_id = self.sp.unk_id()

    def tokenize(self, text: str) -> list[str]:
        text = _normalize_text(text)
        return self.sp.EncodeAsPieces(text)

    def encode(self, text: str) -> list[int]:
        text = _normalize_text(text)
        return self.sp.EncodeAsIds(text)

    def tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self.sp.PieceToId(t) for t in tokens]

    def ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self.sp.IdToPiece(i) for i in ids]

    def split_segments(self, token_ids: list[int], max_tokens: int = 120) -> list[list[int]]:
        if len(token_ids) <= max_tokens:
            return [token_ids]
        segments = []
        start = 0
        while start < len(token_ids):
            end = min(start + max_tokens, len(token_ids))
            segments.append(token_ids[start:end])
            start = end
        return segments


def _normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    text = _tokenize_by_cjk_char(text)
    return text
