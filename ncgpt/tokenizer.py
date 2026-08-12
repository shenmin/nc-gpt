from __future__ import annotations

from pathlib import Path

import sentencepiece as spm


class SentencePieceTokenizer:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"missing tokenizer model: {self.model_path}")
        self.sp = spm.SentencePieceProcessor(model_file=str(self.model_path))

    @property
    def vocab_size(self) -> int:
        return self.sp.vocab_size()

    @property
    def eot_id(self) -> int:
        return self.sp.piece_to_id("<|endoftext|>")

    def encode(self, text: str, add_eot: bool = False) -> list[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_eot:
            ids.append(self.eot_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        if self.eot_id >= 0:
            ids = [idx for idx in ids if idx != self.eot_id]
        return self.sp.decode(ids)
