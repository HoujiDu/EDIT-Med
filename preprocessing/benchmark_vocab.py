"""Stable vocabulary class for generated medication-recommendation PKL files."""
from __future__ import annotations


class Voc:
    def __init__(self) -> None:
        self.idx2word: dict[int, str] = {}
        self.word2idx: dict[str, int] = {}

    def add_word(self, word: str) -> int:
        word = str(word)
        if word not in self.word2idx:
            index = len(self.word2idx)
            self.word2idx[word] = index
            self.idx2word[index] = word
        return self.word2idx[word]

    def add_sentence(self, words) -> None:
        for word in words:
            self.add_word(str(word))
