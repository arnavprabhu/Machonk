#!/usr/bin/env python3
"""Pure-Python Tekken v15 tokenizer for `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

Reads `checkpoints/NemoChonk-Nano-95B-A7B-Preview/tekken.json`:
  * 1000 special tokens occupy IDs 0..999 (rank == token ID).
  * 261144 base64 `token_bytes` vocabulary tokens occupy IDs 1000..262143
    (ID = 1000 + rank; ranks 0..255 are the 256 single-byte tokens).
  * Pre-tokenization uses the exact Unicode regex pattern in tekken.json.
  * Encoding is byte-level BPE: repeatedly merge the adjacent pair whose
    concatenated bytes exist in the vocabulary with the lowest rank.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from typing import Dict, Iterable, List, Optional, Sequence

import regex as re

DEFAULT_TEKKEN_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "checkpoints", "NemoChonk-Nano-95B-A7B-Preview", "tekken.json",
)


class TekkenTokenizer:
    def __init__(self, tekken_path: str = DEFAULT_TEKKEN_PATH):
        self.path = tekken_path
        with open(tekken_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.config = data["config"]
        self.num_special = len(data["special_tokens"])
        self.special_tokens = data["special_tokens"]
        self.vocab = data["vocab"]
        self.version = self.config.get("version", "unknown")
        self.pattern = re.compile(self.config["pattern"])

        # Special tokens: rank == token ID (0..num_special-1)
        self.special_by_id: Dict[int, bytes] = {}
        self.special_str_by_id: Dict[int, str] = {}
        self.special_id_by_str: Dict[str, int] = {}
        for tok in self.special_tokens:
            tid = int(tok["rank"])
            s = tok["token_str"]
            self.special_str_by_id[tid] = s
            self.special_by_id[tid] = s.encode("utf-8")
            self.special_id_by_str[s] = tid

        # Vocabulary: ID = num_special + rank
        self.vocab_bytes: List[bytes] = [b""] * len(self.vocab)
        self.rvocab: List[bytes] = [b""] * (self.num_special + len(self.vocab))
        for tid in range(self.num_special):
            self.rvocab[tid] = self.special_by_id[tid]
        self.bytes_to_rank: Dict[bytes, int] = {}
        for entry in self.vocab:
            rank = int(entry["rank"])
            raw = base64.b64decode(entry["token_bytes"])
            self.vocab_bytes[rank] = raw
            self.rvocab[self.num_special + rank] = raw
            # Keep the lowest rank if a byte string ever appears twice.
            prev = self.bytes_to_rank.get(raw)
            if prev is None or rank < prev:
                self.bytes_to_rank[raw] = rank
        # Sanity: all 256 single bytes exist as ranks 0..255 (byte-level BPE).
        for b in range(256):
            if self.vocab_bytes[b] != bytes([b]):
                raise ValueError(f"unexpected byte token at rank {b}")
        self.byte_to_rank = [b for b in range(256)]
        self.vocab_size = self.num_special + len(self.vocab)
        self.bos_id = self.special_id_by_str.get("<s>", 1)
        self.eos_id = self.special_id_by_str.get("</s>", 2)
        self.unk_id = self.special_id_by_str.get("<unk>", 0)
        self.pad_id = self.special_id_by_str.get("<pad>", 11)

        # Regex splitting special tokens longest-first.
        self._special_split_all = self._build_special_regex(list(self.special_id_by_str))
        self._special_cache: Dict[str, "re.Pattern"] = {}

    @staticmethod
    def _build_special_regex(names: Sequence[str]):
        if not names:
            return None
        ordered = sorted(set(names), key=lambda s: (-len(s), s))
        pat = "(" + "|".join(re.escape(s) for s in ordered) + ")"
        return re.compile(pat)

    def _special_regex_for(self, allowed_special):
        if allowed_special == "all":
            return self._special_split_all
        if allowed_special is None or allowed_special == "none":
            return None
        key = tuple(sorted(allowed_special))
        if key not in self._special_cache:
            names = [s for s in key if s in self.special_id_by_str]
            self._special_cache[key] = self._build_special_regex(names)
        return self._special_cache[key]

    # -- BPE ---------------------------------------------------------------
    def _bpe_chunk(self, chunk: bytes) -> List[int]:
        if not chunk:
            return []
        n = len(chunk)
        parts = [bytes([b]) for b in chunk]
        ranks = [b for b in chunk]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                cand = parts[i] + parts[i + 1]
                r = self.bytes_to_rank.get(cand)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx:best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
            ranks[best_idx:best_idx + 2] = [best_rank]
        return [self.num_special + r for r in ranks]

    def _encode_plain(self, text: str) -> List[int]:
        if not text:
            return []
        raw = text.encode("utf-8")
        out: List[int] = []
        pos = 0
        # regex.finditer on str; encode each piece to UTF-8 bytes for byte BPE.
        for m in self.pattern.finditer(text):
            if m.start() > pos:
                # Pattern is intended to cover all characters; handle gaps safely.
                out.extend(self._bpe_chunk(text[pos:m.start()].encode("utf-8")))
            out.extend(self._bpe_chunk(m.group(0).encode("utf-8")))
            pos = m.end()
        if pos < len(text):
            out.extend(self._bpe_chunk(text[pos:].encode("utf-8")))
        return out

    def encode(self, text: str, add_bos: bool = False,
               allowed_special="all") -> List[int]:
        out: List[int] = []
        if add_bos:
            out.append(self.bos_id)
        if not text:
            return out
        sp_re = self._special_regex_for(allowed_special)
        if sp_re is None:
            out.extend(self._encode_plain(text))
            return out
        pos = 0
        for m in sp_re.finditer(text):
            if m.start() > pos:
                out.extend(self._encode_plain(text[pos:m.start()]))
            out.append(self.special_id_by_str[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        chunks: List[bytes] = []
        for tid in ids:
            tid = int(tid)
            if 0 <= tid < self.num_special:
                if skip_special_tokens:
                    continue
                chunks.append(self.special_by_id[tid])
            elif self.num_special <= tid < self.vocab_size:
                chunks.append(self.rvocab[tid])
            else:
                raise ValueError(f"token id {tid} out of range [0,{self.vocab_size})")
        return b"".join(chunks).decode("utf-8", errors="replace")

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return b"".join(self.rvocab[int(t)] for t in ids)

    def token_bytes(self, tid: int) -> bytes:
        return self.rvocab[int(tid)]

    # -- Chat formatting ---------------------------------------------------
    def format_chat(self, messages: Sequence[dict], system: Optional[str] = None,
                    reasoning_effort: Optional[str] = None) -> str:
        """Deterministic Tekken v15-style Mistral chat template string.

        Layout:
          <s>
          [MODEL_SETTINGS]{"reasoning_effort":"..."}[/MODEL_SETTINGS]   (optional)
          [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]                             (optional)
          [INST] user content [/INST]
           assistant content</s>
          [INST] next user [/INST] ...

        Tool messages / tool calls can be expressed inline with the canonical
        special tokens (`[TOOL_CALLS]`, `[ARGS]`, `[TOOL_RESULTS]`, ...).
        """
        pieces: List[str] = ["<s>"]
        if reasoning_effort is not None:
            settings = json.dumps({"reasoning_effort": reasoning_effort},
                                  separators=(",", ":"))
            pieces.append(f"[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS]")
        sys_text = system
        rest = []
        for msg in messages:
            role = msg.get("role", "user")
            if role == "system":
                sys_text = msg.get("content", "")
            else:
                rest.append(msg)
        if sys_text is not None:
            pieces.append(f"[SYSTEM_PROMPT]{sys_text}[/SYSTEM_PROMPT]")
        need_inst = True
        for msg in rest:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                pieces.append("[INST]")
                pieces.append(f" {content} ")
                pieces.append("[/INST]")
                need_inst = False
            elif role == "assistant":
                if need_inst:
                    pieces.append("[INST] [/INST]")
                    need_inst = False
                pieces.append(f" {content}</s>")
                need_inst = True
            elif role == "tool":
                if need_inst:
                    pieces.append("[INST] [/INST]")
                pieces.append(f"[TOOL_RESULTS]{content}[/TOOL_RESULTS]")
                need_inst = True
            else:
                raise ValueError(f"unknown chat role {role!r}")
        return "".join(pieces)

    def encode_chat(self, messages: Sequence[dict], system: Optional[str] = None,
                    reasoning_effort: Optional[str] = None,
                    add_generation_prompt: bool = True) -> List[int]:
        text = self.format_chat(messages, system=system,
                                reasoning_effort=reasoning_effort)
        if add_generation_prompt and text.endswith("[/INST]"):
            text += " "
        return self.encode(text)


def verify_roundtrip(tok: TekkenTokenizer) -> dict:
    samples = {
        "english": "The quick brown fox jumps over 13 lazy dogs! Hello, world.",
        "code": "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "special": "<s>[INST] hi [/INST][THINK]step 1[/THINK][TOOL_CALLS]{\"name\": \"f\"}[/TOOL_CALLS]</s>",
        "json": '{"answer": 42, "items": ["a", "b"], "ok": true}',
        "multilingual": "Bonjour le monde — こんにちは世界 — Привет мир!",
    }
    chat = tok.format_chat(
        [{"role": "user", "content": "What is 2+2?"},
         {"role": "assistant", "content": "4"},
         {"role": "user", "content": "And doubled?"}],
        system="You are concise.", reasoning_effort="low")
    samples["chat"] = chat
    results = {}
    for name, text in samples.items():
        ids = tok.encode(text)
        dec = tok.decode(ids)
        ok = dec == text
        results[name] = {"num_tokens": len(ids), "roundtrip": ok,
                         "first_ids": ids[:8]}
        if not ok:
            raise AssertionError(f"roundtrip failed for {name}: {dec!r} != {text!r}")
    # Special tokens must map to their exact single IDs.
    assert tok.encode("[INST]") == [3]
    assert tok.encode("<s>") == [1]
    assert tok.encode("[THINK]") == [34]
    assert tok.decode([3]) == "[INST]"
    results["special_single_ids"] = {
        "[INST]": tok.encode("[INST]"),
        "<s>": tok.encode("<s>"),
        "[THINK]": tok.encode("[THINK]"),
    }
    return results


def main():
    ap = argparse.ArgumentParser(description="Tekken v15 tokenizer helper")
    ap.add_argument("--tekken", default=DEFAULT_TEKKEN_PATH)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--encode", default=None)
    ap.add_argument("--decode", default=None)
    args = ap.parse_args()
    tok = TekkenTokenizer(args.tekken)
    if args.verify:
        res = verify_roundtrip(tok)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.encode is not None:
        print(tok.encode(args.encode))
    if args.decode is not None:
        ids = [int(x) for x in args.decode.replace(",", " ").split()]
        print(tok.decode(ids))


if __name__ == "__main__":
    main()
