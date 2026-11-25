"""Synthetic late-call register documents, generated on the device (vectorised) plus an exact Python reference.

One document (all blocks are BLOCK = 32 tokens; a clause is 4 tokens, 8 clauses per block):
    block 0        default   `name WAS v ,` x8 (last clause ends in PERIOD); 2 default values, 4 registers each
    blocks 1..n    program   `X TAKES Y ,` x8; clause order = run order; X := the CURRENT content of Y
    block n+1      entry     `name HAD v ,` x8; 8 DISTINCT entry values (the start state arrives AFTER the program)
    block n+2      question  30 x PAD, ASK, X      (left padded so the answer position is the last token)
                   with `ask_tail` = 1..3 the question carries a tail after X: first `ask_tail` tokens of HAD, WAS, PERIOD
                   (PAD x (30 - ask_tail), ASK, X, tail...); the answer position is still the LAST token
Answer = the entry value that ends in X after the program run on the entry state. X is a register the program wrote,
except in a FREE row (probability `free_share`, needs a register the program did not write): X is a uniformly drawn
unwritten register, walk 0, source = X, answer = X's own entry value.
With `n_questions=8` the question block is 8 clauses `X ASK HAD ,` (X = all 8 registers in a random order, the last clause ends in PERIOD).
The answer of clause c is NOT in the tokens: it is the label at the clause's last token (position 4c+3), 3 tokens after its name.
`ask_tail` and `free_share` are ignored then (a register the program did not write is a walk-0 question). The old fields (`answer`,
`asked`, `walk`, `source`) hold question 0; `answers` / `asked_q` / `walk_q` / `source_q` [B, n_questions] hold every question.
Task structure constants (8 registers, 8 clauses per block, 4 tokens per clause) are not hyperparameters.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

N_REG = 8
CLAUSES = 8
CLAUSE_LEN = 4
BLOCK = CLAUSES * CLAUSE_LEN  # 32 tokens: the smallest block that holds 8 four-token clauses


@dataclass(frozen=True)
class Vocab:
    n_names: int
    n_values: int

    def __post_init__(self):
        if self.n_names < N_REG or self.n_values < N_REG + 2:
            raise ValueError(f"need n_names >= {N_REG} and n_values >= {N_REG + 2}")

    @property
    def value0(self) -> int:
        return self.n_names

    @property
    def TAKES(self) -> int:
        return self.n_names + self.n_values

    HAD_OFF, WAS_OFF, COMMA_OFF, PERIOD_OFF, ASK_OFF, PAD_OFF = 1, 2, 3, 4, 5, 6

    @property
    def HAD(self) -> int:
        return self.TAKES + self.HAD_OFF

    @property
    def WAS(self) -> int:
        return self.TAKES + self.WAS_OFF

    @property
    def COMMA(self) -> int:
        return self.TAKES + self.COMMA_OFF

    @property
    def PERIOD(self) -> int:
        return self.TAKES + self.PERIOD_OFF

    @property
    def ASK(self) -> int:
        return self.TAKES + self.ASK_OFF

    @property
    def PAD(self) -> int:
        return self.TAKES + self.PAD_OFF

    @property
    def size(self) -> int:
        return self.TAKES + 7


@dataclass
class Batch:
    tokens: torch.Tensor        # [B, n+3, BLOCK] long
    answer: torch.Tensor        # [B] long, token id of the entry value
    n_prog: int                 # program blocks (same for the whole batch: shapes are fixed)
    walk: torch.Tensor          # [B] long, clause-steps of the backward walk of the asked register
    default_pair: torch.Tensor  # [B, 2] long, the two default value token ids
    prog: torch.Tensor          # [B, 8 n, 2] long, register indices (x, y) in run order
    asked: torch.Tensor         # [B] long, register index asked
    source: torch.Tensor        # [B] long, register index whose entry value is the answer
    names: torch.Tensor         # [B, 8] long, name token id per register index
    entry: torch.Tensor         # [B, 8] long, entry value token id per register index
    answers: torch.Tensor       # [B, Q] long, answer token per question (Q = 1: answer[:, None])
    asked_q: torch.Tensor       # [B, Q] long, register index asked per question
    walk_q: torch.Tensor        # [B, Q] long, clause-steps of the backward walk per question (0 = the program never wrote it)
    source_q: torch.Tensor      # [B, Q] long, register index whose entry value is the answer, per question

    @property
    def n_questions(self) -> int:
        return self.answers.shape[1]

    @property
    def n_blocks(self) -> int:
        return self.tokens.shape[1]

    def select(self, keep: torch.Tensor) -> "Batch":
        """Rows where the bool mask `keep` [B] is true."""
        f = {k: (v[keep] if torch.is_tensor(v) else v) for k, v in self.__dict__.items()}
        return Batch(**f)

    def to(self, device) -> "Batch":
        f = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.__dict__.items()}
        return Batch(**f)


TAIL_OFFS = ("HAD", "WAS", "PERIOD")


def question_tail(v: Vocab, ask_tail: int) -> list[int]:
    """The first `ask_tail` tokens of [HAD, WAS, PERIOD] (token ids)."""
    return [getattr(v, n) for n in TAIL_OFFS[:ask_tail]]


def _rows_perm(B: int, n: int, gen: torch.Generator, device) -> torch.Tensor:
    return torch.rand(B, n, generator=gen, device=device).argsort(1)


def _block(firsts: torch.Tensor, mid: int, lasts: torch.Tensor, v: Vocab) -> torch.Tensor:
    """firsts, lasts [B, 8] -> [B, 32]: 8 clauses `first mid last ,`, the 8th ends in PERIOD."""
    B = firsts.shape[0]
    body = torch.stack([firsts, torch.full_like(firsts, mid), lasts, torch.full_like(firsts, v.COMMA)], -1)
    body[:, -1, 3] = v.PERIOD
    return body.reshape(B, BLOCK)


def _walk(prog: torch.Tensor, asked: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward walk of the asked registers (asked [B] or [B, Q]): one reverse sweep over the program [B, C, 2] ->
    (source register, walk length), the shape of `asked`."""
    r, walk = asked.clone(), torch.zeros_like(asked)
    sh = (-1,) + (1,) * (asked.ndim - 1)
    for j in range(prog.shape[1] - 1, -1, -1):
        hit = prog[:, j, 0].view(sh) == r
        walk += hit.long()
        r = torch.where(hit, prog[:, j, 1].view(sh), r)
    return r, walk


@torch.no_grad()
def make_batch(v: Vocab, B: int, n_prog: int, gen: torch.Generator, device, free_share: float = 0.0,
               ask_tail: int = 0, n_questions: int = 1) -> Batch:
    if ask_tail not in range(len(TAIL_OFFS) + 1):
        raise ValueError(f"ask_tail must be 0..{len(TAIL_OFFS)}, got {ask_tail}")
    if n_questions not in (1, N_REG):
        raise ValueError(f"n_questions must be 1 or {N_REG}, got {n_questions}")
    names = _rows_perm(B, v.n_names, gen, device)[:, :N_REG]                           # name ids are 0..n_names-1
    vals = _rows_perm(B, v.n_values, gen, device)[:, : N_REG + 2] + v.value0
    pair, entry = vals[:, :2], vals[:, 2:]
    is_a = _rows_perm(B, N_REG, gen, device) < N_REG // 2                              # exactly 4 registers get d_a
    default = torch.where(is_a, pair[:, :1], pair[:, 1:2])
    C = n_prog * CLAUSES
    prog = torch.randint(0, N_REG, (B, C, 2), generator=gen, device=device)
    d_ord, e_ord = _rows_perm(B, N_REG, gen, device), _rows_perm(B, N_REG, gen, device)
    written = torch.zeros(B, N_REG, device=device).scatter_(1, prog[..., 0], 1.0)
    asked = torch.multinomial(written, 1, generator=gen)[:, 0]
    multi = n_questions > 1                                             # free_share / ask_tail are ignored then
    if free_share > 0 and not multi:                                    # new draws come AFTER the old ones
        unwritten = 1.0 - written
        has_free = unwritten.sum(1) > 0
        is_free = (torch.rand(B, generator=gen, device=device) < free_share) & has_free
        pick = torch.multinomial(torch.where(has_free[:, None], unwritten, torch.ones_like(unwritten)), 1,
                                 generator=gen)[:, 0]
        asked = torch.where(is_free, pick, asked)                       # the walk below gives walk 0
    if multi:
        asked_q = _rows_perm(B, N_REG, gen, device)                     # the LAST draw: question order (all 8 registers)
        src_q, walk_q = _walk(prog, asked_q)
        answers = entry.gather(1, src_q)
        asked, r, walk, answer = asked_q[:, 0], src_q[:, 0], walk_q[:, 0], answers[:, 0]
    else:
        r, walk = _walk(prog, asked)                                    # one reverse sweep gives source register and walk length
        answer = entry.gather(1, r[:, None])[:, 0]
        asked_q, src_q, walk_q, answers = asked[:, None], r[:, None], walk[:, None], answer[:, None]
    blocks = [_block(names.gather(1, d_ord), v.WAS, default.gather(1, d_ord), v)]
    xs, ys = names.gather(1, prog[..., 0]), names.gather(1, prog[..., 1])
    for b in range(n_prog):
        sl = slice(b * CLAUSES, (b + 1) * CLAUSES)
        blocks.append(_block(xs[:, sl], v.TAKES, ys[:, sl], v))
    blocks.append(_block(names.gather(1, e_ord), v.HAD, entry.gather(1, e_ord), v))
    if multi:
        nq = names.gather(1, asked_q)
        blocks.append(_block(nq, v.ASK, torch.full_like(nq, v.HAD), v))
    else:
        q = torch.full((B, BLOCK), v.PAD, dtype=torch.long, device=device)
        q[:, BLOCK - 2 - ask_tail], q[:, BLOCK - 1 - ask_tail] = v.ASK, names.gather(1, asked[:, None])[:, 0]
        for i, tk in enumerate(question_tail(v, ask_tail)):
            q[:, BLOCK - ask_tail + i] = tk
        blocks.append(q)
    return Batch(torch.stack(blocks, 1), answer, n_prog, walk, pair, prog, asked, r, names, entry, answers, asked_q, walk_q, src_q)


# ---------------------------------------------------------------- exact reference (pure Python, one row)

def simulate(prog: list[tuple[int, int]], asked: int) -> tuple[int, int]:
    """-> (source register, walk length). Forward run on origin labels (X := current Y), and an independent
    backward trace of the written chain, as `walk_length` in registers.py."""
    state = list(range(N_REG))
    for x, y in prog:
        state[x] = state[y]
    n, end, r = 0, len(prog), asked
    while True:
        j = next((j for j in range(end - 1, -1, -1) if prog[j][0] == r), None)
        if j is None:
            break
        n, r, end = n + 1, prog[j][1], j
    assert r == state[asked]
    return state[asked], n


def parse_row(tokens: torch.Tensor, v: Vocab) -> dict:
    """Reference reader of one document's token ids [n+3, BLOCK], independent of the generator: reads the clauses,
    runs the program on the parsed entry values by brute force. -> answer token, walk, default tokens."""
    t = tokens.tolist()
    nb = len(t)
    n_prog = nb - 3
    assert all(len(b) == BLOCK for b in t)
    default, entry, prog = {}, {}, []
    for c in range(CLAUSES):
        name, was, val, sep = t[0][4 * c: 4 * c + 4]
        assert was == v.WAS and sep == (v.PERIOD if c == CLAUSES - 1 else v.COMMA)
        default[name] = val
    for b in range(1, 1 + n_prog):
        for c in range(CLAUSES):
            x, tk, y, sep = t[b][4 * c: 4 * c + 4]
            assert tk == v.TAKES and sep == (v.PERIOD if c == CLAUSES - 1 else v.COMMA)
            prog.append((x, y))
    for c in range(CLAUSES):
        name, had, val, sep = t[1 + n_prog][4 * c: 4 * c + 4]
        assert had == v.HAD and sep == (v.PERIOD if c == CLAUSES - 1 else v.COMMA)
        entry[name] = val
    q = t[-1]
    state = dict(entry)                                  # name -> value token
    for x, y in prog:
        state[x] = state[y]
    idx = {n_: i for i, n_ in enumerate(sorted(default))}
    prog_i = [(idx[x], idx[y]) for x, y in prog]
    if q[0] != v.PAD:                                    # 8-question layout: clauses `X ASK HAD sep`, answers are labels, not tokens
        askeds = []
        for c in range(CLAUSES):
            x, ask, had, sep = q[4 * c: 4 * c + 4]
            assert ask == v.ASK and had == v.HAD and sep == (v.PERIOD if c == CLAUSES - 1 else v.COMMA)
            askeds.append(x)
        assert sorted(askeds) == sorted(default)         # every register once
        walks = [simulate(prog_i, idx[a])[1] for a in askeds]
        return dict(answer=state[askeds[0]], walk=walks[0], asked=askeds[0], answers=[state[a] for a in askeds], walks=walks,
                    askeds=askeds, default=sorted(set(default.values())), written={x for x, _ in prog},
                    entry_values=sorted(entry.values()), entry=entry)
    ia = q.index(v.ASK)                                  # the asked name is the token after ASK, then an optional tail
    assert q[:ia] == [v.PAD] * ia and q[ia + 2:] == question_tail(v, len(q) - ia - 2)
    asked = q[ia + 1]
    _, walk = simulate(prog_i, idx[asked])
    return dict(answer=state[asked], walk=walk, default=sorted(set(default.values())), asked=asked,
                written={x for x, _ in prog}, entry_values=sorted(entry.values()), entry=entry)
