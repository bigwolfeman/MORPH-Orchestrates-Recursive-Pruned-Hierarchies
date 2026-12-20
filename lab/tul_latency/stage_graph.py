"""Warm batch-one graph sampling on the trained two-stage TUL policies.

The prompt goes through the original eager prefill. The host dispatches
record-, token- and span-specific graph bodies only after live decisions.
A graph for i prior records sees exactly i columns in every cyclic read,
and the final detail read sees exactly the committed tokens. No generated
route, continuation or reference sample is needed for graph construction.
"""
from dataclasses import dataclass
import time

import torch
from torch.nn import functional as F

from lab.tul_stages.cache import StageDecoder, _History
from lab.tul_stages.model import probability, ragged
from unpack import check


class _SplitHistory(_History):
    """Separate cyclic append from the subsequent token-indexed detail read."""

    def __init__(self, model, capacity, tokens):
        super().__init__(model, capacity, tokens)
        self.delayed = False
        self.final_state = None

    def _finish(self, states, start):
        if self.delayed:
            # Cyclic prefill packs the states into the prelude dtype.
            # An append instead returns the unrounded RMS carry. Allocate
            # on the first real warm append, before capturing any graph.
            if self.final_state is None:
                self.final_state = torch.empty_like(states, memory_format=torch.contiguous_format)
            check(states.shape == self.final_state.shape and states.dtype == self.final_state.dtype,
                  "wrong cyclic output layout")
            self.final_state.copy_(states)
            return self.final_state
        return super()._finish(states, start)

    def read_at(self, end):
        self.end = end
        return super()._finish(self.final_state, 0)


@dataclass(frozen=True)
class _Bounds:
    low_rank: int
    high_rank: int
    pending: int
    unfinished: int

    def covers(self, d):
        return (self.low_rank <= d.length <= self.high_rank
                and d.prefix-d.bb.end <= self.pending and d.open_tokens <= self.unfinished)


def _bounds(d, prompt, draws, panel, panel_draws):
    """Use only the prompt. Bound every possible continuation, including the tails."""
    p = d.prefix
    if panel is None:
        check(panel_draws is None, "unexpected panel draws")
        # The seed fixes two records. Every later token could close
        # both decisions in Twice Learned. Fixed Pair closes every four.
        if d.learn_full:
            limit = p-6 if d.learn_local else 2+(p-8)//2
        else:
            limit = 2+(p-8)//2 if d.learn_local else p//4
        return _Bounds(2, limit, p-8 if d.learn_local or d.learn_full else p%4,
                       p-8 if d.learn_local else p%2)
    check(panel.ndim == 2 and panel.size(1) == p and panel_draws is not None
          and panel_draws.shape == (*panel.shape, 2) and panel.device == panel_draws.device == prompt.device,
          "pass prompt rows and only their prompt draws")
    counts, pending, unfinished = [], [], []
    for x, u in [(prompt, draws[:, :p]), *zip(panel.split(1), panel_draws.split(1), strict=True)]:
        d.prefill(x, u)
        counts.append(d.length)
        pending.append(p-d.bb.end)
        unfinished.append(d.open_tokens)
    return _Bounds(min(counts), max(counts), max(pending), max(unfinished))


class _StageBodies:
    """Shared state transitions. CPU validation calls the graph bodies directly."""

    def __init__(self, model, prefix, outputs, prompt, events, *, draws, rng,
                 panel=None, panel_draws=None):
        check(not torch.is_grad_enabled() and not model.training and model.mouth.context == 0,
              "use eval and no_grad with the zero-context decoder")
        check(prompt.shape == (1, prefix) and prompt.dtype == torch.long
              and draws.shape == (1, prefix+outputs, 2) and draws.dtype == torch.float32
              and prompt.device == draws.device == model.embed.weight.device, "invalid prompt or draws")
        self.model, self.prefix, self.outputs = model, prefix, outputs
        self.events, self.rng = events, rng
        self.prompt, self.draws = prompt.contiguous().clone(), draws.contiguous().clone()
        d = self.decoder = StageDecoder(model, prefix, outputs)
        self.bb = d.bb = _SplitHistory(model, d.total-6, d.total)
        self.mouth = d.mouth
        self.bounds = _bounds(d, self.prompt, self.draws, panel, panel_draws)
        d.prefill(self.prompt, self.draws[:, :prefix])
        self.mouth.begin(d.base, self.prompt[:, :0])  # allocate recurrent storage even at a reset
        self._table_source = model.embed.weight[:model.cfg.vocab_size]
        self._table = (torch.empty_like(self._table_source, dtype=torch.bfloat16)
                       if torch.is_autocast_enabled(prompt.device.type) else self._table_source)
        # Persistent graph inputs and outputs. No graph-local tensor is
        # retained as an input to a different graph.
        self._lower, self._upper = torch.empty_like(d.lower_state), torch.empty_like(d.upper_state)
        self._base, self._condition = torch.empty_like(d.base), torch.empty_like(d.base, dtype=torch.float32)
        self._mod = self._condition.new_empty(1, model.correction.width)
        self._group = d.pending.new_empty(1, d.pending.size(-1))
        self._record = d.pending.new_empty(1, 1, self.bb.backbone.width, dtype=self.bb._input_dtype)
        self._tail = torch.empty_like(self.bb.detail.tail)
        self._pos = torch.arange(d.total, device=prompt.device)
        self._cursor, self._end, self._last, self._aligned, self._prev = prompt.new_empty(5, 1).unbind(0)
        self._coin = draws.new_empty(())
        self._decision = prompt.new_empty((), dtype=torch.bool)
        self.host_branches = 0
        self._n = outputs
        self._shapes = self._families()
        self.capture_counts = {name:len(keys) for name,keys in self._shapes.items()}

    def _families(self):
        """Reachable dimensions use counts and bounds, never future draws."""
        p, n = self.prefix, self.outputs
        d, b = self.decoder, self.bounds
        stride = 1 if d.learn_local else 2 if d.learn_full else 4
        closes = range(p + stride - p%stride, d.total+1, stride)
        widths = range(1, b.unfinished+n+1) if d.learn_local else (2,)
        spans = (4,) if stride == 4 else range(stride, b.pending+n+1, stride)
        maximum = min(b.high_rank + len(closes), d.total - 6)
        # A terminal incomplete detail group is reprojected when it
        # later fills. At most three older words can enter that projection.
        tiles = (4,) if stride == 4 else range(4, min(d.total, b.pending+n+3)+1, 4)
        return dict(emit=tuple((place,first) for first in (True, False) for place in range(5)),
                    upper=widths, correct=(0,), pack=spans, core=range(b.low_rank, maximum),
                    detail=tiles, finish=closes)

    @property
    def local(self):
        return self.decoder.local[:, :self.prefix+self._n]

    @property
    def full(self):
        return self.decoder.full[:, :self.prefix+self._n]

    @property
    def cursor(self):
        return self.decoder.cursor

    @property
    def length(self):
        return self.bb.length

    @property
    def local_count(self):
        return self.decoder.local_count

    @property
    def last_local(self):
        return self.decoder.last_local

    @property
    def last_full_rank(self):
        return self.decoder.last_full_rank

    @property
    def open_groups(self):
        return self.decoder.open_groups

    @property
    def open_tokens(self):
        return self.decoder.open_tokens

    def cache_bytes(self):
        # Count unique persistent data, including the original worst-case
        # history, the pending span, graph state and mouth. As in the eager
        # benchmark, exclude weight casts, external inputs and event handles.
        d = self.decoder
        extra = (self.bb.final_state, self._lower, self._upper, self._base, self._condition,
                 self._mod, self._group, self._record, self._pos, self._cursor, self._end,
                 self._last, self._aligned, self._prev, self._coin, self._decision, d.ids,
                 d.pending, d.local, d.full)
        return (self.bb.cache_bytes() + self.bb.detail.cache_bytes() + self.mouth.cache_bytes()
                + sum(t.nbytes for t in extra if t is not None))

    def _prefill(self, timed):
        d = self.decoder
        if self._table is not self._table_source:
            self._table.copy_(self._table_source)
        d.prefill(self.prompt, self.draws[:, :self.prefix])
        check(self.bounds.covers(d), "prompt shape outside captured bank")
        # Populate the mixed table for the prompt's next rank. Later
        # increments need only the normal one-partition refresh. On a wrap
        # _prefix copies all stale versions regardless of prior contents.
        if d.length >= self.bb.groups and d.length % self.bb.groups:
            self.bb._prefix(d.length)
        self._lower.copy_(d.lower_state)
        self._upper.copy_(d.upper_state)
        self._base.copy_(d.base)
        self._condition.copy_(d.condition)
        if d.modulation is None:
            self._mod.zero_()
        else:
            self._mod.copy_(d.modulation)
        self._tail.copy_(self.bb.detail.tail)
        self.bb.detail.tail = self._tail
        self._cursor.fill_(self.prefix)
        self._end.fill_(self.bb.end)
        self._last.fill_(d.last_local)
        self._aligned.fill_(self.bb.detail.length)
        self._prev.copy_(self.prompt[:, -1])
        if timed:
            self.events["prefill"].record()

    def _emit(self, signature):
        """Predict and commit one token. Slot 0 starts a thought, slots 1..4 cycle."""
        slot, first = signature
        m, d = self.model, self.decoder
        if slot == 0:
            h = self.mouth.begin(self._base, self.prompt[:, :0])
        else:
            self.mouth._place = slot-1
            h = self.mouth.advance_with(self._prev, self._condition)
        scores = (h @ self._table.T).float()
        word = torch.multinomial(scores.softmax(-1), 1, generator=self.rng)
        d.ids.scatter_(1, self._cursor[None], word)
        self._prev.copy_(word[:,0])
        if first and self.events is not None:
            self.events["first"].record()
        context, score, state = m.lower.step(m.embed(self._prev), self._lower)
        self._lower.copy_(state)
        idx = (self._cursor - self._end).reshape(1,1,1).expand(1,1,context.size(1))
        d.pending.scatter_(1, idx, context[:,None])
        if d.learn_local or d.learn_full:
            tape = self.draws.index_select(1, self._cursor)[0,0]
            if d.learn_local:
                self._decision.copy_(tape[0] < probability(score[0], d.limit))
            if d.learn_full:
                self._coin.copy_(tape[1])
        self._cursor.add_(1)

    def _upper_close(self, width):
        """Gather the just-closed group at its actual width, preserving mean arithmetic."""
        d = self.decoder
        index = self._pos[:width] + (self._last-self._end)
        group = d.pending.index_select(1, index)
        mean = group.float().mean(1).to(group.dtype)
        upper, score, state = self.model.upper.step(mean, self._upper)
        self._upper.copy_(state)
        self._group.copy_(upper)
        group.add_((upper-mean)[:,None])
        d.pending.scatter_(1, index[None,:,None].expand_as(group), group)
        self._last.copy_(self._cursor)
        d.local.scatter_(1, (self._cursor-1)[None], True)
        if d.learn_full:
            self._decision.copy_(self._coin < probability(score[0], d.limit))

    def _correct(self, _):
        gain, state = self.model.correction.step(self._group, self._mod)
        self._mod.copy_(state)
        self._condition.copy_(self._base * (1+gain))

    def _pack(self, width):
        d = self.decoder
        bins = ragged.segment_means(d.pending[:, :width], d.ids.new_full((1,1),width), bins=4)
        self._record.copy_(self.model.chunk_in(bins))

    def _core(self, rank):
        # FeedbackCache.append includes the prelude and all six versions.
        # Stop before the token-indexed detail read, whose width is not
        # determined by the number of published records.
        bb = self.bb
        bb.length = rank
        bb._mixed = rank >= bb.groups
        bb.delayed = True
        try:
            bb.append(self._record)
        finally:
            bb.delayed = False

    def _detail(self, width):
        # Preserve the original call width and per-tile tail arithmetic.
        detail = self.bb.detail
        pos = self._pos[:width] + self._aligned
        words = self.decoder.ids.index_select(1, pos)
        k, v, tail = detail.reader.project_block(detail.embed(words), self._tail)
        for storage, data in zip(detail.storage.unbind(0), (k,v), strict=True):
            storage.scatter_(1, pos[None,:,None].expand_as(data), data)
        self._tail.copy_(tail)
        self._aligned.add_(width)

    def _finish(self, end):
        detail = self.bb.detail
        rem = end % 4
        if rem:
            partial = F.pad(self.decoder.ids[:,end-rem:end], (0,4-rem))
            k, v, _ = detail.reader.project_block(detail.embed(partial), self._tail)
            for storage, data in zip(detail.storage.unbind(0), (k,v), strict=True):
                storage[:,end-rem:end].copy_(data[:, :rem])
        self._base.copy_(self.bb.read_at(end))
        self._condition.copy_(self._base)
        self._mod.zero_()
        self._end.copy_(self._cursor)
        self.decoder.full[:,end-1].fill_(True)

    def _body(self, operation, key):
        # Called during construction or CPU validation, never during
        # timed CUDA replay. Each operation persists outputs via copy_.
        fn = self._upper_close if operation == "upper" else getattr(self, "_"+operation)
        fn(key)

    def _run(self, operation, key):
        check(key in self._shapes[operation], f"unsupported {operation} shape {key}")
        self._body(operation, key)

    def _decide(self):
        self.host_branches += 1
        return bool(self._decision.item())

    def _generate(self, outputs=None):
        d, bb = self.decoder, self.bb
        self._n = self.outputs if outputs is None else outputs
        check(0 < self._n <= self.outputs, "output count outside graph capacity")
        self.host_branches = 0
        self._prefill(self.events is not None)
        for t in range(self.prefix, self.prefix+self._n):
            end = t+1
            age = t-bb.end
            slot = 0 if age == 0 else 1 + (age-1)%4
            self._run("emit", (slot, t == self.prefix))
            d.cursor = end
            low = self._decide() if d.learn_local else end%2 == 0
            if not low:
                continue
            self._run("upper", end-d.last_local)
            d.last_local = end
            d.local_count += 1
            high = self._decide() if d.learn_full else d.local_count%2 == 0
            if not high:
                self._run("correct", 0)
                continue
            d.last_full_rank = d.local_count
            self._run("pack", end-bb.end)
            rank = bb.length
            self._run("core", rank)
            bb.length = rank+1
            aligned = end-end%4
            if aligned > bb.detail.length:
                self._run("detail", aligned-bb.detail.length)
                bb.detail.length = aligned
            self._run("finish", end)
            bb.end = end
            bb._mixed = rank >= bb.groups
        # Reflect the terminal cursors even when the CUDA graph, not the
        # Python method, performed the update. Expose the actual live values.
        d.lower_state, d.upper_state = self._lower, self._upper
        d.base = self._base
        d.modulation = self._mod if d.open_groups else None
        d.condition = self._condition if d.open_groups else self._base
        self.mouth._place = d.cursor - bb.end - 1
        return d.ids[:, self.prefix:d.cursor]


class StageGraph(_StageBodies):
    """Shape-specialized CUDA graph bank with an eager prefix and paid host dispatch.

    Construct and call replay in one no_grad, bf16 autocast scope on one
    non-default stream. Place prompt and action uniforms in .prompt and
    .draws, seed the default CUDA generator, then call replay(). Both
    returned tokens and .local/.full masks are borrowed until next replay.
    """

    def __init__(self, model, prefix, outputs, prompt, events, *, draws,
                 warm=2, panel=None, panel_draws=None):
        check(prompt.is_cuda and prompt.device.index == torch.cuda.current_device(),
              "use the current CUDA device")
        self.stream = torch.cuda.current_stream()
        check(self.stream != torch.cuda.default_stream(), "capture requires a non-default stream")
        check(warm >= 1 and "first" in events and "prefill" in events, "missing warmup or events")
        check(torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
              and not torch.is_inference_mode_enabled(), "use continuous bf16 autocast and no_grad")
        begin = time.perf_counter()
        super().__init__(model, prefix, outputs, prompt, events, draws=draws,
                         rng=torch.cuda.default_generators[prompt.device.index],
                         panel=panel, panel_draws=panel_draws)
        self._prime()
        self.stream.synchronize()
        self.setup_s = time.perf_counter()-begin
        begin = time.perf_counter()
        self._capture()
        self.replay()
        self.stream.synchronize()
        self.capture_s = time.perf_counter()-begin
        for _ in range(warm):
            self.replay()
        self.stream.synchronize()

    def _prime(self):
        # Warm the layers even if the first sample happens not to invoke
        # them. No outputs or decisions here are reused by any request.
        self._prefill(False)
        end = self.prefix+1
        self._emit((0, False))
        self._upper_close(end-self.decoder.last_local)
        self._correct(0)
        self.mouth.advance_with(self._prev, self._condition)
        self._pack(end-self.bb.end)
        self._core(self.bb.length)
        width = end - end%4 - self.bb.detail.length
        if width:
            self._detail(width)
        self._finish(end)
        if not width:
            # A partial detail tile only. Warm the complete projection
            # separately on the first four prompt tokens and an empty tail.
            self._tail.zero_()
            self._aligned.zero_()
            self._detail(4)

    def _capture(self):
        # The bank is serial and contains no cross-graph scratch references.
        # All permanent buffers, including cached weight casts and live KV,
        # exist before capture. Reuse temporary storage across these graphs.
        # Avoid a full allocator purge per shape by using capture_begin/end.
        self._graphs = {}
        pool = torch.cuda.graph_pool_handle()
        for op, shapes in self._shapes.items():
            for key in shapes:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                try:
                    self._body(op, key)
                finally:
                    graph.capture_end()
                self._graphs[op,key] = graph

    def _run(self, operation, key):
        self._graphs[operation,key].replay()

    def replay(self, outputs=None):
        check(torch.cuda.current_stream() == self.stream and torch.is_autocast_enabled("cuda")
              and torch.get_autocast_dtype("cuda") == torch.bfloat16 and not torch.is_grad_enabled(),
              "replay on the original stream in the same bf16 no_grad scope")
        return self._generate(outputs)
