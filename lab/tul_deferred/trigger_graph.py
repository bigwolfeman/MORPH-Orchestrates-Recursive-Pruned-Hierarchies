"""Live batch-one Triggered TUL sampling with a paid host branch per span.

Construct and replay on one non-default CUDA stream under a single no_grad
and bf16 autocast scope. Keep the autocast weight cache live throughout.
Provide timing events with external=True for 'prefill' and 'first'. Copy a
prompt into route.prompt, set the default CUDA seed, then call route.replay()
on the same stream. The returned tensor is borrowed until the next replay.
"""
import time

import torch

from lab.tul_deferred.model import rating
from lab.tul_deferred.paired import PairHistory
from span_cache import SpanMouth
from unpack import check


class _History(PairHistory):
    """Trace physical dispatches when building a branch, outside replay."""

    def __init__(self, *args):
        super().__init__(*args)
        self.widths = []

    def _step(self, x, *args):
        self.widths.append(x.size(0))
        return super()._step(x, *args)


class _Stages:
    """The actual graph bodies, also callable directly to check state transitions."""

    def __init__(self, model, prefix, outputs, prompt, events, wavefront, rng):
        check(not torch.is_grad_enabled() and not model.training and model.trigger is not None,
              "expected a live Triggered TUL model in eval mode under no_grad")
        check(prefix >= 136 and outputs >= 8 and prefix % 8 == outputs % 8 == 0,
              "expected complete eight-token spans")
        check(prompt.shape == (1, prefix) and prompt.dtype == torch.long
              and prompt.device == model.embed.weight.device, "wrong prompt layout")
        self.model, self.prefix, self.outputs = model, prefix, outputs
        self.prompt = prompt.contiguous().clone()
        self.events, self.wavefront, self.rng = events, wavefront, rng
        self.bb = _History(model, 1, (prefix + outputs) // 4 - 1, "refresh")
        self.mouth = SpanMouth(model.mouth)

        # Allocate all inter-graph state before capture. This includes the
        # backbone's KV, _live, projected detail, and the recurrent mouth's
        # per-layer convolution and matrix state. No graph output allocation
        # may serve as an input to another graph through a Python reference.
        self._condition = self.bb.start(self.prompt)
        self._tail = self.bb.detail.tail
        self.mouth.begin(self._condition, self.prompt[:, :0])
        self._table_source = model.embed.weight[:model.cfg.vocab_size]
        self._table = (torch.empty_like(self._table_source, dtype=torch.bfloat16)
                       if torch.is_autocast_enabled(prompt.device.type) else self._table_source)
        self._words = self.prompt.new_empty(1, 8)
        self._decision = self.prompt.new_empty((), dtype=torch.bool)
        self.result = self.prompt.new_empty(1, outputs)

    @property
    def length(self):
        return self.bb.length

    def cache_bytes(self):
        # Like the eager path, exclude weights, their casts and the I/O.
        return (self.bb.cache_bytes() + self.mouth.cache_bytes()
                + self._condition.nbytes + self._words.nbytes + self._decision.nbytes)

    def _save_tail(self):
        # DetailCache.consume returns a fresh tail. Copy it to a fixed
        # address before the graph-local temporary can be recycled.
        detail = self.bb.detail
        self._tail.copy_(detail.tail)
        detail.tail = self._tail

    def _prefill(self, timed):
        if self._table is not self._table_source:
            self._table.copy_(self._table_source)
        self._condition.copy_(self.bb.start(self.prompt))
        self._save_tail()
        if timed:
            self.events["prefill"].record()

    def _sample(self, j, condition):
        h = (self.mouth.begin(condition, self.prompt[:, :0]) if j == 0
             else self.mouth.advance_with(self._words[:, j - 1], condition))
        logits = (h @ self._table.T).float()
        sample = torch.multinomial(logits.softmax(-1), 1, generator=self.rng)
        self._words[:, j].copy_(sample[:, 0])

    def _first(self, timed):
        self._sample(0, self._condition)
        if timed:
            self.events["first"].record()
        for j in range(1, 4):
            self._sample(j, self._condition)
        # Same public projection, detached normalization and strict cutoff
        # as the eager model. No later word, future action or mask is read.
        score = rating(self.model, self._condition[:, None], self._words[:, None, :4])
        self._decision.copy_(score[0, 0] > self.model.deferred.threshold)

    def _second(self, start, refresh):
        # Both alternatives start and finish with identical *lengths*.
        # Restore Python cursors for capture only. The data at these
        # addresses are supplied by the actual preceding graphs on replay.
        history = self.bb
        history.length = (self.prefix + start) // 4
        history._mixed = start != 0
        history.detail.length = self.prefix + start
        history.detail.tail = self._tail
        history.widths.clear()
        self.mouth._place = 3

        pending = self.wavefront and not refresh
        condition = self._condition
        if not pending:
            revised = history.consume(self._words[:, :4])
            if refresh:
                condition = revised
        for j in range(4, 8):
            self._sample(j, condition)
        self.result[:, start:start+8].copy_(self._words)
        final = start + 8 == self.outputs
        if not final:
            following = (history.consume_pair(self._words) if pending
                         else history.consume(self._words[:, 4:]))
            self._condition.copy_(following)
        elif pending:
            # Pay for the final midpoint even when its readout goes unused.
            history.consume(self._words[:, :4])
        self._save_tail()
        end = self.prefix + start + (4 if final else 8)
        check(history.length * 4 == history.detail.length == end, "lost a public write")
        expected = ([1] * 6 if final else
                    [1, 2, 2, 2, 2, 2, 1] if pending else [1] * 12)
        check(history.widths == expected, "incorrect cyclic dispatch trace")
        return len(history.widths), int(pending and not final), history.length


class TriggerGraph(_Stages):
    """Capture both continuations per offset and execute only the live choice."""

    def __init__(self, model, prefix, outputs, prompt, events, *, warm=2, wavefront=True):
        check(prompt.is_cuda and prompt.device.index == torch.cuda.current_device(),
              "use a CUDA prompt on the current device")
        self.stream = torch.cuda.current_stream()
        check(self.stream != torch.cuda.default_stream(), "capture requires a non-default stream")
        check(warm > 0 and "first" in events and "prefill" in events, "missing warmup or events")
        rng = torch.cuda.default_generators[prompt.device.index]
        check(torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
              and not torch.is_inference_mode_enabled(), "use no_grad and a continuous bf16 scope")
        # The caller's autocast scope owns any cached weight casts. Warm
        # every path before capturing, just as for the single-graph arms.
        super().__init__(model, prefix, outputs, prompt, events, wavefront, rng)
        self._warm(warm)
        self.stream.synchronize()
        begin = time.perf_counter()
        self._capture()
        self.replay()
        self.stream.synchronize()
        self.capture_s = time.perf_counter() - begin
        for _ in range(warm):
            self.replay()
        self.stream.synchronize()

    def _warm(self, warm):
        # Prime both append kernel shapes on committed inputs separately.
        # No dummy choices enter sampling, even in the warm requests.
        self.bb.consume(self.prompt[:, :4])
        if self.wavefront and self.outputs > 8:
            self._prefill(False)
            self.bb.consume_pair(self.prompt[:, :8])
        for _ in range(warm):
            self._prefill(False)
            for start in range(0, self.outputs, 8):
                self._first(False)
                self._second(start, bool(self._decision.item()))

    def _capture(self):
        def capture(body, *args, pool=None):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream, pool=pool,
                                  capture_error_mode="thread_local"):
                metadata = body(*args)
            return graph, metadata

        # First-half captures own private scratch. Their replay order is
        # unrelated to the continuation captures and one graph is reused.
        self._start_graph, _ = capture(self._prefill, True)
        self._initial_graph, _ = capture(self._first, True)
        self._later_graph, _ = capture(self._first, False)
        # Second halves run serially in increasing capture order. The two
        # alternatives at each offset are mutually exclusive. Only preallocated
        # addresses cross these boundaries, so their scratch can be shared.
        pool = torch.cuda.graph_pool_handle()
        self._continuations = [
            tuple(capture(self._second, start, choice, pool=pool) for choice in (False, True))
            for start in range(0, self.outputs, 8)
        ]
        check(self.bb.length == self.bb.capacity and self.bb.detail.tail is self._tail,
              "capture did not settle the last record")

    def replay(self):
        check(torch.cuda.current_stream() == self.stream, "graph cache belongs to one stream")
        check(torch.is_autocast_enabled("cuda") and not torch.is_grad_enabled(),
              "stay inside the original no_grad and autocast scope")
        self.decisions = []
        self.calls = self.pairs = 0
        self._start_graph.replay()
        self.bb.length = self.prefix // 4
        self.bb.detail.length = self.prefix
        for i, paths in enumerate(self._continuations):
            (self._later_graph if i else self._initial_graph).replay()
            # This synchronization and host dispatch are part of decode time.
            refresh = bool(self._decision.item())
            graph, (calls, pairs, end) = paths[refresh]
            graph.replay()
            self.bb.length = end
            self.bb.detail.length = 4 * end
            self.decisions.append(refresh)
            self.calls += calls
            self.pairs += pairs
        return self.result
