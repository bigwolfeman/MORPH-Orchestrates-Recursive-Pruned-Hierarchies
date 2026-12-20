"""Live batch-one readout. Selection never touches history or recomputes a revision."""
from torch.nn import functional as F
from lab.tul_stages.cache import _History, _Mouth, StageDecoder
from unpack import check


class ReadHistory(_History):
    def reset(self):
        super().reset()
        self.prepared = None

    def _finish(self, states, start):
        # Prefill has no dependence on expired candidates. Only materialize
        # the last revision, whose span may straddle the prompt boundary.
        keys, values = self.detail.storage[:, :, :self.end].unbind(0)
        ends = self._pos.new_full((1, 1), self.end)
        readout = self.model.readout
        ordinary, reads = readout.read(self.detail.reader, states[:, -1:], keys, values, ends)
        finished = self.backbone.ln_f(self._blind(ordinary, self._coda))
        self.prepared = readout.candidates(finished, reads)[:, 0]
        return self.model.mouth.cond(finished[:, 0])

    def cache_bytes(self):
        prepared = self.prepared.nbytes if self.prepared is not None else 0
        return super().cache_bytes() + self.detail.cache_bytes() + prepared


class ReadMouth(_Mouth):
    def __init__(self, model, history):
        super().__init__(model.mouth)
        self.readout, self.history = model.readout, history
        self.weights = None

    def _apply(self, x, first):
        check(self.history.prepared is not None, "no prepared candidates")
        position = 0 if first else self._place
        check(0 <= position < 4, "candidate used across a full close")
        for i, (block, layer) in enumerate(zip(self.mouth.blocks,self.layers,strict=True)):
            x = x + layer.mix(block.norm1(x),first)
            x = x + block.out(F.gelu(block.fc(block.norm2(x))))
            if i == 0:
                places = self.readout.places[position:position+1]
                x, self.weights = self.readout.select(self.cond,x,self.history.prepared,places)
        return self.mouth.out_proj(self.mouth.ln_f(x[:, -1]))

    def cache_bytes(self):
        return super().cache_bytes() + (self.weights.nbytes if self.weights is not None else 0)


class ReadoutDecoder(StageDecoder):
    """Use the stage cache's real prefill, sampling, midpoint corrections and full commits."""

    def __init__(self, model, prefix, outputs, *, capture=False):
        super().__init__(model, prefix, outputs)
        check(not self.learn_full and not self.learn_local and hasattr(model,"readout"),
              "expected fixed pairs and a readout")
        self.bb = ReadHistory(model, self.total//4, self.total)
        self.mouth = ReadMouth(model,self.bb)
        self.weights = (model.embed.weight.new_zeros((1, self.total, 4)) if capture else None)

    def _predict(self, position):
        h = super()._predict(position)
        if self.weights is not None:
            self.weights[:, position].copy_(self.mouth.weights[:, 0])
        return h

    def cache_bytes(self):
        return super().cache_bytes() + (self.weights.nbytes if self.weights is not None else 0)
