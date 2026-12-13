"""GPU observation decoding and synchronous or queued FP32 self-play."""

from collections import OrderedDict
from time import perf_counter

import numpy as np
import torch

from .network import ChessNet


def legal_logits(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Mask padded slots so the softmax covers exactly the legal moves."""
    selected = logits.gather(1, actions.clamp_min(0))
    return selected.masked_fill(actions < 0, torch.finfo(logits.dtype).min)


class PackedDecoder:
    """Decode signed views of packed observations for inference and training."""

    def __init__(self, device: torch.device):
        self.shifts = torch.arange(64, device=device)
        # A tensor divisor preserves the CPU encoder's FP32 rounding. Scaling by
        # the rounded reciprocal of 100 would change some input features by 1 ULP.
        self.hundred = torch.tensor(100.0, device=device)

    def __call__(self, words: torch.Tensor) -> torch.Tensor:
        x = torch.empty((len(words), 119, 64), device=words.device, dtype=torch.float32)
        x[:, :112] = (words[:, :112, None] >> self.shifts) & 1
        x[:, 112:] = words[:, 112:, None]
        x[:, 113] /= 512
        x[:, 118] /= self.hundred
        return x.view(-1, 119, 8, 8)


class ForwardGraphs:
    """Keep the last few batch sizes as games finish, without padding network inputs."""

    def __init__(self, model: ChessNet):
        self.model = model
        self.device = next(model.parameters()).device
        if self.device.type != "cuda":
            raise ValueError("--cuda-graphs requires a CUDA device")
        self.stream = torch.cuda.Stream(device=self.device)
        self.decode = PackedDecoder(self.device)
        self.cache = OrderedDict()
        self.captures = 0
        self.capture_s = 0.0

    def _capture(self, host: torch.Tensor):
        words = host.to(self.device)
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            # Warm the stream on first use, then prime each new cuDNN shape once.
            for _ in range(3 if not self.cache else 1):
                self.model(self.decode(words))
        # Use the graph context to release idle private pools of evicted graphs.
        # Raw capture_begin alone left gigabytes reserved as active games declined.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            outputs = self.model(self.decode(words))
        caller.wait_stream(self.stream)
        return graph, words, outputs

    def __call__(self, states: np.ndarray):
        # NetworkEvaluator consumes outputs synchronously and returns a CPU copy.
        # A captured output buffer is overwritten on the next replay of that size.
        n = len(states)
        host = torch.from_numpy(states.view(np.int64))
        if n not in self.cache:
            if len(self.cache) >= 8:
                self.cache.popitem(last=False)
            start = perf_counter()
            self.cache[n] = self._capture(host)
            self.capture_s += perf_counter() - start
            self.captures += 1
        else:
            self.cache.move_to_end(n)
            self.cache[n][1].copy_(host, non_blocking=True)
        graph, _, outputs = self.cache[n]
        graph.replay()
        return outputs


class QueuedGraphs(ForwardGraphs):
    """Two independent host slots let C++ work on one group while CUDA runs the other."""

    def __init__(self, model: ChessNet):
        super().__init__(model)
        self.pending = {}

    def drain(self):
        for event in self.pending.values():
            event.synchronize()
        self.pending.clear()

    def _record(self, size, width):
        # Capture both transfers. Pinned storage must outlive the graph, and cannot
        # be overwritten until that lane has collected the previous result.
        words = torch.zeros((size, 119), dtype=torch.long, pin_memory=True)
        actions = torch.full((size, width), -1, dtype=torch.int16, pin_memory=True)
        output = torch.empty((size, width + 1), dtype=torch.float32, pin_memory=True)

        def evaluate():
            packed = words.to(self.device, non_blocking=True)
            indices = actions.to(self.device, non_blocking=True).long()
            logits, values = self.model(self.decode(packed))
            policy = legal_logits(logits, indices).softmax(1)
            output.copy_(torch.cat((policy, values[:, None]), dim=1), non_blocking=True)

        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            for _ in range(3 if not self.cache else 1):
                evaluate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            evaluate()
        caller.wait_stream(self.stream)
        return graph, words.numpy(), actions.numpy(), output.numpy(), torch.cuda.Event()

    def submit(self, states, actions, lane):
        if lane not in (0, 1) or lane in self.pending:
            raise RuntimeError("Expected an idle inference lane")
        n, width = actions.shape
        # BatchNorm is frozen. A few padded boards avoid a new capture for each
        # terminal leaf. Invalid moves have zero probability after masking.
        size = (n + 7) // 8 * 8
        key = (lane, size, max(128, width))
        if key not in self.cache:
            if len(self.cache) >= 8:
                self.cache.popitem(last=False)
            start = perf_counter()
            self.cache[key] = self._record(size, key[2])
            self.capture_s += perf_counter() - start
            self.captures += 1
        self.cache.move_to_end(key)
        graph, words, indices, output, done = self.cache[key]
        words[:n] = states.view(np.int64)
        indices[:n, :width] = actions
        indices[:n, width:] = -1
        graph.replay()
        done.record(torch.cuda.current_stream(self.device))
        self.pending[lane] = done

        def collect():
            done.synchronize()
            del self.pending[lane]
            # The consumer can retain outputs beyond the next use of this lane.
            result = output[:n].copy()
            if not np.isfinite(result).all():
                raise FloatingPointError("Non-finite network output")
            return result[:, :width], result[:, -1]

        return collect
