"""Run a decision model: on the Hailo device (HEF via HailoRT) or on the CPU (numpy, model.npz).

    from rules2hef.runtime import Decider
    d = Decider('model.npz', hef='model.hef')      # hef=None -> CPU
    r = d.decide({'screen': 'battle', 'hp': 20, 'dialog_open': False})
    r.action        # None when the model abstains (confidence below the calibrated threshold)
    r.confidence    # calibrated top-1 probability
    r.answers       # {question: True/False} for the rule set's yes/no questions

The HailoRT path needs the `hailo_platform` Python package that matches the installed HailoRT
(4.x for Hailo-8/8L, 5.x for Hailo-10H). The input stays float32; HailoRT quantizes on the host.
"""

import json
from dataclasses import dataclass, field

import numpy as np

from .model import Encoder, softmax
from .rules import RuleSet


@dataclass
class Decision:
    action: object  # str, or None when the model abstains
    confidence: float
    best: str  # top-1 action even when abstaining
    probs: dict = field(default_factory=dict)
    answers: dict = field(default_factory=dict)


class Decider:
    def __init__(self, npz, hef=None):
        d = np.load(npz)
        meta = json.loads(str(d['meta']))
        self.rules = RuleSet.from_dict(
            {
                'name': meta['name'],
                'inputs': {
                    'flags': meta['flags'],
                    'categories': meta['categories'],
                    'numbers': meta['numbers'],
                },
                'actions': meta['actions'],
                'default': meta['default'],
                'questions': meta.get('questions') or {},
                'rules': meta.get('rules') or [],
            }
        )
        self.temperature = float(meta.get('temperature', 1.0))
        self.abstain_below = float(meta.get('abstain_below', 0.0))
        self.encoder = Encoder(self.rules)
        n = len([k for k in d.files if k.startswith('w')])
        self._w = [d[f'w{i}'] for i in range(n)]
        self._b = [d[f'b{i}'] for i in range(n)]
        self._hef = _HailoNet(hef) if hef else None

    def logits(self, x):
        if self._hef:
            return self._hef.run(x)
        for i, (w, b) in enumerate(zip(self._w, self._b)):
            x = x @ w + b
            if i < len(self._w) - 1:
                x = np.maximum(x, 0)
        return x

    def decide(self, state, abstain=True):
        z = np.asarray(self.logits(self.encoder.encode(state)[None]), np.float64).reshape(-1)
        na = len(self.rules.actions)
        p = softmax(z[:na], self.temperature)
        best = self.rules.actions[int(p.argmax())]
        conf = float(p.max())
        answers = {q: bool(v > 0) for q, v in zip(self.rules.questions, z[na:])}
        action = None if abstain and conf < self.abstain_below else best
        return Decision(action, conf, best, dict(zip(self.rules.actions, p.tolist())), answers)

    def close(self):
        if self._hef:
            self._hef.close()


class _HailoNet:
    """Minimal HailoRT wrapper with the InferModel API (HailoRT 4.18+ and 5.x; the Hailo-10H
    does not implement the older configure/vstreams path). The VDevice uses the round-robin
    scheduler, so other processes in the same group_id can share the device."""

    def __init__(self, hef_path, group_id='SHARED', timeout_ms=1000):
        from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice

        params = VDevice.create_params()
        params.group_id = group_id
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self._dev = VDevice(params)
        self._model = self._dev.create_infer_model(str(hef_path))
        self._model.input().set_format_type(FormatType.FLOAT32)
        self._out = self._model.outputs[0]
        self._out.set_format_type(FormatType.FLOAT32)
        self._cfg = self._model.configure()
        self._cfg.__enter__()
        self._bind = self._cfg.create_bindings()
        self._buf = np.empty(self._out.shape, np.float32)
        self._bind.output(self._out.name).set_buffer(self._buf)
        self._shape = tuple(self._model.input().shape)  # (1, 1, F) - NHWC without batch
        self._timeout = timeout_ms

    def run(self, x):
        rows = []
        for row in np.asarray(x, np.float32):
            inp = np.ascontiguousarray(row.reshape(self._shape))
            self._bind.input().set_buffer(inp)
            self._cfg.run([self._bind], self._timeout)
            rows.append(self._buf.reshape(-1).copy())
        return np.stack(rows)

    def close(self):
        self._cfg.__exit__(None, None, None)
        self._dev.release()
