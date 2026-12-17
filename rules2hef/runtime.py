"""Run a decision model: on the Hailo device (HEF via HailoRT) or on the CPU (numpy, model.npz).

    from rules2hef.runtime import Decider
    d = Decider('model.npz', hef='model.hef')      # hef=None -> CPU
    action, probs = d.decide({'screen': 'battle', 'hp': 20, 'dialog_open': False})

The HailoRT path needs the `hailo_platform` Python package that matches the installed HailoRT
(4.x for Hailo-8/8L, 5.x for Hailo-10H). The input stays float32; HailoRT quantizes on the host.
"""

import json

import numpy as np

from .model import Encoder
from .rules import RuleSet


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
            }
        )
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

    def decide(self, state):
        z = np.asarray(self.logits(self.encoder.encode(state)[None])).reshape(-1)
        p = np.exp(z - z.max())
        p /= p.sum()
        return self.rules.actions[int(p.argmax())], dict(zip(self.rules.actions, p.tolist()))

    def close(self):
        if self._hef:
            self._hef.close()


class _HailoNet:
    """Minimal HailoRT wrapper: one VDevice, one network, blocking inference."""

    def __init__(self, hef_path):
        from hailo_platform import (
            HEF,
            ConfigureParams,
            FormatType,
            HailoStreamInterface,
            InferVStreams,
            InputVStreamParams,
            OutputVStreamParams,
            VDevice,
        )

        self._hef = HEF(hef_path)
        self._dev = VDevice()
        params = ConfigureParams.create_from_hef(self._hef, interface=HailoStreamInterface.PCIe)
        self._ng = self._dev.configure(self._hef, params)[0]
        self._ng_params = self._ng.create_params()
        self._in = InputVStreamParams.make(self._ng, format_type=FormatType.FLOAT32)
        self._out = OutputVStreamParams.make(self._ng, format_type=FormatType.FLOAT32)
        self._in_name = self._hef.get_input_vstream_infos()[0].name
        self._infer = InferVStreams
        self._act = self._ng.activate(self._ng_params)
        self._act.__enter__()
        self._pipe = InferVStreams(self._ng, self._in, self._out)
        self._pipe.__enter__()

    def run(self, x):
        x = np.asarray(x, np.float32).reshape(len(x), 1, 1, -1)  # NHWC
        out = self._pipe.infer({self._in_name: x})
        return np.asarray(next(iter(out.values()))).reshape(len(x), -1)

    def close(self):
        self._pipe.__exit__(None, None, None)
        self._act.__exit__(None, None, None)
        self._dev.release()
