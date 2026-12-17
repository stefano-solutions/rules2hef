"""Feature encoding, a small numpy MLP, training from a rule set (plus optional traces), save/load.

Feature vector (fixed order, all values in 0..1):
  flags       one value each (0/1)
  categories  one-hot per category input
  numbers     scaled to 0..1 by their [min, max] range
"""

import json
from pathlib import Path

import numpy as np

from .rules import RuleSet


class Encoder:
    def __init__(self, rules: RuleSet):
        self.rules = rules
        self.size = (
            len(rules.flags) + sum(len(v) for v in rules.categories.values()) + len(rules.numbers)
        )

    def encode(self, state):
        r, out = self.rules, []
        out += [1.0 if state.get(f) else 0.0 for f in r.flags]
        for k, values in r.categories.items():
            out += [1.0 if state.get(k) == v else 0.0 for v in values]
        for k, (lo, hi) in r.numbers.items():
            x = (float(state.get(k, lo)) - lo) / ((hi - lo) or 1.0)
            out.append(min(1.0, max(0.0, x)))
        return np.array(out, np.float32)

    def sample(self, rng):
        """A random state; numbers lean towards the thresholds the rules use."""
        r = self.rules
        s = {f: bool(rng.random() < 0.5) for f in r.flags}
        s.update({k: v[rng.integers(len(v))] for k, v in r.categories.items()})
        for k, (lo, hi) in r.numbers.items():
            s[k] = float(rng.uniform(lo, hi))
        return s


class MLP:
    """Dense + ReLU layers, softmax output, trained with Adam."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.w = [
            (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
            for a, b in zip(sizes, sizes[1:])
        ]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self._m = [np.zeros_like(p) for p in self.w + self.b]
        self._v = [np.zeros_like(p) for p in self.w + self.b]
        self._t = 0

    def logits(self, x):
        return self._forward(x)[-1]

    def _forward(self, x):
        acts = [x]
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if i < len(self.w) - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        return acts

    def step(self, x, y, lr=1e-3):
        acts = self._forward(x)
        z = acts[-1] - acts[-1].max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        loss = float(-np.log(p[np.arange(len(y)), y] + 1e-9).mean())
        g = p
        g[np.arange(len(y)), y] -= 1
        g /= len(y)
        gw, gb = [], []
        for i in range(len(self.w) - 1, -1, -1):
            gw.insert(0, acts[i].T @ g)
            gb.insert(0, g.sum(0))
            if i:
                g = (g @ self.w[i].T) * (acts[i] > 0)
        self._t += 1
        for k, (p_, g_) in enumerate(zip(self.w + self.b, gw + gb)):
            self._m[k] = 0.9 * self._m[k] + 0.1 * g_
            self._v[k] = 0.999 * self._v[k] + 0.001 * g_ * g_
            mh = self._m[k] / (1 - 0.9**self._t)
            vh = self._v[k] / (1 - 0.999**self._t)
            p_ -= lr * mh / (np.sqrt(vh) + 1e-8)
        return loss


def load_traces(path, rules):
    """Optional recorded decisions: JSONL lines {"state": {...}, "action": "..."}."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get('action') in rules.actions:
                out.append((d['state'], d['action']))
    return out


def train(rules, samples=50000, hidden=(64, 64), epochs=20, traces=(), seed=0, log=print):
    """-> (encoder, mlp, report). Labels come from the rule engine; traces are added as they are."""
    rng = np.random.default_rng(seed)
    enc = Encoder(rules)
    pairs = [(s, rules.decide(s)) for s in (enc.sample(rng) for _ in range(samples))]
    pairs += list(traces)
    x = np.stack([enc.encode(s) for s, _a in pairs])
    y = np.array([rules.actions.index(a) for _s, a in pairs])
    cut = int(len(x) * 0.9)
    order = rng.permutation(len(x))
    tr, te = order[:cut], order[cut:]
    net = MLP([enc.size, *hidden, len(rules.actions)], seed)
    acc = 0.0
    for ep in range(epochs):
        rng.shuffle(tr)
        for i in range(0, len(tr), 256):
            net.step(x[tr[i : i + 256]], y[tr[i : i + 256]])
        acc = float((net.logits(x[te]).argmax(1) == y[te]).mean())
        log(f'epoch {ep + 1}: held-out agreement with the rules {acc:.4f}')
    report = {'samples': len(x), 'features': enc.size, 'actions': len(rules.actions), 'agree': acc}
    calib = x[tr[: min(1024, len(tr))]]
    check = (x[te[:2000]], y[te[:2000]])
    return enc, net, report, calib, check


def save(path, rules, net, calib, check, report):
    arrays = {f'w{i}': w for i, w in enumerate(net.w)} | {f'b{i}': b for i, b in enumerate(net.b)}
    meta = {
        'name': rules.name,
        'flags': rules.flags,
        'categories': rules.categories,
        'numbers': {k: list(v) for k, v in rules.numbers.items()},
        'actions': rules.actions,
        'default': rules.default,
        'report': report,
    }
    np.savez(
        path,
        meta=np.array(json.dumps(meta)),
        calib=calib,
        check_x=check[0],
        check_y=check[1],
        **arrays,
    )
    return Path(path)
