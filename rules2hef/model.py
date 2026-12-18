"""Feature encoding, a small numpy MLP, training from a rule set (plus optional traces), save/load.

Feature vector (fixed order, all values in 0..1):
  flags       one value each (0/1)
  categories  one-hot per category input
  numbers     scaled to 0..1 by their [min, max] range
"""

import json
from itertools import pairwise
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
        """A random state. The share of true flags is drawn per state, so sparse states (one
        or two flags set, the usual case for "which buttons are visible" inputs) are as common
        as dense ones; a fixed 0.5 almost never produced them with 20+ flags."""
        r = self.rules
        density = rng.random()
        s = {f: bool(rng.random() < density) for f in r.flags}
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
            for a, b in pairwise(sizes)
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

    def step(self, x, y, lr=1e-3, yq=None):
        """One Adam step. Outputs [:A] are the action logits (softmax), the last yq.shape[1]
        outputs answer yes/no questions (sigmoid)."""
        acts = self._forward(x)
        out = acts[-1]
        nq = 0 if yq is None else yq.shape[1]
        a_out = out[:, : out.shape[1] - nq]
        z = a_out - a_out.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        loss = float(-np.log(p[np.arange(len(y)), y] + 1e-9).mean())
        p[np.arange(len(y)), y] -= 1
        g = p / len(y)
        if nq:
            sq = 1 / (1 + np.exp(-out[:, -nq:]))
            g = np.concatenate([g, (sq - yq) / len(y)], 1)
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


def load_traces(path, rules, strict=False):
    """Optional recorded decisions: JSONL lines {"state": {...}, "action": "..."}.

    Lines whose action is not in the rule set are skipped (strict=True raises instead); the
    number of skipped lines is in the returned list's `skipped` attribute."""
    out = _Traces()
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get('action') in rules.actions and isinstance(d.get('state'), dict):
            out.append((d['state'], d['action']))
        elif strict:
            raise ValueError(f'{path}:{n}: unknown action {d.get("action")!r} or no state')
        else:
            out.skipped += 1
    return out


class _Traces(list):
    skipped = 0


def softmax(z, temperature=1.0):
    z = np.asarray(z, np.float64) / temperature
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(-1, keepdims=True)


def ece(p, y, bins=10):
    """Expected calibration error of the top-1 confidence."""
    conf, hit = p.max(1), p.argmax(1) == y
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(err)


def fit_temperature(z, y):
    """Temperature that minimizes the negative log-likelihood (grid search, no SciPy)."""
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 61))
    nll = [-np.log(softmax(z, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def abstain_threshold(p, y, target):
    """Lowest confidence whose accepted decisions still reach `target` accuracy (else 1.0)."""
    conf, hit = p.max(1), p.argmax(1) == y
    order = np.argsort(-conf)
    acc = np.cumsum(hit[order]) / np.arange(1, len(order) + 1)
    ok = np.nonzero(acc >= target)[0]
    return float(conf[order][ok[-1]]) if len(ok) else 1.0


def train(
    rules,
    samples=50000,
    hidden=(64, 64),
    epochs=20,
    traces=(),
    seed=0,
    target_acc=0.99,
    log=print,
):
    """-> (encoder, mlp, report, calib rows, check rows).

    Labels come from the rule engine; traces are added as they are. The held-out tenth is split
    in two: the first half fits the softmax temperature and the abstain threshold (decisions below
    it go back to the rules), the second half measures them."""
    rng = np.random.default_rng(seed)
    enc = Encoder(rules)
    states = [enc.sample(rng) for _ in range(samples)]
    pairs = [(s, rules.decide(s)) for s in states] + list(traces)
    x = np.stack([enc.encode(s) for s, _a in pairs])
    y = np.array([rules.actions.index(a) for _s, a in pairs])
    nq = len(rules.questions)
    yq = np.array([rules.answers(s) for s, _a in pairs], np.float32).reshape(len(pairs), nq)
    order = rng.permutation(len(x))
    cut = int(len(x) * 0.9)
    tr, held = order[:cut], order[cut:]
    cal, ev = held[: len(held) // 2], held[len(held) // 2 :]
    na = len(rules.actions)
    net = MLP([enc.size, *hidden, na + nq], seed)
    for ep in range(epochs):
        rng.shuffle(tr)
        for i in range(0, len(tr), 256):
            b = tr[i : i + 256]
            net.step(x[b], y[b], yq=yq[b] if nq else None)
        acc = float((net.logits(x[ev])[:, :na].argmax(1) == y[ev]).mean())
        log(f'epoch {ep + 1}: held-out agreement with the rules {acc:.4f}')
    z_cal, z_ev = net.logits(x[cal]), net.logits(x[ev])
    temp = fit_temperature(z_cal[:, :na], y[cal])
    thr = abstain_threshold(softmax(z_cal[:, :na], temp), y[cal], target_acc)
    p_ev = softmax(z_ev[:, :na], temp)
    taken = p_ev.max(1) >= thr
    report = {
        'samples': len(x),
        'features': enc.size,
        'actions': na,
        'questions': nq,
        'agree': float((p_ev.argmax(1) == y[ev]).mean()),
        'temperature': round(temp, 4),
        'ece_raw': round(ece(softmax(z_ev[:, :na]), y[ev]), 4),
        'ece_calibrated': round(ece(p_ev, y[ev]), 4),
        'abstain_below': round(thr, 4),
        'target_acc': target_acc,
        'coverage': round(float(taken.mean()), 4),
        'accepted_acc': round(float((p_ev.argmax(1) == y[ev])[taken].mean()), 4)
        if taken.any()
        else None,
    }
    if nq:
        report['question_acc'] = round(float(((z_ev[:, na:] > 0) == (yq[ev] > 0.5)).mean()), 4)
    calib = x[tr[: min(1024, len(tr))]]
    check = (x[ev[:2000]], y[ev[:2000]])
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
        'questions': rules.questions,
        'rules': rules.rules,
        'temperature': report.get('temperature', 1.0),
        'abstain_below': report.get('abstain_below', 0.0),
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
