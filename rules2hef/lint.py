"""Find rules that can never decide anything, before a model learns them.

    from rules2hef.lint import lint
    report = lint(RuleSet.load('rules.json'))
    report['warnings']   # list of human-readable problems, empty when the rule set looks fine

Two checks:

- Static: rule B is *shadowed* by rule A when A's conditions are a subset of B's (so A matches
  whenever B does) and A wins the tie (higher priority, or same priority and earlier). B can then
  never decide. This is exact.
- Sampled: the same random states the model trains on are run through the rule engine. Rules
  that never match, rules that match but never win, actions no state reaches and questions that
  are always (or never) true are reported. With narrow number ranges a rule can be missed by
  chance; the static check has no such gap.
"""

import json

import numpy as np

from .model import Encoder


def _key(cond):
    return json.dumps(cond, sort_keys=True)


def _precedes(rules, a, b):
    pa, pb = float(rules[a].get('priority', 0)), float(rules[b].get('priority', 0))
    return pa > pb or (pa == pb and a < b)


def shadowed(rules):
    """[(b, a)]: rule b can never win because rule a always matches first."""
    out = []
    for b, rb in enumerate(rules.rules):
        wb = {k: _key(v) for k, v in (rb.get('when') or {}).items()}
        for a, ra in enumerate(rules.rules):
            if a == b or not _precedes(rules.rules, a, b):
                continue
            wa = {k: _key(v) for k, v in (ra.get('when') or {}).items()}
            if all(wb.get(k) == v for k, v in wa.items()):
                out.append((b, a))
                break
    return out


def lint(rules, samples=20000, seed=0, states=None):
    """`states`: real states (e.g. the states of a traces file) to check instead of sampled ones;
    rules with narrow conjunctions are then judged on the states that really occur."""
    rng = np.random.default_rng(seed)
    enc = Encoder(rules)
    states = list(states) if states is not None else None
    if states is not None:
        samples = len(states)
    n = len(rules.rules)
    matched, won = [0] * n, [0] * n
    actions = dict.fromkeys(rules.actions, 0)
    q_true = dict.fromkeys(rules.questions, 0)
    fallback = 0
    for k in range(samples):
        s = states[k] if states is not None else enc.sample(rng)
        for i, r in enumerate(rules.rules):
            matched[i] += rules.matches(r.get('when'), s)
        w = rules.winner(s)
        if w is None:
            fallback += 1
        else:
            won[w] += 1
        actions[rules.default if w is None else rules.rules[w]['then']] += 1
        for q, ans in zip(rules.questions, rules.answers(s)):
            q_true[q] += ans

    warnings = []
    shadow = dict(shadowed(rules))
    for i in range(n):
        then = rules.rules[i]['then']
        if i in shadow:
            warnings.append(f'rule {i} ({then}) is shadowed by rule {shadow[i]}: it never wins')
        elif not matched[i]:
            warnings.append(f'rule {i} ({then}) matched none of {samples} states')
        elif not won[i]:
            warnings.append(f'rule {i} ({then}) matches but never wins in {samples} states')
    for a, c in actions.items():
        if not c:
            warnings.append(f'action {a!r} is never chosen')
    for q, c in q_true.items():
        if c in (0, samples):
            warnings.append(f'question {q!r} is always {"true" if c else "false"}')
    return {
        'name': rules.name,
        'samples': samples,
        'real_states': states is not None,
        'rules': [
            {'rule': i, 'then': r['then'], 'matched': matched[i], 'won': won[i]}
            for i, r in enumerate(rules.rules)
        ],
        'actions': actions,
        'no_rule_share': round(fallback / samples, 4) if samples else None,
        'questions_true': q_true,
        'warnings': warnings,
    }
