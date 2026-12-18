"""Rule sets: a JSON file that names the inputs, the actions and the rules that pick an action.

Example (see examples/ui_agent.json):

    {
      "name": "ui_agent",
      "inputs": {
        "flags": ["dialog_open", "button_ok_visible"],
        "categories": {"screen": ["map", "menu", "battle"]},
        "numbers": {"hp": [0, 100]}
      },
      "actions": ["tap_ok", "heal", "attack", "wait"],
      "default": "wait",
      "rules": [
        {"when": {"dialog_open": true, "button_ok_visible": true}, "then": "tap_ok", "priority": 10},
        {"when": {"screen": "battle", "hp": "<30"}, "then": "heal", "priority": 5},
        {"when": {"screen": "battle"}, "then": "attack"}
      ]
    }

Optional "questions" are named yes/no conditions the model answers next to the action
(a second, sigmoid head on the same chip), e.g. "questions": {"in_danger": {"hp": "<20"}}.

A condition is either an exact value (flag true/false, category name), a list of category names,
or a comparison string for numbers ("<30", ">=0.5", "10..20"). The rule with the highest priority
whose conditions all hold wins (ties: the earlier rule); without a match the default action.

A state may leave inputs out: a missing flag is false, a missing category matches no value and a
missing number is the minimum of its range (the same defaults the feature encoder uses).

Inputs and rules are checked strictly (a typo such as "When" is an error). Other top-level keys
are left alone, so an application can keep its own data (descriptions, aliases) in the same file.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_CMP = re.compile(r'^\s*(<=|>=|<|>|==)\s*(-?\d+(?:\.\d+)?)\s*$')
_RANGE = re.compile(r'^\s*(-?\d+(?:\.\d+)?)\s*\.\.\s*(-?\d+(?:\.\d+)?)\s*$')
RULE_KEYS = {'when', 'then', 'priority', 'note'}
INPUT_KEYS = {'flags', 'categories', 'numbers'}


@dataclass
class RuleSet:
    name: str
    flags: list
    categories: dict
    numbers: dict
    actions: list
    default: str
    rules: list = field(default_factory=list)
    questions: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict) or not d.get('actions'):
            raise ValueError('the rule set needs a non-empty "actions" list')
        inp = d.get('inputs') or {}
        _no_unknown_keys('inputs', inp, INPUT_KEYS)
        rs = cls(
            name=d.get('name', 'rules'),
            flags=list(inp.get('flags') or []),
            categories={k: list(v) for k, v in (inp.get('categories') or {}).items()},
            numbers={k: (float(v[0]), float(v[1])) for k, v in (inp.get('numbers') or {}).items()},
            actions=list(d['actions']),
            default=d.get('default', d['actions'][-1]),
            rules=list(d.get('rules') or []),
            questions=dict(d.get('questions') or {}),
        )
        rs.validate()
        return rs

    def validate(self):
        names = set(self.flags) | set(self.categories) | set(self.numbers)
        if len(names) != len(self.flags) + len(self.categories) + len(self.numbers):
            raise ValueError('input names must be unique')
        if len(set(self.actions)) != len(self.actions):
            raise ValueError('action names must be unique')
        if self.default not in self.actions:
            raise ValueError(f'default action {self.default!r} is not in actions')
        for k, values in self.categories.items():
            if not values or len(set(values)) != len(values):
                raise ValueError(f'category {k!r} needs unique values')
        for k, (lo, hi) in self.numbers.items():
            if not lo < hi:
                raise ValueError(f'number {k!r}: range [{lo}, {hi}] needs min < max')
        for i, r in enumerate(self.rules):
            if not isinstance(r, dict):
                raise ValueError(f'rule {i}: must be an object')  # noqa: TRY004
            _no_unknown_keys(f'rule {i}', r, RULE_KEYS)
            if r.get('then') not in self.actions:
                raise ValueError(f'rule {i}: action {r.get("then")!r} is not in actions')
            if not isinstance(r.get('priority', 0), (int, float)):
                raise ValueError(f'rule {i}: priority must be a number')  # noqa: TRY004
            self._check_when(f'rule {i}', r.get('when') or {}, names)
        for q, when in self.questions.items():
            self._check_when(f'question {q}', when or {}, names)

    def _check_when(self, label, when, names):
        for k, v in when.items():
            if k not in names:
                raise ValueError(f'{label}: unknown input {k!r}')
            if k in self.flags and not isinstance(v, bool):
                raise ValueError(f'{label}: flag {k} needs true or false, not {v!r}')
            if k in self.categories:
                for c in v if isinstance(v, list) else [v]:
                    if c not in self.categories[k]:
                        raise ValueError(f'{label}: {k} has no value {c!r}')
            number_test = k in self.numbers and not isinstance(v, (int, float))
            if number_test and not (_CMP.match(str(v)) or _RANGE.match(str(v))):
                raise ValueError(f'{label}: bad number condition {v!r}')

    def value(self, state, key):
        """The state's value of an input, with the defaults for a missing one."""
        if key in state:
            return state[key]
        if key in self.numbers:
            return self.numbers[key][0]
        return False if key in self.flags else None

    def holds(self, key, cond, value):
        if key in self.flags:
            return bool(value) == bool(cond)
        if key in self.categories:
            return value in cond if isinstance(cond, list) else value == cond
        if isinstance(cond, (int, float)):
            return float(value) == float(cond)
        m = _RANGE.match(str(cond))
        if m:
            return float(m.group(1)) <= float(value) <= float(m.group(2))
        op, num = _CMP.match(str(cond)).groups()
        num, value = float(num), float(value)
        return {
            '<': value < num,
            '<=': value <= num,
            '>': value > num,
            '>=': value >= num,
            '==': value == num,
        }[op]

    def matches(self, when, state):
        return all(self.holds(k, c, self.value(state, k)) for k, c in (when or {}).items())

    def answers(self, state):
        """Yes/no answer of every question, in the order of the rule set."""
        return [self.matches(w, state) for w in self.questions.values()]

    def winner(self, state):
        """Index of the rule that decides `state`, or None when the default action applies."""
        best = None
        for i, r in enumerate(self.rules):
            if self.matches(r.get('when'), state):
                key = (-float(r.get('priority', 0)), i)
                if best is None or key < best[0]:
                    best = (key, i)
        return best[1] if best else None

    def decide(self, state):
        """The rule engine itself: state dict -> action name."""
        i = self.winner(state)
        return self.default if i is None else self.rules[i]['then']


def _no_unknown_keys(label, d, allowed):
    if not isinstance(d, dict):
        raise ValueError(f'{label}: must be an object')  # noqa: TRY004
    extra = sorted(set(d) - allowed)
    if extra:
        raise ValueError(f'{label}: unknown key(s) {extra}; allowed: {sorted(allowed)}')
