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

A condition is either an exact value (flag true/false, category name), a list of category names,
or a comparison string for numbers ("<30", ">=0.5", "10..20"). The rule with the highest priority
whose conditions all hold wins (ties: the earlier rule); without a match the default action.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_CMP = re.compile(r'^\s*(<=|>=|<|>|==)\s*(-?\d+(?:\.\d+)?)\s*$')
_RANGE = re.compile(r'^\s*(-?\d+(?:\.\d+)?)\s*\.\.\s*(-?\d+(?:\.\d+)?)\s*$')


@dataclass
class RuleSet:
    name: str
    flags: list
    categories: dict
    numbers: dict
    actions: list
    default: str
    rules: list = field(default_factory=list)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, d):
        inp = d.get('inputs') or {}
        rs = cls(
            name=d.get('name', 'rules'),
            flags=list(inp.get('flags') or []),
            categories={k: list(v) for k, v in (inp.get('categories') or {}).items()},
            numbers={k: (float(v[0]), float(v[1])) for k, v in (inp.get('numbers') or {}).items()},
            actions=list(d['actions']),
            default=d.get('default', d['actions'][-1]),
            rules=list(d.get('rules') or []),
        )
        rs.validate()
        return rs

    def validate(self):
        names = set(self.flags) | set(self.categories) | set(self.numbers)
        if len(names) != len(self.flags) + len(self.categories) + len(self.numbers):
            raise ValueError('input names must be unique')
        if self.default not in self.actions:
            raise ValueError(f'default action {self.default!r} is not in actions')
        for i, r in enumerate(self.rules):
            if r.get('then') not in self.actions:
                raise ValueError(f'rule {i}: action {r.get("then")!r} is not in actions')
            for k, v in (r.get('when') or {}).items():
                if k not in names:
                    raise ValueError(f'rule {i}: unknown input {k!r}')
                if k in self.categories:
                    for c in v if isinstance(v, list) else [v]:
                        if c not in self.categories[k]:
                            raise ValueError(f'rule {i}: {k} has no value {c!r}')
                number_test = k in self.numbers and not isinstance(v, (int, float))
                if number_test and not (_CMP.match(str(v)) or _RANGE.match(str(v))):
                    raise ValueError(f'rule {i}: bad number condition {v!r}')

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

    def decide(self, state):
        """The rule engine itself: state dict -> action name."""
        best = None
        for i, r in enumerate(self.rules):
            if all(self.holds(k, c, state[k]) for k, c in (r.get('when') or {}).items()):
                key = (-float(r.get('priority', 0)), i)
                if best is None or key < best[0]:
                    best = (key, r['then'])
        return best[1] if best else self.default
