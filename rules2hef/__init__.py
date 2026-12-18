"""rules2hef: JSON rule set -> small decision model -> Hailo HEF.

from rules2hef import RuleSet, train, save, Decider, lint

rs = RuleSet.load('rules.json')
print(lint(rs)['warnings'])
enc, net, report, calib, check = train(rs)
save('model.npz', rs, net, calib, check, report)
Decider('model.npz').decide({'screen': 'battle', 'hp': 20})
"""

from .lint import lint
from .model import Encoder, load_traces, save, train
from .rules import RuleSet
from .runtime import Decider, Decision

__version__ = '0.3.0'
__all__ = [
    'Decider',
    'Decision',
    'Encoder',
    'RuleSet',
    '__version__',
    'lint',
    'load_traces',
    'save',
    'train',
]
