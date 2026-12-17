"""rules2hef command line.

rules2hef check   examples/ui_agent.json
rules2hef train   examples/ui_agent.json --out model.npz [--traces decisions.jsonl]
rules2hef decide  model.npz '{"screen": "battle", "hp": 20}' [--hef model.hef]
python3 -m rules2hef.compile_hef --npz model.npz --hw-arch hailo10h --out model.hef  (DFC host)
"""

import argparse
import json
import sys

from .model import load_traces, save, train
from .rules import RuleSet


def main(argv=None):
    ap = argparse.ArgumentParser(prog='rules2hef', description='JSON rule set -> Hailo HEF')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='validate a rule set')
    c.add_argument('rules')
    t = sub.add_parser('train', help='train the MLP from the rule set (and traces)')
    t.add_argument('rules')
    t.add_argument('--out', default='model.npz')
    t.add_argument('--samples', type=int, default=50000)
    t.add_argument('--hidden', default='64,64', help='hidden layer sizes, e.g. 128,64')
    t.add_argument('--epochs', type=int, default=20)
    t.add_argument('--traces', help='JSONL {"state": {...}, "action": "..."} to learn as well')
    d = sub.add_parser('decide', help='run the model on one state (CPU or --hef)')
    d.add_argument('npz')
    d.add_argument('state', help='JSON object')
    d.add_argument('--hef')
    a = ap.parse_args(argv)

    if a.cmd == 'check':
        rs = RuleSet.load(a.rules)
        print(f'{rs.name}: {len(rs.rules)} rules, {len(rs.actions)} actions - ok')
        return 0
    if a.cmd == 'train':
        rs = RuleSet.load(a.rules)
        traces = load_traces(a.traces, rs) if a.traces else ()
        hidden = tuple(int(h) for h in a.hidden.split(','))
        _enc, net, report, calib, check = train(rs, a.samples, hidden, a.epochs, traces=traces)
        print(f'saved {save(a.out, rs, net, calib, check, report)}: {json.dumps(report)}')
        return 0
    from .runtime import Decider

    dec = Decider(a.npz, hef=a.hef)
    try:
        action, probs = dec.decide(json.loads(a.state))
        print(json.dumps({'action': action, 'p': round(probs[action], 4)}))
    finally:
        dec.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
