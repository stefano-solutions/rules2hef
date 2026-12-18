"""rules2hef command line.

rules2hef check   examples/ui_agent.json [--strict] [--json]
rules2hef explain examples/ui_agent.json '{"screen": "battle", "hp": 20}'
rules2hef train   examples/ui_agent.json --out model.npz [--traces decisions.jsonl]
rules2hef decide  model.npz '{"screen": "battle", "hp": 20}' [--hef model.hef]
python3 -m rules2hef.compile_hef --npz model.npz --hw-arch hailo10h --out model.hef  (DFC host)
"""

import argparse
import json
import sys

from . import __version__
from .model import load_traces, save, train
from .rules import RuleSet


def main(argv=None):
    ap = argparse.ArgumentParser(prog='rules2hef', description='JSON rule set -> Hailo HEF')
    ap.add_argument('--version', action='version', version=f'rules2hef {__version__}')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='validate a rule set and look for dead or shadowed rules')
    c.add_argument('rules')
    c.add_argument('--samples', type=int, default=20000)
    c.add_argument('--strict', action='store_true', help='exit 1 when there are warnings')
    c.add_argument('--json', action='store_true', help='print the full lint report as JSON')
    c.add_argument('--traces', help='lint on the states of this traces JSONL instead of samples')
    x = sub.add_parser('explain', help='which rule decides a state (the rule engine itself)')
    x.add_argument('rules')
    x.add_argument('state', help='JSON object')
    t = sub.add_parser('train', help='train the MLP from the rule set (and traces)')
    t.add_argument('rules')
    t.add_argument('--out', default='model.npz')
    t.add_argument('--samples', type=int, default=50000)
    t.add_argument('--hidden', default='64,64', help='hidden layer sizes, e.g. 128,64')
    t.add_argument('--epochs', type=int, default=20)
    t.add_argument('--traces', help='JSONL {"state": {...}, "action": "..."} to learn as well')
    t.add_argument(
        '--target-acc', type=float, default=0.99, help='accuracy the accepted decisions must keep'
    )
    d = sub.add_parser('decide', help='run the model on one state (CPU or --hef)')
    d.add_argument('npz')
    d.add_argument('state', help='JSON object')
    d.add_argument('--hef')
    e = sub.add_parser('e2e', help='check + train + remote DFC compile per --hw-arch + report')
    e.add_argument('rules')
    e.add_argument('--dfc-host', required=True, help='user@host with the Dataflow Compiler')
    e.add_argument(
        '--dfc-python',
        default='python3',
        help="DFC python on the host, or per target: 'hailo10h=/p1,hailo8l=/p2'",
    )
    e.add_argument('--hw-arch', action='append', help='hailo10h, hailo8, hailo8l (repeatable)')
    e.add_argument('--workdir', default='e2e_out')
    e.add_argument('--samples', type=int, default=50000)
    b = sub.add_parser('bench', help='on the device: HEF vs CPU net and vs the rule engine')
    b.add_argument('npz')
    b.add_argument('hef')
    b.add_argument('--rows', type=int, default=500)
    b.add_argument('--states', type=int, default=2000)
    a = ap.parse_args(argv)

    if a.cmd == 'e2e':
        from .pipeline import e2e

        e2e(
            a.rules,
            a.hw_arch or ['hailo10h'],
            a.dfc_host,
            a.workdir,
            a.dfc_python,
            samples=a.samples,
        )
        return 0
    if a.cmd == 'bench':
        from .pipeline import bench

        bench(a.npz, a.hef, a.rows, a.states)
        return 0

    if a.cmd == 'check':
        from .lint import lint

        rs = RuleSet.load(a.rules)
        states = [st for st, _a in load_traces(a.traces, rs)] if a.traces else None
        rep = lint(rs, a.samples, states=states)
        if a.json:
            print(json.dumps(rep, indent=1))
        else:
            print(
                f'{rs.name}: {len(rs.rules)} rules, {len(rs.actions)} actions, '
                f'{len(rs.questions)} questions; no rule matches '
                f'{rep["no_rule_share"]:.1%} of {rep["samples"]} '
                f'{"logged" if states is not None else "sampled"} states (default '
                f'{rs.default!r})'
            )
            for w in rep['warnings']:
                print(f'warning: {w}')
            print('ok' if not rep['warnings'] else f'{len(rep["warnings"])} warning(s)')
        return 1 if a.strict and rep['warnings'] else 0
    if a.cmd == 'explain':
        rs = RuleSet.load(a.rules)
        state = json.loads(a.state)
        i = rs.winner(state)
        out = {
            'action': rs.decide(state),
            'rule': i,
            'when': rs.rules[i].get('when') if i is not None else None,
            'matching_rules': [
                j for j, r in enumerate(rs.rules) if rs.matches(r.get('when'), state)
            ],
            'unknown_inputs': sorted(
                set(state) - set(rs.flags) - set(rs.categories) - set(rs.numbers)
            ),
        }
        if rs.questions:
            out['answers'] = dict(zip(rs.questions, rs.answers(state)))
        print(json.dumps(out))
        return 0
    if a.cmd == 'train':
        rs = RuleSet.load(a.rules)
        traces = load_traces(a.traces, rs) if a.traces else ()
        if a.traces:
            print(f'traces: {len(traces)} used, {traces.skipped} skipped (unknown action)')
        hidden = tuple(int(h) for h in a.hidden.split(','))
        _enc, net, report, calib, check = train(
            rs, a.samples, hidden, a.epochs, traces=traces, target_acc=a.target_acc
        )
        print(f'saved {save(a.out, rs, net, calib, check, report)}: {json.dumps(report)}')
        return 0
    from .runtime import Decider

    dec = Decider(a.npz, hef=a.hef)
    try:
        r = dec.decide(json.loads(a.state))
        out = {'action': r.action, 'best': r.best, 'confidence': round(r.confidence, 4)}
        print(json.dumps(out | ({'answers': r.answers} if r.answers else {})))
    finally:
        dec.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
