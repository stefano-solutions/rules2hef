import json
from pathlib import Path

import pytest

import rules2hef
from rules2hef.cli import main
from rules2hef.lint import lint, shadowed
from rules2hef.model import load_traces
from rules2hef.pipeline import python_for
from rules2hef.rules import RuleSet

EXAMPLE = Path(__file__).resolve().parent.parent / 'examples' / 'ui_agent.json'


def small(rules, **extra):
    return RuleSet.from_dict(
        {
            'inputs': {
                'flags': ['a', 'b'],
                'categories': {'c': ['x', 'y']},
                'numbers': {'n': [0, 10]},
            },
            'actions': ['p', 'q', 'r'],
            'default': 'r',
            'rules': rules,
            **extra,
        }
    )


@pytest.mark.parametrize(
    ('cond', 'value', 'want'),
    [
        ('<3', 2.9, True),
        ('<3', 3, False),
        ('<=3', 3, True),
        ('>7', 7.5, True),
        ('>=7', 6.9, False),
        ('==5', 5, True),
        ('2..4', 4, True),
        ('2..4', 4.1, False),
        (5, 5.0, True),
    ],
)
def test_number_conditions(cond, value, want):
    rs = small([{'when': {'n': cond}, 'then': 'p'}])
    assert (rs.decide({'n': value}) == 'p') is want


def test_category_list_and_flag_conditions():
    rs = small([{'when': {'c': ['x', 'y'], 'a': False}, 'then': 'q'}])
    assert rs.decide({'c': 'y', 'a': False}) == 'q'
    assert rs.decide({'c': 'y', 'a': True}) == 'r'


def test_missing_inputs_use_the_encoder_defaults():
    rs = small([{'when': {'a': False, 'n': '<1'}, 'then': 'p'}, {'when': {'c': 'x'}, 'then': 'q'}])
    assert rs.decide({}) == 'p'  # a missing flag is false, a missing number is the minimum
    assert rs.winner({'a': True, 'n': 5}) is None


def test_priority_then_order_decides_ties():
    rs = small(
        [
            {'when': {'a': True}, 'then': 'p'},
            {'when': {'a': True}, 'then': 'q'},
            {'when': {'b': True}, 'then': 'r', 'priority': 2},
        ]
    )
    assert rs.decide({'a': True}) == 'p'
    assert rs.decide({'a': True, 'b': True}) == 'r'


@pytest.mark.parametrize(
    ('broken', 'message'),
    [
        ({'rules': [{'When': {'a': True}, 'then': 'p'}]}, 'unknown key'),
        ({'rules': [{'when': {'a': 'yes'}, 'then': 'p'}]}, 'true or false'),
        ({'rules': [{'when': {'n': 'about 3'}, 'then': 'p'}]}, 'bad number condition'),
        ({'rules': [{'when': {'zz': 1}, 'then': 'p'}]}, 'unknown input'),
        ({'rules': [{'when': {}, 'then': 'nope'}]}, 'not in actions'),
        ({'rules': [{'when': {}, 'then': 'p', 'priority': 'high'}]}, 'priority'),
        ({'actions': ['p', 'p']}, 'unique'),
        ({'actions': []}, 'non-empty'),
        ({'default': 'zz'}, 'default action'),
        ({'inputs': {'numbers': {'n': [5, 5]}}}, 'min < max'),
        ({'inputs': {'categories': {'c': []}}}, 'unique values'),
        ({'inputs': {'flag': ['a']}}, 'unknown key'),
        ({'questions': {'q1': {'c': 'z'}}}, 'no value'),
    ],
)
def test_validation_errors(broken, message):
    d = {
        'inputs': {'flags': ['a'], 'numbers': {'n': [0, 10]}, 'categories': {'c': ['x']}},
        'actions': ['p', 'q'],
        'default': 'q',
        'rules': [],
    }
    d.update(broken)
    with pytest.raises(ValueError, match=message):
        RuleSet.from_dict(d)


def test_application_keys_at_the_top_level_are_kept_out_of_the_way():
    rs = small([], description='mine', aliases={'p': ['tap:1,2']})
    assert rs.decide({}) == 'r'


def test_static_shadowing():
    rs = small(
        [
            {'when': {'a': True}, 'then': 'p', 'priority': 5},
            {'when': {'a': True, 'b': True}, 'then': 'q'},  # always loses to rule 0
            {'when': {'b': True}, 'then': 'q', 'priority': 9},
        ]
    )
    assert shadowed(rs) == [(1, 0)]


def test_lint_reports_dead_rules_actions_and_constant_questions():
    rs = small(
        [{'when': {'a': True}, 'then': 'p'}, {'when': {'a': True, 'b': True}, 'then': 'q'}],
        questions={'always': {}, 'big': {'n': '>5'}},
    )
    rep = lint(rs, samples=2000)
    text = '\n'.join(rep['warnings'])
    assert 'rule 1 (q) is shadowed by rule 0' in text
    assert "action 'q' is never chosen" in text
    assert "question 'always' is always true" in text
    assert 'big' not in text
    assert rep['rules'][0]['won'] == rep['rules'][0]['matched'] > 0
    assert 0 < rep['no_rule_share'] < 1


def test_example_rule_set_is_clean():
    assert lint(RuleSet.load(EXAMPLE), samples=5000)['warnings'] == []


def test_traces_skip_unknown_actions(tmp_path):
    rs = RuleSet.load(EXAMPLE)
    p = tmp_path / 't.jsonl'
    p.write_text(
        '{"state": {"screen": "map"}, "action": "wait"}\n\n'
        '{"state": {"screen": "map"}, "action": "dance"}\n'
    )
    t = load_traces(p, rs)
    assert len(t) == 1 and t.skipped == 1
    with pytest.raises(ValueError, match='t.jsonl:3'):
        load_traces(p, rs, strict=True)


def test_python_for_targets():
    spec = 'hailo10h=/a/python,hailo8l=/b/python'
    assert python_for(spec, 'hailo10h') == '/a/python'
    assert python_for(spec, 'hailo8') == 'python3'
    assert python_for('/c/python', 'hailo8l') == '/c/python'
    assert python_for('/d/python,hailo8l=/b/python', 'hailo10h') == '/d/python'


def test_cli_check_explain_train_decide(tmp_path, capsys):
    assert main(['check', str(EXAMPLE), '--samples', '2000', '--strict']) == 0
    assert capsys.readouterr().out.strip().endswith('ok')
    assert main(['explain', str(EXAMPLE), '{"screen": "battle", "hp": 10, "x": 1}']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['action'] == 'heal' and out['rule'] == 2 and out['unknown_inputs'] == ['x']
    assert out['answers']['in_danger'] is True
    model = tmp_path / 'm.npz'
    assert (
        main(['train', str(EXAMPLE), '--out', str(model), '--samples', '3000', '--epochs', '3'])
        == 0
    )
    capsys.readouterr()
    assert main(['decide', str(model), '{"screen": "map", "hp": 50}']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['best'] in RuleSet.load(EXAMPLE).actions and 0 < out['confidence'] <= 1


def test_cli_check_strict_fails_on_warnings(tmp_path, capsys):
    d = json.loads(EXAMPLE.read_text())
    d['rules'].append({'when': {'screen': 'battle', 'hp': '<10'}, 'then': 'heal'})
    p = tmp_path / 'r.json'
    p.write_text(json.dumps(d))
    assert main(['check', str(p), '--samples', '1000', '--strict']) == 1
    assert 'rule 8 (heal) is shadowed by rule 4' in capsys.readouterr().out


def test_public_api_and_version(capsys):
    assert rules2hef.RuleSet is RuleSet and callable(rules2hef.train) and callable(rules2hef.lint)
    with pytest.raises(SystemExit):
        main(['--version'])
    assert capsys.readouterr().out.strip() == f'rules2hef {rules2hef.__version__}'


def test_lint_on_real_states_from_traces(tmp_path, capsys):
    rs = small([{'when': {'a': True, 'b': True, 'c': 'y'}, 'then': 'q'}])
    p = tmp_path / 't.jsonl'
    p.write_text('{"state": {"a": true, "b": true, "c": "y"}, "action": "q"}\n' * 3)
    rep = lint(rs, states=[{'a': True, 'b': True, 'c': 'y'}] * 3)
    assert rep['real_states'] and rep['rules'][0]['won'] == 3 and rep['no_rule_share'] == 0
    spec = tmp_path / 'r.json'
    spec.write_text(
        json.dumps(
            {
                'inputs': {'flags': ['a', 'b'], 'categories': {'c': ['x', 'y']}},
                'actions': ['q', 'r'],
                'default': 'r',
                'rules': [{'when': {'a': True, 'b': True, 'c': 'y'}, 'then': 'q'}],
            }
        )
    )
    assert main(['check', str(spec), '--traces', str(p)]) == 0
    assert 'of 3 logged states' in capsys.readouterr().out
