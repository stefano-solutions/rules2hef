import json
from pathlib import Path

import numpy as np
import pytest

from rules2hef.compile_hef import build_onnx, float_logits
from rules2hef.model import Encoder, save, train
from rules2hef.rules import RuleSet
from rules2hef.runtime import Decider

EXAMPLE = Path(__file__).resolve().parent.parent / 'examples' / 'ui_agent.json'


def test_rule_engine_priorities():
    rs = RuleSet.load(EXAMPLE)
    base = {'dialog_open': False, 'button_ok_visible': False, 'inventory_full': False}
    assert rs.decide({**base, 'screen': 'battle', 'hp': 10, 'energy': 0.9}) == 'heal'
    assert rs.decide({**base, 'screen': 'battle', 'hp': 80, 'energy': 0.9}) == 'charge'
    assert rs.decide({**base, 'screen': 'battle', 'hp': 80, 'energy': 0.1}) == 'attack'
    dialog = {**base, 'dialog_open': True, 'button_ok_visible': True}
    assert rs.decide({**dialog, 'screen': 'battle', 'hp': 10, 'energy': 0}) == 'tap_ok'
    assert rs.decide({**base, 'screen': 'menu', 'hp': 50, 'energy': 0}) == 'wait'


def test_validation_names_the_problem():
    d = json.loads(EXAMPLE.read_text())
    d['rules'].append({'when': {'screen': 'castle'}, 'then': 'wait'})
    with pytest.raises(ValueError, match='castle'):
        RuleSet.from_dict(d)


def test_train_save_decide(tmp_path):
    rs = RuleSet.load(EXAMPLE)
    enc, net, report, calib, check = train(rs, samples=20000, epochs=15, log=lambda _m: None)
    assert report['agree'] > 0.97
    assert report['question_acc'] > 0.97
    assert report['accepted_acc'] >= 0.98 and report['coverage'] > 0.8
    path = save(tmp_path / 'm.npz', rs, net, calib, check, report)
    dec = Decider(path)
    state = {
        'dialog_open': False,
        'button_ok_visible': False,
        'inventory_full': False,
        'screen': 'battle',
        'hp': 12,
        'energy': 0.2,
    }
    r = dec.decide(state)
    assert r.best == 'heal' and r.action == 'heal' and 0.5 < r.confidence <= 1.0
    assert r.answers == {'in_danger': True, 'can_charge': False, 'needs_cleanup': False}
    assert Encoder(rs).encode(state).shape == (enc.size,)
    # the saved model carries the full rule set (bench compares the HEF with it)
    assert dec.rules.rules == rs.rules and dec.rules.decide(state) == 'heal'


def test_onnx_matches_the_numpy_net(tmp_path):
    onnx = pytest.importorskip('onnx')
    rs = RuleSet.load(EXAMPLE)
    _e, net, report, calib, check = train(rs, samples=2000, epochs=2, log=lambda _m: None)
    arrays = dict(np.load(save(tmp_path / 'm.npz', rs, net, calib, check, report)))
    f_in, f_out = build_onnx(arrays, tmp_path / 'm.onnx')
    assert (f_in, f_out) == (calib.shape[1], len(rs.actions) + len(rs.questions))
    onnx.checker.check_model(str(tmp_path / 'm.onnx'))
    assert float_logits(arrays, check[0]).shape == (len(check[0]), f_out)


def test_calibration_helpers():
    from rules2hef.model import abstain_threshold, ece, fit_temperature, softmax

    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 3000)
    z = rng.standard_normal((3000, 4))
    z[np.arange(3000), y] += 1.0
    z *= 4.0  # overconfident logits
    t = fit_temperature(z, y)
    assert t > 1.5
    assert ece(softmax(z, t), y) < ece(softmax(z), y)
    thr = abstain_threshold(softmax(z, t), y, 0.95)
    p = softmax(z, t)
    keep = p.max(1) >= thr
    assert (p.argmax(1) == y)[keep].mean() >= 0.95


def test_abstain_returns_none(tmp_path):
    rs = RuleSet.load(EXAMPLE)
    _e, net, report, calib, check = train(rs, samples=3000, epochs=2, log=lambda _m: None)
    report['abstain_below'] = 1.01  # nothing is confident enough
    dec = Decider(save(tmp_path / 'm.npz', rs, net, calib, check, report))
    state = dict.fromkeys(rs.flags, False) | {'screen': 'map', 'hp': 50, 'energy': 0.1}
    r = dec.decide(state)
    assert r.action is None and r.best in rs.actions
    assert dec.decide(state, abstain=False).action == r.best


def test_sampler_covers_sparse_flag_states():
    rs = RuleSet.from_dict(
        {'inputs': {'flags': [f'f{i}' for i in range(24)]}, 'actions': ['a', 'b'], 'rules': []}
    )
    rng = np.random.default_rng(0)
    counts = [sum(Encoder(rs).sample(rng).values()) for _ in range(2000)]
    # "one button visible" states must be common, not ~1e-6 as with a fixed 0.5 per flag
    assert sum(c <= 2 for c in counts) > 100 and sum(c >= 20 for c in counts) > 100
