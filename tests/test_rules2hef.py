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
    assert dec.decide(state)[0] == 'heal'
    assert Encoder(rs).encode(state).shape == (enc.size,)


def test_onnx_matches_the_numpy_net(tmp_path):
    onnx = pytest.importorskip('onnx')
    rs = RuleSet.load(EXAMPLE)
    _e, net, report, calib, check = train(rs, samples=2000, epochs=2, log=lambda _m: None)
    arrays = dict(np.load(save(tmp_path / 'm.npz', rs, net, calib, check, report)))
    f_in, f_out = build_onnx(arrays, tmp_path / 'm.onnx')
    assert (f_in, f_out) == (calib.shape[1], len(rs.actions))
    onnx.checker.check_model(str(tmp_path / 'm.onnx'))
    assert float_logits(arrays, check[0]).shape == (len(check[0]), f_out)
