# rules2hef

[![ci](https://github.com/stefano-solutions/rules2hef/actions/workflows/ci.yml/badge.svg)](https://github.com/stefano-solutions/rules2hef/actions/workflows/ci.yml)

Turn a hand-written **JSON rule set** into a small **decision model** that runs on a
**Hailo** accelerator (Hailo-10H, Hailo-8, Hailo-8L) as a compiled HEF.

You write the rules once. rules2hef samples states, labels them with the rule engine, optionally
adds recorded decisions, trains a tiny MLP, compiles it with the Hailo Dataflow Compiler, and
checks the quantized model against the float model before it hands out the HEF.

```
rules.json ──► rule engine labels sampled states ──► MLP (numpy) ──► ONNX ──► Hailo DFC ──► model.hef
                     (+ optional traces.jsonl)                       1x1 convs   quantize + check
```

Why a model when you already have rules?

- The NPU makes the decision in one forward pass, next to the vision models that already run there.
- Recorded decisions (`--traces`) let the model learn cases the rules do not cover yet. This is how
  the idea started: a game bot learned its next action from logs of its own scripts. On a week of
  held-out logs the MLP picked the scripts' next action 78 % of the time, against 63 % for a state
  lookup table. The quantized hailo10h build agreed with the float net on 99.4 % of the test rows.
- The rule set stays the readable specification; the model is rebuilt from it.

It is a *System One* style classifier: it picks one of a fixed set of actions and generates no text.

## Rule sets

```json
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
```

- `flags`: booleans. `categories`: one value out of a list. `numbers`: a value in `[min, max]`.
- A condition is an exact value, a list of category values, or a number test:
  `"<30"`, `">=0.5"`, `"10..20"`.
- The matching rule with the highest `priority` wins (ties: the earlier rule); no match gives
  `default`.
- A state may leave inputs out: a missing flag is false, a missing category matches nothing,
  a missing number is the minimum of its range.
- Rules may carry a `"note"`. Unknown keys in rules and inputs are errors (typos); other
  top-level keys are free for your own data.
- Full example: [examples/ui_agent.json](examples/ui_agent.json).

### Lint and explain

`rules2hef check` validates the rule set and looks for rules that can never decide anything:

- a rule *shadowed* by another rule whose conditions are a subset of its own and which wins the
  tie (exact, static check);
- on sampled states: rules that never match or never win, actions no state reaches, questions
  that are always true or false.

```bash
rules2hef check rules.json --strict        # exit 1 on warnings (CI); --json for the full report
rules2hef explain rules.json '{"screen": "battle", "hp": 10}'
# {"action": "heal", "rule": 2, "when": {...}, "matching_rules": [2, 4], "unknown_inputs": [], ...}
```

## Confidence, abstaining and yes/no questions

- **Calibrated confidence.** After training, a softmax temperature is fitted on held-out states,
  so a confidence of 0.9 means "right about 9 times out of 10".
- **Abstain.** From the same held-out states rules2hef picks the lowest confidence at which the
  accepted decisions still reach `--target-acc` (default 0.99). Below it, `decide()` returns
  `action=None` and your code falls back to the rule engine (or a safe default). The idea of
  calibrated choices comes from [Von](https://github.com/wfzyx/von).
- **Yes/no questions.** Optional named conditions next to the rules, answered by a second
  (sigmoid) head of the same network on the same chip:

```json
"questions": {"in_danger": {"screen": "battle", "hp": "<20"}, "can_charge": {"energy": ">=0.8"}}
```

## Usage

```bash
pip install -e .                       # numpy only; onnx is needed for the compile step

rules2hef check examples/ui_agent.json
rules2hef train examples/ui_agent.json --out model.npz            # + --traces decisions.jsonl
rules2hef decide model.npz '{"screen": "battle", "hp": 20, "dialog_open": false}'
# {"action": "heal", "best": "heal", "confidence": 0.99, "answers": {"in_danger": false, ...}}

# on the x86 machine with the Hailo Dataflow Compiler installed:
python3 -m rules2hef.compile_hef --npz model.npz --hw-arch hailo10h --out model.hef

# on the device (HailoRT + hailo_platform):
rules2hef decide model.npz '{"screen": "battle", "hp": 20}' --hef model.hef
```

Traces are JSON lines: `{"state": {...}, "action": "heal"}`. Lines with an action that is not in
the rule set are skipped and counted.

### Python API

```python
from rules2hef import Decider, RuleSet, lint, save, train

rs = RuleSet.load('rules.json')
assert not lint(rs)['warnings']
enc, net, report, calib, check = train(rs, samples=50000)
save('model.npz', rs, net, calib, check, report)

d = Decider('model.npz')                # Decider('model.npz', hef='model.hef') on the device
state = {'screen': 'battle', 'hp': 20}
r = d.decide(state)
action = r.action or rs.decide(state)   # None = abstained: fall back to the rule engine
d.close()
```

### End to end in two commands

```bash
# on your workstation: check + train + compile on the DFC host (ssh/rsync, key auth), per target
rules2hef e2e examples/ui_agent.json --dfc-host user@dfc-host \
    --hw-arch hailo10h --hw-arch hailo8l \
    --dfc-python 'hailo10h=$HOME/dfc5/bin/python,hailo8l=$HOME/dfc3/bin/python'

# on the device with the Hailo chip: latency, HEF vs CPU net, HEF vs the rule engine
rules2hef bench e2e_out/model.npz e2e_out/model_hailo10h.hef
```

The Hailo-10H needs Dataflow Compiler 5.x; Hailo-8/8L need DFC 3.x, hence one Python per target.

### Validated end to end (examples/ui_agent.json)

50 000 sampled states, 9 features, 8 actions, 3 questions; Raspberry Pi 5 + Hailo-10H with
HailoRT 5.5. The model was compiled with DFC 5.3 for hailo10h and DFC 3.x for hailo8l.

| step | result |
|---|---|
| train (numpy, Pi 5 CPU) | 6 s; held-out agreement with the rules 99.64 %, questions 99.67 % |
| calibration | temperature 0.79, ECE 0.0027 -> 0.0022, abstain below 0.445, coverage 100 % |
| compile hailo10h (23 s) | quantized vs float 99.95 %, questions 99.77 %, HEF 94 kB |
| compile hailo8l (19 s) | quantized vs float 99.95 %, questions 99.77 %, HEF 267 kB |
| on the Hailo-10H | open 0.11 s, **0.7 ms per decision**, 500/500 equal to the CPU net |
| HEF vs the rule engine (2000 fresh states) | **99.95 %** actions, 99.78 % questions |

The hailo8l HEF compiles and passes the emulator check; it has not been run on a Hailo-8L yet.

## How the compile works

- The dense layers are written as 1x1 convolutions over a 1x1 "image" with F channels. The maths
  is the same, and every Dataflow Compiler version supports the layer type.
- The DFC quantizes with 1024 real feature rows from training.
- The SDK emulator then runs 2000 held-out rows. No HEF is written if the quantized model agrees
  with the float model on fewer than 95 % of them (`--min-agree`).
- Input stays float32 on the device; HailoRT quantizes on the host side.
- On the device, rules2hef uses the HailoRT InferModel API (the Hailo-10H does not implement the
  older configure/vstreams path) with a round-robin scheduled VDevice, so other processes can
  share the chip.

The Hailo Dataflow Compiler and HailoRT are not part of this project; get them from the
[Hailo Developer Zone](https://hailo.ai/developer-zone/). Check the DFC licence before you share
compiled HEFs or benchmark numbers.

## Related projects

- [wfzyx/von](https://github.com/wfzyx/von) - open-source *System One* decision model
  (ModernBERT encoder, choice/score heads). The thread below reports a port of it to the Hailo-10H.
- [Decision Model on Hailo H10?](https://community.hailo.ai/t/decision-model-on-hailo-h10/19859) -
  Hailo community thread about decision models on the Hailo-10H.
- [lawik/bodge_hailo](https://github.com/lawik/bodge_hailo) - Elixir NIF for Hailo-8/10H with
  vision, LLM and speech-to-text.
- [vittoriabitton/nx_hailo](https://github.com/vittoriabitton/nx_hailo) - run neural networks on a
  Hailo accelerator from Elixir (upstream of bodge_hailo).
- [Nerves](https://nerves-project.org) - embedded framework for shipping products with Elixir.
- [hailo-ai/hailort](https://github.com/hailo-ai/hailort) - Hailo runtime library and Python API.
- [hailo-ai/hailo_model_zoo](https://github.com/hailo-ai/hailo_model_zoo) - pre-trained models and
  compile recipes.

## Using the HEF from Elixir / Nerves

The HEF is an ordinary single-input, single-output network: input `[1, 1, F]` float32 features in
the order of `rules2hef.model.Encoder`, output `[1, 1, A + Q]` logits (actions, then questions).
[nx_hailo](https://github.com/vittoriabitton/nx_hailo) and
[bodge_hailo](https://github.com/lawik/bodge_hailo) can load it like any other HEF; port the
encoder (a few lines) and the softmax/temperature to Elixir.

## Limits

- Fixed inputs and actions: change the rule set, then retrain and recompile.
- The model imitates the rules (and traces). It does not reason beyond them; keep the rule engine
  as the reference and compare in shadow mode before you trust the model.
- Status 0.3.0: see *Validated end to end* above and [CHANGELOG.md](CHANGELOG.md).
- English README, MIT licence.
