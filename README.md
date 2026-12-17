# rules2hef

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
- Full example: [examples/ui_agent.json](examples/ui_agent.json).

## Usage

```bash
pip install -e .                       # numpy only; onnx is needed for the compile step

rules2hef check examples/ui_agent.json
rules2hef train examples/ui_agent.json --out model.npz            # + --traces decisions.jsonl
rules2hef decide model.npz '{"screen": "battle", "hp": 20, "dialog_open": false}'

# on the x86 machine with the Hailo Dataflow Compiler installed:
python3 -m rules2hef.compile_hef --npz model.npz --hw-arch hailo10h --out model.hef

# on the device (HailoRT + hailo_platform):
rules2hef decide model.npz '{"screen": "battle", "hp": 20}' --hef model.hef
```

Traces are JSON lines: `{"state": {...}, "action": "heal"}`.

Example run (`examples/ui_agent.json`, 50 000 samples, 9 features, 8 actions):

| step | result |
|---|---|
| MLP vs. rules, held out | 99.7 % agreement |
| hailo10h quantized vs. float | 99.95 % agreement, top-1 99.6 % |
| HEF size | 94 kB |
| on the Hailo-10H (Pi 5) | 0.96 ms per decision, 500/500 equal to the CPU net |

## How the compile works

- The dense layers are written as 1x1 convolutions over a 1x1 "image" with F channels. The maths
  is the same, and every Dataflow Compiler version supports the layer type.
- The DFC quantizes with 1024 real feature rows from training.
- The SDK emulator then runs 2000 held-out rows. No HEF is written if the quantized model agrees
  with the float model on fewer than 95 % of them (`--min-agree`).
- Input stays float32 on the device; HailoRT quantizes on the host side.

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

## Limits

- Fixed inputs and actions: change the rule set, then retrain and recompile.
- The model imitates the rules (and traces). It does not reason beyond them; keep the rule engine
  as the reference and compare in shadow mode before you trust the model.
- Status 0.1.1: tested end to end on a Raspberry Pi 5 with a Hailo-10H (HailoRT 5.5): the
  example HEF opened in 0.13 s, took 0.96 ms per decision and matched the CPU net on 500 of 500
  held-out rows. Hailo-8/8L builds are not tested yet.
- English README, MIT licence.
