# Changelog

## unreleased

- `rules2hef check --traces log.jsonl` lints on logged states instead of sampled ones.
- GitHub Actions CI (Python 3.10 / 3.12 / 3.13); requires Python 3.10+ (3.9 is no longer tested).

## 0.3.0

- `rules2hef check` lints the rule set: rules shadowed by a rule that always matches first
  (exact, static), rules that never match or never win on sampled states, actions no state
  reaches and questions that are always true or false. `--strict` exits 1 on warnings, `--json`
  prints the full report.
- `rules2hef explain rules.json STATE`: which rule decides a state, all matching rules, the
  question answers and unknown inputs.
- Stricter validation: unknown keys in rules and inputs (typos such as `"When"`), non-boolean
  flag conditions, duplicate actions or category values, empty number ranges and non-numeric
  priorities are errors. Other top-level keys stay free for application data.
- Missing inputs in a state use the encoder defaults (flag false, no category, number minimum)
  in the rule engine too, so the engine and the model see the same state.
- `load_traces` reports skipped lines (`.skipped`) and has `strict=True`.
- Public API in `rules2hef` (`RuleSet`, `train`, `save`, `Decider`, `lint`, ...), `--version`.
- Tests for every condition type, validation error, lint check and CLI command (40 tests).

## 0.2.1

- The state sampler draws the share of true flags per state, so sparse states ("one button
  visible") are trained. A 21-flag rule set went from 85 % to 100 % HEF agreement on real states.

## 0.2.0

- Calibrated confidence (temperature), abstain threshold, yes/no question head.
- `rules2hef e2e` (remote DFC compile per target) and `rules2hef bench` (on the device).

## 0.1.0

- JSON rule set -> numpy MLP -> ONNX (1x1 convolutions) -> Hailo DFC -> HEF, with a quantized
  vs float check before the HEF is written.
