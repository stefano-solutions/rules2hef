"""End-to-end pipeline: rule set -> model.npz -> HEF on a DFC host -> device benchmark -> report.

    rules2hef e2e rules.json --dfc-host user@host --hw-arch hailo10h [--hw-arch hailo8l]
                  [--dfc-python '$HOME/venv/bin/python'] [--workdir e2e_out]
    rules2hef bench model.npz model.hef [--rows 500] [--states 2000]

e2e runs check, train and the remote compile (rsync + ssh to the machine with the Hailo Dataflow
Compiler) for each --hw-arch and writes e2e_report.json. `bench` runs on the device with the
Hailo chip: it opens the HEF, measures the latency and compares the HEF with the CPU net on the
held-out rows and with the rule engine itself on fresh random states.
"""

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .model import Encoder, save, train
from .rules import RuleSet

PACKAGE = Path(__file__).resolve().parent


def _run(cmd, timeout):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if r.returncode != 0:
        raise RuntimeError(f'{cmd[0]} failed ({r.returncode}): {(r.stderr or r.stdout)[-800:]}')
    return r.stdout


def remote_compile(npz, host, hw_arch, workdir, dfc_python='python3', remote_dir='rules2hef_e2e'):
    """Compile npz on `host` (ssh/rsync, key auth) -> (local hef path, compile report)."""
    ssh = ['ssh', '-o', 'BatchMode=yes', host]
    _run([*ssh, f'mkdir -p {remote_dir}'], 60)
    _run(
        [
            'rsync',
            '-a',
            '--delete',
            '--exclude',
            '__pycache__',
            str(PACKAGE),
            f'{host}:{remote_dir}/',
        ],
        300,
    )
    _run(['rsync', '-a', str(npz), f'{host}:{remote_dir}/model.npz'], 300)
    out = f'model_{hw_arch}.hef'
    cmd = (
        f'cd {remote_dir} && {dfc_python} -m rules2hef.compile_hef --npz model.npz '
        f'--hw-arch {hw_arch} --out {out}'
    )
    log = _run([*ssh, cmd], 3 * 3600)
    check = next((json.loads(z[6:]) for z in log.splitlines() if z.startswith('CHECK ')), None)
    if not any(z.startswith('HEF ') for z in log.splitlines()):
        raise RuntimeError(f'no HEF for {hw_arch}: {check}')
    workdir = Path(workdir)
    _run(['rsync', '-a', f'{host}:{remote_dir}/{out}', str(workdir / out)], 300)
    return workdir / out, check


def python_for(spec, arch):
    """'python3' for every target, or 'hailo10h=/a/python,hailo8l=/b/python[,default]'."""
    default, per = 'python3', {}
    for part in str(spec).split(','):
        if '=' in part:
            k, v = part.split('=', 1)
            per[k.strip()] = v.strip()
        elif part.strip():
            default = part.strip()
    return per.get(arch, default)


def e2e(
    rules_path, hosts_arch, dfc_host, workdir='e2e_out', dfc_python='python3', log=print, **kw
):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rs = RuleSet.load(rules_path)
    log(
        f'check: {rs.name}, {len(rs.rules)} rules, {len(rs.actions)} actions, '
        f'{len(rs.questions)} questions'
    )
    t0 = time.time()
    _enc, net, report, calib, check = train(rs, log=lambda _m: None, **kw)
    npz = save(workdir / 'model.npz', rs, net, calib, check, report)
    log(f'train ({time.time() - t0:.0f} s): ' + json.dumps(report))
    result = {'rules': str(rules_path), 'train': report, 'compile': {}}
    for arch in hosts_arch:
        t0 = time.time()
        hef, chk = remote_compile(npz, dfc_host, arch, workdir, python_for(dfc_python, arch))
        chk['seconds'] = round(time.time() - t0)
        chk['hef_bytes'] = hef.stat().st_size
        result['compile'][arch] = chk
        log(f'compile {arch}: ' + json.dumps(chk))
    (workdir / 'e2e_report.json').write_text(json.dumps(result, indent=1))
    return result


def bench(npz, hef, rows=500, states=2000, seed=123, log=print):
    """Run on the device: HEF vs CPU net (held-out rows) and HEF vs rule engine (fresh states)."""
    from .runtime import Decider

    cpu = Decider(npz)
    t0 = time.time()
    hw = Decider(npz, hef=hef)
    opened = time.time() - t0
    try:
        d = np.load(npz)
        x = d['check_x'][:rows]
        na = len(cpu.rules.actions)
        t0 = time.time()
        zh = hw.logits(x)
        per = (time.time() - t0) / len(x)
        zc = cpu.logits(x)
        rng = np.random.default_rng(seed)
        enc = Encoder(cpu.rules)
        hits = taken = taken_hits = q_hits = q_total = 0
        for _ in range(states):
            s = enc.sample(rng)
            r = hw.decide(s)
            truth = cpu.rules.decide(s)
            hits += r.best == truth
            if r.action is not None:
                taken += 1
                taken_hits += r.action == truth
            want = cpu.rules.answers(s)
            q_hits += sum(r.answers[q] == w for q, w in zip(cpu.rules.questions, want))
            q_total += len(want)
        result = {
            'open_s': round(opened, 3),
            'ms_per_decision': round(per * 1000, 3),
            'hef_vs_cpu_top1': float((zh[:, :na].argmax(1) == zc[:, :na].argmax(1)).mean()),
            'states': states,
            'hef_vs_rules_top1': round(hits / states, 4),
            'coverage': round(taken / states, 4),
            'accepted_vs_rules': round(taken_hits / taken, 4) if taken else None,
        }
        if q_total:
            result['questions_vs_rules'] = round(q_hits / q_total, 4)
    finally:
        hw.close()
    log('bench: ' + json.dumps(result))
    return result
