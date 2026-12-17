"""Compile a trained decision MLP (model.npz from `rules2hef train`) to a Hailo HEF.

Runs where the Hailo Dataflow Compiler is installed (x86 Linux; the DFC is not part of this
project - get it from the Hailo Developer Zone). Input: model.npz with the dense weights
(w0.., b0..), real feature rows for the calibration ('calib') and held-out test rows
('check_x', 'check_y').

The dense layers become 1x1 convolutions on a 1x1 'image' with F channels - the same maths, and
the layer type every DFC version handles. After the compile the quantized emulator runs the test
rows; the build fails when its top-1 agreement with the float net is below --min-agree.

    python3 -m rules2hef.compile_hef --npz model.npz --hw-arch hailo10h --out model.hef
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def build_onnx(arrays, path):
    """ONNX graph: input [1, F, 1, 1] -> (Conv1x1 + Relu) ... -> Conv1x1 -> logits [1, A, 1, 1]."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    n = len([k for k in arrays if k.startswith('w')])
    f_in = arrays['w0'].shape[0]
    f_out = arrays[f'w{n - 1}'].shape[1]
    nodes, inits, prev = [], [], 'features'
    for i in range(n):
        w = arrays[f'w{i}'].T.reshape(arrays[f'w{i}'].shape[1], -1, 1, 1).astype(np.float32)
        inits += [
            numpy_helper.from_array(w, f'W{i}'),
            numpy_helper.from_array(arrays[f'b{i}'].astype(np.float32), f'B{i}'),
        ]
        out = 'logits' if i == n - 1 else f'h{i}'
        conv = f'c{i}' if i < n - 1 else out
        nodes.append(
            helper.make_node('Conv', [prev, f'W{i}', f'B{i}'], [conv], kernel_shape=[1, 1])
        )
        if i < n - 1:
            nodes.append(helper.make_node('Relu', [conv], [out]))
        prev = out
    graph = helper.make_graph(
        nodes,
        'rules2hef',
        [helper.make_tensor_value_info('features', TensorProto.FLOAT, [1, f_in, 1, 1])],
        [helper.make_tensor_value_info('logits', TensorProto.FLOAT, [1, f_out, 1, 1])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return f_in, f_out


def float_logits(arrays, x):
    n = len([k for k in arrays if k.startswith('w')])
    for i in range(n):
        x = x @ arrays[f'w{i}'] + arrays[f'b{i}']
        if i < n - 1:
            x = np.maximum(x, 0)
    return x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--hw-arch', default='hailo10h')
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-agree', type=float, default=0.95)
    a = ap.parse_args(argv)

    from hailo_sdk_client import ClientRunner, InferenceContext

    arrays = dict(np.load(a.npz))
    onnx_path = Path(a.out).with_suffix('.onnx')
    f_in, f_out = build_onnx(arrays, onnx_path)
    print(f'ONNX {onnx_path}: {f_in} features -> {f_out} outputs')

    runner = ClientRunner(hw_arch=a.hw_arch)
    runner.translate_onnx_model(
        str(onnx_path),
        'rules2hef',
        start_node_names=['features'],
        end_node_names=['logits'],
        net_input_shapes={'features': [1, f_in, 1, 1]},
    )
    calib = arrays['calib'].astype(np.float32).reshape(-1, 1, 1, f_in)  # NHWC
    runner.optimize(calib)
    print(f'optimized with {len(calib)} calibration rows')

    na = len(json.loads(str(arrays['meta']))['actions']) if 'meta' in arrays else f_out
    x = arrays['check_x'].astype(np.float32)
    y = arrays['check_y']
    zf = float_logits(arrays, x)
    ref = zf[:, :na].argmax(1)
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
        q = np.asarray(runner.infer(ctx, x.reshape(-1, 1, 1, f_in))).reshape(len(x), -1)
    agree = float((q[:, :na].argmax(1) == ref).mean())
    report = {
        'hw_arch': a.hw_arch,
        'rows': len(x),
        'float_top1': float((ref == y).mean()),
        'quantized_top1': float((q[:, :na].argmax(1) == y).mean()),
        'agreement': agree,
    }
    if f_out > na:  # yes/no question head: same sign as the float net
        report['question_agreement'] = float(((q[:, na:] > 0) == (zf[:, na:] > 0)).mean())
    print('CHECK ' + json.dumps(report))
    if agree < a.min_agree:
        print(f'quantized net agrees only {agree:.3f} < {a.min_agree} - no HEF')
        return 1

    hef = runner.compile()
    Path(a.out).write_bytes(hef)
    Path(a.out).with_suffix('.json').write_text(json.dumps(report, indent=1))
    print(f'HEF {a.out} ({len(hef)} bytes)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
