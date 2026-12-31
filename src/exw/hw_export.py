"""S0: inspect the flatbuffer, but take arithmetic and layer ordering from exw.golden."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from exw.golden import GoldenModel, _same_pad

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / 'results/bakeoff/CB12/model.tflite'
SIM = ROOT / 'fpga/sim'
TABLE = ROOT / 'fpga/docs/layer_table.md'
ASSET = ROOT / 'android/app/src/main/assets/model_int8.tflite'
COMPUTE = {'CONV_2D', 'DEPTHWISE_CONV_2D', 'AVERAGE_POOL_2D', 'RESHAPE', 'FULLY_CONNECTED'}
PLUMBING = {'SHAPE', 'STRIDED_SLICE', 'PACK'}
BYTE_LINES = np.array([f'{i:02x}\n'.encode() for i in range(256)], dtype='S3')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8')


def model_bytes(path):
    # No arbitrary input/scene loader: the phase only accepts exported model files under results.
    path = Path(path).absolute()
    check(path.is_relative_to(ROOT / 'results') and '..' not in path.parts
          and path.suffix == '.tflite' and path.resolve() == path, 'Expected local results/*.tflite')
    blob = path.read_bytes()
    if path == CONTROL:
        report = json.loads(path.with_name('report.json').read_text(encoding='utf-8'))
        check(report['model_sha256'] == sha(blob) and report['seed'] == 0
              and report['recipe'] == 'control' and report['train']['params'] == 49827
              and report['train']['momentum'] == 0.9, 'CB12 provenance mismatch')
    return blob


def reference(blob):
    import tensorflow as tf

    ref = tf.lite.Interpreter(model_content=blob, experimental_preserve_all_tensors=True,
                              experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    ref.allocate_tensors()
    return ref


def _geometry(operator, name, layer, inp, out):
    from tensorflow.lite.python import schema_py_generated as schema

    if name in {'RESHAPE', 'FULLY_CONNECTED'}:
        return None, None, 'N/A', [0] * 4
    types = {'CONV_2D': schema.Conv2DOptions, 'DEPTHWISE_CONV_2D': schema.DepthwiseConv2DOptions,
             'AVERAGE_POOL_2D': schema.Pool2DOptions}
    options = types[name]()
    raw = operator.BuiltinOptions()
    options.Init(raw.Bytes, raw.Pos)
    stride = [options.StrideH(), options.StrideW()]
    if name == 'AVERAGE_POOL_2D':
        kernel = [options.FilterHeight(), options.FilterWidth()]
        check(kernel == list(layer['hw']) and out[1:3] == [1, 1], 'Not global average pooling')
        check(options.FusedActivationFunction() == schema.ActivationFunctionType.NONE, 'Fused pool')
    else:
        kernel = list(layer['w'].shape[1:3])
        check(options.DilationHFactor() == options.DilationWFactor() == 1 and
              stride == [layer['stride']] * 2 and kernel[0] == kernel[1], 'Unsupported convolution')
        check(options.FusedActivationFunction() == schema.ActivationFunctionType.RELU6, 'Expected ReLU6')
        if name == 'DEPTHWISE_CONV_2D':
            check(options.DepthMultiplier() == 1, 'Depth multiplier must be one')
    mode = {schema.Padding.SAME: 'SAME', schema.Padding.VALID: 'VALID'}[options.Padding()]
    pads = []
    for n, k, s, dest in zip(inp[1:3], kernel, stride, out[1:3], strict=True):
        size, before, after = _same_pad(n, k, s)
        check(size == dest and (mode == 'SAME' or not (before or after)), 'Padding differs from golden')
        pads.extend([int(before), int(after)])
    return kernel, stride, mode, pads


def describe(blob, *, allow_small=False):
    from tensorflow.lite.python import schema_py_generated as schema

    fb = schema.Model.GetRootAsModel(blob, 0)
    check(fb.SubgraphsLength() == 1, 'Expected one subgraph')
    graph = fb.Subgraphs(0)
    ref = reference(blob)
    details = {t['index']: t for t in ref.get_tensor_details()}
    ops = ref._get_ops_details()
    unexpected = {o['op_name'] for o in ops} - COMPUTE - PLUMBING
    check(not unexpected, f'STOP: unsupported compute ops {unexpected}')
    check(len(ops) == graph.OperatorsLength(), 'Interpreter changed the graph')
    golden = GoldenModel(blob)
    check(golden.in_q == (1 / 128, 0), 'Input must be pixel - 128')
    check(len(ref.get_input_details()) == len(ref.get_output_details()) == 1, 'Non-linear graph')
    prev = ref.get_input_details()[0]['index']
    layers = []
    memories = {}
    for op_index, op in enumerate(ops):
        name = op['op_name']
        if name in PLUMBING:
            continue
        idx = len(layers)
        layer = golden.layers[idx]
        check(name == layer['op'] and op['inputs'][0] == prev, 'Golden layer order mismatch')
        src, dst = details[prev], details[op['outputs'][0]]
        prev = int(dst['index'])
        inp, out = src['shape'].tolist(), dst['shape'].tolist()
        check(src['dtype'] == dst['dtype'] == np.int8 and inp[0] == out[0] == 1, 'Expected batch-one INT8')
        si, zi = src['quantization']
        so, zo = dst['quantization']
        kernel, stride, mode, pads = _geometry(graph.Operators(op_index), name, layer, inp, out)
        tag = f'L{idx:02d}'
        spec = dict(id=tag, op=name, tensor=prev, input_shape=inp, output_shape=out,
                    kernel=kernel, stride=stride, padding=mode, pad_tblr=pads,
                    in_channels=inp[-1], out_channels=out[-1], input_scale=si, input_zp=zi,
                    output_scale=so, output_zp=zo, output_bytes=math.prod(out),
                    weight_bytes=0, bias_bytes=0, macs=0, files={})
        params = {}
        lo, hi = -128, 127
        if 'w' in layer:
            w, b = layer['w'], layer['b']
            wt = details[op['inputs'][1]]
            q = wt['quantization_parameters']
            axis = 3 if name == 'DEPTHWISE_CONV_2D' else 0
            check(wt['dtype'] == np.int8 and np.all(q['zero_points'] == 0)
                  and q['quantized_dimension'] == axis and len(q['scales']) == b.size == out[-1],
                  f'{tag}: expected symmetric per-output-channel weights')
            check(np.array_equal(ref.get_tensor(wt['index']), w), f'{tag}: weight mismatch')
            if op['inputs'][2] >= 0:
                raw_bias = ref.get_tensor(op['inputs'][2])
                check(raw_bias.dtype == np.int32 and np.array_equal(raw_bias, b), f'{tag}: bias mismatch')
            check((zi, zo) == (layer['z_in'], layer['z_out']), f'{tag}: activation zp mismatch')
            lo, hi = layer['lo'], layer['hi']
            fc = name == 'FULLY_CONNECTED'
            spec.update(weight_shape=list(w.shape), weight_scales=q['scales'].tolist(),
                        weight_zp=0, weight_axis=axis, weight_bytes=w.size, bias_bytes=4*b.size,
                        multiplier=layer['mult'].tolist(), shift=layer['shift'].tolist(),
                        rounding='single' if fc else 'double',
                        macs=w.size * math.prod(out[1:-1]))
            params.update(weights=w, bias=b, mult=layer['mult'], shift=layer['shift'])
        else:
            check((si, zi) == (so, zo), f'{tag}: golden requires identical activation quantization')
            spec['rounding'] = 'half-away' if name == 'AVERAGE_POOL_2D' else 'none'
        spec['clamp'] = [lo, hi]
        params['config'] = np.array([zi, zo, lo, hi], dtype=np.int32)
        for kind, array in params.items():
            filename = f'{kind}_{tag}.mem'
            spec['files'][kind] = filename
            memories[filename] = (array, 8 if kind == 'weights' else 32)
        layers.append(spec)
    expected = ['CONV_2D'] + ['DEPTHWISE_CONV_2D', 'CONV_2D']*4 + [
        'AVERAGE_POOL_2D', 'RESHAPE', 'FULLY_CONNECTED']
    check([s['op'] for s in layers] == expected and len(layers) == golden.n_layers and
          prev == ref.get_output_details()[0]['index'], 'Not the frozen TileCNN')
    check(layers[0]['input_shape'] == [1, 96, 96, 3] and layers[-1]['output_shape'] == [1, 3],
          'Unexpected model I/O')
    widths=[16,16,32,32,64,64,128,128,256,256,256,3]
    if allow_small:
        widths=[16,16,24,24,48,48,96,96,192,192,192,3]
    check([s['out_channels'] for s in layers] == widths, 'Wrong TileCNN width')
    check([s['kernel'][0] for s in layers[:10]] == [3,3,1,3,1,3,1,3,1,6] and
          [s['stride'][0] for s in layers[:9]] == [2,1,1,2,1,2,1,2,1], 'Wrong kernel or stride')
    return golden, ref, layers, memories


def encode_mem(values, bits):
    a = np.asarray(values).ravel()
    check(bits in (8, 32) and np.issubdtype(a.dtype, np.signedinteger), 'Expected signed words')
    bound = 1 << (bits-1)
    check(a.size and int(a.min()) >= -bound and int(a.max()) < bound, 'Signed word overflow')
    if bits == 8:
        return BYTE_LINES[a.astype(np.uint8)].tobytes()
    return ''.join(f'{int(v) & 0xffffffff:08x}\n' for v in a).encode('ascii')


def manifest(blob, layers, memories):
    files = {}
    for name, (a, bits) in memories.items():
        files[name] = dict(word_bits=bits, words=a.size, sha256=sha(encode_mem(a, bits)))
    return dict(schema='tilecnn-s0-v1', model_sha256=sha(blob), radix=16,
                encoding='ASCII lowercase two\'s complement, MS nibble first, one word per LF',
                endianness='text words; little-endian if serialized as binary words',
                layout='C row-major; activations NHWC; conv OHWI; depthwise 1HWO; FC OI',
                config_words=['input_zp', 'output_zp', 'clamp_min', 'clamp_max'],
                layer_order=[s['id'] for s in layers], layers=layers, files=files,
                totals={k: sum(s[k] for s in layers) for k in ('macs', 'weight_bytes', 'bias_bytes')},
                peak_output_bytes=max(s['output_bytes'] for s in layers))


def table(spec):
    def shape(dims):
        return 'x'.join(map(str, dims)) if dims else '-'

    rows = ['# TileCNN S0 layer table', '', 'Generated by `scripts/make_layer_table.py` from the '
            'TFLite flatbuffer and `exw.golden.GoldenModel`. Do not edit by hand.', '',
            f"Model SHA-256: `{spec['model_sha256']}`", '',
            'NHWC including batch. Pads = top/bottom/left/right. MACs include padded taps, '
            'exclude pooling additions and reshape. W/B/out are bytes.', '',
            '| ID | Op | Input | Output | K | S | Padding | Cin→Cout | MACs | W | B | Out |',
            '|---|---|---|---|---|---|---|---|---:|---:|---:|---:|']
    for s in spec['layers']:
        pad = '/'.join(map(str, s['pad_tblr']))
        rows.append(f"| {s['id']} | {s['op']} | {shape(s['input_shape'])} | {shape(s['output_shape'])} "
                    f"| {shape(s['kernel'])} | {shape(s['stride'])} | {s['padding']} {pad} "
                    f"| {s['in_channels']}→{s['out_channels']} | {s['macs']:,} | {s['weight_bytes']:,} "
                    f"| {s['bias_bytes']:,} | {s['output_bytes']:,} |")
    t = spec['totals']
    rows.extend(['', f"Total: **{t['macs']:,} MACs**, {t['weight_bytes']:,} weight bytes, "
                 f"{t['bias_bytes']:,} bias bytes. Peak output: {spec['peak_output_bytes']:,} bytes.",
                 '', '## Activation quantization', '',
                 '| ID | Input zp | Input scale | Output zp | Output scale | Clamp | Rounding |',
                 '|---|---:|---:|---:|---:|---|---|'])
    for s in spec['layers']:
        rows.append(f"| {s['id']} | {s['input_zp']} | {s['input_scale']} | {s['output_zp']} "
                    f"| {s['output_scale']} | {s['clamp']} | {s['rounding']} |")
    rows += ['', '## Per-output-channel parameters', '',
             'Symmetric INT8 weights (zp 0). M and signed shift are the actual golden integers. '
             'Pooling and reshape have no weight or requantization vectors.']
    for s in spec['layers']:
        if not s['weight_bytes']:
            continue
        rows += ['', f"### {s['id']} — {s['op']}", '', '| Channel | Weight scale | M | Shift |',
                 '|---:|---:|---:|---:|']
        for c, (scale, mult, shift) in enumerate(zip(s['weight_scales'], s['multiplier'],
                                                      s['shift'], strict=True)):
            rows.append(f'| {c} | {scale} | {mult} | {shift} |')
    return ('\n'.join(rows)+'\n').encode('utf-8')
