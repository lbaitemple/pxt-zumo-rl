#!/usr/bin/env python3
"""Convert V6 Zumo actor NPZ (W0,b0,W1,b1,W2,b2) to packed PXT TypeScript."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

Q = 1 << 14
BOUND = (1 << 29) - 1  # conservatively inside PXT tagged integer and int32 limits
MAX_HIDDEN = 32
LUT = [round(math.tanh(i / 32) * Q) for i in range(257)]
NTEST = 8
ORDER = ["floor_left", "floor_center", "floor_right", "ir_left",
         "ir_front", "ir_right", "estimated_left_track_speed",
         "estimated_right_track_speed", "previous_left_command",
         "previous_right_command"]


def fixture():
    # Deterministic non-trained fixture; deliberately blocked from motor arming.
    rng = np.random.default_rng(2612)
    dims = (10, 8, 8, 2)
    return {k: v for i,(a,b) in enumerate(zip(dims,dims[1:]))
            for k,v in [(f"W{i}", rng.normal(0, .35, (a,b)).astype(np.float32)),
                        (f"b{i}", rng.normal(0, .15, b).astype(np.float32))]}


def load(path):
    # No pickle/object loading. Validate shapes before allocating embedded model.
    with np.load(path, allow_pickle=False) as z:
        p = {k: np.asarray(z[k], dtype=np.float64)
             for i in range(3) for k in (f"W{i}", f"b{i}")}
    return p


def validate(p):
    ws = [p[f"W{i}"] for i in range(3)]
    if any(w.ndim != 2 for w in ws):
        raise ValueError("W0, W1, W2 must be rank-2 input-major matrices")
    n, h1 = ws[0].shape
    a, h2 = ws[1].shape
    b, out = ws[2].shape
    if not 1 <= n <= 16 or not (1 <= h1 <= MAX_HIDDEN and 1 <= h2 <= MAX_HIDDEN) or a != h1 or b != h2 or out != 2:
        raise ValueError("Expected 1–16 inputs, two hidden layers 1..32, and 2 outputs")
    for i,w in enumerate(ws):
        if p[f"b{i}"].shape != (w.shape[1],):
            raise ValueError(f"b{i} shape does not match W{i}")
        if not np.isfinite(w).all() or not np.isfinite(p[f"b{i}"]).all():
            raise ValueError("Non-finite parameters")
    return (n,h1,h2,2)


def quantize(w, b):
    # Choose the highest shift with all 16-bit weights and safe accumulator
    # bounds for any legal Q14 activation; bias is stored in accumulator units.
    for shift in range(14, -1, -1):
        wf = np.rint(w * (1 << shift))
        bf = np.rint(b * Q * (1 << shift))
        if np.max(np.abs(wf)) > 32767 or np.max(np.abs(bf)) > BOUND:
            continue
        wi = wf.astype(np.int64)
        bi = bf.astype(np.int64)
        bound = np.abs(bi) + Q * np.abs(wi).sum(axis=0)
        if np.max(bound) <= BOUND:
            return shift, wi, bi, int(np.max(bound))
    raise ValueError("Cannot represent layer safely; retrain/regularize model")


def pack(qs):
    payload = bytearray()
    for _,w,b,_ in qs:
        for j in range(w.shape[1]):
            payload += struct.pack("<i", int(b[j]))
            payload += struct.pack("<" + "h"*w.shape[0], *map(int,w[:,j]))
    return bytes(payload)


def rounded_shift(x, s):
    if s == 0:
        return x
    return np.sign(x) * ((np.abs(x) + (1 << (s-1))) >> s)


def activation(x):
    a = np.minimum(np.abs(x), 8*Q)
    idx = a >> 9
    frac = a & 511
    table = np.asarray(LUT, dtype=np.int64)
    lo = table[idx]
    hi = table[np.minimum(idx+1, 256)]
    return np.sign(x) * (lo + ((hi-lo)*frac + 256 >> 9))


def fixed_inference(qs, xq):
    a = xq.astype(np.int64)
    for s,w,b,_ in qs:
        acc = a @ w + b
        assert np.abs(acc).max() <= BOUND
        a = activation(rounded_shift(acc,s))
    return a


def float_inference(p, x):
    x = np.asarray(x, dtype=np.float32)
    for i in range(3):
        x = np.tanh(x @ np.asarray(p[f"W{i}"],dtype=np.float32) +
                    np.asarray(p[f"b{i}"],dtype=np.float32))
    return x


def hextemplate(data):
    h = data.hex()
    return "hex`\n" + "\n".join("        "+h[i:i+96] for i in range(0,len(h),96)) + "\n    `"


def unsigned_input(n, i):
    if n in (6, 10):
        return i < 6
    if n in (7, 8):
        return i < 5 or (n == 8 and i == 7)
    return False

def observation_order(n):
    if n in (6, 10):
        return ORDER[:n]
    if n in (7, 8):
        return (["floor_far_left", "floor_left", "floor_center", "floor_right", "floor_far_right",
                 "accel_x", "accel_y"] + (["ultrasonic_proximity"] if n == 8 else []))
    return [f"input_{i}" for i in range(n)]

def crc16(data):
    crc = 65535
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ (4129 if crc & 32768 else 0)) & 65535
    return crc

def export(p, out, name, allow_drive=False, tolerance=.01, runtime_out=None):
    dims = validate(p)
    n,h1,h2,_ = dims
    qs = [quantize(p[f"W{i}"], p[f"b{i}"]) for i in range(3)]
    packed = pack(qs)
    rng = np.random.default_rng(123)
    x = rng.uniform(0, 1, (4096,n))
    for i in range(n):
        if not unsigned_input(n, i):
            x[:, i] = rng.uniform(-1, 1, len(x))
    # Include corner cases and all-zero. Start with the 8 self-test vectors.
    x[0] = 0
    x[1] = 1
    x[2] = [0 if unsigned_input(n,i) else -1 for i in range(n)]
    x[3] = [1 if unsigned_input(n,i) else -1 for i in range(n)]
    x[4] = [0 if i % 2 == 0 else 1 for i in range(n)]
    # Convert exactly as device's Math.round for live normalized inputs.
    xq = np.floor(x*Q + .5).astype(np.int64)
    yq = fixed_inference(qs,xq)
    y_float = float_inference(p,x)
    errors = np.abs(yq/Q-y_float)
    err = float(np.max(errors))
    if err > tolerance:
        raise ValueError(f"Quantization max sampled error {err:.6f} > {tolerance}; not exported")
    testdata = np.concatenate([xq[:NTEST],yq[:NTEST]],axis=1).astype("<i2").tobytes()
    if runtime_out is not None:
        packet = bytes([90,82,76,49,n,h1,h2,*(q[0] for q in qs),int(allow_drive),NTEST]) + packed + testdata
        Path(runtime_out).write_bytes(packet + struct.pack("<H",crc16(packet)))
    table = struct.pack("<"+"h"*len(LUT),*LUT)
    content = f"""// AUTO-GENERATED by tools/export_makecode.py. Do not edit weights by hand.
// Model: {name.replace(chr(10),' ').replace(chr(13),' ')}
// SHA256 packed policy: {hashlib.sha256(packed).hexdigest()}
// A fixture is NEVER allowed to drive motors. Train and validate your own policy.
namespace zumoRLModel {{
    export const inputs = {n};
    export const hidden1 = {h1};
    export const hidden2 = {h2};
    export const shift0 = {qs[0][0]};
    export const shift1 = {qs[1][0]};
    export const shift2 = {qs[2][0]};
    export const canDrive = {str(allow_drive).lower()};
    export const tests = {NTEST};
    // Each neuron: little-endian int32 bias, then int16 weights, input-major converted to output rows.
    export const data = {hextemplate(packed)};
    export const tanhTable = {hextemplate(table)};
    // Each test record: input Q14 values then 2 expected output Q14 values.
    export const vectors = {hextemplate(testdata)};
}}
"""
    static_bytes = len(packed)+len(table)+len(testdata)
    scratch = 2*sum(dims)
    report = dict(model=name, dimensions=list(dims), drive_enabled=allow_drive,
        packed_policy_bytes=len(packed), original_float32_parameter_bytes=sum(p[k].size for i in range(3) for k in (f"W{i}",f"b{i}"))*4,
        tanh_lut_bytes=len(table), self_test_bytes=len(testdata),
        static_payload_bytes=static_bytes, mutable_activation_payload_bytes=scratch,
        worst_case_payload_if_static_copied_to_ram=static_bytes+scratch,
        shift_bits=[q[0] for q in qs], max_accumulator_by_layer=[q[3] for q in qs],
        accumulator_limit=BOUND, float_comparison_vectors=len(x),
        max_absolute_output_error=err, mean_absolute_output_error=float(errors.mean()),
        observation_order=observation_order(n), action_order=["left_motor","right_motor"],
        policy_sha256=hashlib.sha256(packed).hexdigest(),
        caveat="Payload bytes only; not measured total PXT flash/RAM. Quantization validation is sampled, not a win-rate or physical test.")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(content)
    out.with_name("rl_model_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint",type=Path,help="tested_actor.npz, best.npz, or other V6 actor")
    src.add_argument("--demo",action="store_true",help="Generate a non-trained, motor-disabled test fixture")
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"rlWeights.ts")
    ap.add_argument("--enable-drive",action="store_true",help="Opt in to motor arming for a real, independently validated checkpoint")
    ap.add_argument("--max-error",type=float,default=.01,help="Max sampled absolute output error (0 < T <= .02)")
    args=ap.parse_args()
    if args.demo and args.enable_drive:
        ap.error("The demo is not a trained policy and cannot enable drive")
    if not math.isfinite(args.max_error) or not (0 < args.max_error <= .02):
        ap.error("--max-error must be in (0, .02]")
    if args.out.name != "rlWeights.ts":
        ap.error("Output must be named rlWeights.ts")
    try:
        export(fixture() if args.demo else load(args.checkpoint),args.out,
               "deterministic synthetic fixture (not trained)" if args.demo else args.checkpoint.name,
               args.enable_drive,args.max_error)
    except (ValueError,KeyError,OSError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
