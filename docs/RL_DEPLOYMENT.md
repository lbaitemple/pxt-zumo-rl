# Deploying a PPO actor on the Zumo SAMD21

> **Historical v0.1 documentation/firmware.** For the new v0.2 paste workflow, see [the repository README](../README.md). Earlier native builds do not validate the new source.
**Experimental v0.1.0 • MakeCode Maker v0.15.70 • SparkFun SAMD21 Dev Breakout**

## Start here

This is a standalone overlay of the existing `lbaitemple/pxt-samd21-zumo`
extension, based on master snapshot `00c72f932a33e34c8321f43c87ad64ae40c95198`.
No GitHub branch or repository was changed. All active upstream source modules
are included. The old unused `QTR.ts` and `qtr.ts` are archived as two differently
named text files under `legacy/`, because their case-only filenames collide on
default Mac filesystems. Neither is listed in the MakeCode manifest.

1. Unzip, then open this folder, which contains `pxt.json`.
2. Create an experimental branch (e.g. `rl-actor`) in your existing GitHub repo.
   Overlay the contents of this package onto that branch, keeping the repository's
   original `.github/` workflow and unspecified files. Don't merge to master yet.
3. Open [MakeCode Maker](https://maker.makecode.com/) and choose **SparkFun SAMD21
   Dev Breakout**. Import the extension from your experimental GitHub branch
   (or pin the package dependency to `github:lbaitemple/pxt-samd21-zumo#rl-actor`).
   Alternatively import the repository as a MakeCode project and select the branch.
4. In Blocks, open **Zumo → Reinforcement Learning**, or in JavaScript use
   `zumo.rlInitialize()`. Functions are annotated as custom blocks.
5. First use the **inference-only** example, or the bundled motor-disabled
   serial diagnostic UF2 for the specified board. Lift tracks and disconnect
   motor power during diagnostics. The shipped model is a synthetic fixture,
   not a trained competition policy. It is permanently disabled for motor arming.
6. Export YOUR independently tested actor from the V6 training lab (NPZ); rebuild
   the extension with the new `rlWeights.ts`. Run all diagnostics again.

## What changed

| File | Purpose |
|---|---|
| rlWeights.ts | Generated packed coefficients, lookup table, self-test vectors |
| rlActor.ts | Integer Q14 inference, static shape/bound verification, one reusable buffer |
| rlController.ts | Blocks, RAM/timing diagnostics, optional guarded drive adapter |
| QTRSensor.ts | Fix batch-extrema reset, line-loss divide-by-zero, add nonallocating RL read |
| pxt.json | Register RL modules, version 0.1.0 |
| tools/export_makecode.py | Convert V6 input-major W0,W1,W2,b0,b1,b2 NPZ |
| tests/verify.py | Host tests of actual TS inference/guard with mock hardware |
| tests/native_build.py | Reproducible native PXT flash-size matrix (compile only) |
| examples/ | Motor-disabled diagnostics, commented drive template |
| firmware/ | Serial-only motor-disabled synthetic fixture diagnostic |

No motor mappings, existing motor PWM behavior, or IMU APIs were changed.
No online PPO training, critic, optimizer, tensor library, dynamic model import,
or Wi-Fi connection runs on the microcontroller.

## Memory design and verified flash build

ATSAMD21G18: 256 KiB flash (262,144 bytes), 32 KiB SRAM (32,768 bytes).
The MakeCode runtime, code, stack/fibers, sensor and OLED libraries also consume memory.

The actor uses signed int16 weights, signed int32 accumulator-scaled biases,
Q14 signed activations, and a 257-entry tanh lookup table with linear
interpolation. Per-layer power-of-two scales are selected by the exporter.
Every neuron is checked against a conservative 2^29-1 worst-case accumulator
bound for all legal Q14 inputs; invalid, nonfinite, oversized and incompatible
models are rejected. The firmware repeats the shape and bound checks before
inference. No precision-dependent float exponential is computed in the
forward pass. Coefficients, tanh LUT and self-test records are compiled
as hex buffers; activations use a single mutable Buffer of exact required size.
No actor buffer/array is created in each forward pass. The control adapter
uses a reusable five-element QTR array.

| 10-input topology | Raw FP32 parameters | Packed weight/bias payload | All static payload (incl LUT + vectors) | Mutable activation payload | Native compiler flash free* |
|---|---:|---:|---:|---:|---:|
| 10-4-4-2 | 296 B | 168 B | 874 B | 40 B | 55,380 B |
| 10-8-8-2 | 712 B | 392 B | 1,098 B | 56 B | 54,916 B |
| 10-16-16-2 | 1,928 B | 1,032 B | 1,738 B | 88 B | 53,620 B |
| 10-16-32-2 | 3,144 B | 1,672 B | 2,378 B | 120 B | 52,336 B |
| 10-32-32-2 | 5,896 B | 3,080 B | 3,786 B | 152 B | 49,556 B |

*Actual native MakeCode Maker 0.15.70 compiler link results with RL motor
control and watchdog, QTR initialization, OLED and IMU code linked.
See `docs/native-build-results.json`; also compiled 6-8-8-2 (55,160 B free).
The largest model's static payload plus activation bytes is under 4 KiB even
if all static actor buffers were copied into RAM. Actual object headers,
globals, stack, native allocations, sensors, and program text are not included
in these payload figures. The UF2 **container** file may exceed 256 KiB; UF2
uses 512-byte records holding a smaller flash payload. The compiler's
reported flash bytes, not the file size, are the meaningful check.

**Hardware RAM is not proven from a build.** Before arming, the package:
- requires eight exact Q14 reference-vector matches;
- requires a 100–5000 iteration motor-disabled stress test (default 500);
- requires at least 4096 B reported free managed GC heap and a largest
  free block of at least 1024 B, measured after garbage collection;
- checks the heap again immediately before arming;
- rejects worst measured inference above 50,000 microseconds (50 ms);
- reports last free heap, largest block and minimum observed free heap.

These are deliberately conservative engineering gates, not a guarantee of
total native RAM or hard real-time operation. GC statistics can be unavailable
in the simulator (reported as -1; stress/arming fail). Initialize the intended
OLED, IMU and sensor libraries before stress testing the final firmware.
Additional application features can change the available memory. Repeat the
measurements under realistic load and prefer 8x8 if measured headroom is low.

## Export an actor from the existing Zumo training lab

Works with the V6 `best.npz`, `tested_actor.npz`, or browser actor export
(not the full browser JSON checkpoint or PyTorch PT). The NPZ must contain
W0,b0,W1,b1,W2,b2, using the existing input-major convention; logstd is ignored.
Both hidden layers can be 1–32 wide; input count is 6 or 10; output count is 2.
The original policy applies tanh at both hidden layers and at its output;
this implementation approximates that SAME function in fixed point.

From the extracted extension on your Mac:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r tools/requirements.txt
python3 tools/export_makecode.py --checkpoint /path/to/tested_actor.npz
```

The script overwrites `rlWeights.ts` and writes `rl_model_report.json`
with dimensions, memory bytes, accumulator bounds, SHA-256 and measured
quantization error over 4096 deterministic random/edge test vectors.
It rejects max sampled output error above 0.01 by default. This error is
a numerical check, not preservation of simulation win rate or performance.

For pure verification, leave drive disabled (default). After independent policy
validation, hardware calibration and a deliberate decision to enable driving:

```bash
python3 tools/export_makecode.py --checkpoint /path/to/tested_actor.npz --enable-drive
```

For comparison, `examples/V6_seed_rlWeights.ts.txt` is an optional
motor-disabled conversion of the saved V6 Python seed (6-16-16-2). Its maximum
sampled output error was 0.000660 (see `docs/v6-seed-conversion-test.json`).
It is not a validated competition policy; to test it, copy it over the
generated rlWeights.ts and rebuild. Use the corresponding report for payload details.

The explicit flag enables the *possibility* of guarded arming, not movement.
It does NOT certify the supplied checkpoint. Never use the flag on an untrained
or untested policy. `--demo` regenerates the bundled fixture and rejects
`--enable-drive`. Commit the generated TS and report to your experimental branch,
reimport/update the extension, and compile/download firmware for SparkFun SAMD21.

## Observations: exact order and meaning

| Index (zero-based) | Input | Training range / meaning |
|---|---|---|
| 0 | floor left | 0 black, 1 white |
| 1 | floor center | 0 black, 1 white |
| 2 | floor right | 0 black, 1 white |
| 3 | opponent proximity left | 0 no return, 1 very near |
| 4 | opponent proximity front | same |
| 5 | opponent proximity right | same |
| 6 | left track speed (10-input only) | -1 reverse, +1 forward |
| 7 | right track speed (10-input only) | same |
| 8 | previous raw left actor command (10-input only) | maintained by adapter |
| 9 | previous raw right actor command (10-input only) | maintained by adapter |

The simulator's proximity strength is approximately max(0, 1 - distance/0.30 m)
from directional opponent rays. Use properly calibrated equivalent sensor
measurements, not IR remote-control button codes. For measured track speed,
the simulator normalizes using 0.30 m/s, clipped to [-1,1]. If your physical
robot lacks encoders or a validated speed estimator, **train a 6-input actor**.
If directional opponent sensors are unavailable, add them or retrain a policy
with the actual observation modalities. Do not use fabricated readings.

The five-channel digital QTR array is D4,A3,D11,A2,D5; actor floor uses
indices 0,2,4; the border monitor uses all five. Verify actual physical
left/right orientation and whether white reads low or high.
Run `zumo.Initialization(Lightype.DIGITAL)` while moving the robot by hand
across white and black with motors stopped for the 10 s calibration.
The new adapter rejects any calibration channel with less than 50 raw timer
units of measured range. Verify each resulting calibrated QTR channel using
upstream readLine() and display blocks while disarmed.

Your HCSR04 block's original D7 trigger conflicts with right motor direction;
D2 is the QTR emitter. Do not use these pins for sonar while using the motors
and QTR. Assign/verify other pins on your actual wiring with appropriate
echo-voltage level shifting. No proximity or encoder wiring was assumed.
Existing HCSR04 API is intentionally unchanged.

## Runtime examples and guards

See `examples/inference_only.ts.txt` (OLED),
`examples/serial_selftest.ts.txt` (serial output) and
`examples/guarded_drive_template.ts.txt` (commented integration plan).

1. Initialize and verify actor. Run the stress test on the actual board.
2. Confirm direction and sensor calibration, configure
   `zumo.rlConfigureFloor(whiteReadsLow, reverseOrder, 65)`.
3. Set max motor percentage (25% default). Arm explicitly, only after a
   successful stress test with final peripherals initialized.
4. At a measured 100 ms policy interval, acquire fresh directional proximity
   (and real track speed if applicable) and call `rlDriveStep6` or `rlDriveStep10`.
   The adapter supplies floor readings and command history automatically.
5. Keep a physical stop accessible; test at low speed within a contained arena.

The adapter maps Q14 actor outputs to signed percentage requests and uses
existing `runMotor()`; upstream minimum-duty mapping and physical actuator
response are nonlinear. The speed cap affects actual motor requests.
The software watchdog checks the D12 button, stale steps (>250 ms), and
QTR white border between policy calls (cooperative ~10 ms polling). It
immediately disarms/stops when these or an invalid input/fault occurs and
requires explicit re-arming. Boundary behavior is intentionally a hard stop,
not the simulator's reverse-on-border shield, so real competition behavior
will differ. Fresh proximity/speed data is the caller's responsibility;
the adapter cannot distinguish a stale but numerically valid scalar.
Do not call other motor or QTR operations concurrently while armed.

Cooperative monitoring cannot protect against a blocked CPU, power or wiring
fault, physical inertia or failed sensor. Use physical containment,
hardware stop/power disconnect and safe staged tests; a build or self-test
does not establish physical safety or real-world win rate.

## Verification and reproducing builds

Host: `python3 tests/verify.py` (NumPy and Node.js 22.7+), actual TypeScript
with PXT Buffer/board mocks. Tests the shipped motor-disabled fixture and
6/10-input 4x4, 8x8, 16x16, 16x32, 32x32 networks; includes integer vector
equality, sampled float comparison, bounds and guard logic. See host log.

Native PXT target (npm required, ~large one-time dependency installation):

```bash
mkdir -p /tmp/zumo-pxt && cd /tmp/zumo-pxt
npm init -y
npm install pxt-maker@0.15.70
cd /path/to/pxt-samd21-zumo
python3 tests/native_build.py --maker-root /tmp/zumo-pxt/node_modules/pxt-maker
```

This builds compile-only harnesses including the real driver code. Do not
flash those temporary harnesses; they exist only to test linking/flash size.
The separately included serial diagnostic UF2 is motor-disabled by design.
Physical board timing, real SRAM headroom, sensor calibration and policy
performance remain to be tested on your robot.
