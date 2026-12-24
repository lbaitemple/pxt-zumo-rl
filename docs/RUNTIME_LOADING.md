# Runtime PPO weight loader — v0.1.0 runtime update

> **Historical v0.1 documentation/firmware.** For the new v0.2 paste workflow, see [the repository README](../README.md). Earlier native builds do not validate the new source.
Built from lbaitemple/pxt-zumo-rl main commit dbbd77da19f36fb319a368d220b94a7f49860b4d.
No GitHub changes made. Existing compiled models and APIs are retained.

## 1. Wiring (SparkFun SAMD21 Dev Breakout)
MakeCode Maker 0.15.80's serial.device() constructs a hardware UART using
CFG_PIN_RX and CFG_PIN_TX. The board config maps these to D0 and D1.
The native USB port is HF2 for programming/console; its HF2 serial input
is not exposed to the MakeCode serial API. Use a **3.3 V TTL USB-UART adapter**:
- Adapter TX → board D0 (RX)
- Adapter RX → board D1 (TX)
- Adapter GND → board GND
- Leave adapter VCC disconnected; power the robot/board normally.
  Do not use RS-232, 5 V logic, or an adapter with unknown logic voltage.
- Verify these pins are unused by any additional hardware. The current extension's
  documented motor and floor-sensor mappings do not use D0/D1.

## 2. Install once
Unzip and upload the files to a new test branch in your existing repository.
Do not overwrite main until physical diagnostics pass. In MakeCode Maker,
import the extension from that branch and select SparkFun SAMD21 Dev Breakout.
Add **Zumo > Reinforcement Learning > RL start USB-UART weight loader** to
On Start. For diagnostic-only firmware, use examples/runtime_loader.ts.txt as
your project's JavaScript. An equivalent compiled diagnostic UF2 is included
in firmware/ if present; it contains no call to rlArm or rlDriveStep.
The original self-test UF2 is older and does NOT contain the loader. Flash the
runtime diagnostic once, with motor power disconnected and tracks lifted.
For normal guarded operation, include the loader in your calibrated project
alongside the existing local arm and control blocks; compile once.

## 3. Open the browser loader
From this folder on Mac or Windows, run:
```sh
python3 -m http.server 8000
```
Open http://localhost:8000/loader/ in desktop Chrome or Edge (localhost is a
secure context). Alternatively publish only the loader/ directory to GitHub
Pages over HTTPS; the files are static and process the model locally.

1. Choose a trained NPZ from your training lab. Supported keys W0,b0,W1,b1,W2,b2,
   input-major, little-endian float32/float64, C-order, tanh on each layer.
2. Load it, inspect topology, packed bytes and sampled max quantization error.
   The browser rejects error >0.01 on 4,096 vectors. This isn't a win-rate test.
   Optional RLW export works without a robot. A Python fallback is below.
3. Connect USB-UART at 115200 baud. Choose the adapter's serial port.
4. Upload Model. Motors stop and remain disarmed; firmware checks CRC, dimensions,
   worst-case accumulator bound and all eight reference vectors.
5. Run 500-inference stress test. The firmware reports worst inference time and
   remaining managed heap; failure prevents arming.
6. Disconnect from browser when desired. The weights remain in SRAM while powered.
   A reset/power cycle restores the compiled model. Nothing writes flash here.

First try loader/demo.rlw (synthetic, motor-disabled). Never enable drive for a
synthetic fixture. Browser drive permission is opt-in only for an independently
validated trained NPZ; it never sends a remote arm command. On the actual
robot, the existing rlArm() additionally requires reference-vector verification,
stress test, heap margin, calibrated floor, clear boundary, and local arming.
Only call it explicitly after verifying sensor order/polarity, the physical
proximity/track-speed observations, and reduced motor speed in a contained arena.
Do not use the motor-disabled diagnostic to drive; it has no motor-step loop.

If you prefer Python conversion:
```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r tools/requirements.txt
python tools/export_runtime.py --checkpoint ~/Downloads/tested_actor.npz --out tested_actor.rlw
```
Only for independently validated trained policies, add --enable-drive if local
arming is intended. No source-code weight file is rewritten.

## 4. Runtime format and protocol
Packet: ASCII ZRL1, 8 one-byte fields (inputs, hidden1, hidden2, 3 layer shifts,
drive permission 0/1, test count 8), packed neurons (int32 bias then int16 weights
LE), eight test records (signed Q14 obs then outputs), little-endian CRC16
CCITT-FALSE (poly 0x1021, init 0xffff) over preceding bytes. Max 3286 bytes.
CRC detects accidental corruption; it is not a signature or authentication.
Only connect trusted local model files and users. Active bank and pending bank
are separate; candidate replaces old model only after all reference checks pass.
On failure, old bank is retained but controller verification is cleared. Explicit
reinitialize/stress are required. The board rejects uploads above the bounded
size and checks free heap/largest free block before allocating.

Protocol (ASCII LF, 115200 8N1):
- ZRL HELLO → ZRL READY 1
- ZRL BEGIN <bytes> → ZRL OK BEGIN
- ZRL DATA <up to 64 raw bytes encoded as hex> → ZRL OK DATA <cumulative bytes>
- ZRL END → ZRL OK MODEL or ZRL ERR MODEL
- ZRL STATUS → ZRL STATUS RAM/FLASH <n> <h1> <h2>
- ZRL STRESS → ZRL OK STRESS <worst_us> <free_heap_bytes> or error
- ZRL ABORT discards pending upload; ZRL STOP also disarms.
- Five-second inactivity timeout releases incomplete upload.
No remote ARM/DRIVE command. Browser waits for every ACK before next chunk.
Transfer duration is longer than raw binary UART due to hex framing and ACKs.

## 5. Memory budget (10 inputs, 2 outputs)
| Layers | Coefficient bytes | Packet incl. metadata/vectors | Two packet banks |
|---|---:|---:|---:|
| 4×4 | 168 | 374 | 748 |
| 8×8 | 392 | 598 | 1196 |
| 16×16 | 1032 | 1238 | 2476 |
| 16×32 | 1672 | 1878 | 3756 |
| 32×32 | 3080 | 3286 | 6572 |

Activation buffer allocated once at maximum 152 bytes for all shapes; LUT 514 B.
These figures are payload bytes, not total runtime RAM. The controller checks
free managed heap >= packet bytes+4608 and largest block >= packet+64 before
allocating, and the existing 4096 free/1024 largest gate after stress and before arm.
Large models can be rejected if board SRAM has too little headroom. Start with
8×8 or 16×16; actual board testing remains mandatory.

## 6. Verification
Run python tests/verify.py and python tests/runtime_verify.py (NumPy, Node 22.7+).
The latter exercises real TypeScript logic against mocked UART/sensors/motors,
not physical hardware; 20 packets (Python+JS exporters, 6/10 inputs and five
architectures), CRC and bad vector rejection, timeout, memory gate, disarm.
See docs/runtime-build-results.txt for the native build report. Browser NPZ parsing
and conversion were exercised via Node's native decompressor, not real USB hardware.
