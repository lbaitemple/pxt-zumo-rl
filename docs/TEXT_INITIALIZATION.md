# Text initializer — model contract and integration

## Architecture and packet

The browser converter reuses `loader/model.js`. It supports NPZ arrays (C-order little-endian float32/64) and JSON with top-level keys `W0,b0,W1,b1,W2,b2`. Each W is shaped [input width, output width]; each bias is one-dimensional. The actual network is `tanh(tanh(tanh(x W0 + b0) W1 + b1) W2 + b2)`. Do not transpose an input-major export. A raw PyTorch Linear weight is typically output-major and needs conversion before using this tool.

Example JSON for a tiny 1–1–1–2 network:

```json
{"W0":[[0.1]],"b0":[0.0],"W1":[[0.2]],"b1":[0.0],"W2":[[0.3,-0.3]],"b2":[0.1,-0.1]}
```

Alternatively each tensor may use `{"shape":[1,2],"values":[0.3,-0.3]}` (row-major flattening). Bias shape is `[outputWidth]`. Only finite numeric values are allowed. The supported architecture is 1–16 → 1–32 → 1–32 → 2, with the normalization profiles described in the README.

The text is lower-case hexadecimal encoding of the entire ZRL1 binary packet. Uppercase hex is also accepted. No prefix, separators or whitespace. Each two characters encode one byte. The header is:

| Offset | Contents |
|---:|---|
| 0–3 | ASCII ZRL1 |
| 4–6 | Input count, hidden layer 1, hidden layer 2 |
| 7–9 | Per-layer coefficient shift (0..14) |
| 10 | Local motor arming permission (0 or 1) |
| 11 | Number of self-test vectors (8) |
| 12 onward | Output-major packed neurons: little-endian signed 32-bit bias, followed by input-width signed 16-bit weights |
| After coefficients | Eight records of signed Q14 observations followed by expected two outputs |
| Last 2 | CRC16 CCITT-FALSE little-endian over preceding bytes |

For n,h1,h2, packed bytes are (2n+4)h1 + (2h1+4)h2 + (2h2+4)×2. Packet adds 14 + 16(n+2) bytes. Largest supported packet is 3,766 bytes (16–32–32–2), or 7,532 hexadecimal characters. Old v0.1 firmware only supports the original 6/10 widths; update source/firmware for new profiles.

Initialization allocates a bounded packet buffer and a scratch buffer, validates the byte count, checksum, shifts, accumulator safety and all eight reference vectors before enabling prediction. Imported packets remain in RAM; the pasted source string is compiled into the program, so reset reconstructs the model from the text in on start. Invalid models clear controller verification; the previous bank may remain allocated but cannot predict or arm until successfully re-verified. Blank text explicitly verifies the active bank. Stop/disarm before changing models. No allocation per dense forward pass; the external sensor arrays may allocate.

CRC and embedded vectors detect accidental corruption and compatibility issues, not authenticity or training quality. Quantization uses conservative accumulation bounds and 4,096 sampled float comparisons, not a global guarantee. Motor permission is not a security boundary, and trusted weights and physical tests are required.

## Sensor integration

The new 7/8-input profile assumes a calibrated five-sensor digital QTR array. Use the existing calibration block; sweep all five sensors over known black and white surfaces during calibration. Use **set up RL floor** to set the polarity and left/right order according to actual measurements. `rlReadFloorWhite()` yields [far left, left, center, right, far right], white=1, black=0. This helper returns an empty list if invalid; never continue driving on that result.

Read physical IMU X and Y using the existing IMU block after enabling the IMU. The current LSM303 implementation calculates acceleration in m/s²; verify this and the axes on your particular board. Choose a measured zero-offset and a positive scale Amax (for example, 19.62 m/s² for a **proposed** ±2g clipping range). Compute `clamp((raw - offset)/Amax, -1, 1)`. If removing gravity, filtering, or tracking peak impacts, apply the same procedure in the training simulator and robot. A single acceleration sample can indicate an impact, but cannot reliably locate an opponent before collision.

Choose a forward ultrasonic maximum useful detection range R (for example, 100 cm, if validated). For a valid positive distance d in cm, the proposed proximity encoding is `clamp(1-d/R, 0, 1)`. Treat a confirmed no-echo as 0, not as a close target. A disconnected/faulty sensor needs independent diagnostics; the raw zero/no-echo result does not distinguish a fault. Confirm the physical minimum range, reflectivity, field of view and sample rate. Train with this exact mapping, noise/dropouts, and timing.

**Hardware wiring caution:** The supplied HCSR04 block has default pin labels D7/D6 and an internal initial echo pin D2. D7 is already the right motor direction pin; D2 is the QTR emitter pin. Do not use these defaults for the added ultrasonic sensor without a verified pin map. Choose separate unused pins after checking the actual board/shield and all accessories. Standard 5 V HC-SR04 echo is not suitable for direct connection to a 3.3 V SAMD21; use a validated level interface or a compatible 3.3 V sensor. The existing ultrasonic driver waits before triggering and can block while waiting for echo; measure the complete observation + inference + control loop before arming.

For simulator inference experiments use a manual vector such as `[0,0,0,0,0,-0.3,0.2,0.7]` instead. This is not a physics-backed environment. There is no trained eight-input actor supplied. Training in MuJoCo or the Zumo Training Lab needs an updated observation function and sensor model.

The controller supports `rlPredictVector(values)` for motor-disabled inference, `rlOutputNormalized(motor)` or the old percent accessor, and `rlDriveVector(values)` for the explicitly armed guarded loop. The guarded loop has an independent floor check and stops on an invalid vector or white detection; it will not automatically reverse because the policy requested reverse.

## Verification limits

The archive includes old compiled UF2 examples for historical reference only. Use newly compiled MakeCode source for the text initializer. Test the current actor in MakeCode Maker on the exact target before hardware use. The host tests mock PXT Buffer/control/motors and do not model physical sensors or prove native compilation. The browser converter is static ES-module JavaScript and needs an HTTP(S) origin.
