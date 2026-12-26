# Zumo RL for MakeCode Maker

**v0.2.0 — paste a trained PPO actor directly into a MakeCode initialization block.**

This extension targets the **SparkFun SAMD21 Dev Breakout** in [MakeCode Maker](https://maker.makecode.com/). It retains existing motors, reflectance, IMU, ultrasonic, OLED, calibration, fixed-point inference and safety blocks. The new converter and actor also support the proposed eight-input observation vector.

- [Open the Weight Converter](https://lbaitemple.github.io/pxt-zumo-rl/converter/) (after deploying this update to GitHub Pages).
- [Open the Zumo Training Lab](https://lbaitemple.github.io/zumo_training_lab/lab/).
- [Legacy USB–UART loader](loader/) (optional; not needed for the paste workflow).
- [Detailed text format and testing](docs/TEXT_INITIALIZATION.md).

## 1. Train a PPO actor

Train the policy in the Zumo Training Lab, then export the actor weights as **NPZ** (for example, `best.npz` or `tested_actor.npz`) or the compatible JSON format below.

The proposed eight-input policy has **five floor sensor readings, two accelerometer axes, one forward ultrasonic proximity reading**, and two motor outputs:

```text
8 inputs → hidden layer 1 → hidden layer 2 → 2 outputs
```

Choose 4–4, 8–8, 16–16, 16–32 or other hidden-layer widths from 1 to 32. The inference engine accepts **1–16 inputs** and exactly **two hidden layers and two outputs**. Start with 8–16–16–2 or a smaller 8–4–4–2 network if SAMD21 RAM/timing is tight.

**Important:** the existing training lab's 6/10-input profiles have different observations. An 8-input checkpoint must be trained in a simulator configured for the eight-input profile; changing the converter or adding two numbers does not retrain a policy. This repository implements inference and deployment, not the eight-sensor physics/training environment.

## 2. Convert the weights on GitHub Pages

1. Open the [Weight Converter](https://lbaitemple.github.io/pxt-zumo-rl/converter/).
2. Choose the exported `.npz`, compatible `.json` or `.rlw` file.
3. Verify its architecture and the expected input vector. The browser validates shapes, packed bounds, reference vectors and CRC. For float models it also checks max sampled quantization error (≤ 0.01 across 4,096 vectors).
4. Leave **Allow guarded motor arming** unchecked for simulator testing.
5. Click **Copy weights**. The result is a single line of hexadecimal text (not JavaScript source). Do not add spaces, line breaks or quotation marks when pasting into a block.

The **Try 8-input demo** button creates a small synthetic, motor-disabled 8–4–4–2 model for testing the converter and inference path. It is not a trained policy.

No USB, upload server, online service or manual editing of `rlWeights.ts` is required.

## 3. Import this extension into MakeCode

1. Visit [maker.makecode.com](https://maker.makecode.com/) and create a new project.
2. Select **SparkFun SAMD21 Dev Breakout**.
3. Open **Extensions** (under Advanced or the gear menu, depending on the editor).
4. Search for `https://github.com/lbaitemple/pxt-zumo-rl` and import the updated extension. If already installed, update/remove and re-add it so you get v0.2.0.
5. Open the **Zumo → Reinforcement Learning** block category. It holds the ten blocks most projects need:

| Group | Block | What it does |
|---|---|---|
| Model | **load RL model** | Loads the text from the converter. |
| Model | **RL model is ready** | True when the model loaded and passed its self-test. |
| Model | **RL status** | Short text: `ready`, `driving`, or why something stopped. |
| Predict | **run RL model on inputs** | Runs the model. Never moves the motors. |
| Predict | **RL output left/right** | Last model output, −100 to 100. |
| Predict | **RL floor sensors** | Five calibrated readings, 0 black to 1 white. |
| Drive | **set up RL floor** | Sensor polarity. Press **+** for left/right order and border level. |
| Drive | **start RL driving at max speed** | Runs every safety check, then allows driving. |
| Drive | **RL drive with inputs** | Runs the model and drives the motors once. |
| Drive | **stop RL driving** | Stops the motors. |

The original blocks are in **Zumo → RL Advanced**: true/false versions of each check, the 6- and 10-input drive blocks, model size, memory, timing and the USB loader. Existing programs keep working.

To edit the extension source itself, use **Import → Import URL** with the same repository URL. You do not need to edit the source to swap weights.

## 4. Initialize in **on start**

Drag **load RL model** into **on start** and paste the text from the converter into it. The model is ready only if it passes decoding, architecture, checksum, accumulator and eight embedded reference-vector checks.

```text
on start
    load RL model [PASTE COPIED TEXT HERE]
```

The text contains input count, hidden widths, layer scalings, weights, biases, eight self-test vectors and drive permission. The actor detects all dimensions automatically. No array of weight constants is needed.

Use **RL model is ready** to check the result, or show **RL status** on the OLED or console. A blank text input loads the bundled test model, which cannot drive the motors. An invalid text disables prediction and driving, and **RL status** reads `model failed to load`.

When you paste a new policy, MakeCode treats it as a program change and normally rebuilds/restarts the simulator (run/reset it manually if your editor does not automatically restart). A new hardware download is necessary to deploy the new text to a real robot.

## 5. Build the observation vector

Use MakeCode's **Arrays** blocks to create a numeric list. Every control step must supply exactly the model's input count in the same order and with the same scaling as training.

### Proposed 8-input model

| Index (zero-based) | Physical input | Normalized range |
|---:|---|---|
| 0 | Far-left floor reflectance | 0 black, 1 white |
| 1 | Left floor reflectance | 0 black, 1 white |
| 2 | Center floor reflectance | 0 black, 1 white |
| 3 | Right floor reflectance | 0 black, 1 white |
| 4 | Far-right floor reflectance | 0 black, 1 white |
| 5 | X acceleration (signed, forward/back) | −1 to +1 |
| 6 | Y acceleration (signed, left/right) | −1 to +1 |
| 7 | Forward ultrasonic proximity | 0 clear/far, 1 very near |

For the 7-input variant simply omit the final ultrasonic channel. Existing 6- and 10-input checkpoints retain their original input meaning: three floor readings and three proximity readings (0..1), then for 10 inputs two track speeds and two previous motor commands (−1..1). Other input counts use custom signed normalized channels (−1..1). To use a different sensor ordering on any of these profiles, the model must still respect the profile ranges or the extension must be adjusted accordingly.

In the simulator, use a manually constructed array (for example `[0,0,0,0,0,-0.3,0.2,0.7]`) while testing inference. This does not simulate physical motion, floor optics, collisions or ultrasound. Use the Zumo Training Lab/MuJoCo for robotics physics and policy validation.

On a real Zumo, after digital QTR calibration and **set up RL floor**, **RL floor sensors** returns the five separate values in configured left-to-right order. It returns an empty list on invalid calibration. Use the existing IMU X/Y reads and ultrasonic distance block, normalize them, and add to the end of the floor array. See [sensor integration details](docs/TEXT_INITIALIZATION.md#sensor-integration) for scaling, orientation, timing and important pin conflicts.

## 6. Run inference and read motor outputs

```text
forever
    if RL model is ready
        set inputs to [0, 0, 0, 0, 0, -0.3, 0.2, 0.7]
        run RL model on inputs [inputs]
        set left to RL output [left]
        set right to RL output [right]
    pause 100 ms
```

This does not move either motor. Outputs range from −100 to 100. A list with the wrong length, or a non-finite or out-of-range value, resets the outputs to zero and **RL status** says why.

A minimal MakeCode JavaScript equivalent (optional) is in [examples/text_policy_simulator.ts.txt](examples/text_policy_simulator.ts.txt). Students do not need JavaScript for the blocks workflow.

## 7. Real robot deployment (optional; only after validation)

1. Validate the trained policy in physics simulation and on motor-disabled hardware.
2. In the converter, explicitly allow guarded motor arming only for a real, independently validated trained policy. Recopy its text. Synthetic demo files must not drive.
3. Download the updated MakeCode program to the SAMD21 using the board's supported MakeCode/UF2 workflow. Keep motor power disconnected and tracks raised during diagnostic tests.
4. Check initialization, calibrate all five QTR sensors and confirm physical polarity/order. Verify IMU units/orientation and ultrasound wiring/range/timeout.
5. In **on start**, calibrate the sensors, then use **set up RL floor** and **load RL model**.
6. Use **start RL driving at max speed** (begin at 25% or lower). It runs the 500-inference stress test once per loaded model with the motors off, so the first start takes longer, then checks memory, timing, calibration, border and stop button. It does not move the motors itself. Trigger it with a deliberate action such as an IR remote button, not directly in **on start**. The Zumo push button is the stop button: if you also start with it, wait until it is released first.
   Then supply fresh readings to **RL drive with inputs** at every control step:

   ```text
   forever
       set inputs to RL floor sensors
       add your other normalized sensor values to inputs
       RL drive with inputs [inputs]
       pause 100 ms
   ```

   Each step independently checks the five floor sensors, the stop button and a 250 ms timeout. If any check fails the robot stops, stays stopped until started again, and **RL status** gives the reason.
7. Use a contained test arena and a physical power cutoff. The software watchdog is cooperative and not a hardware safety system. The white-boundary guard stops and disarms rather than letting the policy learn to reverse across the edge.

The 6/10-input guarded drive blocks remain available in **RL Advanced**. Avoid calling unguarded motor blocks from an inference-only example.

## 8. Publish this update and enable GitHub Pages

Unzip the package. Upload the **contents** of the extracted `pxt-zumo-rl-main` directory, not the enclosing folder, to the root of the existing `lbaitemple/pxt-zumo-rl` repository. Preserve any existing files not included in this snapshot (such as hidden GitHub workflows). Prefer a test branch before merging back to main.

GitHub web upload: open the repository, choose your branch, select **Add file → Upload files**, drag the files/folders in, and commit. Or from a local clone of the repository, copy the extracted contents into it and then:

```bash
git checkout -b rl-text-init
git add .
git commit -m "Add MakeCode text initialization and browser policy converter"
git push -u origin rl-text-init
```

Review and merge the branch when satisfied. In **Settings → Pages**, choose **Deploy from a branch**, then **main / (root)** and Save. Once deployment finishes:

- Converter: https://lbaitemple.github.io/pxt-zumo-rl/converter/
- Extension: https://github.com/lbaitemple/pxt-zumo-rl

To run the converter before publishing, open a terminal in this folder:

```bash
python3 -m http.server 8000
```

Open http://localhost:8000/converter/. On Windows PowerShell, `py -m http.server 8000` also works. Do not double-click the HTML file: browser ES module restrictions can prevent loading local modules from file:// URLs.

## 9. Troubleshooting

| Symptom | What to check |
|---|---|
| File rejected | Use the PPO actor's W0/b0/W1/b1/W2/b2 export. Each W is input-major; don't use a critic or arbitrary PyTorch checkpoint. |
| `model failed to load` | Paste the full single-line text; check architecture/CRC; try a smaller model if memory is limited. Reinstall/update extension if the block lacks a text field. |
| No inference or outputs zero | Check **RL status**, then the input count, order and signed ranges. |
| Robot will not start | Read **RL status**. Demo/unchecked converter permission intentionally prevents arming. Check floor calibration, heap and stress, stop button, and boundary. |
| Robot stops at white border | Intended independent safety behavior. Reposition safely, then use **start RL driving** again. |
| Simulator doesn't move, or `needs real robot` | Driving needs the real board's memory check. This workflow tests actor math with manual observations; a physics-backed Zumo simulator is not included. |
| Browser clipboard blocked | Select the output box and use Cmd+C/Ctrl+C, or download the text file. |

## 10. Format and validation

The same compact fixed-point packet used by the legacy loader encodes coefficients in signed 16-bit words, biases in signed 32-bit words, signed Q14 activations and a tanh lookup table. Hex text is twice the packet byte count. For 8–16–16–2 the packet is 1,142 bytes (2,284 hex characters); actual embedded heap and flash usage includes the string, packet, runtime and other modules, so test on the board.

Host verification commands:

```bash
python3 -m pip install -r tools/requirements.txt
python3 tests/verify.py
python3 tests/runtime_verify.py
python3 tests/verify_text.py
node tests/browser_ui.mjs
```

Requires NumPy and Node.js with TypeScript namespace transform support (tested with Node 24). See [v0.2 host results](docs/TEXT_TEST_RESULTS.txt). The historical diagnostic UF2 images and reports in `firmware/` and `docs/` are from earlier versions and **do not implement the new initialization block**. Rebuild from source before physical use.

For more detail on the original compiled model deployment and optional UART workflow, see [RL deployment guide](docs/RL_DEPLOYMENT.md) and [runtime loading](docs/RUNTIME_LOADING.md). Those legacy documents refer to earlier versions and their historical build measurements.

* Metadata: PXT/maker
