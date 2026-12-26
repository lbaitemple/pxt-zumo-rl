/** Student-facing MakeCode actor and opt-in guarded motor adapter. */
enum ZumoRLFault {
    //% block="none"
    None = 0,
    //% block="self test or model"
    BadModel = 1,
    //% block="fixture or deployment disabled"
    Disabled = 2,
    //% block="floor configuration or calibration"
    Calibration = 3,
    //% block="invalid observation"
    Observation = 4,
    //% block="white border"
    Border = 5,
    //% block="stop button"
    Button = 6,
    //% block="control timeout"
    Timeout = 7,
    //% block="wrong actor input count"
    InputCount = 8,
    //% block="manual stop"
    Stopped = 9,
    //% block="insufficient heap headroom"
    Memory = 10,
    //% block="stress test or timing"
    Timing = 11
}

namespace zumo {
    let rlVerified = false;
    let rlUploadPending = false;
    let rlStressPassed = false;
    let rlHeapFree = -1;
    let rlHeapLargest = -1;
    let rlHeapMinimumObserved = -1;
    let rlMaxInferenceUs = 0;
    let rlArmedState = false;
    let rlBusy = false;
    let rlWatchdogStarted = false;
    let rlConfigured = false;
    let rlWhiteLow = true;
    let rlReverseOrder = false;
    let rlMaxPercent = 25;
    let rlWhiteThreshold = 65;
    let rlFaultState = ZumoRLFault.None;
    let rlLastStep = 0;
    let rlPrevLeft = 0;
    let rlPrevRight = 0;
    // Preallocated once when RL controller is used. Five calibrated QTR channels.
    const rlFloor = [0, 0, 0, 0, 0];

    // ---- Simple blocks: the "Reinforcement Learning" toolbox section ----
    // Statement versions of the checked functions below. They run the same
    // checks; read rlStatus() to see why something did not work. The original
    // true/false blocks are in "RL Advanced".

    /**
     * Load a trained model from the text made by the Weight Converter.
     * Leave the text empty to use the built-in test model, which cannot drive.
     */
    //% blockId=zumo_rl_load block="load RL model $weights"
    //% subcategory="Reinforcement Learning" group="Model" weight=100
    export function rlLoadModel(weights: string): void { rlInitialize(weights); }

    /** True when a model has loaded and passed its self-test. */
    //% blockId=zumo_rl_ready block="RL model is ready"
    //% subcategory="Reinforcement Learning" group="Model" weight=99
    export function rlIsReady(): boolean { return rlVerified; }

    /** What the RL controller is doing, or why it stopped. */
    //% blockId=zumo_rl_status block="RL status"
    //% subcategory="Reinforcement Learning" group="Model" weight=98
    export function rlStatus(): string {
        if (rlArmedState) return "driving";
        // Each message fits one 21-character line of the OLED.
        switch (rlFaultState) {
            case ZumoRLFault.None: return rlVerified ? "ready" : "no model loaded";
            case ZumoRLFault.BadModel: return "model failed to load";
            case ZumoRLFault.Disabled: return "model may not drive";
            case ZumoRLFault.Calibration: return "calibrate floor first";
            case ZumoRLFault.Observation: return "input out of range";
            case ZumoRLFault.Border: return "white border";
            case ZumoRLFault.Button: return "stop button";
            case ZumoRLFault.Timeout: return "RL drive too late";
            case ZumoRLFault.InputCount: return "wrong input count";
            case ZumoRLFault.Stopped: return "stopped";
            // The simulator has no heap statistics, so the driving check cannot pass.
            case ZumoRLFault.Memory: return rlHeapFree < 0 ? "needs real robot" : "not enough memory";
            case ZumoRLFault.Timing: return "model too slow";
        }
        return "unknown";
    }

    /** Run the model on a list of inputs, in training order. Never moves the motors. */
    //% blockId=zumo_rl_run block="run RL model on inputs $inputs"
    //% subcategory="Reinforcement Learning" group="Predict" weight=89
    export function rlRunModel(inputs: number[]): void { rlPredictVector(inputs); }

    /**
     * Describe the floor sensors. Use after calibrating them.
     * @param whiteReadsLow true when white gives a lower reading than black
     * @param reverseOrder true when the sensors are wired right to left
     * @param border stop when any sensor sees at least this much white, in percent, eg: 65
     */
    //% blockId=zumo_rl_floor_setup block="set up RL floor: white reads low $whiteReadsLow||reversed $reverseOrder border at $border \\%"
    //% whiteReadsLow.shadow=toggleYesNo whiteReadsLow.defl=true
    //% reverseOrder.shadow=toggleYesNo border.min=30 border.max=95
    //% expandableArgumentMode="toggle" inlineInputMode=inline
    //% subcategory="Reinforcement Learning" group="Drive" weight=80
    export function rlSetUpFloor(whiteReadsLow: boolean, reverseOrder: boolean = false, border: number = 65): void {
        rlConfigureFloor(whiteReadsLow, reverseOrder, border);
    }

    /**
     * Check everything, then allow "RL drive" to move the robot. The first
     * start after loading a model takes longer: it runs the 500-step stress
     * test with the motors off. Does nothing if already driving.
     * @param maxSpeed top motor speed in percent, eg: 25
     */
    //% blockId=zumo_rl_start block="start RL driving at max speed $maxSpeed \\%"
    //% maxSpeed.min=1 maxSpeed.max=100 maxSpeed.defl=25
    //% subcategory="Reinforcement Learning" group="Drive" weight=79
    export function rlStartDriving(maxSpeed: number): void {
        if (rlArmedState || !rlSetMaxMotorSpeed(maxSpeed)) return;
        // Models that may not drive skip the test; rlArm reports the reason.
        if (rlVerified && zumoRLCore.canDrive() && !rlStressPassed && !rlStressTest(500)) return;
        rlArm();
    }

    /**
     * Run the model and drive the motors once. Repeat at least every 250 ms.
     * Does nothing until "start RL driving" succeeds, or after a safety stop.
     */
    //% blockId=zumo_rl_drive block="RL drive with inputs $inputs"
    //% subcategory="Reinforcement Learning" group="Drive" weight=78
    export function rlDrive(inputs: number[]): void { rlDriveVector(inputs); }

    // ---- Checked functions: the "RL Advanced" toolbox section ----

    /**
     * Inference self-test. This block NEVER commands either motor.
     * Keep motors disabled/lift wheel tracks when testing new firmware.
     */
    //% blockId=zumo_rl_selftest block="RL initialize actor from text $weights"
    //% weights.defl=""
    //% subcategory="RL Advanced" group="Setup" weight=100
    export function rlInitialize(weights: string = ""): boolean {
        if (rlArmedState || rlBusy || rlUploadPending) return false;
        rlBusy = true;
        rlStressPassed = false;
        rlVerified = false;
        if (!weights || weights.length == 0) rlVerified = zumoRLCore.selfTest();
        else {
            const size = zumoRLCore.textSize(weights);
            if (size && textMemoryOK(size)) rlVerified = zumoRLCore.loadText(weights);
        }
        rlBusy = false;
        rlFaultState = rlVerified ? ZumoRLFault.None : ZumoRLFault.BadModel;
        return rlVerified;
    }

    // A simulator may not expose native managed-heap stats. Text parsing is
    // bounded; when stats are available reserve extra space for app/scratch.
    function textMemoryOK(size: number): boolean {
        // Simulator targets reporting zero RAM do not have native heap limits.
        if (control.ramSize() == 0) return true;
        control.gc();
        const stats = control.gcStats();
        if (!stats) return true;
        if (stats.lastFreeBytes < 0 || (stats.lastFreeBytes == 0 && stats.lastMaxBlockBytes == 0 && control.ramSize() == 0)) return true;
        return stats.lastFreeBytes >= size + 4096 + 256 &&
            stats.lastMaxBlockBytes >= size + 64;
    }

    // Hooks for the existing optional UART loader.
    export function rlBeginRuntimeUpload(size: number): boolean {
        if (rlArmedState || rlBusy || rlUploadPending ||
            size < 14 || size > zumoRLCore.maxPacketBytes || size != Math.floor(size)) return false;
        if (!probeMemory() || rlHeapFree < size + 4096 + 256 || rlHeapLargest < size + 64) return false;
        rlUploadPending = true;
        rlVerified = false;
        rlStressPassed = false;
        return true;
    }
    export function rlAbortRuntimeUpload(): void {
        rlUploadPending = false;
    }
    export function rlFinishRuntimeUpload(candidate: Buffer): boolean {
        if (!rlUploadPending) return false;
        rlUploadPending = false;
        rlBusy = true;
        rlVerified = zumoRLCore.installPacket(candidate);
        rlStressPassed = false;
        rlFaultState = rlVerified ? ZumoRLFault.None : ZumoRLFault.BadModel;
        rlBusy = false;
        return rlVerified;
    }

    //% blockId=zumo_rl_inputs block="RL actor input count"
    //% subcategory="RL Advanced" group="Model size" weight=85
    export function rlInputCount(): number { return zumoRLCore.inputs(); }

    //% blockId=zumo_rl_payload block="RL packed static payload bytes"
    //% subcategory="RL Advanced" group="Model size" weight=70
    export function rlStaticBytes(): number { return zumoRLCore.staticBytes(); }

    //% blockId=zumo_rl_scratch block="RL activation buffer bytes"
    //% subcategory="RL Advanced" group="Model size" weight=69
    export function rlScratchBytes(): number { return zumoRLCore.scratchBytes(); }

    //% blockId=zumo_rl_time block="RL last inference time (microseconds)"
    //% subcategory="RL Advanced" group="Memory and timing" weight=68
    export function rlInferenceMicros(): number { return zumoRLCore.inferenceUs(); }

    /** Snapshot managed heap AFTER a collection, only while disarmed. */
    function probeMemory(): boolean {
        control.gc();
        const stats = control.gcStats();
        if (!stats) {
            rlHeapFree = -1;
            rlHeapLargest = -1;
            rlHeapMinimumObserved = -1;
            return false;
        }
        rlHeapFree = stats.lastFreeBytes;
        rlHeapLargest = stats.lastMaxBlockBytes;
        rlHeapMinimumObserved = stats.minFreeBytes;
        // Conservative margin for fibers, sensors, UI and transient allocations.
        // GC pool stats do not account for all native stack/C++ memory.
        return rlHeapFree >= 4096 && rlHeapLargest >= 1024;
    }

    //% blockId=zumo_rl_ram block="RL board RAM size (bytes)"
    //% subcategory="RL Advanced" group="Memory and timing" weight=67
    export function rlBoardRAMBytes(): number { return control.ramSize(); }

    //% blockId=zumo_rl_heap_check block="RL check heap headroom (disarmed)"
    //% subcategory="RL Advanced" group="Memory and timing" weight=66
    export function rlCheckMemory(): boolean {
        if (rlArmedState || rlBusy) return false;
        return probeMemory();
    }

    //% blockId=zumo_rl_heap_free block="RL last free managed heap (bytes)"
    //% subcategory="RL Advanced" group="Memory and timing" weight=65
    export function rlFreeHeapBytes(): number { return rlHeapFree; }

    //% blockId=zumo_rl_heap_largest block="RL largest free heap block (bytes)"
    //% subcategory="RL Advanced" group="Memory and timing" weight=64
    export function rlLargestHeapBlockBytes(): number { return rlHeapLargest; }

    //% blockId=zumo_rl_heap_min block="RL GC minimum observed free heap (bytes)"
    //% subcategory="RL Advanced" group="Memory and timing" weight=63
    export function rlMinObservedHeapBytes(): number { return rlHeapMinimumObserved; }

    //% blockId=zumo_rl_worst_time block="RL stress test worst inference (microseconds)"
    //% subcategory="RL Advanced" group="Memory and timing" weight=62
    export function rlWorstInferenceMicros(): number { return rlMaxInferenceUs; }

    /**
     * Run repeated forward passes, check timing and heap margin. Does not
     * command motors. Must pass on the real board before arming.
     */
    //% blockId=zumo_rl_stress block="RL motor-disabled stress test $repeats inferences"
    //% repeats.defl=500 repeats.min=100 repeats.max=5000
    //% subcategory="RL Advanced" group="Setup" weight=99
    export function rlStressTest(repeats: number): boolean {
        if (!rlVerified || rlArmedState || rlBusy ||
            !(repeats >= 100 && repeats <= 5000)) return false;
        rlStressPassed = false;
        rlBusy = true;
        repeats = Math.floor(repeats);
        rlMaxInferenceUs = 0;
        // First collect after initialization, then repeat with bounded inputs.
        if (!probeMemory()) {
            rlFaultState = ZumoRLFault.Memory; rlBusy = false; return false;
        }
        for (let k = 0; k < repeats; k++) {
            for (let i = 0; i < zumoRLCore.inputs(); i++) {
                let value = (k + i) % 2 == 0 ? 0 : 16384;
                if (!zumoRLCore.unsignedInput(i) && value == 0) value = -16384;
                zumoRLCore.setQ14(i, value);
            }
            if (!zumoRLCore.predict()) {
                rlFaultState = ZumoRLFault.BadModel; rlBusy = false; return false;
            }
            rlMaxInferenceUs = Math.max(rlMaxInferenceUs, zumoRLCore.inferenceUs());
            if ((k % 20) == 19) pause(1);
        }
        zumoRLCore.reset();
        const memoryOK = probeMemory();
        // 50 ms inference headroom target for 100 ms simulator control interval.
        rlStressPassed = memoryOK && rlMaxInferenceUs <= 50000;
        rlFaultState = rlStressPassed ? ZumoRLFault.None :
            (memoryOK ? ZumoRLFault.Timing : ZumoRLFault.Memory);
        rlBusy = false;
        return rlStressPassed;
    }

    /** Set a zero-based normalized observation for inference-only experiments. */
    //% blockId=zumo_rl_set_obs block="RL set observation index $index to $value"
    //% index.min=0 index.max=15 value.min=-1 value.max=1
    //% subcategory="RL Advanced" group="Predict" weight=82
    export function rlSetObservation(index: number, value: number): boolean {
        if (!rlVerified || rlArmedState || rlBusy) return false;
        return zumoRLCore.setNormalized(index, value);
    }

    /** Run a forward pass without motor commands. */
    //% blockId=zumo_rl_predict block="RL predict (motors disabled)"
    //% subcategory="RL Advanced" group="Predict" weight=81
    export function rlPredict(): boolean {
        if (!rlVerified || rlArmedState || rlBusy) return false;
        return zumoRLCore.predict();
    }

    /** Read last actor output as percent, before the hardware speed cap. */
    //% blockId=zumo_rl_output block="RL output %motor (-100 to 100)"
    //% subcategory="Reinforcement Learning" group="Predict" weight=88
    export function rlOutput(motor: ZumoMotor): number {
        if (motor != ZumoMotor.left && motor != ZumoMotor.right) return 0;
        if (!rlVerified) return 0;
        return zumoRLCore.outputQ14(motor) * 100 / 16384;
    }

    //% blockId=zumo_rl_output_normalized block="RL actor output for %motor (-1 to 1)"
    //% subcategory="RL Advanced" group="Predict" weight=79
    export function rlOutputNormalized(motor: ZumoMotor): number {
        return rlOutput(motor) / 100;
    }

    //% blockId=zumo_rl_hidden1 block="RL first hidden layer size"
    //% subcategory="RL Advanced" group="Model size" weight=78
    export function rlHidden1(): number { return zumoRLCore.hidden1(); }

    //% blockId=zumo_rl_hidden2 block="RL second hidden layer size"
    //% subcategory="RL Advanced" group="Model size" weight=77
    export function rlHidden2(): number { return zumoRLCore.hidden2(); }

    function setVector(values: number[]): boolean {
        if (!values || values.length != zumoRLCore.inputs()) return false;
        for (let i = 0; i < values.length; i++) {
            if (!zumoRLCore.setNormalized(i, values[i])) return false;
        }
        return true;
    }

    /** Supply the full observation in training order; outputs are not sent to motors. */
    //% blockId=zumo_rl_predict_vector block="RL predict from observation array $values (motors disabled)"
    //% subcategory="RL Advanced" group="Predict" weight=93
    export function rlPredictVector(values: number[]): boolean {
        if (!rlVerified || rlArmedState || rlBusy || rlUploadPending) return false;
        if (!values || values.length != zumoRLCore.inputs()) {
            zumoRLCore.reset();
            rlFaultState = ZumoRLFault.InputCount;
            return false;
        }
        if (!setVector(values)) {
            zumoRLCore.reset();
            rlFaultState = ZumoRLFault.Observation;
            return false;
        }
        rlFaultState = ZumoRLFault.None;
        return zumoRLCore.predict();
    }

    /** Read the five calibrated reflectance values left-to-right, 0 black, 1 white.
     * Returns an empty array on failure; do not substitute fake readings.
     */
    //% blockId=zumo_rl_floor_vector block="RL floor sensors (0 black to 1 white)"
    //% subcategory="Reinforcement Learning" group="Predict" weight=87
    export function rlReadFloorWhite(): number[] {
        if (!rlConfigured || rlBusy || rlUploadPending) return [];
        rlBusy = true;
        if (!readRLCalibratedInto(rlFloor)) {
            rlBusy = false;
            return [];
        }
        const result: number[] = [];
        for (let i = 0; i < 5; i++) result.push(whiteLevel(rlReverseOrder ? 4-i : i));
        rlBusy = false;
        return result;
    }

    /** Configure sensor polarity and physical orientation AFTER QTR calibration. */
    //% blockId=zumo_rl_floor_config block="RL floor: white reads low $whiteReadsLow | reverse left/right $reverseOrder | border threshold $threshold percent"
    //% whiteReadsLow.defl=true reverseOrder.defl=false threshold.defl=65 threshold.min=30 threshold.max=95
    //% subcategory="RL Advanced" group="Setup" weight=97
    export function rlConfigureFloor(whiteReadsLow: boolean, reverseOrder: boolean, threshold: number): boolean {
        if (rlArmedState || rlBusy || !(threshold >= 30 && threshold <= 95)) return false;
        rlWhiteLow = whiteReadsLow;
        rlReverseOrder = reverseOrder;
        rlWhiteThreshold = threshold;
        rlConfigured = true;
        return true;
    }

    /** Limit hardware motor requests. Default 25%; increase only after safe tests. */
    //% blockId=zumo_rl_max_motor block="RL maximum motor speed $percent percent"
    //% percent.min=1 percent.max=100 percent.defl=25
    //% subcategory="RL Advanced" group="Setup" weight=96
    export function rlSetMaxMotorSpeed(percent: number): boolean {
        if (rlArmedState || rlBusy || !(percent >= 1 && percent <= 100)) return false;
        rlMaxPercent = Math.floor(percent);
        return true;
    }

    function whiteLevel(index: number): number {
        const v = rlFloor[index] / 1000;
        return rlWhiteLow ? 1 - v : v;
    }

    function whiteDetected(): boolean {
        for (let i = 0; i < 5; i++) {
            if (whiteLevel(i) * 100 >= rlWhiteThreshold) return true;
        }
        return false;
    }

    function stopWithFault(fault: ZumoRLFault): void {
        rlArmedState = false;
        rlFaultState = fault;
        rlPrevLeft = 0;
        rlPrevRight = 0;
        stopMotor(ZumoMotor.All);
    }

    function watchdog(): void {
        // Cooperative software monitor, not a hardware watchdog. Runs only
        // after explicit arming; no automatic motor movement.
        while (true) {
            pause(10);
            if (rlArmedState) {
                if (getZumoButtonState()) stopWithFault(ZumoRLFault.Button);
                else if (control.millis() - rlLastStep > 250)
                    stopWithFault(ZumoRLFault.Timeout);
                else if (!rlBusy) {
                    // Separate boundary check between actor steps. Same QTR
                    // storage and sensor pins; do not use manual QTR reads while armed.
                    rlBusy = true;
                    if (!readRLCalibratedInto(rlFloor))
                        stopWithFault(ZumoRLFault.Calibration);
                    else if (whiteDetected()) stopWithFault(ZumoRLFault.Border);
                    rlBusy = false;
                }
            }
        }
    }

    /** Arm only an explicitly drive-enabled checkpoint; does not start motors. */
    //% blockId=zumo_rl_arm block="RL arm guarded motor controller"
    //% subcategory="RL Advanced" group="Drive" weight=94
    export function rlArm(): boolean {
        if (rlArmedState || rlBusy || rlUploadPending) return false;
        if (!zumoRLCore.canDrive()) { rlFaultState = ZumoRLFault.Disabled; return false; }
        if (!rlVerified) { rlFaultState = ZumoRLFault.BadModel; return false; }
        if (!rlStressPassed) { rlFaultState = ZumoRLFault.Timing; return false; }
        if (!probeMemory()) { rlFaultState = ZumoRLFault.Memory; return false; }
        if (!rlConfigured || !readRLCalibratedInto(rlFloor)) {
            rlFaultState = ZumoRLFault.Calibration; return false;
        }
        if (whiteDetected()) { rlFaultState = ZumoRLFault.Border; return false; }
        if (getZumoButtonState()) { rlFaultState = ZumoRLFault.Button; return false; }
        stopMotor(ZumoMotor.All);
        zumoRLCore.reset();
        rlPrevLeft = 0;
        rlPrevRight = 0;
        rlFaultState = ZumoRLFault.None;
        rlLastStep = control.millis();
        rlArmedState = true;
        if (!rlWatchdogStarted) {
            rlWatchdogStarted = true;
            control.runInParallel(watchdog);
        }
        return true;
    }

    function setFloorAndProximity(left: number, front: number, right: number): boolean {
        return zumoRLCore.setNormalized(0, whiteLevel(rlReverseOrder ? 4 : 0)) &&
            zumoRLCore.setNormalized(1, whiteLevel(2)) &&
            zumoRLCore.setNormalized(2, whiteLevel(rlReverseOrder ? 0 : 4)) &&
            zumoRLCore.setNormalized(3, left) &&
            zumoRLCore.setNormalized(4, front) &&
            zumoRLCore.setNormalized(5, right);
    }

    function drive(n: number, left: number, front: number, right: number,
        trackLeft: number, trackRight: number): boolean {
        if (!rlArmedState || rlBusy) return false;
        if (zumoRLCore.inputs() != n) { stopWithFault(ZumoRLFault.InputCount); return false; }
        if (control.millis() - rlLastStep > 250) { stopWithFault(ZumoRLFault.Timeout); return false; }
        if (getZumoButtonState()) { stopWithFault(ZumoRLFault.Button); return false; }
        rlBusy = true;
        if (!readRLCalibratedInto(rlFloor)) {
            stopWithFault(ZumoRLFault.Calibration); rlBusy = false; return false;
        }
        if (whiteDetected()) {
            stopWithFault(ZumoRLFault.Border); rlBusy = false; return false;
        }
        if (!setFloorAndProximity(left, front, right) ||
            (n == 10 && (!zumoRLCore.setNormalized(6, trackLeft) ||
                !zumoRLCore.setNormalized(7, trackRight) ||
                !zumoRLCore.setQ14(8, rlPrevLeft) ||
                !zumoRLCore.setQ14(9, rlPrevRight)))) {
            stopWithFault(ZumoRLFault.Observation); rlBusy = false; return false;
        }
        if (!zumoRLCore.predict()) {
            stopWithFault(ZumoRLFault.BadModel); rlBusy = false; return false;
        }
        return driveOutputs();
    }

    function driveOutputs(): boolean {
        // Previous commands match simulation: raw actor outputs before clipping
        // by the hardware speed cap. A fault clears the history.
        const a = zumoRLCore.outputQ14(0);
        const b = zumoRLCore.outputQ14(1);
        if (!rlArmedState || getZumoButtonState()) {
            stopWithFault(ZumoRLFault.Button); rlBusy = false; return false;
        }
        if (control.millis() - rlLastStep > 250) {
            stopWithFault(ZumoRLFault.Timeout); rlBusy = false; return false;
        }
        rlLastStep = control.millis();
        runMotor(ZumoMotor.left, Math.round(a * rlMaxPercent / 16384));
        if (rlArmedState) runMotor(ZumoMotor.right, Math.round(b * rlMaxPercent / 16384));
        if (!rlArmedState) {
            stopMotor(ZumoMotor.All); rlBusy = false; return false;
        }
        rlPrevLeft = a;
        rlPrevRight = b;
        rlBusy = false;
        return true;
    }

    /** Supply a full fresh observation vector. Independent calibrated floor,
     * button, timeout and capped motor safety checks still apply.
     */
    //% blockId=zumo_rl_drive_vector block="RL guarded drive from observation array $values"
    //% subcategory="RL Advanced" group="Drive" weight=90
    export function rlDriveVector(values: number[]): boolean {
        if (!rlArmedState || rlBusy || rlUploadPending) return false;
        if (control.millis() - rlLastStep > 250) { stopWithFault(ZumoRLFault.Timeout); return false; }
        if (getZumoButtonState()) { stopWithFault(ZumoRLFault.Button); return false; }
        rlBusy = true;
        if (!readRLCalibratedInto(rlFloor)) {
            stopWithFault(ZumoRLFault.Calibration); rlBusy = false; return false;
        }
        if (whiteDetected()) {
            stopWithFault(ZumoRLFault.Border); rlBusy = false; return false;
        }
        if (!values || values.length != zumoRLCore.inputs()) {
            stopWithFault(ZumoRLFault.InputCount); rlBusy = false; return false;
        }
        if (!setVector(values)) {
            stopWithFault(ZumoRLFault.Observation); rlBusy = false; return false;
        }
        if (!zumoRLCore.predict()) {
            stopWithFault(ZumoRLFault.BadModel); rlBusy = false; return false;
        }
        return driveOutputs();
    }

    /** Six-input policy: fresh normalized proximity L/F/R; 0 = none, 1 = near. */
    //% blockId=zumo_rl_step6 block="RL drive 6 inputs | proximity L $left F $front R $right"
    //% subcategory="RL Advanced" group="Drive" weight=92
    export function rlDriveStep6(left: number, front: number, right: number): boolean {
        return drive(6, left, front, right, 0, 0);
    }

    /** Ten-input policy adds normalized signed track speed; previous commands are automatic. */
    //% blockId=zumo_rl_step10 block="RL drive 10 inputs | proximity L $left F $front R $right | track speed L $trackLeft R $trackRight"
    //% subcategory="RL Advanced" group="Drive" weight=91
    export function rlDriveStep10(left: number, front: number, right: number,
        trackLeft: number, trackRight: number): boolean {
        return drive(10, left, front, right, trackLeft, trackRight);
    }

    //% blockId=zumo_rl_stop block="stop RL driving"
    //% subcategory="Reinforcement Learning" group="Drive" weight=77
    export function rlStop(): void { stopWithFault(ZumoRLFault.Stopped); }

    //% blockId=zumo_rl_armed block="RL is armed"
    //% subcategory="RL Advanced" group="Drive" weight=89
    export function rlIsArmed(): boolean { return rlArmedState; }

    //% blockId=zumo_rl_fault block="RL last fault code"
    //% subcategory="RL Advanced" group="Drive" weight=88
    export function rlFault(): ZumoRLFault { return rlFaultState; }

    //% blockId=zumo_rl_drive_enabled block="RL checkpoint allows motor arming"
    //% subcategory="RL Advanced" group="Drive" weight=84
    export function rlDriveEnabled(): boolean { return zumoRLCore.canDrive(); }
}
