/**
 * Fixed-point deterministic actor. No allocations in the forward pass.
 * Model weights/biases, tanh LUT and test vectors are compile-time hex buffers.
 * Activation is signed Q14. Each layer has a power-of-two coefficient scale.
 */
namespace zumoRLCore {
    const Q = 16384;
    const ACC_LIMIT = 536870911;
    let work: Buffer = null;
    let prepared = false;
    let elapsedUs = 0;
    // The original compiled model remains the fallback; a verified packet can
    // replace it in SRAM. The packet itself is kept as the active coefficient bank.
    let modelInputs = zumoRLModel.inputs;
    let modelH1 = zumoRLModel.hidden1;
    let modelH2 = zumoRLModel.hidden2;
    let modelShift0 = zumoRLModel.shift0;
    let modelShift1 = zumoRLModel.shift1;
    let modelShift2 = zumoRLModel.shift2;
    let modelDrive = zumoRLModel.canDrive;
    let modelData = zumoRLModel.data;
    let modelVectors = zumoRLModel.vectors;
    let dataStart = 0;
    let vectorsStart = 0;
    let dataLength = zumoRLModel.data.length;
    let vectorsLength = zumoRLModel.vectors.length;
    let runtimeLoaded = false;
    export function canDrive(): boolean { return modelDrive; }
    export function isRuntimeLoaded(): boolean { return runtimeLoaded; }
    export function hidden1(): number { return modelH1; }
    export function hidden2(): number { return modelH2; }


    function read16(buf: Buffer, byteOffset: number): number {
        return buf.getNumber(NumberFormat.Int16LE, byteOffset);
    }

    function read32(buf: Buffer, byteOffset: number): number {
        return buf.getNumber(NumberFormat.Int32LE, byteOffset);
    }

    function put(index: number, value: number): void {
        work.setNumber(NumberFormat.Int16LE, index * 2, value);
    }

    function get(index: number): number {
        return read16(work, index * 2);
    }

    export function inputs(): number { return modelInputs; }

    export function scratchBytes(): number {
        return 2 * (inputs() + modelH1 + modelH2 + 2);
    }

    export function staticBytes(): number {
        return dataLength + zumoRLModel.tanhTable.length +
            vectorsLength;
    }

    function layerBytes(nin: number, nout: number): number {
        return (4 + 2 * nin) * nout;
    }

    // Verify every neuron before allocating or executing the actor.
    function layerSafe(offset: number, nin: number, nout: number, shift: number): boolean {
        if (shift < 0 || shift > 14) return false;
        for (let j = 0; j < nout; j++) {
            let bound = Math.abs(read32(modelData, dataStart + offset));
            offset += 4;
            if (bound > ACC_LIMIT) return false;
            for (let i = 0; i < nin; i++) {
                bound += Q * Math.abs(read16(modelData, dataStart + offset));
                offset += 2;
                if (bound > ACC_LIMIT) return false;
            }
        }
        return true;
    }

    export function prepare(): boolean {
        if (prepared) return true;
        const n = inputs();
        const a = modelH1;
        const b = modelH2;
        if ((n != 6 && n != 10) || a < 1 || a > 32 || b < 1 || b > 32)
            return false;
        const l0 = layerBytes(n, a);
        const l1 = layerBytes(a, b);
        const l2 = layerBytes(b, 2);
        if (dataLength != l0 + l1 + l2 ||
            zumoRLModel.tanhTable.length != 514 ||
            zumoRLModel.tests != 8 ||
            vectorsLength != zumoRLModel.tests * (n + 2) * 2)
            return false;
        if (!layerSafe(0, n, a, modelShift0) ||
            !layerSafe(l0, a, b, modelShift1) ||
            !layerSafe(l0 + l1, b, 2, modelShift2)) return false;
        // One reusable mutable Buffer. At maximum supported size: 152 bytes.
        if (!work) work = pins.createBuffer(152);
        prepared = true;
        return true;
    }

    export function reset(): void {
        if (!prepared) return;
        for (let i = 0; i < scratchBytes() / 2; i++) put(i, 0);
    }

    function roundShift(value: number, shift: number): number {
        if (shift == 0) return value;
        const a = Math.abs(value);
        const r = (a + (1 << (shift - 1))) >> shift;
        return value < 0 ? -r : r;
    }

    function activation(value: number): number {
        const a = Math.min(Math.abs(value), 8 * Q);
        const index = a >> 9; // 512 Q14 units = 1/32
        const lo = read16(zumoRLModel.tanhTable, index * 2);
        const hi = read16(zumoRLModel.tanhTable, Math.min(index + 1, 256) * 2);
        const r = lo + (((hi - lo) * (a & 511) + 256) >> 9);
        return value < 0 ? -r : r;
    }

    function dense(offset: number, inputOffset: number, outputOffset: number,
        nin: number, nout: number, shift: number): void {
        for (let j = 0; j < nout; j++) {
            let acc = read32(modelData, dataStart + offset);
            offset += 4;
            for (let i = 0; i < nin; i++) {
                acc += get(inputOffset + i) * read16(modelData, dataStart + offset);
                offset += 2;
            }
            put(outputOffset + j, activation(roundShift(acc, shift)));
        }
    }

    // Float-to-Q14 only at boundary. NaN/Infinity and out-of-range inputs fail.
    export function setNormalized(index: number, value: number): boolean {
        if (!prepared || index < 0 || index >= inputs() || index != Math.floor(index))
            return false;
        const min = index < 6 ? 0 : -1;
        if (!(value >= min && value <= 1)) return false;
        put(index, Math.round(value * Q));
        return true;
    }

    export function setQ14(index: number, value: number): boolean {
        if (!prepared || index < 0 || index >= inputs() || index != Math.floor(index))
            return false;
        const min = index < 6 ? 0 : -Q;
        if (!(value >= min && value <= Q && value == Math.floor(value))) return false;
        put(index, value);
        return true;
    }

    export function predict(): boolean {
        if (!prepared) return false;
        const n = inputs();
        const a = modelH1;
        const b = modelH2;
        const l0 = layerBytes(n, a);
        const l1 = layerBytes(a, b);
        const start = control.micros();
        dense(0, 0, n, n, a, modelShift0);
        dense(l0, n, n+a, a, b, modelShift1);
        dense(l0+l1, n+a, n+a+b, b, 2, modelShift2);
        elapsedUs = Math.max(0, control.micros() - start);
        return true;
    }

    export function outputQ14(motor: number): number {
        if (!prepared || (motor != 0 && motor != 1)) return 0;
        return get(inputs() + modelH1 + modelH2 + motor);
    }

    export function inferenceUs(): number { return elapsedUs; }

    // Exact comparison of eight exported fixed-point vectors. No motor I/O.
    export function selfTest(): boolean {
        if (!prepare()) return false;
        const n = inputs();
        for (let t = 0; t < zumoRLModel.tests; t++) {
            const offset = t * (n + 2) * 2;
            for (let i = 0; i < n; i++) {
                if (!setQ14(i, read16(modelVectors, vectorsStart + offset + i * 2))) {
                    reset(); return false;
                }
            }
            if (!predict() ||
                outputQ14(0) != read16(modelVectors, vectorsStart + offset + n * 2) ||
                outputQ14(1) != read16(modelVectors, vectorsStart + offset + (n + 1) * 2)) {
                reset(); return false;
            }
        }
        reset();
        return true;
    }
    // RLW1 format: 12-byte header, packed rows, 8 exact test records,
    // CRC16-CCITT-FALSE little endian. Never called while motors are armed.
    function byteAt(packet: Buffer, offset: number): number {
        return packet.getNumber(NumberFormat.UInt8LE, offset);
    }
    export function packetCRC(packet: Buffer, count: number): number {
        let crc = 65535;
        for (let i = 0; i < count; i++) {
            crc ^= byteAt(packet, i) << 8;
            for (let bit = 0; bit < 8; bit++)
                crc = ((crc << 1) ^ ((crc & 32768) ? 4129 : 0)) & 65535;
        }
        return crc;
    }

    /** Transactional model replacement. On failure keep the previous bank. */
    export function installPacket(packet: Buffer): boolean {
        if (!packet || packet.length < 14 || packet.length > 3286) return false;
        if (byteAt(packet, 0) != 90 || byteAt(packet, 1) != 82 ||
            byteAt(packet, 2) != 76 || byteAt(packet, 3) != 49) return false;
        const n = byteAt(packet, 4);
        const a = byteAt(packet, 5);
        const b = byteAt(packet, 6);
        const s0 = byteAt(packet, 7);
        const s1 = byteAt(packet, 8);
        const s2 = byteAt(packet, 9);
        const drive = byteAt(packet, 10);
        if ((n != 6 && n != 10) || a < 1 || a > 32 || b < 1 || b > 32 ||
            s0 > 14 || s1 > 14 || s2 > 14 || drive > 1 || byteAt(packet, 11) != 8)
            return false;
        const dl = layerBytes(n, a) + layerBytes(a, b) + layerBytes(b, 2);
        const vl = 8 * (n + 2) * 2;
        if (packet.length != 12 + dl + vl + 2) return false;
        const expected = byteAt(packet, packet.length - 2) + 256 * byteAt(packet, packet.length - 1);
        if (packetCRC(packet, packet.length - 2) != expected) return false;

        const oldN = modelInputs, oldA = modelH1, oldB = modelH2;
        const oldS0 = modelShift0, oldS1 = modelShift1, oldS2 = modelShift2;
        const oldDrive = modelDrive, oldData = modelData, oldVectors = modelVectors;
        const oldDS = dataStart, oldVS = vectorsStart, oldDL = dataLength, oldVL = vectorsLength;
        const oldPrepared = prepared;
        modelInputs = n; modelH1 = a; modelH2 = b;
        modelShift0 = s0; modelShift1 = s1; modelShift2 = s2;
        modelDrive = drive == 1;
        modelData = packet; modelVectors = packet;
        dataStart = 12; vectorsStart = 12 + dl;
        dataLength = dl; vectorsLength = vl;
        prepared = false;
        if (!selfTest()) {
            modelInputs = oldN; modelH1 = oldA; modelH2 = oldB;
            modelShift0 = oldS0; modelShift1 = oldS1; modelShift2 = oldS2;
            modelDrive = oldDrive; modelData = oldData; modelVectors = oldVectors;
            dataStart = oldDS; vectorsStart = oldVS; dataLength = oldDL; vectorsLength = oldVL;
            prepared = oldPrepared;
            reset();
            return false;
        }
        runtimeLoaded = true;
        return true;
    }
}
