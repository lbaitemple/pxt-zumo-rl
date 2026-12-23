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

    export function inputs(): number { return zumoRLModel.inputs; }

    export function scratchBytes(): number {
        return 2 * (inputs() + zumoRLModel.hidden1 + zumoRLModel.hidden2 + 2);
    }

    export function staticBytes(): number {
        return zumoRLModel.data.length + zumoRLModel.tanhTable.length +
            zumoRLModel.vectors.length;
    }

    function layerBytes(nin: number, nout: number): number {
        return (4 + 2 * nin) * nout;
    }

    // Verify every neuron before allocating or executing the actor.
    function layerSafe(offset: number, nin: number, nout: number, shift: number): boolean {
        if (shift < 0 || shift > 14) return false;
        for (let j = 0; j < nout; j++) {
            let bound = Math.abs(read32(zumoRLModel.data, offset));
            offset += 4;
            if (bound > ACC_LIMIT) return false;
            for (let i = 0; i < nin; i++) {
                bound += Q * Math.abs(read16(zumoRLModel.data, offset));
                offset += 2;
                if (bound > ACC_LIMIT) return false;
            }
        }
        return true;
    }

    export function prepare(): boolean {
        if (prepared) return true;
        const n = inputs();
        const a = zumoRLModel.hidden1;
        const b = zumoRLModel.hidden2;
        if ((n != 6 && n != 10) || a < 1 || a > 32 || b < 1 || b > 32)
            return false;
        const l0 = layerBytes(n, a);
        const l1 = layerBytes(a, b);
        const l2 = layerBytes(b, 2);
        if (zumoRLModel.data.length != l0 + l1 + l2 ||
            zumoRLModel.tanhTable.length != 514 ||
            zumoRLModel.tests != 8 ||
            zumoRLModel.vectors.length != zumoRLModel.tests * (n + 2) * 2)
            return false;
        if (!layerSafe(0, n, a, zumoRLModel.shift0) ||
            !layerSafe(l0, a, b, zumoRLModel.shift1) ||
            !layerSafe(l0 + l1, b, 2, zumoRLModel.shift2)) return false;
        // One reusable mutable Buffer. At maximum supported size: 152 bytes.
        work = pins.createBuffer(scratchBytes());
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
            let acc = read32(zumoRLModel.data, offset);
            offset += 4;
            for (let i = 0; i < nin; i++) {
                acc += get(inputOffset + i) * read16(zumoRLModel.data, offset);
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
        const a = zumoRLModel.hidden1;
        const b = zumoRLModel.hidden2;
        const l0 = layerBytes(n, a);
        const l1 = layerBytes(a, b);
        const start = control.micros();
        dense(0, 0, n, n, a, zumoRLModel.shift0);
        dense(l0, n, n+a, a, b, zumoRLModel.shift1);
        dense(l0+l1, n+a, n+a+b, b, 2, zumoRLModel.shift2);
        elapsedUs = Math.max(0, control.micros() - start);
        return true;
    }

    export function outputQ14(motor: number): number {
        if (!prepared || (motor != 0 && motor != 1)) return 0;
        return get(inputs() + zumoRLModel.hidden1 + zumoRLModel.hidden2 + motor);
    }

    export function inferenceUs(): number { return elapsedUs; }

    // Exact comparison of eight exported fixed-point vectors. No motor I/O.
    export function selfTest(): boolean {
        if (!prepare()) return false;
        const n = inputs();
        for (let t = 0; t < zumoRLModel.tests; t++) {
            const offset = t * (n + 2) * 2;
            for (let i = 0; i < n; i++) {
                if (!setQ14(i, read16(zumoRLModel.vectors, offset + i * 2))) {
                    reset(); return false;
                }
            }
            if (!predict() ||
                outputQ14(0) != read16(zumoRLModel.vectors, offset + n * 2) ||
                outputQ14(1) != read16(zumoRLModel.vectors, offset + (n + 1) * 2)) {
                reset(); return false;
            }
        }
        reset();
        return true;
    }
}
