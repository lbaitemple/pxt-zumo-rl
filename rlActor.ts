/**
 * Fixed-point deterministic actor. No allocations in the forward pass.
 * Supports compiled fallback and validated packed model text in RAM.
 * Activation is signed Q14. Each layer has a power-of-two coefficient scale.
 */
namespace zumoRLCore {
    const Q = 16384;
    const ACC_LIMIT = 536870911;
    let work: Buffer = null;
    let prepared = false;
    let elapsedUs = 0;
    let packet: Buffer = null;
    export const maxPacketBytes = 3766;
    function data(): Buffer { return packet ? packet : zumoRLModel.data; }
    function dataOffset(): number { return packet ? 12 : 0; }
    function byteAt(buf: Buffer, index: number): number {
        return buf.getNumber(NumberFormat.UInt8LE, index);
    }
    function shift(k: number): number {
        if (packet) return byteAt(packet, 7 + k);
        if (k == 0) return zumoRLModel.shift0;
        if (k == 1) return zumoRLModel.shift1;
        return zumoRLModel.shift2;
    }
    export function hidden1(): number { return packet ? byteAt(packet, 5) : zumoRLModel.hidden1; }
    export function hidden2(): number { return packet ? byteAt(packet, 6) : zumoRLModel.hidden2; }
    export function canDrive(): boolean { return packet ? byteAt(packet, 10) == 1 : zumoRLModel.canDrive; }
    export function isRuntimeLoaded(): boolean { return !!packet; }
    // Legacy 6/10 profiles, new 7/8 sensor profiles, other widths signed.
    export function unsignedInput(index: number): boolean {
        const n = inputs();
        if (n == 6 || n == 10) return index < 6;
        if (n == 7 || n == 8) return index < 5 || (n == 8 && index == 7);
        return false;
    }
    export function packetCRC(buf: Buffer, length: number): number {
        let crc = 65535;
        for (let i = 0; i < length; i++) {
            crc = crc ^ (byteAt(buf, i) << 8);
            for (let b = 0; b < 8; b++)
                crc = ((crc << 1) ^ ((crc & 32768) ? 4129 : 0)) & 65535;
        }
        return crc;
    }
    function hexDigit(c: number): number {
        if (c >= 48 && c <= 57) return c - 48;
        if (c >= 65 && c <= 70) return c - 55;
        if (c >= 97 && c <= 102) return c - 87;
        return -1;
    }
    export function textSize(text: string): number {
        if (!text || text.length % 2 != 0) return 0;
        const len = text.length / 2;
        if (len < 14 || len > maxPacketBytes) return 0;
        for (let i = 0; i < text.length; i++)
            if (hexDigit(text.charCodeAt(i)) < 0) return 0;
        return len;
    }
    export function loadText(text: string): boolean {
        const len = textSize(text);
        if (!len) return false;
        const candidate = pins.createBuffer(len);
        for (let i = 0; i < len; i++) {
            candidate.setNumber(NumberFormat.UInt8LE, i,
                hexDigit(text.charCodeAt(2*i)) * 16 + hexDigit(text.charCodeAt(2*i+1)));
        }
        return installPacket(candidate);
    }
    // Validate the byte format before changing the active bank. Restore old
    // bank on self-test failure; controller independently clears verification.
    export function installPacket(candidate: Buffer): boolean {
        if (!candidate || candidate.length < 14 || candidate.length > maxPacketBytes) return false;
        if (byteAt(candidate, 0) != 90 || byteAt(candidate, 1) != 82 ||
            byteAt(candidate, 2) != 76 || byteAt(candidate, 3) != 49) return false;
        const n = byteAt(candidate, 4), a = byteAt(candidate, 5), b = byteAt(candidate, 6);
        if (n < 1 || n > 16 || a < 1 || a > 32 || b < 1 || b > 32 ||
            byteAt(candidate, 10) > 1 || byteAt(candidate, 11) != 8) return false;
        const packed = layerBytes(n,a) + layerBytes(a,b) + layerBytes(b,2);
        if (candidate.length != 14 + packed + 16*(n+2)) return false;
        const end = candidate.length - 2;
        if (packetCRC(candidate, end) != byteAt(candidate,end) + 256*byteAt(candidate,end+1)) return false;
        const old = packet;
        const oldWork = work;
        const oldPrepared = prepared;
        packet = candidate;
        prepared = false;
        work = null;
        if (selfTest()) return true;
        packet = old;
        work = oldWork;
        prepared = oldPrepared;
        reset();
        return false;
    }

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

    export function inputs(): number { return packet ? byteAt(packet, 4) : zumoRLModel.inputs; }

    export function scratchBytes(): number {
        return 2 * (inputs() + hidden1() + hidden2() + 2);
    }

    export function staticBytes(): number {
        return (packet ? packet.length : zumoRLModel.data.length + zumoRLModel.vectors.length) + zumoRLModel.tanhTable.length;
    }

    function layerBytes(nin: number, nout: number): number {
        return (4 + 2 * nin) * nout;
    }

    // Verify every neuron before allocating or executing the actor.
    function layerSafe(offset: number, nin: number, nout: number, shift: number): boolean {
        if (shift < 0 || shift > 14) return false;
        for (let j = 0; j < nout; j++) {
            let bound = Math.abs(read32(data(), offset));
            offset += 4;
            if (bound > ACC_LIMIT) return false;
            for (let i = 0; i < nin; i++) {
                bound += Q * Math.abs(read16(data(), offset));
                offset += 2;
                if (bound > ACC_LIMIT) return false;
            }
        }
        return true;
    }

    export function prepare(): boolean {
        if (prepared) return true;
        const n = inputs();
        const a = hidden1();
        const b = hidden2();
        if ((n < 1 || n > 16) || a < 1 || a > 32 || b < 1 || b > 32)
            return false;
        const l0 = layerBytes(n, a);
        const l1 = layerBytes(a, b);
        const l2 = layerBytes(b, 2);
        if (zumoRLModel.tanhTable.length != 514) return false;
        if (!packet && (zumoRLModel.data.length != l0 + l1 + l2 ||
            zumoRLModel.tests != 8 || zumoRLModel.vectors.length != 16 * (n + 2))) return false;
        const start = dataOffset();
        if (!layerSafe(start, n, a, shift(0)) ||
            !layerSafe(start + l0, a, b, shift(1)) ||
            !layerSafe(start + l0 + l1, b, 2, shift(2))) return false;
        // One reusable mutable Buffer. At maximum supported size: 164 bytes.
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
            let acc = read32(data(), offset);
            offset += 4;
            for (let i = 0; i < nin; i++) {
                acc += get(inputOffset + i) * read16(data(), offset);
                offset += 2;
            }
            put(outputOffset + j, activation(roundShift(acc, shift)));
        }
    }

    // Float-to-Q14 only at boundary. NaN/Infinity and out-of-range inputs fail.
    export function setNormalized(index: number, value: number): boolean {
        if (!prepared || index < 0 || index >= inputs() || index != Math.floor(index))
            return false;
        const min = unsignedInput(index) ? 0 : -1;
        if (!(value >= min && value <= 1)) return false;
        put(index, Math.round(value * Q));
        return true;
    }

    export function setQ14(index: number, value: number): boolean {
        if (!prepared || index < 0 || index >= inputs() || index != Math.floor(index))
            return false;
        const min = unsignedInput(index) ? 0 : -Q;
        if (!(value >= min && value <= Q && value == Math.floor(value))) return false;
        put(index, value);
        return true;
    }

    export function predict(): boolean {
        if (!prepared) return false;
        const n = inputs();
        const a = hidden1();
        const b = hidden2();
        const l0 = layerBytes(n, a);
        const l1 = layerBytes(a, b);
        const start = control.micros();
        const base = dataOffset();
        dense(base, 0, n, n, a, shift(0));
        dense(base+l0, n, n+a, a, b, shift(1));
        dense(base+l0+l1, n+a, n+a+b, b, 2, shift(2));
        elapsedUs = Math.max(0, control.micros() - start);
        return true;
    }

    export function outputQ14(motor: number): number {
        if (!prepared || (motor != 0 && motor != 1)) return 0;
        return get(inputs() + hidden1() + hidden2() + motor);
    }

    export function inferenceUs(): number { return elapsedUs; }

    // Exact comparison of eight exported fixed-point vectors. No motor I/O.
    export function selfTest(): boolean {
        if (!prepare()) return false;
        const n = inputs();
        const vectors = packet ? packet : zumoRLModel.vectors;
        const start = packet ? 12 + layerBytes(n,hidden1()) + layerBytes(hidden1(),hidden2()) + layerBytes(hidden2(),2) : 0;
        for (let t = 0; t < 8; t++) {
            const offset = start + t * (n + 2) * 2;
            for (let i = 0; i < n; i++) {
                if (!setQ14(i, read16(vectors, offset + i * 2))) {
                    reset(); return false;
                }
            }
            if (!predict() ||
                outputQ14(0) != read16(vectors, offset + n * 2) ||
                outputQ14(1) != read16(vectors, offset + (n + 1) * 2)) {
                reset(); return false;
            }
        }
        reset();
        return true;
    }
}
