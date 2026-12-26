/** Stop-and-wait serial upload. Run once at startup, no remote motor-arm command. */
namespace zumo {
    let loaderStarted = false;
    let upload: Buffer = null;
    let received = 0;
    let lastByte = 0;
    let line = "";
    let discard = false;

    function reply(message: string): void { serial.writeLine("ZRL " + message); }
    function abortUpload(): void {
        if (upload) zumo.rlAbortRuntimeUpload();
        upload = null; received = 0;
    }
    function digit(c: number): number {
        if (c >= 48 && c <= 57) return c - 48;
        if (c >= 65 && c <= 70) return c - 55;
        if (c >= 97 && c <= 102) return c - 87;
        return -1;
    }
    function command(s: string): void {
        if (s == "ZRL HELLO") { reply("READY 1"); return; }
        if (s == "ZRL ABORT") { abortUpload(); reply("OK ABORT"); return; }
        if (s == "ZRL STOP") { abortUpload(); zumo.rlStop(); reply("OK STOP"); return; }
        if (s == "ZRL STATUS") {
            reply("STATUS " + (zumoRLCore.isRuntimeLoaded() ? "RAM" : "FLASH") + " " +
                zumo.rlInputCount() + " " + zumoRLCore.hidden1() + " " + zumoRLCore.hidden2());
            return;
        }
        if (s.indexOf("ZRL BEGIN ") == 0) {
            abortUpload();
            const size = parseInt(s.substr(10));
            if (!zumo.rlBeginRuntimeUpload(size)) { reply("ERR MEMORY_OR_BUSY"); return; }
            upload = pins.createBuffer(size); received = 0; lastByte = control.millis();
            reply("OK BEGIN"); return;
        }
        if (s.indexOf("ZRL DATA ") == 0) {
            const count = s.length - 9;
            if (!upload || count < 2 || count > 128 || count % 2 != 0 ||
                received + count / 2 > upload.length) {
                abortUpload(); reply("ERR LENGTH"); return;
            }
            for (let i = 9; i < s.length; i += 2) {
                const a = digit(s.charCodeAt(i)), b = digit(s.charCodeAt(i + 1));
                if (a < 0 || b < 0) { abortUpload(); reply("ERR HEX"); return; }
                upload.setNumber(NumberFormat.UInt8LE, received, a * 16 + b);
                received++;
            }
            lastByte = control.millis();
            reply("OK DATA " + received); return;
        }
        if (s == "ZRL END") {
            if (!upload || received != upload.length) {
                abortUpload(); reply("ERR INCOMPLETE"); return;
            }
            const candidate = upload;
            upload = null; received = 0;
            if (zumo.rlFinishRuntimeUpload(candidate)) reply("OK MODEL");
            else reply("ERR MODEL");
            return;
        }
        if (s == "ZRL STRESS") {
            if (upload) { reply("ERR BUSY"); return; }
            const ok = zumo.rlStressTest(500);
            if (ok) reply("OK STRESS " + zumo.rlWorstInferenceMicros() + " " + zumo.rlFreeHeapBytes());
            else reply("ERR STRESS " + zumo.rlFault());
            return;
        }
        reply("ERR COMMAND");
    }
    function service(): void {
        while (true) {
            if (upload && control.millis() - lastByte > 5000) {
                abortUpload(); line = ""; discard = false; reply("ERR TIMEOUT");
            }
            const part = serial.readString();
            for (let i = 0; i < part.length; i++) {
                const ch = part.charAt(i);
                if (ch == "\n") {
                    if (discard) { abortUpload(); reply("ERR LINE"); }
                    else if (line.length > 0) command(line);
                    line = ""; discard = false;
                } else if (ch != "\r" && !discard) {
                    if (line.length >= 144) { line = ""; discard = true; }
                    else line += ch;
                }
            }
            pause(10);
        }
    }
    /** USB-to-UART serial loader. Only the local MakeCode program can arm the motors. */
    //% blockId=zumo_rl_serial_loader block="RL start USB-UART weight loader"
    //% subcategory="RL Advanced" group="USB loader" weight=101
    export function rlStartWeightLoader(): void {
        if (loaderStarted) return;
        loaderStarted = true;
        serial.setBaudRate(BaudRate.BaudRate115200);
        serial.setRxBufferSize(256);
        control.runInParallel(service);
    }
    //% blockId=zumo_rl_loaded_ram block="RL model loaded from serial"
    //% subcategory="RL Advanced" group="USB loader" weight=83
    export function rlRuntimeModelLoaded(): boolean { return zumoRLCore.isRuntimeLoaded(); }
}
