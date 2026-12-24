# Motor-disabled diagnostic firmware
`Zumo_RL_SAMD21_SelfTest.uf2` is built for **SparkFun SAMD21 Dev Breakout**,
MakeCode Maker target 0.15.70, from `examples/serial_selftest.ts.txt` and the
synthetic fixture `rlWeights.ts`. It NEVER calls runMotor or arms the controller.

With tracks raised and motor power disabled, put your board into its UF2
bootloader mode and copy the file to the bootloader drive, if your board has
the compatible MakeCode UF2 bootloader. Otherwise use MakeCode to build and
download the source example. This replaces the current firmware, so retain
your existing project first. Open the board's serial monitor to see results
repeated every 3 s. LED on means the stress test passed; LED off means review
the serial fault code. Confirm actor/stress pass, managed heap >= 4096,
largest block >= 1024, and worst inference <= 50000 microseconds.
This serial-only test verifies the actor, not the eventual application's full
runtime memory. Re-test after adding display, IMU and sensor processing.

## Runtime loader diagnostic (new)
Zumo_RL_Runtime_Loader_Diagnostic.uf2: Maker v0.15.80, SparkFun SAMD21 Dev
Breakout. Source examples/runtime_loader.ts.txt. No arm or motor drive step
is called. Upload weights via 3.3 V USB-UART (TX→D0, RX→D1, GND→GND).
The original SelfTest UF2 above is legacy and does not accept weight packets.
Keep motor power disconnected and tracks lifted; actual hardware operation is
not verified here.
