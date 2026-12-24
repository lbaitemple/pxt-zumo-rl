# Motor-disabled diagnostic firmware

> **Historical v0.1 documentation/firmware.** For the new v0.2 paste workflow, see [the repository README](../README.md). Earlier native builds do not validate the new source.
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
