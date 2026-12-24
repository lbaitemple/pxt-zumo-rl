"""Reproducible MakeCode Maker native link and flash-size matrix.
Install pxt-maker@0.15.70 with npm in a separate directory.
python3 tests/native_build.py --maker-root /path/to/node_modules/pxt-maker
Compile-only synthetic enabled fixtures never shipped/flashed.
"""
import argparse, contextlib, io, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from export_makecode import export
from verify import random_actor

# Exercise the RL related APIs, floor calibration, OLED and IMU to force linker
# inclusion. This is a compile-only harness, NEVER upload this program.
MAIN = """
zumo.createI2C(pins.SCL, pins.SDA)
zumo.init(128, 64)
zumo.enableIMU()
zumo.Initialization(Lightype.DIGITAL)
let imu = zumo.readIMU(ZumoIMUMode.ACC, ZumoIMUDirection.X)
let ok = zumo.rlInitialize("POLICY_HEX_PLACEHOLDER")
let width1 = zumo.rlHidden1()
let width2 = zumo.rlHidden2()
let floor = zumo.rlReadFloorWhite()
let obs = [0, 0, 0, 0, 0, -0.1, 0.2, 0.5]
let vecOK = zumo.rlPredictVector(obs)
let normOut = zumo.rlOutputNormalized(ZumoMotor.left)
let vectorDrive = zumo.rlDriveVector(obs)
zumo.rlStartWeightLoader()
let n = zumo.rlInputCount()
let s = zumo.rlStaticBytes()
let w = zumo.rlScratchBytes()
let t = zumo.rlInferenceMicros()
let ram = zumo.rlBoardRAMBytes()
let memory = zumo.rlCheckMemory()
let heap = zumo.rlFreeHeapBytes()
let largest = zumo.rlLargestHeapBlockBytes()
let minimum = zumo.rlMinObservedHeapBytes()
let stress = zumo.rlStressTest(500)
let worst = zumo.rlWorstInferenceMicros()
let set = zumo.rlSetObservation(0, 0.2)
let pred = zumo.rlPredict()
let a = zumo.rlOutput(ZumoMotor.left)
let b = zumo.rlOutput(ZumoMotor.right)
let configured = zumo.rlConfigureFloor(true, false, 65)
let cap = zumo.rlSetMaxMotorSpeed(25)
let arm = zumo.rlArm()
let step6 = zumo.rlDriveStep6(0, 0, 0)
let step10 = zumo.rlDriveStep10(0, 0, 0, 0, 0)
let armed = zumo.rlIsArmed()
let fault = zumo.rlFault()
let enabled = zumo.rlDriveEnabled()
zumo.rlStop()
zumo.writeStringNewLine("compile only")
zumo.writeNumNewLine(heap+largest+minimum+worst+imu)
"""

def run(cmd,cwd):
    r=subprocess.run(cmd,cwd=cwd,text=True,capture_output=True)
    if r.returncode: raise RuntimeError(r.stdout+"\n"+r.stderr)
    return r.stdout

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maker-root",type=Path,required=True)
    args=ap.parse_args()
    maker=args.maker_root.resolve()
    cli=maker.parent/"pxt-core"/"built"/"pxt.js"
    if not cli.is_file(): cli=maker/"node_modules"/"pxt-core"/"built"/"pxt.js"
    version=json.loads((maker/"package.json").read_text())["version"]
    results=[]
    with tempfile.TemporaryDirectory(prefix="zumo-rl-compile-",dir=maker) as dir:
        d=Path(dir)
        manifest=json.loads((ROOT/"pxt.json").read_text())
        for name in manifest["files"]:
            shutil.copyfile(ROOT/name,d/name)
        manifest["files"].append("main.ts")
        (d/"pxt.json").write_text(json.dumps(manifest))
        (d/"main.ts").write_text(MAIN)
        run(["node",str(cli),"install"],d)
        for n,a,b in [(6,8,8),(8,4,4),(8,16,16),(8,16,32),(10,32,32),(16,32,32)]:
            with contextlib.redirect_stdout(io.StringIO()):
                policy=export(random_actor(n,a,b),d/"rlWeights.ts","compile only synthetic fixture",True,runtime_out=d/"actor.rlw")
            (d/"main.ts").write_text(MAIN.replace("POLICY_HEX_PLACEHOLDER",(d/"actor.rlw").read_bytes().hex()))
            run(["node",str(cli),"build"],d)
            asm=(d/"built"/"binary.asm").read_text()
            match=re.search(r"total bytes: (\d+) .*? with (\d+) free",asm)
            if not match: raise RuntimeError("Flash summary unavailable")
            result=dict(dimensions=[n,a,b,2],native_compiler_flash_bytes=int(match[1]),native_compiler_flash_free_bytes=int(match[2]),
                static_payload_bytes=policy["static_payload_bytes"],mutable_activation_payload_bytes=policy["mutable_activation_payload_bytes"],
                uf2_file_bytes=(d/"built"/"binary.uf2").stat().st_size,status="PASS")
            results.append(result)
            print(json.dumps(result),flush=True)
    out=dict(target="maker",target_version=version,board="sparkfun-samd21-dev-breakout",flash_capacity_bytes=262144,
             test="native compile/link including actor, guarded motor adapter, QTR calibration, OLED and IMU; synthetic temporary models; no flashing or measured RAM",
             results=results)
    (ROOT/"docs"/"native-text-build-results.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":main()
