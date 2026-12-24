"""Host verification of exporter, actual TS inference, and guarded controller.
Run: python3 tests/verify.py. Needs NumPy and Node.js 22.7+.
This is not a hardware simulation or PXT compiler test.
"""
import contextlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from export_makecode import export, fixture, validate, quantize

PRELUDE = r"""
import assert from "node:assert/strict";
enum NumberFormat { Int16LE, Int32LE, UInt8LE }
class TestBuffer {
    bytes: any;
    constructor(data: any) { this.bytes = data; }
    get length() { return this.bytes.length; }
    getNumber(fmt: NumberFormat, off: number) {
        if (fmt === NumberFormat.UInt8LE) return this.bytes.readUInt8(off);
        return fmt === NumberFormat.Int16LE ? this.bytes.readInt16LE(off) : this.bytes.readInt32LE(off);
    }
    setNumber(fmt: NumberFormat, off: number, v: number) {
        if (fmt === NumberFormat.UInt8LE) this.bytes.writeUInt8(v, off);
        else if (fmt === NumberFormat.Int16LE) this.bytes.writeInt16LE(v, off);
        else this.bytes.writeInt32LE(v, off);
    }
}
function hex(parts: TemplateStringsArray) {return new TestBuffer(Buffer.from(parts[0].replace(/\s/g,''),'hex'));}
let allocations=0, elapsed=0, timeMs=0, free=8192, largest=4096, microsDelta=20;
let sensor= [900,900,900,900,900], button=false, calibration=true, motorWrites:any[]=[];
let watchdogCallback: any = null;
const pins = {createBuffer(n:number) {allocations++; return new TestBuffer(Buffer.alloc(n));}};
const control = {
    micros() { elapsed += microsDelta; return elapsed; },
    millis() {return timeMs;},
    gc() {},
    gcStats() {return {lastFreeBytes:free,lastMaxBlockBytes:largest,minFreeBytes:free};},
    ramSize() {return 32768;},
    runInParallel(f:any) {watchdogCallback=f;}
};
let pauseLimit=-1;
const stopMockWatchdog = {};
function pause(ms:number) {
    if (pauseLimit === 0) throw stopMockWatchdog;
    if (pauseLimit > 0) pauseLimit--;
    timeMs+=ms;
}
function oneWatchdogTick() {
    assert.ok(watchdogCallback);
    pauseLimit=1;
    try { watchdogCallback(); assert.fail("watchdog should repeat"); }
    catch(e) { if(e!==stopMockWatchdog) throw e; }
    finally { pauseLimit=-1; }
}
enum ZumoMotor {left,right,All}
    function runMotor(m:ZumoMotor,s:number) {motorWrites.push([m,s]);}
    function stopMotor(m:ZumoMotor) {motorWrites.push([m,0]);}
    function getZumoButtonState(){return button;}
    function readRLCalibratedInto(v:number[]) {
        if(!calibration)return false;
        for(let i=0;i<5;i++) v[i]=sensor[i];
        return true;
    }
"""
ASSERTIONS = r"""
assert.equal(zumo.rlInitialize(),true);
assert.equal(allocations,1);
assert.equal(motorWrites.length,0);
assert.equal(zumo.rlScratchBytes(),(zumoRLModel.inputs+zumoRLModel.hidden1+zumoRLModel.hidden2+2)*2);
assert.equal(zumo.rlSetObservation(0,-1),false);
assert.equal(zumo.rlSetObservation(0,NaN),false);
assert.equal(zumo.rlSetObservation(0,Infinity),false);
assert.equal(zumo.rlSetObservation(0,0.5),true);
assert.equal(zumo.rlPredict(),true);
assert.equal(zumo.rlSetObservation(zumoRLModel.inputs,0),false);
assert.equal(zumo.rlSetObservation(0.5,0),false);
free=3000;
assert.equal(zumo.rlStressTest(100),false);
assert.equal(zumo.rlFault(),ZumoRLFault.Memory);
free=8192;
microsDelta=60000;
assert.equal(zumo.rlStressTest(100),false);
assert.equal(zumo.rlFault(),ZumoRLFault.Timing);
microsDelta=20;
assert.equal(zumo.rlStressTest(500),true);
assert.equal(allocations,1);
assert.equal(motorWrites.length,0);
if (!zumoRLModel.canDrive) {
    assert.equal(zumo.rlArm(),false);
    assert.equal(zumo.rlFault(),ZumoRLFault.Disabled);
    assert.equal(motorWrites.length,0);
} else {
    assert.equal(zumo.rlArm(),false); // no explicit calibration configuration
    assert.equal(zumo.rlConfigureFloor(true,false,65),true);
    calibration=false;
    assert.equal(zumo.rlArm(),false);
    calibration=true;
    free=3000;
    assert.equal(zumo.rlArm(),false);
    assert.equal(zumo.rlFault(),ZumoRLFault.Memory);
    free=8192;
    assert.equal(zumo.rlArm(),true);
    assert.equal(zumo.rlIsArmed(),true);
    const step= (v:number) => zumoRLModel.inputs===6 ? zumo.rlDriveStep6(v,0.3,0.1) : zumo.rlDriveStep10(v,0.3,0.1,0.2,-0.2);
    assert.equal(step(0.5),true);
    assert.equal(motorWrites.at(-1)[0],ZumoMotor.right);
    assert.equal(motorWrites.at(-2)[0],ZumoMotor.left);
    assert.ok(Math.abs(motorWrites.at(-1)[1])<=25);
    assert.ok(Math.abs(motorWrites.at(-2)[1])<=25);
    assert.equal(step(-1),false);
    assert.equal(zumo.rlFault(),ZumoRLFault.Observation);
    assert.equal(zumo.rlIsArmed(),false);
    assert.equal(motorWrites.at(-1)[0],ZumoMotor.All);
    assert.equal(zumo.rlArm(),true);
    sensor[1]=0; // independently protected intermediate QTR sensor
    assert.equal(step(0.5),false);
    assert.equal(zumo.rlFault(),ZumoRLFault.Border);
    sensor[1]=900;
    assert.equal(zumo.rlArm(),true);
    button=true;
    assert.equal(step(0.5),false);
    assert.equal(zumo.rlFault(),ZumoRLFault.Button);
    button=false;
    assert.equal(zumo.rlArm(),true);
    timeMs+=251;
    assert.equal(step(0.5),false);
    assert.equal(zumo.rlFault(),ZumoRLFault.Timeout);
    assert.equal(zumo.rlArm(),true);
    timeMs+=251;
    oneWatchdogTick();
    assert.equal(zumo.rlFault(),ZumoRLFault.Timeout);
    assert.equal(zumo.rlIsArmed(),false);
    assert.equal(zumo.rlArm(),true);
    sensor[3]=0;
    oneWatchdogTick();
    assert.equal(zumo.rlFault(),ZumoRLFault.Border);
    assert.equal(zumo.rlIsArmed(),false);
    sensor[3]=900;
    assert.equal(zumo.rlArm(),true);
    const wrong = zumoRLModel.inputs===6 ? zumo.rlDriveStep10(0,0,0,0,0) : zumo.rlDriveStep6(0,0,0);
    assert.equal(wrong,false);
    assert.equal(zumo.rlFault(),ZumoRLFault.InputCount);
    assert.equal(zumo.rlArm(),true);
    zumo.rlStop();
    assert.equal(zumo.rlIsArmed(),false);
    assert.equal(zumo.rlFault(),ZumoRLFault.Stopped);
}
assert.equal(allocations,1);
console.log("TypeScript exact vectors, stress, bounds and motor guard PASS");
"""

def random_actor(n,a,b):
    r=np.random.default_rng(1234+n+a+b)
    dims=(n,a,b,2)
    return {key: val for i,(x,y) in enumerate(zip(dims,dims[1:]))
            for key,val in ((f"W{i}",r.normal(0,.3,(x,y)).astype("f4")),
                            (f"b{i}",r.normal(0,.1,y).astype("f4")))}

def host_check(weight, dest):
    sources=[weight.read_text(),(ROOT/"rlActor.ts").read_text(),(ROOT/"rlController.ts").read_text()]
    dest.write_text(PRELUDE+"\n"+"\n".join(sources)+"\n"+ASSERTIONS)
    p=subprocess.run(["node","--experimental-transform-types",str(dest)],text=True,capture_output=True)
    if p.returncode: raise RuntimeError(p.stderr+p.stdout)
    return p.stdout.strip()

def main():
    logs=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        # The shipped non-trained actor must not arm.
        logs.append({"name":"shipped fixture","host":host_check(ROOT/"rlWeights.ts",d/"test.ts")})
        logs.append({"name":"motor-disabled V6 seed","host":host_check(ROOT/"examples"/"V6_seed_rlWeights.ts.txt",d/"test.ts")})
        for n in (6,10):
            for a,b in ((4,4),(8,8),(16,16),(16,32),(32,32)):
                p=random_actor(n,a,b)
                with contextlib.redirect_stdout(io.StringIO()):
                    # Motor-enabled test data used ONLY in temporary host mocks.
                    r=export(p,d/"rlWeights.ts",f"host test {n}/{a}/{b}",True)
                r["host"]=host_check(d/"rlWeights.ts",d/"test.ts")
                logs.append(r)
        # Reject incompatible shape and unsafe numeric values.
        bad=random_actor(10,33,8)
        try: validate(bad); raise AssertionError("oversize accepted")
        except ValueError: pass
        bad=random_actor(10,8,8); bad["W0"][0,0]=np.nan
        try: validate(bad); raise AssertionError("NaN accepted")
        except ValueError: pass
        try: quantize(np.full((2,2),1e9),np.zeros(2)); raise AssertionError("unsafe accumulator accepted")
        except ValueError: pass
    print(f"PASS: shipped fixture and saved V6 seed and {len(logs)-2} 6/10-input compact networks; invalid shapes and coefficients rejected")
    print(json.dumps(logs,indent=2))
if __name__=="__main__":main()
