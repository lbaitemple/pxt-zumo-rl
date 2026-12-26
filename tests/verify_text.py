"""Test actual actor/controller TS, JavaScript converter and independent numpy.
No MakeCode target compiler, physical sensors or motor controller emulation.
"""
import contextlib, io, json, subprocess, tempfile
from pathlib import Path
import numpy as np
from verify import ROOT, PRELUDE, random_actor
from export_makecode import float_inference, unsigned_input, export

CHECKS = r"""
assert.equal(zumo.rlInitialize(),true);
for (const c of cases) {
    assert.equal(zumo.rlInitialize(c.text),true, c.name);
    assert.equal(zumo.rlInputCount(),c.dims[0]);
    assert.equal(zumo.rlHidden1(),c.dims[1]);
    assert.equal(zumo.rlHidden2(),c.dims[2]);
    assert.equal(zumo.rlDriveEnabled(),false);
    assert.equal(zumo.rlIsArmed(),false);
    assert.equal(zumo.rlArm(),false);
    assert.equal(zumo.rlPredictVector(c.obs),true);
    assert.ok(Math.abs(zumo.rlOutputNormalized(ZumoMotor.left)-c.expected[0])<=.01);
    assert.ok(Math.abs(zumo.rlOutputNormalized(ZumoMotor.right)-c.expected[1])<=.01);
    assert.equal(zumo.rlPredictVector(c.obs.slice(1)),false);
    assert.equal(zumo.rlFault(),ZumoRLFault.InputCount);
    assert.equal(zumo.rlOutputNormalized(ZumoMotor.left),0);
    const old=c.obs[0];c.obs[0]=NaN;
    assert.equal(zumo.rlPredictVector(c.obs),false);
    c.obs[0]=old;
    assert.equal(zumo.rlPredictVector(c.obs),true);
}
const c=cases.find(c=>c.dims[0]===8);
assert.equal(zumo.rlInitialize(c.text),true);
let v=[0,.2,.4,.6,1,-.75,.5,.2];
assert.equal(zumo.rlPredictVector(v),true);
v[7]=-.2;assert.equal(zumo.rlPredictVector(v),false);
v[7]=.2;v[4]=-.2;assert.equal(zumo.rlPredictVector(v),false);
assert.equal(zumo.rlInitialize("not hex"),false);
assert.equal(zumo.rlPredictVector(c.obs),false);
assert.equal(zumo.rlOutputNormalized(ZumoMotor.left),0);
assert.equal(zumo.rlInitialize(c.text.slice(0,-2)),false);
const corrupted=c.text.slice(0,-2)+(c.text.endsWith("00")?"01":"00");
assert.equal(zumo.rlInitialize(corrupted),false);
assert.equal(zumo.rlInitialize(c.text),true);
let raw=Buffer.from(c.text,"hex");raw[raw.length-4]^=1;
raw.writeUInt16LE(zumoRLCore.packetCRC(new TestBuffer(raw),raw.length-2),raw.length-2);
assert.equal(zumo.rlInitialize(raw.toString("hex")),false);
assert.equal(zumo.rlInitialize("ab".repeat(3767)),false);
free=4000;assert.equal(zumo.rlInitialize(c.text),false);
free=16384;largest=8192;
assert.equal(zumo.rlInitialize(c.text),true);
assert.equal(zumo.rlStressTest(100),true);
assert.equal(zumo.rlArm(),false);
assert.ok(motorWrites.every(v=>v[1]===0));
// Verify motor permission only in a host mock, and exercise vector guard.
assert.equal(zumo.rlInitialize(armedText),true);
assert.equal(zumo.rlArm(),false); // no stress test after initialize
assert.equal(zumo.rlStressTest(100),true);
assert.equal(zumo.rlConfigureFloor(true,false,65),true);
assert.equal(zumo.rlReadFloorWhite().length,5);
assert.equal(zumo.rlArm(),true);
assert.equal(zumo.rlInitialize(c.text),false);
assert.equal(zumo.rlDriveVector([0,0,0,0,0,-.5,.5,.7]),true);
assert.ok(Math.abs(motorWrites.at(-1)[1])<=25);
sensor[4]=0;
assert.equal(zumo.rlDriveVector([0,0,0,0,0,-.5,.5,.7]),false);
assert.equal(zumo.rlFault(),ZumoRLFault.Border);
assert.equal(zumo.rlIsArmed(),false);
assert.equal(motorWrites.at(-1)[1],0);
// Simple statement blocks: same checks, readable status, no motion before drive.
motorWrites=[];sensor[4]=900;
zumo.rlLoadModel("not hex");
assert.equal(zumo.rlIsReady(),false);
assert.equal(zumo.rlStatus(),"model failed to load");
zumo.rlStartDriving(25);assert.equal(zumo.rlIsArmed(),false);
zumo.rlLoadModel(c.text);
assert.equal(zumo.rlIsReady(),true);assert.equal(zumo.rlStatus(),"ready");
zumo.rlRunModel(c.obs);
assert.ok(Math.abs(zumo.rlOutput(ZumoMotor.left)-100*c.expected[0])<=1);
zumo.rlRunModel([0]);
assert.equal(zumo.rlStatus(),"wrong input count");assert.equal(zumo.rlOutput(ZumoMotor.left),0);
zumo.rlRunModel([0,0,0,0,0,2,0,0]);assert.equal(zumo.rlStatus(),"input out of range");
let clock=timeMs;zumo.rlStartDriving(25);
assert.equal(zumo.rlStatus(),"model may not drive");
assert.equal(timeMs,clock); // a model that may not drive skips the stress test
assert.ok(motorWrites.every(v=>v[1]===0));
zumo.rlLoadModel(armedText);
const good=[0,0,0,0,0,-.5,.5,.7];
zumo.rlDrive(good);assert.ok(motorWrites.every(v=>v[1]===0)); // not started
for (const bad of [0,-5,101,NaN]) { zumo.rlStartDriving(bad);assert.equal(zumo.rlIsArmed(),false); }
zumo.rlSetUpFloor(true);
free=3000;zumo.rlStartDriving(10);
assert.equal(zumo.rlIsArmed(),false);assert.equal(zumo.rlStatus(),"not enough memory");
free=16384;microsDelta=60000;zumo.rlStartDriving(10);
assert.equal(zumo.rlIsArmed(),false);assert.equal(zumo.rlStatus(),"model too slow");
microsDelta=20;calibration=false;zumo.rlStartDriving(10);
assert.equal(zumo.rlIsArmed(),false);assert.equal(zumo.rlStatus(),"calibrate floor first");
calibration=true;button=true;zumo.rlStartDriving(10);
assert.equal(zumo.rlIsArmed(),false);assert.equal(zumo.rlStatus(),"stop button");
button=false;zumo.rlStartDriving(10);
assert.equal(zumo.rlIsArmed(),true);assert.equal(zumo.rlStatus(),"driving");
assert.ok(motorWrites.every(v=>v[1]===0)); // starting alone never moves
zumo.rlStartDriving(100); // ignored while driving: keeps the 10 percent cap
zumo.rlDrive(good);
assert.ok(motorWrites.some(v=>v[1]!==0));assert.ok(motorWrites.every(v=>Math.abs(v[1])<=10));
zumo.rlStop();assert.equal(zumo.rlStatus(),"stopped");assert.equal(motorWrites.at(-1)[1],0);
zumo.rlStartDriving(10);sensor[4]=0;zumo.rlDrive(good);
assert.equal(zumo.rlStatus(),"white border");assert.equal(zumo.rlIsArmed(),false);
sensor[4]=900;zumo.rlStartDriving(10);timeMs+=300;zumo.rlDrive(good);
assert.equal(zumo.rlStatus(),"RL drive too late");assert.equal(motorWrites.at(-1)[1],0);
console.log("PASS: simple blocks (load, run, status, set up floor, start, drive, stop).");
console.log("PASS: paste initialization, vector inference, ranges, malformed data, CRC, exact self-tests, heap rejection and guarded 8-input drive.");
"""
def main():
    cases=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        script=d/'convert.mjs'
        script.write_text(f"""import fs from 'node:fs';
import {{readNpz,readJson,convertNpz,toText}} from {json.dumps((ROOT/'loader/model.js').as_uri())};
const file=process.argv[2];const p=file.endsWith('.json')?readJson(fs.readFileSync(file,'utf8')):await readNpz(new Uint8Array(fs.readFileSync(file)));
console.log(toText(convertNpz(p,false).bytes));""")
        # Include minimum and maximum shapes, legacy/new profiles, and generic widths.
        for n in (1,5,6,7,8,10,16):
            for h1,h2 in ((4,4),(8,8),(16,16),(16,32),(32,32)):
                p=random_actor(n,h1,h2)
                obs=np.array([.37 if unsigned_input(n,i) else -.48 for i in range(n)])
                expected=float_inference(p,obs).tolist()
                npz=d/'actor.npz';np.savez_compressed(npz,**p)
                j=d/'actor.json';j.write_text(json.dumps({k:v.tolist() for k,v in p.items()}))
                for file in (npz,j):
                    text=subprocess.check_output(['node',str(script),str(file)],text=True).strip()
                    cases.append(dict(name=f'{n}-{h1}-{h2} {file.suffix}',dims=[n,h1,h2],text=text,obs=obs.tolist(),expected=expected))
                # Python .rlw output as well, verifying independent converter.
                with contextlib.redirect_stdout(io.StringIO()):
                    export(p,d/'rlWeights.ts','host test',False,runtime_out=d/'p.rlw')
                cases.append(dict(name=f'{n}-{h1}-{h2} Python',dims=[n,h1,h2],text=(d/'p.rlw').read_bytes().hex(),obs=obs.tolist(),expected=expected))
        with contextlib.redirect_stdout(io.StringIO()):
            export(random_actor(8,4,4),d/'rlWeights.ts','host only',True,runtime_out=d/'p.rlw')
        arm=(d/'p.rlw').read_bytes().hex()
        mock=PRELUDE.replace('free=8192, largest=4096','free=16384, largest=8192')
        src=mock+'\n'+'\n'.join((ROOT/f).read_text() for f in ['rlWeights.ts','rlActor.ts','rlController.ts'])
        src+='\nconst cases:any[]='+json.dumps(cases)+';\nconst armedText='+json.dumps(arm)+';\n'+CHECKS
        test=d/'test.ts';test.write_text(src)
        subprocess.run(['node','--experimental-transform-types',str(test)],check=True)
    print(f'PASS: {len(cases)} text initialization cases (NPZ, JSON and Python packed output).')
if __name__=='__main__':main()
