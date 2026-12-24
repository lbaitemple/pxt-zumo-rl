"""Exercise original actor/controller plus actual serial service on host mocks.
Tests Python and browser-generated packets, byte-wise transfer, checksum and
reference-vector failures, memory rejection, timeout, and no auto-arming.
No hardware or real USB is emulated.
"""
import contextlib, io, subprocess, tempfile, sys, json
from pathlib import Path
import numpy as np
from verify import PRELUDE, random_actor, ROOT
from export_makecode import export

MOCK = r"""
enum BaudRate { BaudRate115200 }
let rx="", replies:string[]=[];
const serial={
  writeLine(s:string){replies.push(s);}, readString(){const r=rx;rx="";return r;},
  setBaudRate(n:number){},setRxBufferSize(n:number){}
};
"""
CHECKS = r"""
assert.equal(zumo.rlInitialize(),true);
zumo.rlStartWeightLoader();
let listener=watchdogCallback;
function tick(s:string){
  rx=s; pauseLimit=0;
  try{listener();}catch(e){if(e!==stopMockWatchdog)throw e;}
  finally{pauseLimit=-1;}
}
function cmd(s:string){tick(s+"\n");return replies.at(-1);}
function sendPacket(packet:string){
  assert.equal(cmd("ZRL BEGIN "+packet.length/2),"ZRL OK BEGIN");
  assert.equal(zumo.rlArm(),false);
  for(let i=0;i<packet.length;i+=128){
    const chunk=packet.slice(i,i+128);
    assert.equal(cmd("ZRL DATA "+chunk),"ZRL OK DATA "+((i+chunk.length)/2));
  }
  return cmd("ZRL END");
}
assert.equal(cmd("ZRL HELLO"),"ZRL READY 1");
assert.equal(cmd("ZRL STATUS"),"ZRL STATUS FLASH 10 8 8");
for(const [n,a,b,packet] of cases){
  assert.equal(sendPacket(packet),"ZRL OK MODEL");
  assert.equal(cmd("ZRL STATUS"),"ZRL STATUS RAM "+n+" "+a+" "+b);
  assert.equal(zumo.rlInputCount(),n);
  assert.equal(zumo.rlIsArmed(),false);
  assert.equal(zumo.rlArm(),false);
  assert.equal(zumo.rlPredict(),true);
  assert.equal(zumo.rlStressTest(500),true);
}
let last=cases.at(-1)[3];
const lastStatus=cmd("ZRL STATUS");
let corrupt=last.slice(0,-2)+(last.endsWith("00")?"01":"00");
assert.equal(sendPacket(corrupt),"ZRL ERR MODEL");
assert.equal(cmd("ZRL STATUS"),lastStatus);
assert.equal(zumo.rlPredict(),false); // failed upload invalidates controller verification
assert.equal(zumo.rlInitialize(),true);
// Alter last expected output but recompute CRC: vector verification must reject.
let raw=Buffer.from(last,"hex");raw[raw.length-4]^=1;
let check=zumoRLCore.packetCRC(new TestBuffer(raw),raw.length-2);
raw.writeUInt16LE(check,raw.length-2);
assert.equal(sendPacket(raw.toString("hex")),"ZRL ERR MODEL");
assert.equal(cmd("ZRL STATUS"),lastStatus);
free=4500;
assert.equal(cmd("ZRL BEGIN 598"),"ZRL ERR MEMORY_OR_BUSY");
free=8192;largest=4096;
assert.equal(cmd("ZRL BEGIN 598"),"ZRL OK BEGIN");
assert.equal(cmd("ZRL DATA ZZ"),"ZRL ERR HEX");
assert.equal(cmd("ZRL BEGIN 598"),"ZRL OK BEGIN");
assert.equal(cmd("ZRL DATA 00"),"ZRL OK DATA 1");
timeMs+=5001;tick("");
assert.equal(replies.at(-1),"ZRL ERR TIMEOUT");
assert.equal(zumo.rlIsArmed(),false);
assert.ok(motorWrites.every(v=>v[1]===0));
assert.equal(cmd("ZRL STOP"),"ZRL OK STOP");
console.log("PASS: serial protocol, replacement, CRC, vector integrity, memory, timeout and motor disarm.");
"""
def main():
  with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp);cases=[]
    for n in (6,10):
      for a,b in ((4,4),(8,8),(16,16),(16,32),(32,32)):
        p=random_actor(n,a,b)
        path=d/'python.rlw'
        with contextlib.redirect_stdout(io.StringIO()):
          export(p,d/'rlWeights.ts','test',False,runtime_out=path)
        cases.append([n,a,b,path.read_bytes().hex()])
        npz=d/'actor.npz';np.savez_compressed(npz,**p)
        # Node uses the same native DecompressionStream and converter as browser.
        js=d/'convert.mjs'
        js.write_text(f"""import fs from 'node:fs';import {{readNpz,convertNpz}} from {json.dumps((ROOT/'loader/model.js').as_uri())};const m=convertNpz(await readNpz(new Uint8Array(fs.readFileSync(process.argv[2]))));console.log(Buffer.from(m.bytes).toString('hex'));""")
        result=subprocess.check_output(['node',str(js),str(npz)],text=True).strip()
        cases.append([n,a,b,result])
    source=PRELUDE+MOCK+'\n'+'\n'.join((ROOT/f).read_text() for f in ['rlWeights.ts','rlActor.ts','rlController.ts','rlSerial.ts'])
    source+='\nconst cases:any[]='+json.dumps(cases)+';\n'+CHECKS
    test=d/'test.ts';test.write_text(source)
    subprocess.run(['node','--experimental-transform-types',str(test)],check=True)
    print(f'PASS: {len(cases)} runtime models from Python and browser exporters.')
if __name__=='__main__':main()
