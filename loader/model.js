// Runtime model contract shared by the browser loader and SAMD21.
// Native browser ZIP/NPY parsing; no remote service or uploaded weights.
export const Q=16384, BOUND=536870911;
export const MAX_PACKET_BYTES=3766;
export function unsignedInput(n,i){return n===6||n===10?i<6:n===7||n===8?i<5||(n===8&&i===7):false;}
const td=new TextDecoder(), keys=['W0','b0','W1','b1','W2','b2'];
function requireThat(ok,msg){if(!ok)throw Error(msg);}
export function crc16(bytes){
  let crc=65535;
  for(const byte of bytes){crc^=byte<<8;for(let i=0;i<8;i++)crc=((crc<<1)^((crc&32768)?4129:0))&65535;}
  return crc;
}
export function validatePacket(bytes){
  requireThat(bytes.length>=14&&bytes.length<=MAX_PACKET_BYTES&&td.decode(bytes.subarray(0,4))==='ZRL1','Invalid RLW header');
  const [n,h1,h2,s0,s1,s2,drive,tests]=bytes.subarray(4,12);
  requireThat(n>=1&&n<=16&&h1>=1&&h1<=32&&h2>=1&&h2<=32&&[s0,s1,s2].every(s=>s<=14)&&drive<=1&&tests===8,'Unsupported model configuration');
  const packed=(2*n+4)*h1+(2*h1+4)*h2+(2*h2+4)*2;
  requireThat(bytes.length===14+packed+16*(n+2),'Incorrect RLW length');
  const dv=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  requireThat(crc16(bytes.subarray(0,-2))===dv.getUint16(bytes.length-2,true),'RLW checksum mismatch');
  const layers=[], dims=[n,h1,h2,2], shifts=[s0,s1,s2];let off=12;
  for(let k=0;k<3;k++){
    const ni=dims[k],m=dims[k+1],bias=[],weights=Array(ni*m);
    for(let j=0;j<m;j++){
      const v=dv.getInt32(off,true);off+=4;bias.push(v);let bound=Math.abs(v);
      for(let i=0;i<ni;i++){const w=dv.getInt16(off,true);off+=2;weights[i*m+j]=w;bound+=Q*Math.abs(w);}
      requireThat(bound<=BOUND,'Unsafe packed accumulator');
    }
    layers.push({n:ni,m,shift:shifts[k],bias,weights});
  }
  for(let t=0;t<8;t++){
    const x=[];for(let i=0;i<n;i++){const v=dv.getInt16(off,true);off+=2;requireThat(v>=(unsignedInput(n,i)?0:-Q)&&v<=Q,'Invalid reference observation');x.push(v);}
    const y=inferFixed(layers,x);
    for(let i=0;i<2;i++){requireThat(y[i]===dv.getInt16(off,true),'Reference vector mismatch');off+=2;}
  }
  return {n,h1,h2,drive:!!drive,packed,bytes:bytes.length};
}
function parseNpy(bytes){
  requireThat(bytes.length>=10&&bytes[0]===147&&td.decode(bytes.subarray(1,6))==='NUMPY','Invalid NPY');
  const dv=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength), v=bytes[6];
  requireThat([1,2,3].includes(v),'Unsupported NPY version');
  const start=v===1?10:12, len=v===1?dv.getUint16(8,true):dv.getUint32(8,true);
  requireThat(len<=4096&&start+len<=bytes.length,'Invalid NPY header');
  const h=td.decode(bytes.subarray(start,start+len));
  const typ=h.match(/['"]descr['"]\s*:\s*['"](<f4|<f8|\|f4|\|f8)['"]/);
  const sh=h.match(/['"]shape['"]\s*:\s*\(([^)]*)\)/);
  requireThat(typ&&sh&&/['"]fortran_order['"]\s*:\s*False/.test(h),'Expected little-endian, C-order float32/64 arrays');
  const shape=sh[1].split(',').map(x=>x.trim()).filter(Boolean).map(Number);
  requireThat([1,2].includes(shape.length)&&shape.every(n=>Number.isInteger(n)&&n>=1&&n<=32),'Invalid tensor shape');
  const count=shape.reduce((a,b)=>a*b,1), step=Number(typ[1].slice(-1));
  requireThat(start+len+count*step===bytes.length,'Incorrect tensor length');
  const values=Array.from({length:count},(_,i)=>step===4?dv.getFloat32(start+len+i*step,true):dv.getFloat64(start+len+i*step,true));
  requireThat(values.every(Number.isFinite),'Non-finite model parameters');
  return {shape,values};
}
export async function readNpz(bytes){
  requireThat(bytes.length<=8*1024*1024&&bytes.length>=22,'NPZ exceeds 8 MiB or is invalid');
  const dv=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const u16=i=>dv.getUint16(i,true),u32=i=>dv.getUint32(i,true);
  let end=-1;
  for(let i=bytes.length-22;i>=Math.max(0,bytes.length-65557);i--)
    if(u32(i)===0x06054b50&&i+22+u16(i+20)===bytes.length){end=i;break;}
  requireThat(end>=0,'ZIP directory missing');
  requireThat(u16(end+4)===0&&u16(end+6)===0,'Multi-disk ZIP unsupported');
  const count=u16(end+10);let off=u32(end+16);const result={};
  requireThat(count<=512&&off<=end,'Invalid ZIP directory');
  for(let i=0;i<count;i++){
    requireThat(off+46<=end&&u32(off)===0x02014b50,'Invalid ZIP entry');
    const flags=u16(off+8),method=u16(off+10),csize=u32(off+20),size=u32(off+24);
    const nlen=u16(off+28),extra=u16(off+30),comment=u16(off+32),local=u32(off+42);
    requireThat(off+46+nlen+extra+comment<=end,'Truncated ZIP directory');
    const name=td.decode(bytes.subarray(off+46,off+46+nlen));off+=46+nlen+extra+comment;
    if(!keys.some(k=>name===k+'.npy'))continue;
    const key=name.slice(0,-4);
    requireThat(!result[key]&&!(flags&1)&&[0,8].includes(method)&&size<=16384&&csize<=32768,'Unsupported tensor ZIP entry');
    requireThat(local+30<=bytes.length&&u32(local)===0x04034b50,'Invalid ZIP local entry');
    const start=local+30+u16(local+26)+u16(local+28);
    requireThat(start+csize<=bytes.length,'Truncated ZIP tensor');
    let out=bytes.subarray(start,start+csize);
    if(method===8){
      const reader=new Blob([out]).stream().pipeThrough(new DecompressionStream('deflate-raw')).getReader();
      let parts=[],total=0;
      try{while(true){const {done,value}=await reader.read();if(done)break;total+=value.length;requireThat(total<=size&&total<=16384,'Inflated tensor exceeds limit');parts.push(value);}}
      finally{await reader.cancel().catch(()=>{});reader.releaseLock();}
      out=new Uint8Array(total);let cursor=0;for(const part of parts){out.set(part,cursor);cursor+=part.length;}
    }
    requireThat(out.length===size,'NPY size mismatch'); result[key]=parseNpy(out);
  }
  requireThat(keys.every(k=>result[k]),'NPZ must contain W0,b0,W1,b1,W2,b2');
  return result;
}
const roundEven=x=>{const f=Math.floor(x);return x-f===0.5?(f%2===0?f:f+1):Math.round(x);};
const lut=Array.from({length:257},(_,i)=>roundEven(Math.tanh(i/32)*Q));
function activation(x){let a=Math.min(Math.abs(x),8*Q),i=a>>9;return Math.sign(x)*(lut[i]+(((lut[Math.min(i+1,256)]-lut[i])*(a&511)+256)>>9));}
function quantize(w,b,n,m){
  for(let shift=14;shift>=0;shift--){
    const scale=2**shift,weights=w.map(x=>roundEven(x*scale)),bias=b.map(x=>roundEven(x*Q*scale));
    if(weights.some(x=>Math.abs(x)>32767)||bias.some(x=>Math.abs(x)>BOUND))continue;
    if(bias.some((x,j)=>Math.abs(x)+Q*Array.from({length:n},(_,i)=>Math.abs(weights[i*m+j])).reduce((a,b)=>a+b,0)>BOUND))continue;
    return {shift,weights,bias,n,m};
  }
  throw Error('Layer accumulator cannot be safely represented');
}
function inferFixed(layers,x){
  for(const l of layers){
    x=l.bias.map((b,j)=>{
      let sum=b;for(let i=0;i<l.n;i++)sum+=x[i]*l.weights[i*l.m+j];
      const s=l.shift;return activation(s?Math.sign(sum)*Math.floor((Math.abs(sum)+2**(s-1))/2**s):sum);
    });
  }
  return x;
}
function inferFloat(p,d,x){
  for(let k=0;k<3;k++){
    const w=p['W'+k].values,b=p['b'+k].values;
    x=b.map((v,j)=>{for(let i=0;i<d[k];i++)v+=x[i]*w[i*d[k+1]+j];return Math.tanh(v);});
  }
  return x;
}
export function convertNpz(p,allowDrive=false){
  const [n,h1]=p.W0.shape,[a,h2]=p.W1.shape,[b,o]=p.W2.shape;
  requireThat(n>=1&&n<=16&&h1>=1&&h1<=32&&h2>=1&&h2<=32&&a===h1&&b===h2&&o===2,'Expected 1–16 inputs, two hidden layers of 1–32 neurons, two outputs');
  const d=[n,h1,h2,2];
  const layers=[0,1,2].map(i=>{
    const w=p['W'+i],b=p['b'+i];
    requireThat(w.shape.length===2&&w.shape[0]===d[i]&&w.shape[1]===d[i+1]&&b.shape.length===1&&b.shape[0]===d[i+1],'Weight/bias shape mismatch');
    requireThat(w.values.length===d[i]*d[i+1]&&b.values.length===d[i+1]&&w.values.every(Number.isFinite)&&b.values.every(Number.isFinite),'Non-finite or malformed tensor');
    return quantize(w.values,b.values,d[i],d[i+1]);
  });
  let seed=123;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;}
  let vectors=[],maxError=0;
  for(let k=0;k<4096;k++){
    const x=Array.from({length:n},(_,i)=>k===0?0:k===1?1:k===2?(unsignedInput(n,i)?0:-1):k===3?(unsignedInput(n,i)?1:-1):unsignedInput(n,i)?rand():2*rand()-1);
    const xq=x.map(v=>Math.round(v*Q)), y=inferFixed(layers,xq), reference=inferFloat(p,d,x);
    maxError=Math.max(maxError,...y.map((v,i)=>Math.abs(v/Q-reference[i])));
    if(k<8)vectors.push(...xq,...y);
  }
  requireThat(maxError<=.01,'Quantization error exceeds 0.01: '+maxError.toFixed(6));
  const packed=layers.reduce((s,l)=>s+(4+2*l.n)*l.m,0);
  const bytes=new Uint8Array(12+packed+vectors.length*2+2),dv=new DataView(bytes.buffer);
  bytes.set([90,82,76,49,n,h1,h2,...layers.map(l=>l.shift),allowDrive?1:0,8]);
  let off=12;
  for(const l of layers)for(let j=0;j<l.m;j++){
    dv.setInt32(off,l.bias[j],true);off+=4;
    for(let i=0;i<l.n;i++){dv.setInt16(off,l.weights[i*l.m+j],true);off+=2;}
  }
  for(const v of vectors){dv.setInt16(off,v,true);off+=2;}
  dv.setUint16(off,crc16(bytes.subarray(0,off)),true);
  return {bytes,maxError,info:validatePacket(bytes)};
}

// JSON: named input-major nested matrices and 1D biases, or {shape,values}.
export function readJson(text){
  const root=JSON.parse(text);
  requireThat(root&&typeof root==='object','Expected a JSON object');
  const p={};
  for(const key of keys){
    const v=root[key], matrix=key[0]==='W';
    if(v&&Array.isArray(v.shape)&&Array.isArray(v.values)){
      requireThat(v.shape.length===(matrix?2:1)&&v.shape.every(n=>Number.isInteger(n)&&n>=1&&n<=32),'Invalid shape: '+key);
      p[key]={shape:v.shape,values:v.values};
    }else if(matrix){
      requireThat(Array.isArray(v)&&v.length>=1&&v.length<=32&&Array.isArray(v[0])&&v[0].length>=1&&v[0].length<=32&&v.every(row=>Array.isArray(row)&&row.length===v[0].length),'Expected rectangular matrix: '+key);
      p[key]={shape:[v.length,v[0].length],values:v.flat()};
    }else{
      requireThat(Array.isArray(v)&&v.length>=1&&v.length<=32,'Expected bias vector: '+key);
      p[key]={shape:[v.length],values:v};
    }
    requireThat(p[key].values.length===p[key].shape.reduce((a,b)=>a*b,1)&&p[key].values.every(Number.isFinite),'Invalid values: '+key);
  }
  return p;
}
export function toText(bytes){validatePacket(bytes);return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('');}
// For paste converter only: make drive permission an explicit separate choice.
export function withDrive(bytes,enabled){
  validatePacket(bytes);const out=bytes.slice();out[10]=enabled?1:0;
  new DataView(out.buffer).setUint16(out.length-2,crc16(out.subarray(0,-2)),true);
  validatePacket(out);return out;
}
