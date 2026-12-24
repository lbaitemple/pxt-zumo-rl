import {readNpz,convertNpz,validatePacket} from './model.js';
const $=id=>document.getElementById(id);
let model=null,port=null,reader=null,writer=null,active=false,pending=null,busy=false,source=null,selection=0;
function log(s){const e=$('log');e.textContent=(e.textContent+s+'\n').slice(-10000);e.scrollTop=e.scrollHeight;}
function state(s){$('state').textContent=s;log(s);}
function refresh(){
  $('connect').disabled=!!port||busy||!navigator.serial;
  $('disconnect').disabled=!port||busy;
  $('upload').disabled=!port||!active||!model||busy;
  $('save').disabled=!model||busy;
  for(const id of ['status','stress','stop'])$(id).disabled=!port||!active||busy;
  $('file').disabled=busy;$('drive').disabled=busy;
}
function show(info,error){
  $('stats').replaceChildren();
  for(const [label,value] of [['Architecture',info.n+'–'+info.h1+'–'+info.h2+'–2'],['Packed parameters',info.packed+' B'],['Transfer size',info.bytes+' B'],['Local arm permission',info.drive?'Allowed':'Blocked'],['Sampled max error',error==null?'Source report':error.toFixed(6)]]){
    const div=document.createElement('div'),small=document.createElement('small'),strong=document.createElement('strong');small.textContent=label;strong.textContent=value;div.append(small,strong);$('stats').append(div);
  }
}
async function loadSelected(){
  const token=++selection;model=null;refresh();$('stats').replaceChildren();
  const file=$('file').files[0];if(!file)return;
  try{
    if(file.size>8*1024*1024)throw Error('File too large');
    const bytes=new Uint8Array(await file.arrayBuffer());
    let result=file.name.toLowerCase().endsWith('.rlw')?{bytes,info:validatePacket(bytes)}:convertNpz(await readNpz(bytes),$('drive').checked);
    if(token!==selection)return;
    model=result.bytes;source=file.name.replace(/\.[^.]+$/,'');show(result.info,result.maxError);$('detail').textContent='Model loaded locally. Ready to transfer.';log('Validated '+file.name);
  }catch(e){if(token===selection){$('detail').textContent=e.message;log('Model error: '+e.message);}}finally{refresh();}
}
$('file').onchange=loadSelected;$('drive').onchange=loadSelected;
$('save').onclick=()=>{if(!model)return;const u=URL.createObjectURL(new Blob([model]));const a=document.createElement('a');a.href=u;a.download=source+'.rlw';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
function failPending(e){if(pending){const p=pending;pending=null;clearTimeout(p.timer);p.reject(e);}}
async function readLoop(){
  let line='', decoder=new TextDecoder();
  try{while(port){const {value,done}=await reader.read();if(done)break;line+=decoder.decode(value,{stream:true});let end;while((end=line.indexOf('\n'))>=0){const s=line.slice(0,end).trim();line=line.slice(end+1);if(!s)continue;log('< '+s);if(pending&&s.startsWith('ZRL ')){const p=pending;pending=null;clearTimeout(p.timer);if(s.startsWith('ZRL ERR'))p.reject(Error(s));else p.resolve(s);}}if(line.length>2048)line='';}}
  catch(e){log('Serial read ended: '+e.message);}finally{active=false;failPending(Error('Serial connection lost'));refresh();}
}
async function command(s,expected,ms=3000){
  if(!writer||pending)throw Error('Serial unavailable or command in progress');
  log('> '+(s.startsWith('ZRL DATA')?'ZRL DATA [chunk]':s));
  const promise=new Promise((resolve,reject)=>{pending={resolve,reject,timer:setTimeout(()=>failPending(Error('Timeout: '+s.split(' ').slice(0,2).join(' '))),ms)};});
  try{await writer.write(new TextEncoder().encode(s+'\n'));}catch(e){failPending(e);}
  const reply=await promise;if(!reply.startsWith(expected))throw Error('Unexpected response: '+reply);return reply;
}
async function closePort(){
  active=false;failPending(Error('Disconnected'));
  if(reader){await reader.cancel().catch(()=>{});reader.releaseLock();reader=null;}
  if(writer){writer.releaseLock();writer=null;}
  if(port){await port.close().catch(()=>{});port=null;}
}
async function job(fn){busy=true;refresh();try{await fn();}catch(e){state('Error: '+e.message);}finally{busy=false;refresh();}}
$('connect').onclick=()=>job(async()=>{
  if(!navigator.serial)throw Error('Use Chrome or Edge on HTTPS or localhost.');
  try{port=await navigator.serial.requestPort();await port.open({baudRate:115200});reader=port.readable.getReader();writer=port.writable.getWriter();readLoop();await command('ZRL HELLO','ZRL READY 1',6000);active=true;state('Connected to Zumo UART runtime');}
  catch(e){await closePort();throw e;}
});
$('disconnect').onclick=()=>job(async()=>{await closePort();state('Disconnected');});
$('upload').onclick=()=>job(async()=>{
  const bytes=model.slice();$('progress').value=0;
  try{
    await command('ZRL BEGIN '+bytes.length,'ZRL OK BEGIN');
    for(let i=0;i<bytes.length;i+=64){
      const chunk=bytes.subarray(i,i+64),hex=Array.from(chunk,b=>b.toString(16).padStart(2,'0')).join('');
      const count=i+chunk.length,reply=await command('ZRL DATA '+hex,'ZRL OK DATA ');
      if(reply!=='ZRL OK DATA '+count)throw Error('Upload offset mismatch');
      $('progress').value=100*count/bytes.length;
    }
    await command('ZRL END','ZRL OK MODEL',8000);state('Model installed; reference vectors passed. Motors remain disarmed.');
    await command('ZRL STATUS','ZRL STATUS');
  }catch(e){try{await command('ZRL ABORT','ZRL OK ABORT');}catch{}throw e;}
});
$('status').onclick=()=>job(async()=>{state(await command('ZRL STATUS','ZRL STATUS'));});
$('stress').onclick=()=>job(async()=>{state(await command('ZRL STRESS','ZRL OK STRESS',60000));});
$('stop').onclick=()=>job(async()=>{await command('ZRL STOP','ZRL OK STOP');state('Robot disarmed');});
if(!navigator.serial)$('detail').textContent='Web Serial unavailable. Use desktop Chrome or Edge over HTTPS or localhost.';
refresh();
