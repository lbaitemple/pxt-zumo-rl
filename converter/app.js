import {readNpz,readJson,convertNpz,validatePacket,toText,withDrive,unsignedInput} from '../loader/model.js';
const $=id=>document.getElementById(id);
let source=null, result=null, token=0, demo=false;
const floor=['Far-left floor','Left floor','Center floor','Right floor','Far-right floor'];
function labels(n){
  if(n===7||n===8)return [...floor,'Acceleration X','Acceleration Y',...(n===8?['Forward ultrasonic proximity']:[])];
  if(n===6||n===10)return ['Left floor','Center floor','Right floor','Left opponent proximity','Front opponent proximity','Right opponent proximity',...(n===10?['Left track speed','Right track speed','Previous left command','Previous right command']:[])];
  return Array.from({length:n},(_,i)=>'Custom input '+(i+1));
}
function displayMessage(msg,error=false){$('status').textContent=msg;$('status').classList.toggle('error',error);}
function clear(){
  result=null;$('output').value='';$('copy').disabled=$('download').disabled=true;$('copy-status').textContent='';
  for(const [i,e] of [...$('architecture').children].entries())e.textContent=i===3?'2':'—';
  for(const [i,e] of [...$('stats').querySelectorAll('dd')].entries())e.textContent=i===3?'Blocked':'—';
  const li=document.createElement('li');li.textContent='Load an actor to see its input profile.';$('observations').replaceChildren(li);
}
function render(r){
  const {n,h1,h2,drive,bytes}=r.info;
  [...$('architecture').children].forEach((el,i)=>el.textContent=[n,h1,h2,2][i]);
  const count=(n+1)*h1+(h1+1)*h2+(h2+1)*2;
  const vals=[count.toLocaleString(),bytes.toLocaleString()+' B',r.maxError==null?'Not available (packed file)':r.maxError.toFixed(6),drive?'Guarded arming allowed':'Blocked'];
  [...$('stats').querySelectorAll('dd')].forEach((el,i)=>el.textContent=vals[i]);
  $('observations').replaceChildren(...labels(n).map((label,i)=>{const li=document.createElement('li');li.textContent=label+' · '+(unsignedInput(n,i)?'0 to 1':'−1 to 1');return li;}));
  $('output').value=toText(r.bytes);$('copy').disabled=$('download').disabled=false;
}
function convert(){
  clear();if(!source)return;
  try{
    const allow=$('drive').checked&&!demo;
    if(source.packet){
      const original=validatePacket(source.packet);
      const bytes=withDrive(source.packet,allow&&original.drive);
      result={bytes,info:validatePacket(bytes)};
    }else result=convertNpz(source.model,allow);
    render(result);
    displayMessage((demo?'Synthetic demo (not trained)':source.name)+' · validated. Ready to copy.');
  }catch(e){clear();displayMessage(e.message,true);}
}
async function select(file,isDemo=false){
  const own=++token;clear();source=null;demo=isDemo;$('drive').checked=false;$('drive').disabled=true;
  if(!file)return;
  displayMessage('Reading '+file.name+'…');
  try{
    if(file.size>8*1024*1024)throw Error('File exceeds 8 MiB.');
    let next={name:file.name};const ext=file.name.split('.').pop().toLowerCase();
    if(ext==='npz')next.model=await readNpz(new Uint8Array(await file.arrayBuffer()));
    else if(ext==='json')next.model=readJson(await file.text());
    else if(ext==='rlw'){next.packet=new Uint8Array(await file.arrayBuffer());validatePacket(next.packet);}
    else throw Error('Choose NPZ, JSON or RLW.');
    if(own!==token)return;
    source=next;$('drive').disabled=isDemo||!!(next.packet&&!validatePacket(next.packet).drive);convert();
  }catch(e){if(own===token){clear();displayMessage(e.message,true);}}
}
$('file').addEventListener('change',()=>select($('file').files[0]));
$('drive').addEventListener('change',convert);
$('demo').addEventListener('click',()=>{
  ++token;clear();demo=true;$('file').value='';$('drive').checked=false;$('drive').disabled=true;
  // Deterministic untrained actor. Nonzero values show the inference path.
  const d=[8,4,4,2],model={};
  for(let k=0;k<3;k++){
    const a=d[k],b=d[k+1];
    model['W'+k]={shape:[a,b],values:Array.from({length:a*b},(_,i)=>((i*7+k*3)%13-6)/20)};
    model['b'+k]={shape:[b],values:Array.from({length:b},(_,i)=>(i%3-1)/20)};
  }
  source={name:'8-input-demo',model};convert();
});
$('copy').addEventListener('click',async()=>{
  if(!result)return;
  try{await navigator.clipboard.writeText($('output').value);$('copy-status').textContent='Copied. Paste directly into the MakeCode text field.';}
  catch{$('output').focus();$('output').select();$('copy-status').textContent='Text selected. Press Ctrl+C or Cmd+C to copy.';}
});
$('download').addEventListener('click',()=>{
  if(!result)return;
  const url=URL.createObjectURL(new Blob([$('output').value],{type:'text/plain'}));
  const a=document.createElement('a');a.href=url;a.download=source.name.replace(/\.[^.]+$/,'')+'-makecode.txt';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
clear();
