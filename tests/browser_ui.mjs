import assert from 'node:assert/strict';
class Element {
    constructor(tag='div'){this.tagName=tag;this.children=[];this.value='';this.textContent='';this.checked=false;this.disabled=false;this.files=[];this.events={};this.classes=new Set();this.classList={toggle:(x,v)=>v?this.classes.add(x):this.classes.delete(x),contains:x=>this.classes.has(x)};}
    addEventListener(ev,fn){this.events[ev]=fn;}
    async fire(ev){await this.events[ev]?.();}
    replaceChildren(...nodes){this.children=nodes;}
    querySelectorAll(tag){return this.children.filter(x=>x.tagName===tag);}
    focus(){} select(){} click(){if(this.tagName==='a')downloaded=this.download;}
}
const ids=['status','output','copy','download','copy-status','architecture','stats','observations','file','drive','demo'];
const nodes=Object.fromEntries(ids.map(id=>[id,new Element()]));
nodes.architecture.children=Array.from({length:4},()=>new Element('span'));
nodes.stats.children=Array.from({length:4},()=>new Element('dd'));
globalThis.document={getElementById:id=>nodes[id],createElement:tag=>new Element(tag)};
let clipboard='',downloaded='';
Object.defineProperty(globalThis,'navigator',{configurable:true,value:{clipboard:{writeText:async s=>{clipboard=s;}}}});
await import('../converter/app.js');
assert.equal(nodes.copy.disabled,true);
await nodes.demo.fire('click');
assert.equal(nodes.architecture.children[0].textContent,8);
assert.equal(nodes.drive.disabled,true);
assert.equal(nodes.output.value.slice(20,22),'00');
await nodes.copy.fire('click');
assert.equal(clipboard,nodes.output.value);
await nodes.download.fire('click');
assert.equal(downloaded,'8-input-demo-makecode.txt');
const d=[8,16,32,2],p={};
for(let k=0;k<3;k++){
  p['W'+k]=Array.from({length:d[k]},(_,i)=>Array.from({length:d[k+1]},(_,j)=>((i+j)%7-3)/10));
  p['b'+k]=Array(d[k+1]).fill(.1);
}
let f=new File([JSON.stringify(p)],'actor.json',{type:'application/json'});
nodes.file.files=[f];await nodes.file.fire('change');
assert.deepEqual(nodes.architecture.children.map(x=>x.textContent),[8,16,32,2]);
assert.equal(nodes.drive.disabled,false);
nodes.drive.checked=true;await nodes.drive.fire('change');
assert.equal(nodes.output.value.slice(20,22),'01');
nodes.drive.checked=false;await nodes.drive.fire('change');
assert.equal(nodes.output.value.slice(20,22),'00');
nodes.file.files=[new File(['{}'],'bad.json')];await nodes.file.fire('change');
assert.equal(nodes.status.classList.contains('error'),true);
assert.equal(nodes.output.value,'');
assert.equal(nodes.copy.disabled,true);
console.log('PASS: converter DOM logic (demo, JSON upload, copy, text download, permission, bad file). Browser APIs mocked.');
