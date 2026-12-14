'use strict';
const $ = id => document.getElementById(id);
const {records:R,pairs,groups,samples,baselines} = window.BENCH;
const esc = s => String(s ?? '').replace(/[&<>"']/g, ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const input=$('search'),kind=$('kind'),model=$('model'),panel=$('case');
const models={'checkpoint-247':'Tuned Qwen · archive', 'qwen-base':'Qwen · archive','internvl':'InternVL · archive'};
for (const id of baselines) models['release-'+id]=id==='internvl'?'InternVL · public':'Qwen · public';
const tabs={
 pairs:{title:'One character can reverse a match.',sub:'Inspect the same card under two requests, or hold the request fixed and compare two photographs.',
 options:{all:'All pairs',single:'One character',request:'Same card',frame:'Request frame',photo:'Change photo'}},
 cards:{title:'What can one card establish?',sub:'Compare each score with the historical reference for the selected variant.',
 options:{all:'All inputs',single:'Single cards',rewrite:'Reworded',recall:'Retrieved',attribute:'Appearance',entity:'Variant',structure:'Structure',style:'Style',fit:'Fit'}},
 lists:{title:'What moves up the list?',sub:'Reorder the same four positions. Equal scores keep their original retrieval order.',
 options:{all:'All lists',mixed:'Mixed labels',positive:'All positive',negative:'All negative',incomplete:'Incomplete'}},
 results:{title:'Reproduce the measurements.',sub:'Compare published scores without a GPU, or run your own model on the public split.'}
};
const example={
 CS0779:'A tabletop figurine of a white hen with a red comb and yellow chicks.',
 CS0344:'A tabletop figurine of a white hen with a red comb and white chicks.',
 CS1607:'A black Bluetooth speaker with a colored light ring on top.',
 CS2952:'A black Bluetooth speaker without a colored light ring on top.',
 CS3301:'A burgundy jacket with slanted pockets on both sides near the hem.',
 CS2560:'A burgundy jacket without slanted pockets on either side near the hem.',
 CS1380:'A short-sleeved split-leg sleep sack for a baby.',CS0081:'A short-sleeved split-leg sleep sack for a baby.'
};
function menu(el,opts) {
 el.replaceChildren(...Object.entries(opts).map(([k,v])=>new Option(v,k)));
}
menu(model,models);
let tab='pairs',set=[],idx=0,sort='original';
const isNew=()=>model.value.startsWith('release-');
function photo(id) {
 const item=R[id], name=item.im.split('/').pop();
 const path=samples.includes(name)?'samples/'+name:((location.protocol==='file:'||['localhost','127.0.0.1'].includes(location.hostname))?'../../CardShift-CN-data/':'https://raw.githubusercontent.com/AresML-arch/CardShift-CN-data/v1.0.0/')+item.im;
 return '<button type="button" class="photo" aria-label="Enlarge '+id+'"><img src="'+esc(path)+'" alt="'+esc(item.p.split('\n')[0])+'"><b>Expand ↗</b></button>';
}
function chips(id) {
 const r=R[id];
 const labels=['Text','Image last','Image first'];
 const verdict=(v)=>v?'Accept':'Reject';
 return '<div class="scoreline"><div class="chip ref"><small>Reference</small><strong>'+verdict(r.y)+'</strong></div>'+
 r.scores[model.value].map((s,i)=>{
  const missing=s==null, same=Number(s>=3)===r.y;
  return '<div class="chip '+(missing?'':same?'correct':'incorrect')+'"><small>'+labels[i]+'</small><strong>'+
    (missing?'Invalid':s+' · '+verdict(s>=3))+'</strong></div>';
 }).join('')+'</div>';
}
const product=id=>'<div class="prod prodbox" lang="zh">'+esc(R[id].p)+'</div>';
const category=c=>({entity:'Identity or variant',attribute:'Appearance',structure:'Part or structure',fit:'Use or fit',style:'Visual style',recall:'Retrieved'})[c]||c;
function highlighted(s,t) {
 if (!t || s===t) return esc(s);
 let i=0,j=0;
 while(i<Math.min(s.length,t.length)&&s[i]===t[i])i++;
 while(j<Math.min(s.length,t.length)-i&&s[s.length-1-j]===t[t.length-1-j])j++;
 return esc(s.slice(0,i))+'<mark>'+esc(s.slice(i,s.length-j))+'</mark>'+esc(s.slice(s.length-j));
}
function side(id,other,index) {
 return '<div class="request"><div class="label"><span class="cap">'+(other?'Request '+index:category(R[id].cat))+'</span><a class="perma" href="#cards/'+id+'">'+id+' ↗</a></div>'+
  '<h2 lang="zh">'+highlighted(R[id].q,other&&R[other].q)+'</h2>'+
  (example[id]?'<p class="gloss">'+example[id]+'</p>':'')+chips(id)+'</div>';
}
function showPair(t) {
 const {a,b}=t,swap=t.kind==='photo', frame=t.kind==='frame';
 $('headline').textContent=swap?'Which photo fits the request?':frame?'Does wording change the decision?':t.single_char?tabs.pairs.title:'Same card, different requirements.';
 $('sub').textContent=swap?'Compare two photographs with the same request and product text.':frame?'Only the opening phrase changes. Both requests have the same reference.':'Compare two requests for the same listing and photograph. One request matches the product and the other does not.';
 const vis=swap?'<div class="dual"><div>'+photo(a)+'<span>01 · '+a+'</span></div><div>'+photo(b)+'<span>02 · '+b+'</span></div></div>':photo(a);
 const kindLabel=swap?'Different photographs':frame?'Request frame':t.single_char?'One character':'Same card';
 const need=frame?'The two decisions should agree with the same reference.':'The two decisions should follow opposite references.';
 const joint=R[a].scores[model.value].map((v,i)=>{
    const w=R[b].scores[model.value][i];
    return ['Text','Image last','Image first'][i]+' '+(w==null||v==null?'unscored': Number(v>=3)===R[a].y && Number(w>=3)===R[b].y?'passes':'fails');
 }).join(' · ');
 return '<div class="panel paired"><div class="visual">'+vis+'<p class="cap">Listing · '+esc(category(R[a].cat))+'</p>'+product(a)+'</div><div class="content">'+
 '<div class="shead"><span class="tag">'+kindLabel+'</span><a href="#pairs/'+a+'/'+b+'" class="perma" data-copy>Copy pair link ↗</a></div>'+
 side(a,b,'01')+side(b,a,'02')+'<p class="note"><b>'+joint+'</b><br>'+need+' Both decisions must be correct.</p></div></div>';
}
function showCard(t) {
 const id=t.id;
 const matching=pairs.filter(k=>k.a===id||k.b===id);
 const group=groups.find(k=>k.items.includes(id));
 return '<div class="panel paired"><div class="visual">'+photo(id)+'</div><div class="content"><div class="shead"><span class="tag">Product card</span><a class="perma" data-copy href="#cards/'+id+'">Copy card link ↗</a></div>'+side(id,null,1)+
 '<p class="cap" style="margin:20px 0 8px">Listing</p>'+product(id)+'<p class="note">'+matching.map((k,i)=>'<a href="#pairs/'+k.a+'/'+k.b+'">Related pair '+(i+1)+' ↗</a>').join(' · ')+(group?'<a href="#lists/'+group.group+'">View list '+group.group+' ↗</a>':'')+'</p></div></div>';
}
function groupType(row) {
 if (row.items.includes(null))return 'incomplete';
 const y=row.items.map(i=>R[i].y);
 return new Set(y).size>1?'mixed':y[0]?'positive':'negative';
}
function ndcg(items) {
 if(items.length!==4)return 'incomplete list';
 const dcg=ys=>ys.reduce((n,y,i)=>n+y/Math.log2(i+2),0);
 const ys=items.map(i=>R[i.id].y),den=dcg([...ys].sort((a,b)=>b-a));
 return den?(dcg(ys)/den).toFixed(4):'no positive';
}
function showList(t) {
 const key=t.items.find(Boolean);
 const orig=t.items.map((id,n)=>({id,n:n+1})).filter(v=>v.id);
 const options=['Original','Text','Image last',...(isNew()?['Image first']:[])];
 if(!options.includes(sort))sort='Original';
 const field=options.indexOf(sort)-1;
 let visible=orig.slice();let invalid=false;
 if(field>=0){
    invalid=visible.some(v=>R[v.id].scores[model.value][field]==null);
    if(!invalid)visible.sort((a,b)=>R[b.id].scores[model.value][field]-R[a.id].scores[model.value][field]||a.n-b.n);
 }
 const slots=field<0||invalid||orig.length!==4?t.items.map((id,n)=>id?{id,n:n+1}:null):[...visible,...Array(4-visible.length).fill(null)];
 const cards=slots.map((r,i)=>!r?'<div class="candidate note">Position '+(i+1)+' · Unavailable</div>':
 '<div class="candidate"><div class="label" style="margin:0 0 10px"><span class="cap">#'+(i+1)+' ← '+r.n+'</span><a class="perma" href="#cards/'+r.id+'">'+r.id+' ↗</a></div>'+photo(r.id)+product(r.id)+chips(r.id)+'</div>').join('');
 return '<div class="panel"><div class="rankhead"><div class="runline"><span class="tag">'+t.group+' · '+tabs.lists.options[groupType(t)]+'</span><label>Order <select id="order">'+options.map(o=>'<option '+(sort===o?'selected':'')+'>'+o+'</option>').join('')+'</select></label><b>nDCG@4 · '+(invalid?'invalid score, original order shown':ndcg(visible))+'</b></div><h2 lang="zh">'+esc(R[key].q)+'</h2></div><div class="grid">'+cards+'</div></div>';
}
function publicTable(){
 const rows=baselines.map(name=>{
  const mode='release-'+name;
  const available=pairs.filter(p=>p.kind==='request'&&[p.a,p.b].every(i=>R[i].scores[mode].every(s=>s!==null)));
  const cells=[0,1,2].map(j=>{
    const correct=available.filter(p=>[p.a,p.b].every(i=>Number(R[i].scores[mode][j]>=3)===R[i].y)).length;
    return '<td title="'+correct+' of '+available.length+'">'+(100*correct/available.length).toFixed(1)+'%</td>';
  });
  return '<tr><td><a href="https://github.com/AresML-arch/CardShift-CN/blob/main/reports/'+name+'.json">'+(name==='internvl'?'InternVL':'Qwen')+'</a></td><td>'+available.length+'</td>'+cells.join('')+'</tr>';
 });
 return '<p class="kicker" style="margin-top:22px">Public prompt · v1.0.0</p><h2>Does order matter?</h2><p>Joint accuracy on the subset with valid outputs in all three conditions for each model. Select a model name for its full report.</p><div class="tablebox"><table><thead><tr><th>Model</th><th>Pairs</th><th>Text</th><th>Image last</th><th>Image first</th></tr></thead><tbody>'+rows.join('')+'</tbody></table></div>';
}
function results() {
 return '<div class="panel results"><div><p class="kicker">Paper archive · historical inputs</p><h2>Both requests must be correct.</h2><p>Joint success on opposite-label requests for a fixed card. Pairs can reuse the same product.</p>'+
 '<table><thead><tr><th>Model</th><th>Pairs</th><th>Text</th><th>Image last</th></tr></thead><tbody><tr><td>Qwen</td><td>736</td><td>8.2%</td><td>11.0%</td></tr><tr class="focus"><td>Tuned</td><td>749</td><td>21.4%</td><td>68.9%</td></tr><tr><td>InternVL</td><td>749</td><td>3.1%</td><td>5.3%</td></tr></tbody></table>'+
 '<p class="note">The archive retains all 3,383 historical records as numeric results. The public image release has 3,280 records and 193 additional phrasings. The two runs below use a provider-neutral prompt.</p>'+publicTable()+'</div>'+
 '<div class="steps"><div><p class="kicker">Quick start</p><h2>Check a result on your machine.</h2><p>Download the code and data into adjacent folders. The historical replay needs only Python and NumPy.</p><pre>python -m pip install -r requirements.txt\npython verify.py --data ../CardShift-CN-data</pre><a href="https://github.com/AresML-arch/CardShift-CN#quick-start">Inference and scoring guide ↗</a></div></div></div>';
}
const recordIds=Object.keys(R);
function pool(){
 if(tab==='pairs')return pairs;
 if(tab==='lists')return groups;
 return recordIds.map(id=>({id}));
}
const code=t=>t.a?t.a+'/'+t.b:t.group||t.id;
const idList=t=>t.a?[t.a,t.b]:t.group?t.items.filter(Boolean):[t.id];
function apply(find=''){
 const val=input.value.trim().toLowerCase(),type=kind.value;
 set=pool().filter(t=>{
   if(type!=='all'){
    if(tab==='pairs'&&!(type==='single'?t.single_char:t.kind===type))return false;
    if(tab==='lists'&&groupType(t)!==type)return false;
    if(tab==='cards'){
       if(type==='rewrite')return t.id.endsWith('-r')&&(!val||(t.id+' '+R[t.id].q+' '+R[t.id].p).toLowerCase().includes(val));
       if(t.id.endsWith('-r')||!(type==='single'?R[t.id].cat!=='recall':R[t.id].cat===type))return false;
    }
   }
   if(!val)return true;
   return code(t).toLowerCase().includes(val)||idList(t).some(id=>(id+' '+R[id].q+' '+R[id].p).toLowerCase().includes(val));
 });
 idx=Math.max(0,set.findIndex(t=>code(t)===find||idList(t).includes(find)));
 draw();
}
function draw() {
 const row=set[idx];
 $('prev').disabled=$('next').disabled=set.length<2;
 $('count').textContent=(set.length?idx+1:0)+' / '+set.length;
 const empty='<div class="empty panel">No matches. Try a shorter Chinese phrase or a different ID.</div>';
 panel.innerHTML=tab==='results'?results():!row?empty:tab==='pairs'?showPair(row):tab==='lists'?showList(row):showCard(row);
 if($('order'))$('order').onchange=e=>{sort=e.target.value;draw()};
 for (const btn of panel.querySelectorAll('.photo')){
   const img=btn.querySelector('img');
   img.onerror=()=>{btn.disabled=true;btn.querySelector('b').textContent='Image unavailable · check dataset path';};
   btn.onclick=()=>{$('full').src=img.src;$('zoom').showModal()};
 }
 const copy=panel.querySelector('[data-copy]');
 if(copy)copy.onclick=async e=>{e.preventDefault();try{await navigator.clipboard.writeText(copy.href);copy.textContent='Link copied'}catch{location.hash=copy.hash}};
 $('notes').innerHTML=tab==='results'?'':'<span>0–2 reject · 3–4 accept. Reference labels come from historical review.</span><span>'+(isNew()?'Public prompt · both image orders':'Archived prompt · original scores')+'</span>';
 if(tab!=='results'&&row&&location.protocol!=='file:')history.replaceState(null,'','#'+tab+'/'+code(row));
}
function route(){
 const [page,...keys]=location.hash.slice(1).split('/');
 tab=Object.hasOwn(tabs,page)?page:'pairs';
 document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.dataset.tab===tab));
 $('headline').textContent=tabs[tab].title;
 $('sub').textContent=tabs[tab].sub;
 $('controls').hidden=tab==='results';
 input.value='';menu(kind,tabs[tab].options||{all:'All'});apply(keys.join('/'));
}
function step(n){if(set.length){idx=(idx+n+set.length)%set.length;draw()}}
$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);
$('close').onclick=()=>$('zoom').close();
$('zoom').onclick=e=>{if(e.target===$('zoom'))$('zoom').close()};
input.oninput=()=>apply();kind.onchange=()=>apply();model.onchange=()=>draw();
window.addEventListener('hashchange',route);
document.addEventListener('keydown',e=>{if(tab==='results'||['INPUT','SELECT'].includes(e.target.tagName)||$('zoom').open)return;
 if(e.key==='ArrowLeft')step(-1);if(e.key==='ArrowRight')step(1)});
route();
