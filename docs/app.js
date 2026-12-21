'use strict';
const $=id=>document.getElementById(id), all=(q,el=document)=>[...el.querySelectorAll(q)];
const assetPath=path=>path;
const domains=['Presentation Slides','Editorial Publications','Institutional Documents','Commercial Materials','Technical Documents'];
const counts=[122,285,42,89,40],keys=Object.keys(DB.stats.primary_assignments);
const names=s=>s.split('_').map(w=>w==='and'?'&':w[0].toUpperCase()+w.slice(1)).join(' ');
const dimension=keys.map(names),pretty=n=>n.toLocaleString('en-US');
const prefersStill=matchMedia('(prefers-reduced-motion: reduce)').matches;
const icon=id=>'<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const clamp=(n,a,b)=>Math.min(b,Math.max(a,n));
const opt=(v,label)=>new Option(label,v);
const txt=(el,t)=>el.textContent=t;
const severityTag=s=>'<span class="severity '+s+'">'+s+'</span>';
const tagNames=d=>Object.keys(d.tags).map(names).join(' · ');
txt($('abstractBody'),DB.abstract.replace(/\s+/g,' ').trim());
const sections=all('main section'),links=all('#nav a');
function navState(){
 const h=document.querySelector('header').offsetHeight;
 let current=sections.filter(s=>s.getBoundingClientRect().top<h+115).pop()||sections[0];
 const scrollable=document.documentElement.scrollHeight-innerHeight;
 if(scrollY>=scrollable-3) current=sections.at(-1);
 links.forEach(a=>{const on=a.hash==='#'+current.id;a.classList.toggle('on',on);if(on)a.setAttribute('aria-current','location');else a.removeAttribute('aria-current')});
 $('progress').style.transform='scaleX('+clamp(scrollY/Math.max(1,scrollable),0,1)+')';
}
window.addEventListener('scroll',navState,{passive:true});
function controls(container,step,toggle){
 const bar=$(container);
 function button(label,id,action){
  const b=document.createElement('button');b.innerHTML=icon(id);b.setAttribute('aria-label',label);b.title=label;b.onclick=action;bar.append(b);return b;
 }
 const name=container==='railControls'?'gallery':'tour';
 button('Previous '+(name==='tour'?'difference':'document'),'left',()=>step(-1));
 const play=button('Pause','pause',()=>toggle());
 button('Next '+(name==='tour'?'difference':'document'),'right',()=>step(1));
 return running=>{const t=(running?'Pause ':'Play ')+name;play.title=t;play.setAttribute('aria-label',t);play.innerHTML=icon(running?'pause':'play')};
}
const detail=$('detail'), rail=$('rail');
const thumb=id=>assetPath('images/'+id+'-thumb.webp');
const percent=n=>(100*n/DB.stats.cases).toFixed(1)+'%';
const wrapIndex=(n,len)=>(n%len+len)%len;
const make=(tag,cls='')=>{const node=document.createElement(tag);node.className=cls;return node};
const center=(box,button)=>{
 box.scrollTo({left:button.offsetLeft+(button.offsetWidth-box.clientWidth)/2,behavior:prefersStill?'instant':'smooth'});
};
function preview(id){
 txt($('caseName'),DB.gallery[id]);
 $('fullPage').src=assetPath('images/'+id+'-ref.webp');
 $('fullPage').alt=DB.gallery[id];
 $('toPair').hidden=!DB.items[id];
 $('toPair').onclick=()=>{detail.close();jumpTo(id)};
 detail.showModal();
}
$('close').onclick=()=>detail.close();
detail.onclick=e=>{if(e.target===detail && (e.clientX<detail.getBoundingClientRect().left || e.clientX>detail.getBoundingClientRect().right))detail.close()};

// A single rail, with the active document centered even at the ends of a category.
let category=0,slide=0,rolling=!prefersStill,elapsed=0,hover=false;
const railIcon=controls('railControls',by=>{roll(by);elapsed=0},()=>{rolling=!rolling;railIcon(rolling);elapsed=0});
railIcon(rolling);
domains.forEach((name,i)=>{
 const button=make('button');
 button.innerHTML=name+'<small>'+counts[i]+' cases · '+percent(counts[i])+'</small>';
 button.onclick=()=>{showGallery(i,0);elapsed=0};
 $('categories').append(button)
});
function showGallery(group,index,direction=0){
 category=group;slide=index;
 const groupIds=DB.groups[group],tab=$('categories').children[group];
 [...$('categories').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===group));
 center($('categories'),tab);
 rail.setAttribute('data-count',groupIds.length);
 const track=make('div','film');
 for(let offset=-3;offset<=3;offset++){
  const id=groupIds[wrapIndex(index+offset,groupIds.length)],button=make('button','slide');
  if(Math.abs(offset)>=Math.ceil(groupIds.length/2)){button.tabIndex=-1;button.setAttribute('aria-hidden','true')}
  button.setAttribute('aria-current',String(!offset));
  button.innerHTML='<span><img src="'+thumb(id)+'" alt=""></span><strong>'+DB.gallery[id]+'</strong>';
  button.onclick=()=>{
   if(offset)showGallery(group,groupIds.indexOf(id));
   elapsed=0;preview(id);
  };
  track.append(button);
 }
 rail.replaceChildren(track);
 if(!prefersStill && direction && track.animate){
  track.animate([{transform:'translateX('+direction*100/7+'%)'},{transform:'translateX(0)'}],{duration:540,easing:'cubic-bezier(.24,.72,.26,1)'});
 }
}
function roll(by){
 const next=slide+by;
 if(next<0||next>=DB.groups[category].length){
  const group=wrapIndex(category+by,domains.length);
  showGallery(group,by>0?0:DB.groups[group].length-1)
 }else showGallery(category,next,by)
}
rail.onmouseenter=()=>hover=true;
rail.onmouseleave=()=>hover=false;
let finger=null;
rail.ontouchstart=e=>{finger=e.touches[0].clientX};
rail.ontouchend=e=>{const delta=e.changedTouches[0].clientX-finger;if(finger!==null&&Math.abs(delta)>42){roll(delta<0?1:-1);elapsed=0}finger=null};
showGallery(0,0);

// The coverage rows overlap, while the four frequency bins partition the cases.
const stats=DB.stats,total=stats.bins.reduce((s,v)=>s+v[1],0);
$('totals').innerHTML='<b>'+stats.cases+'</b> cases &nbsp; · &nbsp; <b>'+pretty(total)+'</b> verified differences &nbsp; · &nbsp; <b>'+(total/stats.cases).toFixed(2)+'</b> differences per case';
const dot=i=>'<i class="dot c'+i+'"></i>';
$('coverage').innerHTML='<div class="dataRow caption"><span>Dimension</span><span>Cases</span><span>Diffs</span><span>Per case</span></div>'+keys.map((key,i)=>{
 const c=stats.coverage[i],n=stats.primary_assignments[key];
 return '<div class="dataRow"><span>'+dimension[i]+'<i class="gauge"><i class="c'+i+'" style="width:'+percent(c)+'"></i></i></span><span>'+c+' <small>'+percent(c)+'</small></span><span>'+pretty(n)+'</span><span>'+(n/stats.cases).toFixed(2)+'</span></div>';
}).join('');
let end=0;
const arcs=stats.bins.map(([count],i)=>{
 const start=end;end+=count*360/stats.cases;
 return 'var(--c'+i+') '+start+'deg '+(end-1.6)+'deg, white '+(end-1.6)+'deg '+end+'deg';
});
$('donut').style.background='conic-gradient('+arcs.join(',')+')';
$('donut').innerHTML='<span><b>'+stats.cases+'</b>cases</span>';
$('frequency').innerHTML='<div class="dataRow caption"><span>Range</span><span>Cases</span><span>Diffs</span></div>'+stats.bins.map(([c,n],i)=>
 '<div class="dataRow"><span>'+dot(i)+['0–9','10–19','20–29','30+'][i]+'</span><span>'+c+' <small>'+percent(c)+'</small></span><span>'+pretty(n)+'</span></div>').join('');

// Region coordinates are curated for this demo on two independent 480-unit page grids.
// Keep the original annotation order within each pair, including multi-region differences.
const tour=[212,0,533,139,3,209,315,307,438];
let pairIndex=-1,diffIndex=0,playing=!prefersStill,timer=0;
const tourIcon=controls('tourControls',by=>{setPlay(false);advance(by)},()=>setPlay(!playing));
function setPlay(on){playing=on;timer=0;tourIcon(on)}
setPlay(playing);
tour.forEach((id,i)=>$('caseSelect').add(opt(i,(i+1)+' / '+tour.length+'   ·   '+DB.items[id].name+'   ·   '+DB.items[id].notes.length+' differences')));
$('caseSelect').onchange=()=>{selectPair(+$('caseSelect').value,0)};
function jumpTo(id){
 selectPair(tour.indexOf(id),0);
 $('differences').scrollIntoView({block:'start'});
}
function setupPair(c){
 $('pair').replaceChildren();$('diffList').replaceChildren();
 c.images.forEach((path,j)=>{
  const figure=make('figure'),label=make('figcaption'),view=make('div','view'),sheet=make('div','sheet'),image=make('img'),crop=make('div','crop'),zoom=make('img');
  txt(label,j?'Candidate':'Reference');
  image.alt=c.name+' — '+label.textContent;
  image.src=zoom.src=assetPath(path);zoom.alt='';
  sheet.style.aspectRatio='480 / '+c.height[j];
  sheet.style.setProperty('--ratio',480/Math.max(...c.height));
  sheet.append(image);
  for(let k=0;k<Math.max(...c.notes.map(note=>note.boxes[j].length));k++)sheet.append(make('i','focus'));
  view.append(sheet);crop.append(zoom);figure.append(label,view,crop);$('pair').append(figure);
 });
 c.notes.forEach((n,i)=>{
  const b=make('button','row');
  b.innerHTML='<span class="index">'+String(i+1).padStart(2,'0')+'</span><span>'+n.label+'</span>'+severityTag(n.severity);
  b.onclick=()=>{setPlay(false);selectDiff(i)};
  $('diffList').append(b);
 });
}
function selectPair(index,which=0){
 const changed=index!==pairIndex;
 pairIndex=index;
 $('caseSelect').value=String(index);
 const c=DB.items[tour[index]];
 if(changed)setupPair(c);
 selectDiff(which,changed);
}
// Scroll only the list so that playback never repositions the document pair.
function followDifference(instant=false){
 const list=$('diffList'),row=list.children[diffIndex];
 if(!row)return;
 const y=row.offsetTop,h=row.offsetHeight,view=list.clientHeight;
 const top=list.scrollTop,bottom=top+view;
 if(instant||y<top||y+h>bottom){
  const target=diffIndex===0?0:Math.max(0,y-(view-h)/2);
  list.scrollTo({top:target,behavior:instant||prefersStill?'instant':'smooth'});
 }
}
function selectDiff(index,resetScroll=false){
 diffIndex=index;timer=0;
 const c=DB.items[tour[pairIndex]],n=c.notes[index];
 txt($('counter'), 'Difference '+(index+1)+' of '+c.notes.length);
 [...$('diffList').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===index));
 followDifference(resetScroll);
 txt($('meta'),tagNames(n));txt($('annotation'),n.text);
 // A common scale preserves changes in size and spacing between the two crops.
 const span=n.detail?.[2]??Math.min(480,Math.max(66,...n.boxes.map(([b])=>Math.max(b[2]*1.12,3.52*b[3]))));
 [...$('pair').children].forEach((figure,j)=>{
  const sheet=figure.children[1].firstElementChild,zoom=figure.children[2].firstElementChild,h=c.height[j];
  [...sheet.children].slice(1).forEach((frame,k)=>{
   const box=n.boxes[j][k];
   if(!box){frame.style.opacity='0';return}
   const [x,y,w,height]=box;
   Object.assign(frame.style,{left:x/4.8+'%',top:y/h*100+'%',width:w/4.8+'%',height:height/h*100+'%',opacity:'1'});
  });
  const [x,y,w,height]=n.boxes[j][0];
  const cx=clamp(n.detail?.[j===1?3:0]??n.detail?.[0]??(x+w/2),span/2,480-span/2);
  const cy=clamp(n.detail?.[j===1?4:1]??n.detail?.[1]??(y+height/2),span/6.4,h-span/6.4);
  zoom.style.width=48000/span+'%';
  zoom.style.transform='translate('+(-cx/4.8)+'%,'+(-cy/h*100)+'%)';
 });
}
function advance(by){
 let i=pairIndex,next=diffIndex+by;
 if(next===DB.items[tour[i]].notes.length){i=wrapIndex(i+1,tour.length);next=0}
 if(next<0){i=wrapIndex(i-1,tour.length);next=DB.items[tour[i]].notes.length-1}
 selectPair(i,next);
}
selectPair(0);
function visible(el){
 const box=el.getBoundingClientRect();
 return Math.min(box.bottom,innerHeight)-Math.max(80,box.top)>=Math.min(box.height*.55,innerHeight*.45);
}
setInterval(()=>{
 if(document.hidden||detail.open)return;
 if(rolling&&!hover&&!rail.contains(document.activeElement)&&visible(rail)&&(elapsed+=250)>=2800){roll(1);elapsed=0}
 if(playing&&visible($('pair'))&&(timer+=250)>=7500)advance(1);
},250);
// The paper reports a subset of models for each subdimension.
const subLabels=keys.map(k=>Object.keys(DB.stats.subdimension_assignments[k]).map(names));
let metric=0,sort=1,dir=-1;
['Overall',...dimension].forEach((name,i)=>{
 const b=document.createElement('button');b.textContent=name;
 b.onclick=()=>{metric=i;sort=1;dir=-1;table()};$('metrics').append(b)
});
function table(){
 all('button',$('metrics')).forEach((b,i)=>b.setAttribute('aria-pressed',String(i===metric)));
 const m=metric-1,type=$('filter').selectedIndex;
 const columns=metric?['Model',dimension[m],...subLabels[m]]:['Model','Overall',...dimension];
 const rows=[];
 DB.models.forEach((r,i)=>{
  if(type&&type!==(i<4?1:2))return;
  if(metric&&!DB.sub[m][i])return;
  rows.push(metric?[r[0],r[m+2],...DB.sub[m][i]]:r);
 });
 rows.sort((a,b)=>dir*(sort?a[sort]-b[sort]:a[0].localeCompare(b[0])));
 $('cols').replaceChildren();
 columns.forEach((name,i)=>{
  const th=document.createElement('th'),b=document.createElement('button');
  th.scope='col';th.setAttribute('aria-sort',sort===i?(dir===1?'ascending':'descending'):'none');
  txt(b,name+(sort===i?(dir===1?' ↑':' ↓'):''));
  b.onclick=()=>{dir=sort===i?-dir:i?-1:1;sort=i;table();$('cols').children[i].firstChild.focus({preventScroll:true})};
  th.append(b);$('cols').append(th);
 });
 const best=columns.map((_,i)=>Math.max(...rows.map(r=>r[i])));
 $('scores').innerHTML=rows.map((r,index)=>'<tr>'+r.map((v,i)=>i?'<td class="'+(i===1?'number ':'')+(v===best[i]?'best':'')+'">'+v.toFixed(2)+'</td>':'<td><span class="rank">'+(index+1)+'</span>'+v+'</td>').join('')+'</tr>').join('');
 txt($('scoreNote'),'Strict Accuracy (%) · '+(metric?'Only models with published '+dimension[m]+' subdimension scores are shown. The shaded column gives the dimension score.':'Select a column to sort, or a dimension to view its subdimensions.')+' Bold marks the best result in each visible column.');
}
$('filter').onchange=table;table();
DB.models.forEach((model,i)=>{if(DB.sub.some(values=>values[i]))$('breakModel').add(opt(i,model[0]))});
function bars(){
 const id=+$('breakModel').value;$('breakdown').replaceChildren();
 dimension.forEach((title,m)=>{
  const scores=DB.sub[m][id],panel=document.createElement('div');panel.className='bars';
  panel.innerHTML='<h4>'+title+'</h4>'+(scores?scores.map((v,i)=>'<div class="stat"><span>'+subLabels[m][i]+'</span><span class="track"><i style="width:'+v+'%"></i></span><b>'+v.toFixed(2)+'</b></div>').join(''):'<p>The paper does not report layout subdimensions for this model.</p>');
  $('breakdown').append(panel)
 })
}
$('breakModel').onchange=bars;bars();
$('copyBib').onclick=async()=>{
 const target=$('copyBib').querySelector('span');let ok=false;
 try{await navigator.clipboard.writeText($('bib').textContent);ok=true}
 catch{
  const selection=getSelection(),range=document.createRange();range.selectNodeContents($('bib'));selection.removeAllRanges();selection.addRange(range);
  try{ok=document.execCommand('copy')}catch{}
  if(ok)selection.removeAllRanges();
 }
 txt(target,ok?'Copied':'Select and copy');setTimeout(()=>txt(target,'Copy BibTeX'),2400);
};
window.addEventListener('resize',()=>{navState();followDifference(true)});navState();
