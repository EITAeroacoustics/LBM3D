for (const bar of document.querySelectorAll('.cmd')) {
  const block = bar.nextElementSibling;
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = '复制';
  button.setAttribute('aria-live','polite');
  block.tabIndex = 0;
  let reset;
  button.addEventListener('click', async () => {
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(block.textContent);
      button.textContent = '已复制';
    } catch {
      block.focus();
      const range = document.createRange();
      range.selectNodeContents(block);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = '已选中，请手动复制';
    }
    reset = setTimeout(() => {button.textContent = '复制'}, 3500);
  });
  bar.append(button);
}

const $ = s => document.querySelector(s);
const all = s => [...document.querySelectorAll(s)];
for (const eq of all('.eq')) {
  if (window.katex) katex.render(eq.textContent,eq,{displayMode:true});
}
function lattice() {
  const a = +$('#az').value*Math.PI/180;
  function project([x,y,z]){
    const u=x*Math.cos(a)+y*Math.sin(a), v=y*Math.cos(a)-x*Math.sin(a);
    return {x:180+81*u,y:145+81*(.45*v-.893*z),depth:.893*v+.45*z};
  }
  // Every grid line spans two lattice spacings. Draw the frame behind the links.
  const grid=[];
  for(let axis=0;axis<3;axis++){
    for(let i=-1;i<=1;i++) for(let j=-1;j<=1;j++){
      const end=k=>{
        const v=[i,j];
        v.splice(axis,0,k);
        return project(v);
      };
      const start=end(-1), stop=end(1);
      const outer=i!==0 && j!==0;
      grid.push('<path d="M'+start.x+' '+start.y+' L'+stop.x+' '+stop.y+'" opacity="'+(outer?1:.42)+'" stroke-width="'+(outer?1.5:1)+'"/>');
    }
  }
  $('#wire').innerHTML=grid.join('');
  const points=[];
  for(let x=-1;x<=1;x++) for(let y=-1;y<=1;y++) for(let z=-1;z<=1;z++){
    const n=x*x+y*y+z*z;
    if(n<=2)points.push({...project([x,y,z]),n});
  }
  $('#lattice').innerHTML=points.sort((a,b)=>a.depth-b.depth).map(p=>{
    const color=['#233853','#008d88','#ca6b29'][p.n];
    return `<line x1="180" x2="`+p.x+'" y1="145" y2="'+p.y+'" stroke="'+color+'" stroke-width="2"/><circle cx="'+p.x+'" cy="'+p.y+'" r="5" fill="'+color+'"/>';
  }).join('');
}
$('#az').oninput=lattice;
lattice();
function estimate(){
  const inputs=all('#calc input');
  const [f,c,u,dx,dt]=inputs.map(i=>i.value.trim()?Number(i.value):NaN);
  const l=(c-Math.abs(u))/f, n=l/dx, t=1/(f*dt);
  $('#estimate').textContent=[f,c,dx,dt,l,n,t].every(x=>Number.isFinite(x)&&x>0)?
    '最短波长 '+l.toFixed(3)+'　每波长 '+n.toFixed(2)+' 格　每周期 '+t.toFixed(2)+' 点'+
    (t<=2?'　注意，已达到或超过奈奎斯特频率。':n<16||t<24?'　低于建议起始分辨率，需做加密对照。':'　仍需检查幅相收敛。'):
    '请填写有限数值。频率、声速、格宽和时间间隔应大于零，来流速率须小于声速。';
}
for (const [key,values] of [
  ['single',[0.075,0.577350269,0.08,0.25,0.5]],
  ['pair',[0.15,0.577350269,0.08,0.125,0.25]]
]) {
  $('#freq-'+key).onclick=()=>{
    all('#calc input').forEach((el,i)=>{el.value=values[i]});
    estimate();
  };
}
$('#calc').oninput=estimate;
$('#calc').onsubmit=e=>e.preventDefault();
estimate();
function link(el,label){
  const a=document.createElement('a');
  a.href='#'+el.id;
  a.textContent=label||el.textContent;
  return a;
}
const headings=all('main h2,main h3,main h4');
headings.forEach((h,i)=>{if(!h.id) h.id='topic-'+i});
let active;
function highlight(){
  const current=all('h2').filter(h=>h.getBoundingClientRect().top<140).pop()||$('h2');
  if(active===current) return;
  active=current;
  for(const a of all('#chapters a')) a.classList.toggle('active',a.hash==='#'+current.id);
  const start=headings.indexOf(current);
  let end=headings.findIndex((h,i)=>i>start&&h.tagName==='H2');
  const toc=$('#toc');
  toc.replaceChildren();
  const title=document.createElement('b');
  title.textContent='本章内容';
  toc.append(title);
  headings.slice(start,end<0?undefined:end).forEach(h=>toc.append(link(h)));
  toc.append(link($('#top'),'↑　返回页首'));
}
addEventListener('scroll',highlight,{passive:true});
highlight();
const search=$('#query'), hits=$('#hits');
const entries=all('main :is(h2,h3,h4,p,li,pre,tr,dd,aside)').map((el,i)=>{
  if(!el.id)el.id='entry-'+i;
  return [el,el.textContent.trim()];
});
search.oninput=()=>{
  const q=search.value.trim().toLowerCase();
  hits.hidden=!q;
  hits.replaceChildren();
  if(!q)return;
  for(const [el,text] of entries){
    const p=text.toLowerCase().indexOf(q);
    if(p<0)continue;
    const a=link(el,text.slice(Math.max(0,p-12),p+52));
    a.onclick=()=>{const d=el.closest('details');if(d)d.open=true;hits.hidden=true};
    hits.append(a);
    if(hits.children.length>=30)break;
  }
  if(!hits.children.length)hits.textContent='未找到结果，请尝试更短的关键词。';
};
search.onfocus=search.oninput;
document.addEventListener('click',e=>{if(!e.target.closest('.search'))hits.hidden=true});
document.addEventListener('keydown',e=>{
  if(e.key==='Escape')hits.hidden=true;
  if(e.key==='Enter'&&e.target===search&&hits.firstElementChild)hits.firstElementChild.click();
  if(e.key==='/'&&!e.target.matches('input')){e.preventDefault();search.focus()}
});
$('#theme').onclick=e=>{e.target.textContent=document.documentElement.classList.toggle('dark')?'浅色':'深色'};
$('#print').onclick=()=>window.print();
addEventListener('beforeprint',()=>all('details:not([open])').forEach(d=>{d.dataset.print='1';d.open=true}));
addEventListener('afterprint',()=>all('details[data-print]').forEach(d=>{d.open=false;delete d.dataset.print}));
const zoom=document.createElement('dialog');
document.body.append(zoom);
zoom.onclick=()=>zoom.close();
for(const svg of all('figure svg')){
  svg.setAttribute('tabindex','0');
  svg.onclick=()=>{
    const copy=svg.cloneNode(true);
    copy.querySelectorAll('[id]').forEach(el=>el.removeAttribute('id'));
    zoom.replaceChildren(copy,'点击关闭');
    zoom.showModal();
  };
  svg.onkeydown=e=>{if(e.key==='Enter')svg.onclick()};
}

function pose(){
  const t=Number($('#clock').value);
  $('#instant').textContent=t;
  for(const [id,phase] of [['A',22.5+3*t],['B',45-4.5*t]]){
    const x=id==='A'?160:480;
    const group=$('#blade'+id);
    group.setAttribute('transform','translate('+x+' 94) rotate('+(-phase)+')');
    if(!group.children.length){
      const count=id==='A'?3:4;
      for (let i=0;i<count;i++){
        const blade=document.createElementNS('http://www.w3.org/2000/svg','path');
        blade.setAttribute('d','M-5 0 Q-25 -51 -7 -79 Q18 -76 5 0Z');
        blade.setAttribute('transform','rotate('+(360*i/count)+')');
        blade.setAttribute('opacity',i===0?1:.52);
        group.append(blade);
      }
    }
    $('#label'+id).textContent=(id==='A'?'甲 · rotor_2':'乙 · rotor_7')+'　'+((phase%360+360)%360).toFixed(1)+'°';
  }
}
function tilt(){
  const angle=Number($('#angle').value);
  $('#degrees').textContent=angle+'°';
  $('#tilt').setAttribute('transform','rotate('+(-angle)+' 200 100)');
  $('#mach').textContent=Math.sqrt(.2**2+.45**2+2*.2*.45*Math.sin(angle*Math.PI/180)).toFixed(3);
}
$('#clock').oninput=pose;
$('#check-pose').onclick=()=>{ $('#clock').value=10; pose(); };
$('#angle').oninput=tilt;
pose();
tilt();

function singlePropeller(){
  const angle=Number($('#prop-angle').value);
  const a=angle*Math.PI/180;
  $('#prop-phase').textContent=angle+'°';
  $('#propeller').setAttribute('transform','translate(158 139) rotate('+(-angle)+')');
  const x=158-7*Math.cos(a)-78*Math.sin(a);
  const y=139+7*Math.sin(a)-78*Math.cos(a);
  $('#leader').setAttribute('d','M'+x+' '+y+' L310 136 H357');
}
$('#prop-angle').oninput=singlePropeller;
singlePropeller();

// A distance of 3.4 m spans 120 drawing units and 10 ms in still air.
const elapsed=$('#elapsed'), pulse=$('#pulse');
function drawPulse(){
  const m=Number($('#delay-mach').value), t=Number(elapsed.value);
  const center=370+12*m*t, now=132+27*t;
  $('#delay-m').textContent=m.toFixed(2);
  $('#delay-t').textContent=t.toFixed(2)+' ms';
  $('#front').setAttribute('cx',center);
  $('#front').setAttribute('r',12*t);
  $('#origin-wave').setAttribute('cx',center);
  $('#now-line').setAttribute('d','M'+now+' 173V263');
  const left=10/(1-m), right=10/(1+m);
  for(const [side,arrival] of [['left',left],['right',right]]){
    const x=132+27*arrival, dot=$('#'+side+'-time');
    dot.setAttribute('cx',x);
    $('#'+side+'-value').setAttribute('x',x);
    $('#'+side+'-value').textContent=arrival.toFixed(2)+' ms';
    $('#'+side+'-mic').setAttribute('fill',t>=arrival?dot.getAttribute('fill'):'#7895a5');
  }
  $('#arrivals').textContent=(t<right?'两侧尚未收到':t<left?'右侧已收到，左侧尚未收到':'两侧均已收到')+'　到达时差 '+(left-right).toFixed(2)+' ms';
}
let animation, paused=false;
function stopPulse(hold=false){
  paused=hold;
  cancelAnimationFrame(animation);
  animation=null;
  pulse.textContent=paused?'继续':'播放脉冲';
}
pulse.onclick=()=>{
  if(animation)return stopPulse(true);
  const start=performance.now()-(paused?Number(elapsed.value)*250:0);
  pulse.textContent='暂停';
  function tick(now){
    elapsed.value=Math.min(20,(now-start)/250);
    drawPulse();
    if(now-start>=5000)stopPulse();
    else animation=requestAnimationFrame(tick);
  }
  animation=requestAnimationFrame(tick);
};
elapsed.oninput=()=>{stopPulse();drawPulse()};
$('#delay-mach').oninput=drawPulse;
drawPulse();
