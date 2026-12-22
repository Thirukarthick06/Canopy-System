// The dashboard only reads local artifacts. No online inference.
const html=escapeText
const percent=x=>x==null?'—':(100*x).toFixed(1)+'%'
const num=x=>x==null?'—':Number(x).toFixed(3)
const cards=items=>'<div class="metrics">'+items.map(([label,value])=>'<div><small>'+html(label)+'</small><strong>'+html(value)+'</strong></div>').join('')+'</div>'
const options=(xs,any='All')=>(any?'<option value="">'+any+'</option>':'')+xs.map(x=>'<option>'+html(x)+'</option>').join('')
async function api(route,init){
  const res=await fetch('/api/'+route,init)
  if(!res.ok)throw Error('Cannot load '+route+' ('+res.status+'). Check local artifacts and filters.')
  return await res.json()
}
const reportError=e=>$('notice').textContent=e.message
let guidance={provider:'Local review',notes:{}}
function tip(key){
  const text=guidance.notes[key]
  return text?'<div class="tip"><small>'+html(guidance.provider)+' · offline guidance</small><p>'+html(text)+'</p></div>':''
}
function decision(d){
  if(!d)return ''
  const label={known:'Known candidate',uncertain:'Insufficient evidence',environment:'Likely environmental',unfamiliar:'Unfamiliar locally'}
  return '<div class="tip '+(d.state==='known'?'':'warn')+'"><strong>'+label[d.state]+'</strong><p>Closest prototype · '+html(d.closest)+'<br>Cosine '+num(d.similarity)+' · acceptance '+num(d.threshold)+'</p>'+
  (d.external?'<p>External native candidate · '+html(d.external)+' (unverified)</p>':'')+
  '<p>'+html(d.reasons.join(' · '))+'</p><small>Heuristic priority '+num(d.priority)+'</small>'+
  (d.state==='unfamiliar'?'<p>Outside local coverage does not imply a new species.</p>':'')+'</div>'+tip(d.state)
}
async function drawSpectrum(f){
  $('spectrum').hidden=$('spectrumLabel').hidden=true
  try{
    const ctx=new OfflineAudioContext(1,1,32000)
    const buf=await ctx.decodeAudioData(await f.arrayBuffer())
    if(f!==file||kind!=='audio')return
    const n=512,c=$('spectrum'),g=c.getContext('2d'),im=g.createImageData(c.width,c.height)
    const channels=Array.from({length:buf.numberOfChannels},(_,i)=>buf.getChannelData(i))
    const x=new Float32Array(n),y=new Float32Array(n)
    for(let t=0;t<c.width;t++){
      const start=Math.floor(t*Math.max(0,buf.length-n)/(c.width-1))
      y.fill(0)
      for(let j=0;j<n;j++){
        let v=0
        for(const ch of channels)v+=ch[start+j]||0
        x[j]=v/channels.length*(.5-.5*Math.cos(2*Math.PI*j/(n-1)))
      }
      for(let i=1,j=0;i<n;i++){
        let bit=n>>1
        for(;j&bit;bit>>=1)j^=bit
        j^=bit
        if(i<j)[x[i],x[j]]=[x[j],x[i]]
      }
      for(let w=2;w<=n;w*=2)for(let j=0;j<w/2;j++){
        const a=-2*Math.PI*j/w,co=Math.cos(a),si=Math.sin(a)
        for(let i=j;i<n;i+=w){
          const k=i+w/2,re=x[k]*co-y[k]*si,im=y[k]*co+x[k]*si
          x[k]=x[i]-re;y[k]=y[i]-im;x[i]+=re;y[i]+=im
        }
      }
      for(let r=0;r<c.height;r++){
        const j=Math.floor((c.height-1-r)*256/c.height)
        const v=Math.max(0,Math.min(1,(20*Math.log10(Math.hypot(x[j],y[j])/128+1e-8)+85)/80))
        im.data.set([12+225*v*v,46+200*v,45+95*v,255],4*(r*c.width+t))
      }
    }
    g.putImageData(im,0,0)
    $('spectrumLabel').textContent='Original recording · 0–16 kHz ↑ · time →'
    c.hidden=$('spectrumLabel').hidden=false
  }catch{if(file===f)$('spectrumLabel').hidden=false,$('spectrumLabel').textContent='No browser spectrogram available for this file.'}
}

const saved={}
function comparison(d){
  const lines=(d.evidence||[]).map((e,i)=>html(e.kind+' · '+e.species)+' · weight '+num(d.weights[i]))
  return '<div class="tip"><strong>'+html(d.status)+'</strong><p>'+lines.join('<br>')+'</p>'+
    (d.support!=null?'Support '+num(d.support):d.priority?'Review priority '+num(d.priority):'')+'<p>'+html(d.note||'')+'</p></div>'+(d.status==='different candidates'?tip('conflict'):'')
}
$('record').onclick=async()=>{
  const current=window.currentResult
  const item=kind==='audio'?current:current?.regions[$('crop').selectedIndex]
  const site=$('locationId').value.trim(),when=$('captured').value
  if(!item?.open_set||!site||!when||variant){
    $('match').textContent='Analyse an original with a candidate, then enter verified site and capture time.'
    return
  }
  saved[kind]={site,when:new Date(when).toISOString(),verified:true,kind,species:item.custom[0].label,
    score:item.custom[0].score,state:item.open_set.state,quality:item.open_set.quality}
  try{
    $('match').innerHTML=comparison(await api('evidence/correlate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.values(saved))}))
  }catch(e){reportError(e)}
}
$('scenario').ontoggle=async()=>{
  if(!$('scenario').open)return
  try{
    $('example').innerHTML='<p>Only the predictions are measured. Site and time are simulated for unrelated samples.</p>'+
      (await api('evidence/demo')).map(d=>comparison(d)+'<p>Source labels · '+html(d.source_labels.join(' / '))+
        '. Even agreement can be wrong.</p><small>'+html(d.ids.join(' · '))+'</small>').join('')
  }catch(e){reportError(e)}
}
function scatter(rows){
  const pts=rows.filter(r=>r.xy)
  if(!pts.length)return '<p>No projection for this group.</p>'
  const scale=(axis,size)=>{
    const vals=pts.map(r=>r.xy[axis]),lo=Math.min(...vals),range=Math.max(...vals)-lo||1
    return r=>14+(r.xy[axis]-lo)*(size-28)/range
  }
  const x=scale(0,460),y=scale(1,210)
  return '<svg class="scatter" viewBox="0 0 460 210" role="img" aria-label="Two dimensional PCA scatter">'+pts.map(r=>
    '<circle cx="'+x(r)+'" cy="'+y(r)+'" r="4" fill="'+(r.cluster<0?'#bf6529':'#157454')+'" opacity=".75"><title>'+html(r.id)+'</title></circle>').join('')+'</svg>'
}
async function discovery(){
  $('discovery').innerHTML='<section><small>Local reference coverage</small><h1>Unknown discovery</h1><div class="row"><label>Feature space <select id="space"><option>audio</option><option>image</option></select></label><label>Review queue <select id="queue"><option>unfamiliar</option><option>uncertain</option><option>environment</option><option>known</option></select></label></div><p>Precomputed test observations. Live uploads stay transient. A cluster can reflect background, recording conditions or a familiar species.</p><div id="discoveries"></div></section>'
  async function renderDiscovery(){
    const k=$('space').value,q=$('queue').value
    const [d,rows]=await Promise.all([api('discovery/clusters?kind='+k),api('discovery/observations?kind='+k+'&state='+q)])
    if($('space').value!==k||$('queue').value!==q)return
    const metrics=d.metrics
    const reps=d.clusters.map(r=>r.representative)
    function galleryCard(r){
      const url='/api/discovery/media/'+k+'/'+encodeURIComponent(r.id)
      const media=k==='audio'?'<audio controls preload="none" src="'+url+'"></audio>':'<img loading="lazy" alt="Source image" src="'+url+'">'
      return '<article>'+media+'<p>'+html(r.id)+(r.crop!=null&&k==='image'?' · crop '+r.crop:'')+'</p>'+
        '<strong>'+(reps.includes(r.id)?'Representative · ':'')+html(r.closest||'Unmatched')+'</strong>'+
        '<p>'+(r.cluster==null?'':r.cluster<0?'Outlier · ':'Group '+r.cluster+' · ')+'Priority '+num(r.priority)+'</p>'+
        '<p>Similarity '+num(r.similarity)+' · threshold '+num(r.threshold)+'</p><p>'+html(r.external?'External candidate · '+r.external:'')+'</p>'+
        '<details><summary>Evidence and source</summary><p>'+html((r.reasons||[r.reason]).join(' · '))+'</p>'+
        Object.entries(r.factors||{}).map(([n,v])=>html(n)+' '+num(v)).join(' · ')+'<p>'+html(r.credit)+' · '+html(r.license)+'</p></details></article>'
    }
    rows.sort((a,b)=>Number(reps.includes(b.id))-Number(reps.includes(a.id)))
    $('discoveries').innerHTML=cards([['In queue',rows.length],['Unfamiliar recall',percent(metrics.recall)],['Precision',percent(metrics.precision)],['Adjusted Rand index',num(metrics.ari)]])+
      (q==='unfamiliar'?'<div class="splitGrid"><div class="card"><small>PCA · '+k+' only · orange outliers</small>'+scatter(rows)+'</div><div>'+d.clusters.map(c=>'<h3>Group '+c.cluster+' · '+c.size+' candidates</h3><p>Closest to '+html(c.closest)+' · distance '+num(c.distance)+'<br>Compactness '+num(c.compactness)+' · membership '+num(c.membership)+'</p>'+html(c.explanation)).join('')+'<p>Weak agreement with held-out labels. Review manually.</p></div></div>'+tip('cluster'):'')+
      '<p>Review order uses quality-weighted distance, disagreement, unfamiliar status and recurrence. Scores are heuristic.</p><div class="gallery">'+rows.map(galleryCard).join('')+'</div>'
  }
  $('queue').onchange=$('space').onchange=()=>renderDiscovery().catch(reportError)
  await renderDiscovery()
}
