const $ = id => document.getElementById(id)
const names = {audio:'Perch v2', image:'SpeciesNet'}
let kind, file, url, busy=false, variant, modifiedUrl, baseline
const historyRows=[]
const escapeText = s => String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const seconds = n => n.toFixed(3)+' s'
const pct = n => (n*100).toFixed(1)+'%'
const timestamp = t => Math.floor(t/60)+':'+(t%60).toFixed(2).padStart(5,'0')
const nameOf = p => p.common || p.scientific || p.label
function scores(items){
  return items.map(p=>`<div class="row"><div><strong>${escapeText(nameOf(p))}</strong>
    <em>${escapeText(p.common?p.scientific:'')}</em></div>
    <span>${p.logit==null?'':'logit '+p.logit.toFixed(3)+' · '}${p.score.toPrecision(5)}</span></div>
    <div class="track"><div style="width:${100*p.score}%"></div></div>`).join('')
}
async function status(){
  let state={}
  try{state=await (await fetch('/api/models/status')).json()}catch{}
  $('status').innerHTML=Object.keys(names).map(k=>{
    const value=busy&&kind===k?'Loading':state[k]||'Error'
    return `<span><i class="${value}"></i>${names[k]} · ${value}</span>`
  }).join('')
}
function historyView(){
  document.querySelector('tbody').innerHTML=historyRows.map(row=>'<tr>'+row.map(v=>'<td>'+escapeText(v)+'</td>').join('')+'</tr>').join('')||'<tr><td colspan="5">Analysed files will appear here until you refresh or clear the session.</td></tr>'
}
function reset(){
  window.currentResult=null
  $('alert').textContent=''
  $('boxes').innerHTML=''
  $('toggle').hidden=true
  $('results').innerHTML='<div class="empty"><strong>Waiting for a sample</strong><p>Run an analysis to see predictions and timings.</p></div>'
}
function select(k){
  if(busy)return
  kind=k
  $('spectrum').hidden=$('spectrumLabel').hidden=true
  clearEffect()
  file=null
  URL.revokeObjectURL(url)
  $('player').removeAttribute('src')
  $('player').load()
  $('photo').removeAttribute('src')
  $('file').value=''
  const a=k==='audio'
  const examples=a?[['audio-252334939','Coyote'],['audio-105187957','Steller’s jay'],['audio-1-32373-A-35.wav','Washing machine']]:
    [['image-59ccd0c3-23d2-11e8-a6a3-ec086b02610b','Coyote'],['image-409467066','Plains zebra']]
  $('preset').replaceChildren(new Option('Select a sample',''),...examples.map(([value,text])=>new Option(text,value)))
  for(const id of Object.keys(names))$(id).classList.toggle('active',id===k)
  $('model').textContent=names[k]+'  /  CPU'
  $('title').textContent=a?'Audio recording':'Wildlife image'
  $('prompt').textContent='Drop '+(a?'audio':'an image')+' here'
  $('formats').textContent=(a?'WAV, MP3, FLAC, OGG':'JPG, JPEG, PNG, WEBP')+' · Up to 64 MiB'
  $('file').accept=a?'.wav,.mp3,.flac,.ogg':'.jpg,.jpeg,.png,.webp'
  $('art').innerHTML=a?Array.from({length:31},(_,i)=>{
    const h=4+Math.abs(Math.sin(i*.53)*Math.sin(i*.104))*48
    return `<rect x="${i*5}" y="${31-h/2}" width="3" height="${h}" rx="2" fill="#38845c"/>`
  }).join(''):'<g fill="none" stroke="#38845c" stroke-width="3"><rect x="47" y="6" width="60" height="48" rx="8"/><circle cx="63" cy="21" r="5"/><path d="M48 46L68 32L77 40L93 22L107 39"/></g>'
  $('analyse').textContent=a?'Analyse Audio':'Analyse Image'
  $('analyse').disabled=true
  $('drop').hidden=false
  $('preview').hidden=true
  reset()
}
function choose(f){
  if(!f||busy)return
  if(!$( 'file').accept.split(',').includes('.'+f.name.split('.').pop().toLowerCase())||!f.size||f.size>64*1024**2){
    $('alert').textContent='Choose a valid file in one of the listed formats, up to 64 MiB.'
    return
  }
  reset()
  $('preset').value=''
  file=f
  clearEffect()
  URL.revokeObjectURL(url)
  url=URL.createObjectURL(file)
  $('filename').textContent=file.name
  $('preview').hidden=false
  $('drop').hidden=true
  $('player').hidden=kind!=='audio'
  $('picture').hidden=kind==='audio'
  $(kind==='audio'?'player':'photo').src=url
  if(kind==='audio')drawSpectrum(f)
  $('analyse').disabled=false
}
$('player').onloadedmetadata=()=>{
  if(file&&Number.isFinite($('player').duration))$('filename').textContent=file.name+' · '+timestamp($('player').duration)
}
function customPanel(item){
  if(!item.custom)return ''
  const activity=item.biological==null?'':'<p>Biological activity '+pct(item.biological)+' · Environmental '+pct(1-item.biological)+'</p>'
  return decision(item.open_set)+'<h4>Custom · closed set</h4><p>Limited training species. Even a high score cannot confirm membership.</p>'+
    (item.disagreement?'<p>Custom and native classifier leaders differ.</p>':'')+activity+scores(item.custom)
}
function render(data){
  window.currentResult=data
  $('crop').innerHTML=kind==='image'?data.regions.map((r,i)=>'<option>Region '+(i+1)+'</option>').join(''):'<option>Recording</option>'
  let html=`<p>Processing ${seconds(data.processing_s)} · Inference ${seconds(data.inference_s)}<br>Preprocessing ${seconds(data.preprocessing_s)} · Load ${seconds(data.load_s)}</p>`
  let winners=[]
  if(data.custom_error)html+='<p>'+escapeText(data.custom_error)+'</p>'
  if(kind==='audio'){
    winners=data.top
    html+=customPanel(data)+'<h3>Native Perch v2</h3>'
    $('filename').textContent=file.name+' · '+timestamp(data.duration)
    html+='<h3>Recording candidates · ranked by peak</h3><p>Species identification is uncertain. Calibration is pending. Several candidates can rank together without confirming simultaneous calls.</p><p>Peak-window logit · softmax across all labels. Mean includes every window.</p>'
    for(const c of data.top){
      html+=scores([c])+`<p>Mean ${c.mean.toPrecision(4)} · Top five in ${c.appearances}/${data.windows.length} windows (${pct(c.occurrence)})<br>Strongest interval ${timestamp(c.strongest_start)} – ${timestamp(c.strongest_end)}</p>`
    }
    html+='<details><summary>Compare native peak logits</summary><p>Uncalibrated raw scores. Rankings may change across windows.</p>'+data.raw_candidates.map(c=>escapeText(c.label)+' · '+c.logit.toFixed(3)).join('<br>')+'</details>'
    if(data.events?.length)html+='<h3>Sound events</h3>'+scores(data.events)
    html+='<h3>Five-second windows</h3>'+data.windows.map(w=>`<details><summary>${timestamp(w.start)} – ${timestamp(w.end)} · ${escapeText(nameOf(w.top[0]))}</summary>${scores(w.top)}${w.events?.length?'<h4>Sound events</h4>'+scores(w.events):''}</details>`).join('')
  }else{
    const r=data.regions
    if(!r.length)html+='<p>Insufficient evidence. No detection does not establish absence.</p>'
    html+=r.length?`<h3>Animal regions · ${r.length}</h3>`:'<h3>No animal detected</h3>'
    html+='<p>Detection threshold '+pct(data.threshold)+'</p>'
    if(r.length)html+='<p>Species identification may be uncertain. Calibration is pending. The ensemble may only support a broader taxon.</p>'
    $('toggle').hidden=!r.length
    $('boxes').innerHTML=r.map(({bbox:[x,y,w,h],confidence,top,prediction},i)=>{
      const winner=prediction||top[0]
      if(winner)winners.push(winner)
      html+=`<details open><summary>Region ${i+1} · Detection ${pct(confidence)}</summary>
      <h3>${winner?escapeText(nameOf(winner))+' · '+pct(winner.score):'Unclassified'}</h3>
      <p>${escapeText(winner?.scientific)} · ${prediction?'Ensemble':'Classifier'}</p>
      ${top.length?'<h4>Native SpeciesNet classifier</h4>'+scores(top):''}${customPanel(r[i])}</details>`
      return `<div style="left:${100*x}%;top:${100*y}%;width:${100*w}%;height:${100*h}%"><span>${i+1} · ${pct(confidence)}</span></div>`
    }).join('')
  }
  const summary=winners.map(p=>escapeText(nameOf(p))+' · '+pct(p.score)).join('<br>')||(data.regions?.length?'Unclassified':'No animal')
  if(!variant)baseline=summary
  if(variant&&baseline)html='<div class="compare"><div><b>Original</b><br>'+baseline+'</div><div><b>Synthetic</b><br>'+summary+'</div></div>'+html
  $('results').innerHTML=html
  historyRows.unshift([file.name+(variant?' · '+$('variant').textContent:''),names[kind],winners.map(nameOf).join(', ')||(data.regions?.length?'Unclassified':'No animal'),winners.map(p=>pct(p.score)).join(', ')||'—',seconds(data.inference_s)])
  historyView()
}
$('analyse').onclick=async()=>{
  reset()
  busy=true
  const buttons=['audio','image','change','analyse','apply']
  buttons.forEach(id=>$(id).disabled=true)
  status()
  $('results').innerHTML='<div class="empty"><div class="spinner"></div><p>Analysing with '+names[kind]+'… First load may take a minute.</p></div>'
  try{
    const body=new FormData()
    body.append('file',variant||file)
    const res=await fetch('/api/predict/'+kind,{method:'POST',body})
    const data=await res.json()
    if(!res.ok)throw Error(data.detail)
    render(data)
  }catch(e){reset();$('alert').textContent=e.message}
  finally{busy=false;buttons.forEach(id=>$(id).disabled=false);status()}
}
$('clear').onclick=()=>{historyRows.length=0;historyView()}
$('show').onchange=()=>{$('boxes').hidden=!$('show').checked}
$('browse').onclick=$('change').onclick=()=>{$('file').value='';$('file').click()}
$('file').onchange=e=>choose(e.target.files[0])
$('preset').onchange=async()=>{
  const sample=$('preset').value,space=kind
  if(!sample||busy)return
  try{
    const response=await fetch('/api/discovery/media/'+space+'/'+encodeURIComponent(sample))
    if(!response.ok)throw Error('Sample unavailable on this machine.')
    const blob=await response.blob()
    const name=sample.includes('.')?sample:sample+(space==='audio'?'.wav':'.jpg')
    if(!busy&&space===kind&&$('preset').value===sample)choose(new File([blob],name,{type:blob.type}))
  }catch(e){$('alert').textContent=e.message}
}
document.ondragover=e=>{e.preventDefault();$('drop').classList.add('over')}
document.ondragleave=()=>$('drop').classList.remove('over')
document.ondrop=e=>{e.preventDefault();document.ondragleave();if(!$('lab').hidden)choose(e.dataTransfer.files[0])}
for(const id of Object.keys(names))$(id).onclick=()=>select(id)
select('audio')
historyView()
status()
setInterval(status,5000)
