const waves=['W0','W1','W2','W3']
const unique=(rows,key)=>[...new Set(rows.map(r=>r[key]))].sort()
const mean=(rows,key)=>rows.reduce((total,r)=>total+r[key],0)/rows.length
const table=(headers,rows)=>'<div class="scroll"><table><thead><tr>'+headers.map(h=>'<th>'+html(h)+'</th>').join('')+
  '</tr></thead><tbody>'+rows.map(cols=>'<tr>'+cols.map(c=>'<td>'+html(c)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
function plot(series){
  let svg='<svg class="trendchart" viewBox="0 0 440 230" role="img" aria-label="Raw reporting, smoothed occupancy and detection reliability by wave">'
  const x=i=>50+115*i,y=v=>188-170*v
  for(let i=0;i<=4;i++)svg+='<path d="M48 '+y(i/4)+'H414" stroke="#dae4dc"/><text x="0" y="'+(y(i/4)+4)+'" font-size="12">'+25*i+'%</text>'
  waves.forEach((w,i)=>svg+='<text x="'+(x(i)-9)+'" y="211">'+w+'</text>')
  for(const [key,color] of [['presence','#166449'],['raw_rate','#bf5723'],['p','#435d9b']]){
    svg+='<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+series.map((r,i)=>x(i)+','+y(r[key])).join(' ')+'"/>'
    svg+=series.map((r,i)=>'<circle cx="'+x(i)+'" cy="'+y(r[key])+'" r="5" fill="'+color+'"><title>'+key+' '+percent(r[key])+'</title></circle>').join('')
  }
  return svg+'</svg><div class="tags"><span style="color:#166449">Corrected occupancy</span><span style="color:#a74b20">Raw reports</span><span style="color:#435d9b">Detection if present</span></div>'
}
let ghostData
async function ghost(){
  $('ghost').innerHTML='<section><small>Bonus mission · supplied synthetic surveys</small><h1>The Ghost Population</h1><p>Retrospective estimates use all four waves. CAL predictions use a full fit. BLIND sites have no known occupancy labels. SP identifiers are separate from wildlife taxonomy.</p><div id="filters" class="filters"></div><div class="tags"><button class="action" id="biasCase">Apparent decline</button><button class="action" id="lossCase">Probable loss</button><button id="allSites">Reset filters</button></div><div id="historyView"></div></section><section><h2>Occupancy by site and species</h2><p id="heatLabel"></p><div class="heatScroll"><div class="heat" id="heat"></div></div></section><section><h2>Endpoint review · W0 to W3</h2><select aria-label="Trend category" id="category"></select><div id="caseList"></div></section><section id="audit"></section>'
  ghostData??=await Promise.all(['occupancy','trends','data-quality','summary','priorities'].map(route=>api('ghost/'+route)))
  const [grid,changes,audit,summary,priorities]=ghostData
  const species=unique(grid,'species_id')
  const filters=[['region','Region',unique(grid,'region')],['partition','Scope',['CAL','BLIND']],['site','Site',unique(grid,'site_id')],['taxon','Species',species],['wave','Wave',waves]]
  $('filters').innerHTML=filters.map(([id,label,values])=>'<label>'+label+'<select id="'+id+'">'+options(values,id==='wave'?null:'All')+'</select></label>').join('')
  $('wave').value='W3'
  $('category').innerHTML=options(unique(changes,'trend'))
  function focus(site,sp){
    $('region').value=$('partition').value=$('category').value=''
    $('site').innerHTML=options(unique(grid,'site_id'))
    $('site').value=site
    $('taxon').value=sp
    renderHistory()
    $('ghost').scrollIntoView()
  }
  function renderHistory(){
    const wave=$('wave').value,sp=$('taxon').value,region=$('region').value,scope=$('partition').value
    const inScope=r=>(!scope||r.split===scope)&&(!region||r.region===region)
    const sites=unique(grid.filter(inScope),'site_id')
    const prev=$('site').value
    $('site').innerHTML=options(sites)
    const site=$('site').value=sites.includes(prev)?prev:''
    const keep=r=>inScope(r)&&(!sp||r.species_id===sp)&&(!site||r.site_id===site)
    const rows=grid.filter(keep)
    const series=waves.map(w=>{
      const sub=rows.filter(r=>r.wave===w)
      return Object.fromEntries(['presence','raw_rate','p','q','effort','entropy','presence_sd','loss','audio_raw_rate','camera_raw_rate'].map(k=>[k,mean(sub,k)]))
    })
    const current=series[waves.indexOf(wave)]
    const selected=changes.filter(keep)
    const example=selected.length===1?selected[0]:null
    const trend=example?.trend
    const note=trend==='probable loss'?tip('loss'):trend==='apparent decline'?tip('bias'):''
    const meta=rows[0]
    $('historyView').innerHTML=cards([[wave+' presence',percent(current.presence)],['W0 → W3 joint loss',percent(current.loss)],['Entropy · bits',num(current.entropy)],['Mean active min',Math.round(current.effort)]])+
      '<div class="splitGrid"><article><h3>'+html(site||region||'All sites')+' · '+html(sp||'All species')+'</h3>'+plot(series)+'</article><article class="card">'+
      '<small>'+html(site?meta.region+' · '+meta.split:scope||'CAL + BLIND')+' · '+selected.length+' histories</small><h3>'+html(trend||'Average across filtered histories')+'</h3>'+
      '<p>Raw reporting '+percent(series[0].raw_rate)+' → '+percent(series[3].raw_rate)+'<br>Corrected presence '+percent(series[0].presence)+' → '+percent(series[3].presence)+'<br>Detection if present '+percent(series[0].p)+' → '+percent(series[3].p)+'<br>False positive '+percent(series[0].q)+' → '+percent(series[3].q)+'</p>'+
      '<p>'+wave+' reported · audio '+percent(current.audio_raw_rate)+' · camera '+percent(current.camera_raw_rate)+'</p>'+
      (example?'<p>Sensor comparison · '+html(rows.find(r=>r.wave===wave).sensor_evidence)+'<br>Log evidence · audio '+num(rows.find(r=>r.wave===wave).audio_log_evidence)+' / camera '+num(rows.find(r=>r.wave===wave).camera_log_evidence)+'</p>':'')+
      '<p>Mean bootstrap SD '+num(current.presence_sd)+'</p>'+
      (example?'<p>Joint loss bootstrap range (5–95%) '+percent(example.loss_lo)+' to '+percent(example.loss_hi)+'</p>':'')+
      '<p>Endpoint loss means present at W0 and absent at W3. Survey events are not animal counts.</p></article></div>'+note+
      '<details><summary>Survey and habitat evidence</summary>'+table(['Wave','Valid visits','Habitat canopy','Water','Fragmentation','Noise','Rain','Obstruction','F2 share'],waves.map(w=>{
        const subset=rows.filter(r=>r.wave===w)
        return [w,...['opportunities','canopy_fraction','water_availability','fragmentation','noise','rain','obstruction','f2_share'].map(k=>num(mean(subset.filter(r=>r[k]!=null),k)))]
      }))+'</details>'
    $('heatLabel').textContent=wave+' · darker green indicates higher presence probability. Select a cell to inspect its history.'
    const subset=rows.filter(r=>r.wave===wave)
    const columns=sp?[sp]:species
    $('heat').style.gridTemplateColumns='105px repeat('+columns.length+',minmax(45px,1fr))'
    $('heat').innerHTML='<b>Site</b>'+columns.map(s=>'<b>'+s+'</b>').join('')+unique(subset,'site_id').map(id=>{
      const group=subset.filter(r=>r.site_id===id)
      return '<b>'+id+'</b>'+group.map(r=>'<button data-cell="'+id+','+r.species_id+'" title="'+id+' '+r.species_id+' '+r.split+'" style="background:hsl(157 40% '+(96-73*r.presence)+'%);color:'+(r.presence>.61?'white':'#0e2d21')+'">'+Math.round(r.presence*100)+'%</button>').join('')
    }).join('')
    const list=selected.filter(r=>!$('category').value||r.trend===$('category').value).sort((a,b)=>b.loss-a.loss)
    $('caseList').innerHTML=list.length?list.map(r=>'<div class="row"><button data-cell="'+r.site_id+','+r.species_id+'">'+r.site_id+' · '+r.species_id+'</button><span>'+r.region+' · '+r.split+'</span><strong>'+r.trend+'</strong><span>Loss '+percent(r.loss)+' · Gain '+percent(r.gain)+'</span></div>').join(''):'<p>No cases in this selection.</p>'
  }
  for(const [id] of filters)$(id).onchange=renderHistory
  $('category').onchange=renderHistory
  for(const id of ['heat','caseList'])$(id).onclick=e=>{if(e.target.dataset.cell)focus(...e.target.dataset.cell.split(','))}
  $('biasCase').onclick=()=>{$('wave').value='W3';focus('SITE-026','SP02')}
  $('lossCase').onclick=()=>{$('wave').value='W3';focus('SITE-088','SP03')}
  $('allSites').onclick=()=>{$('wave').value='W3';focus('','')}
  $('audit').innerHTML='<h2>Coverage and model checks</h2>'+cards([['Valid observations',audit.observations.used],['Excluded',audit.observations.excluded],['Inactive surveys',audit.duration.zero],['CAL temporal Brier',num(summary.validation.occupancy.temporal.brier)]])+
    '<p>Whole-site CAL evaluation · 60 labelled sites and 60 BLIND sites. Missing and inactive reports give no detection evidence.</p>'+
    table(['Source','Original','Exact duplicates','Conflicts','Clean'],['surveys','detector_outputs','habitat_by_wave','reference_occupancy'].map(k=>[k,...['original','exact_duplicates','conflicting_rows','clean'].map(c=>audit[k][c])]))+
    '<h3>Regional overview · all sites</h3>'+table(['Region','W0 presence','W3 presence','W3 entropy','Mean priority'],unique(grid,'region').map(region=>{
      const reg=summary.regions.filter(r=>r.region===region&&r.species_id==='ALL'&&r.split==='all')
      return [region,percent(reg[0].presence),percent(reg[3].presence),num(reg[3].entropy),num(mean(priorities.filter(r=>r.region===region),'utility'))]
    }))
  renderHistory()
}
async function field(){
  const d=await api('ghost/verification-plan'),best=d.optimized
  $('field').innerHTML='<section><small>Field verification · mixed CAL and BLIND sites</small><h1>Survey allocation</h1>'+
    cards([['Resources used',best.cost+' / '+d.budget],['Remaining',d.budget-best.cost],['Selected sites',d.plan.length],['Total utility',num(best.total)]])+
    '<div class="track"><div style="width:'+100*best.cost/d.budget+'%"></div></div>'+
    '<h3>At least two per region</h3><div class="tags">'+Object.entries(best.regions).map(([name,n])=>'<span>'+name+' · '+n+' selected ✓</span>').join('')+'</div>'+
    '<p>Binary optimization · greedy utility '+num(d.greedy.total)+' for '+d.greedy.cost+' units. '+(Math.abs(best.total-d.greedy.total)<1e-6?'The greedy solution ties the optimum.':'')+'</p>'+
    '<p>Utility combines normalized conservation-weighted loss (40%), uncertainty (20%), trend disagreement (15%), information gain (15%) and weak coverage (10%). It is a review score, not a probability.</p>'+
    table(['Site','Region','Split','Cost','Utility','Weighted risk','Reason'],d.plan.map(r=>[r.site_id,r.region,r.split,r.audit_cost,num(r.utility),num(r.risk),r.reason]))+'</section>'
}
const modules={lab:async()=>{},discovery,ghost,field}
const ready=api('guidance').then(x=>guidance=x).catch(()=>{})
$('views').onclick=async e=>{
  const view=e.target.dataset.view
  if(!view)return
  $('notice').textContent=''
  for(const tab of $('views').children)tab.classList.toggle('active',tab.dataset.view===view)
  for(const key of Object.keys(modules))$(key).hidden=key!==view
  try{
    await ready
    if(!$(view).dataset.loaded){
      if(view!=='lab')$(view).textContent='Loading local results…'
      await modules[view]()
      $(view).dataset.loaded='yes'
    }
  }catch(e){reportError(e)}
}
