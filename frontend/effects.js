// Synthetic previews are generated locally. Only the selected file goes to inference.
function clearEffect(){
  baseline=null
  variant=null
  URL.revokeObjectURL(modifiedUrl)
  $('modified').hidden=true
  $('modified').removeAttribute('src')
  $('modified').load()
  $('variant').textContent=''
  $('robust').open=false
  $('noise').value=''
  const modes=kind==='audio'?['Volume −12 dB','White noise','Environmental recording']:
    ['Dim to 45%','Gaussian blur','Quarter resolution','Central occlusion','Contrast 40%']
  $('effect').replaceChildren(...['Original',...modes].map(s=>new Option(s,s)))
  $('snr').replaceChildren(...[20,10,5,0,-5].map(n=>new Option(n+' dB SNR',n)))
  $('effect').onchange=()=>{
    $('snr').hidden=kind!=='audio'||$('effect').selectedIndex<2
    $('noise').hidden=kind!=='audio'||$('effect').selectedIndex!==3
  }
  $('effect').onchange()
}
async function imageEffect(mode){
  const img=await createImageBitmap(file)
  if(img.width*img.height>24000000){img.close();throw Error('Maximum 24 megapixels.')}
  const c=document.createElement('canvas')
  const scale=mode===3?0.25:1
  c.width=Math.max(1,Math.round(img.width*scale))
  c.height=Math.max(1,Math.round(img.height*scale))
  const ctx=c.getContext('2d')
  ctx.filter=['none','brightness(45%)','blur(5px)','none','none','contrast(40%)'][mode]
  ctx.drawImage(img,0,0,c.width,c.height)
  img.close()
  if(mode===4)ctx.fillRect(c.width*.33,c.height*.33,c.width*.34,c.height*.34)
  const blob=await new Promise(resolve=>c.toBlob(resolve,'image/png'))
  if(!blob||blob.size>64*1024**2)throw Error('Preview too large. Use a smaller image.')
  return new File([blob],'synthetic.png',{type:blob.type})
}
function wav(samples){
  const data=new ArrayBuffer(44+samples.length*2)
  const view=new DataView(data)
  const tag=(p,s)=>[...s].forEach((x,i)=>view.setUint8(p+i,x.charCodeAt(0)))
  tag(0,'RIFF');tag(8,'WAVEfmt ');tag(36,'data')
  for(const [p,n] of [[4,data.byteLength-8],[16,16],[24,32000],[28,64000],[40,data.byteLength-44]])view.setUint32(p,n,true)
  for(const [p,n] of [[20,1],[22,1],[32,2],[34,16]])view.setUint16(p,n,true)
  let peak=1
  for(const s of samples)peak=Math.max(peak,Math.abs(s))
  samples.forEach((s,i)=>view.setInt16(44+i*2,Math.round(32767*s/peak),true))
  return new File([data],'synthetic.wav',{type:'audio/wav'})
}
async function audioEffect(mode,snr,noiseFile){
  const ctx=new OfflineAudioContext(1,1,32000)
  async function decode(f){
    if(!f||f.size>64*1024**2)throw Error('Select a recording up to 64 MiB.')
    const audio=await ctx.decodeAudioData(await f.arrayBuffer())
    if(audio.duration>120)throw Error('Synthetic audio previews support clips up to two minutes.')
    const out=new Float32Array(audio.length)
    for(let k=0;k<audio.numberOfChannels;k++){
      const ch=audio.getChannelData(k)
      for(let i=0;i<out.length;i++)out[i]+=ch[i]/audio.numberOfChannels
    }
    return out
  }
  const x=await decode(file)
  if(mode===1)return wav(x.map(s=>s*10**(-12/20)))
  const y=mode===2?Float32Array.from({length:x.length},()=>2*Math.random()-1):await decode(noiseFile)
  let a=0,b=0
  for(let i=0;i<x.length;i++){
    a+=x[i]**2
    b+=y[i%y.length]**2
  }
  if(!a||!b)throw Error('SNR needs non-silent signal and noise.')
  const gain=Math.sqrt(a/b)*10**(-snr/20)
  for(let i=0;i<x.length;i++)x[i]+=gain*y[i%y.length]
  return wav(x)
}
document.getElementById('apply').onclick=async()=>{
  if(busy)return
  busy=true
  const ids=['apply','analyse','change','audio','image','effect','snr','noise']
  ids.forEach(id=>$(id).disabled=true)
  try{
    reset()
    const mode=$('effect').selectedIndex
    const audio=kind==='audio'
    const next=!mode?null:audio?await audioEffect(mode,Number($('snr').value),$('noise').files[0]):await imageEffect(mode)
    URL.revokeObjectURL(modifiedUrl)
    variant=next
    modifiedUrl=next?URL.createObjectURL(next):null
    $('variant').textContent=next?'Synthetic · '+$('effect').value+(audio&&mode>1?' · '+$('snr').value+' dB SNR':''):''
    $('modified').hidden=!audio||!next
    $('modified').pause()
    if(audio&&next)$('modified').src=modifiedUrl
    if(!audio)$('photo').src=modifiedUrl||url
  }catch(e){$('alert').textContent='Preview failed. '+e.message}
  finally{busy=false;ids.forEach(id=>$(id).disabled=false)}
}
