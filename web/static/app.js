const video = document.querySelector('#video'), canvas = document.querySelector('#preview'), ctx = canvas.getContext('2d');
const statusText = document.querySelector('#status'), result = document.querySelector('#result'), detail = document.querySelector('#detail');
const start = document.querySelector('#start'), stop = document.querySelector('#stop'), placeholder = document.querySelector('#placeholder');
let stream = null, session = null, running = false, sentence = [], recording = false;
const captureButton = document.querySelector('#capture'), slovoControls = document.querySelector('#slovo-controls');
function isSlovo(){return document.querySelector('#model').value.startsWith('slovo_');}
document.querySelector('#model').addEventListener('change',()=>{
  document.querySelector('.swap-option').hidden=document.querySelector('#model').value!=='original';
});
const edges = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function setStatus(text, active=false) { statusText.textContent=text; document.querySelector('.status').classList.toggle('active',active); }
function renderSentence() {
  document.querySelector('#sentence').textContent=sentence.length ? sentence.join(' · ') : 'Выберите вариант выше, чтобы добавить его.';
  document.querySelector('#undo').disabled=!sentence.length; document.querySelector('#clear').disabled=!sentence.length;
}
async function end() {
  running=false; recording=false; slovoControls.hidden=true; captureButton.disabled=false; captureButton.textContent='Начать запись жеста';
  if(stream) stream.getTracks().forEach(t=>t.stop()); stream=null;
  if(session) { const id=session; session=null; try { await fetch('/api/session/'+id,{method:'DELETE'}); } catch {} }
  document.querySelector('#model').disabled=false; document.querySelector('#swap').disabled=false; start.hidden=false; stop.hidden=true; placeholder.hidden=false; setStatus('Камера выключена');
}
async function loop() {
  let lastVideoTime=-1, frameCount=0, fpsStart=performance.now(), fps=0;
  while(running) {
    if(video.readyState < 2) { await new Promise(r=>setTimeout(r,100)); continue; }
    if(video.currentTime===lastVideoTime){await new Promise(r=>setTimeout(r,5));continue;}
    lastVideoTime=video.currentTime;
    canvas.width=480; canvas.height=Math.max(1,Math.round(480*video.videoHeight/video.videoWidth));
    // The Slovo experiments use the same mirrored input as their offline extraction.
    ctx.save(); if(document.querySelector('#model').value!=='easy'){ctx.translate(canvas.width,0);ctx.scale(-1,1);} ctx.drawImage(video,0,0,canvas.width,canvas.height); ctx.restore();
    const blob=await new Promise(r=>canvas.toBlob(r,'image/jpeg',0.8));
    try {
      const auto=isSlovo() && document.querySelector('#auto-compare').checked;
      const response=await fetch('/api/frame/'+session+'?auto='+auto,{method:'POST',headers:{'Content-Type':'image/jpeg'},body:blob});
      if(!response.ok) throw new Error('Не удалось обработать кадр ('+response.status+')');
      const data=await response.json();
      if(!running) break;
      frameCount++; const now=performance.now(); if(now-fpsStart>=1000){fps=frameCount*1000/(now-fpsStart);frameCount=0;fpsStart=now;}
      for(const hand of data.landmarks) {ctx.strokeStyle='#b8df91';ctx.lineWidth=2;for(const [a,b] of edges){ctx.beginPath();ctx.moveTo(hand.points[a][0]*canvas.width,hand.points[a][1]*canvas.height);ctx.lineTo(hand.points[b][0]*canvas.width,hand.points[b][1]*canvas.height);ctx.stroke()}ctx.fillStyle='#efffda';for(const p of hand.points){ctx.beginPath();ctx.arc(p[0]*canvas.width,p[1]*canvas.height,3,0,Math.PI*2);ctx.fill()}}
      setStatus(data.hands ? 'Руки обнаружены: '+data.hands : 'Покажите руки в кадре',true);
      if(isSlovo()){
        document.querySelector('#progress').textContent=(recording?'Записано кадров: '+data.progress+' / '+data.window:'Кадров за последние 2 секунды: '+data.recent_frames+' (минимум '+data.auto_min_frames+(data.recent_frames>=data.auto_min_frames && data.recent_frames<20?', часть кадров повторяется':'')+')')+' · обработка: '+fps.toFixed(1)+' кадров/с'+(data.full?' · лимит записи, завершите жест':'');
        const live=document.querySelector('#live-results');
        if(!auto || !data.hands)live.replaceChildren();
        if(auto && data.comparison && !recording){live.replaceChildren();for(const item of data.comparison){const row=document.createElement('p');row.textContent=item.model+': '+item.label+' · варианты: '+item.alternatives.join(', ');live.append(row);}}
      } else {document.querySelector('#progress').textContent='Кадров в окне: '+data.progress+' / '+data.window+' · обработка: '+fps.toFixed(1)+' кадров/с';}
      document.querySelector('#bar').style.width=(data.progress/data.window*100)+'%';
      if(data.prediction){
        result.textContent=data.prediction.label; detail.textContent='Нажмите подходящий вариант, чтобы добавить его в последовательность.';
        const choices=document.querySelector('#alternatives'); choices.replaceChildren();
        for(const candidate of data.prediction.alternatives){const button=document.createElement('button');button.textContent=candidate.label;button.addEventListener('click',()=>{sentence.push(candidate.label);renderSentence();});choices.appendChild(button);}
      }
    } catch(e) { if(running){ await end(); setStatus(e.message); } break; }
    await new Promise(r=>setTimeout(r,0));
  }
}
start.addEventListener('click',async()=>{start.disabled=true;try{
  result.textContent='—'; document.querySelector('#alternatives').replaceChildren();
  if(!navigator.mediaDevices?.getUserMedia) throw new Error('Доступ к камере недоступен в этом браузере или соединении');
  stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'},audio:false});
  const response=await fetch('/api/session?model='+document.querySelector('#model').value+'&swap_hands='+document.querySelector('#swap').checked,{method:'POST'}); if(!response.ok) {const error=await response.json();throw new Error(error.detail || 'Не удалось загрузить модели');}
  session=(await response.json()).id; video.srcObject=stream; await video.play(); running=true; document.querySelector('#model').disabled=true; document.querySelector('#swap').disabled=true; start.hidden=true; stop.hidden=false; placeholder.hidden=true; slovoControls.hidden=!isSlovo(); document.querySelector('#compare-results').replaceChildren(); setStatus('Камера включена',true); loop();
}catch(e){await end();setStatus('Ошибка: '+e.message);}finally{start.disabled=false;}});
stop.addEventListener('click',end);
captureButton.addEventListener('click',async()=>{
  if(!session || !running)return;
  captureButton.disabled=true;
  try {
    const action=recording?'finish':'begin';
    const response=await fetch('/api/session/'+session+'/capture/'+action,{method:'POST'});
    const data=await response.json();
    if(!response.ok)throw new Error(data.detail || 'Не удалось записать жест');
    if(action==='begin'){
      recording=true; captureButton.textContent='Завершить запись жеста';
      document.querySelector('#compare-results').replaceChildren(); result.textContent='Запись…'; detail.textContent='Покажите один жест и завершите запись.';
    } else {
      recording=false; captureButton.textContent='Начать запись жеста'; result.textContent=data.results.length===1?'Результат готов':'Сравнение готово';
      detail.textContent='Кадров: '+data.frames+', с руками: '+data.with_hands+'.'+(data.shoulder_visible_fraction===null?'':' Плечи видны в '+Math.round(data.shoulder_visible_fraction*100)+'% кадров.');
      const target=document.querySelector('#compare-results');target.replaceChildren();
      for(const item of data.results){const row=document.createElement('p');const title=document.createElement('strong');title.textContent=item.model+': '+item.label;row.append(title,document.createTextNode(' · варианты: '+item.alternatives.join(', ')));target.append(row);}
    }
  } catch(e){recording=false;captureButton.textContent='Начать запись жеста';result.textContent='—';detail.textContent=e.message;}
  finally {captureButton.disabled=false;}
});
document.querySelector('#undo').addEventListener('click',()=>{sentence.pop();renderSentence();});
document.querySelector('#clear').addEventListener('click',()=>{sentence=[];renderSentence();});
window.addEventListener('pagehide',()=>{if(stream)stream.getTracks().forEach(t=>t.stop());});
