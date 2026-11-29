/* Markieren am Handy: Dachvorsprung und Rinne/Fallrohr auf gesammelten Mapillary-Fotos.
   Foto füllt den Bildschirm, zwei Finger zoomen und verschieben, ein Tipp markiert. Gespeichert wird im Browser
   (dieselbe Datenbank wie die große Markier-Seite), verschickt wird ein ZIP über das Teilen-Menü des Handys. */
(function(){
"use strict";
var $=function(id){return document.getElementById(id);};
var SEG=window.HausSeg,cv=$("cv"),ctx=cv.getContext("2d"),stage=$("stage");
var NAMES=["Hintergrund","Dach","Wand","Fenster","Tür","Dachvorsprung","Rinne/Fallrohr"];
var COL={5:[214,64,214],6:[40,215,230]},REPO="maks1212/hausprobe",MAXSIDE=1600;
var queue=[],cur=null,cls=5,taps=[],cands=[],pick=0,busy=false,undo=[],marked=0,ticket=0,unsent=0,loadingPack=false;
var V={s:1,x:0,y:0};
/* Ecken setzen (Standard): der Nutzer tippt die Ecken des Bauteils, das Vieleck wird eingetragen. Gerade Kanten,
   keine Fehlgriffe in Himmel oder Wand. Automatisch: Tipp mit Vorschlag der Erkennung. */
/* Wischen (Standard): mit einem Finger am Bauteil entlangfahren; daraus wird ein gerades Band mit einstellbarer Dicke.
   Jeder neue Wischer trägt den vorigen ein. */
var mode="wisch",line=null,stroke=false,thick=12;
try{mode=localStorage.getItem("hausprobe.vorsprung.mode2")||"wisch";thick=+localStorage.getItem("hausprobe.vorsprung.dicke")||12;}catch(e){}
function poly(){return mode!=="auto";}
function band(){
  if(!line||!cur)return null;var W=cur.w,H=cur.h,ax=line.a.x*W,ay=line.a.y*H,bx=line.b.x*W,by=line.b.y*H,L=Math.hypot(bx-ax,by-ay);
  if(L<4)return null;var t=thick/1000*Math.max(W,H)/2,nx=-(by-ay)/L*t,ny=(bx-ax)/L*t;
  return [[ax+nx,ay+ny],[bx+nx,by+ny],[bx-nx,by-ny],[ax-nx,ay-ny]].map(function(p){return {x:p[0]/W,y:p[1]/H};});
}
function shape(){return mode==="wisch"?band():mode==="ecken"&&taps.length?taps:null;}
function ready(){return mode==="wisch"?!!band()&&!stroke:mode==="ecken"?taps.length>=3:!!cands[pick];}

/* ---------- Speicher ---------- */
var dbp=null;
function db(){if(dbp)return dbp;dbp=new Promise(function(res,rej){var r=indexedDB.open("hausprobe-label",1);
  r.onupgradeneeded=function(){r.result.createObjectStore("items",{keyPath:"id"});};r.onsuccess=function(){res(r.result);};r.onerror=function(){rej(r.error);};});return dbp;}
function tx(mode,fn){return db().then(function(d){return new Promise(function(res,rej){var t=d.transaction("items",mode),s=t.objectStore("items"),out=fn(s);t.oncomplete=function(){res(out&&out.result);};t.onerror=function(){rej(t.error);};});});}
function all(){return tx("readonly",function(s){return s.getAll();});}
function mine(list){return list.filter(function(it){return it.meta&&it.meta.thin;});}
function count(){return all().then(function(l){unsent=mine(l).filter(function(it){return !it.meta.sent;}).length;$("count").textContent=unsent+" neu";});}

/* ---------- Anzeige ---------- */
function msg(t){$("msg").textContent=t;$("msg").hidden=!t;}
function fit(){
  if(!cur)return;var r=stage.getBoundingClientRect(),s=Math.min(r.width/cur.w,r.height/cur.h);
  V.min=s;V.s=s;V.x=(r.width-cur.w*s)/2;V.y=(r.height-cur.h*s)/2;apply();
}
function clampV(){
  var r=stage.getBoundingClientRect(),w=cur.w*V.s,h=cur.h*V.s;
  V.x=w<=r.width?(r.width-w)/2:Math.min(0,Math.max(r.width-w,V.x));
  V.y=h<=r.height?(r.height-h)/2:Math.min(0,Math.max(r.height-h,V.y));
}
function apply(){if(!cur)return;clampV();cv.style.transform="translate("+V.x+"px,"+V.y+"px) scale("+V.s+")";draw();}
var tint=document.createElement("canvas"),over=document.createElement("canvas");
function paintOver(){
  var L=cur.label,lw=cur.lw,lh=cur.lh;over.width=lw;over.height=lh;
  var g=over.getContext("2d"),im=g.createImageData(lw,lh),d=im.data,i,c;
  for(i=0;i<L.length;i++){c=COL[L[i]];if(!c)continue;d[i*4]=c[0];d[i*4+1]=c[1];d[i*4+2]=c[2];d[i*4+3]=255;}
  g.putImageData(im,0,0);
}
function draw(){
  if(!cur)return;var W=cur.w,H=cur.h;
  ctx.drawImage(cur.canvas,0,0);
  ctx.globalAlpha=.6;ctx.imageSmoothingEnabled=false;ctx.drawImage(over,0,0,W,H);ctx.imageSmoothingEnabled=true;ctx.globalAlpha=1;
  var c=cands[pick];
  if(c){
    tint.width=W;tint.height=H;var g=tint.getContext("2d");g.drawImage(c.canvas,0,0,W,H);
    g.globalCompositeOperation="source-in";g.fillStyle="#ffe14d";g.fillRect(0,0,W,H);
    ctx.globalAlpha=.7;ctx.drawImage(tint,0,0);ctx.globalAlpha=1;
  }
  var k=1/V.s;
  var S=shape();
  if(S){
    ctx.beginPath();S.forEach(function(t,i){i?ctx.lineTo(t.x*W,t.y*H):ctx.moveTo(t.x*W,t.y*H);});
    if(S.length>=3){ctx.closePath();ctx.fillStyle="rgba(255,225,77,.5)";ctx.fill();}
    ctx.lineWidth=2*k;ctx.strokeStyle="#ffe14d";ctx.stroke();
  }
  if(mode==="wisch")return;
  taps.forEach(function(t){ctx.beginPath();ctx.arc(t.x*W,t.y*H,7*k,0,7);ctx.fillStyle="#fff";ctx.fill();ctx.lineWidth=2*k;ctx.strokeStyle="#10181a";ctx.stroke();});
}
function ui(){
  Array.prototype.forEach.call(document.querySelectorAll("#cls button"),function(b){b.setAttribute("aria-pressed",+b.dataset.c===cls);});
  $("apply").disabled=busy||!ready();$("less").disabled=busy||pick<=0;$("more").disabled=busy||pick>=cands.length-1;
  $("less").hidden=$("more").hidden=poly();$("thick-row").hidden=mode!=="wisch";
  Array.prototype.forEach.call(document.querySelectorAll("#mode button"),function(b){b.setAttribute("aria-pressed",b.dataset.m===mode);});
  $("undo").disabled=!taps.length&&!line&&!undo.length;$("done").disabled=!cur||busy;$("skip").disabled=!cur;
  if(!cur)return;
  if(mode==="wisch"){
    if(stroke)msg("Bis zum Ende des Bauteils fahren, dann loslassen.");
    else if(line)msg("Passt das gelbe Band? Dicke unten einstellen. Nächstes Stück einfach wischen, zum Schluss „Fertig“.");
    else msg(marked?"Noch ein Stück? Wischen. Alles markiert: „Fertig“.":cls===5?"Fahr mit dem Finger am Dachvorsprung entlang, vom einen Ende zum anderen. Zoomen mit zwei Fingern.":"Fahr mit dem Finger an Rinne oder Fallrohr entlang. Zoomen mit zwei Fingern.");
    return;
  }
  if(poly()){
    var what=cls===5?"des Dachvorsprungs":"von Rinne oder Fallrohr";
    if(!taps.length)msg(marked?"Noch ein Stück? Ecken antippen. Alles markiert: „Fertig“.":"Tippe die Ecken "+what+" der Reihe nach an (meist 4). Zum Zoomen zwei Finger.");
    else if(taps.length<3)msg("Weiter: nächste Ecke antippen.");
    else msg("Alle Ecken gesetzt? Dann ✓ Übernehmen. ↶ nimmt die letzte Ecke zurück.");
    return;
  }
  if(busy)msg("Einen Moment …");
  else if(cands[pick])msg("Passt die gelbe Fläche? Dann ✓ Übernehmen. Sonst − oder +.");
  else if(taps.length)msg("Hier wurde nichts gefunden. Tippe eine andere Stelle an.");
  else if(marked)msg("Noch ein Stück? Antippen. Alles markiert: „Fertig“.");
  else msg(cls===5?"Tippe auf den Dachvorsprung (Stirnbrett oder Untersicht). Zoomen mit zwei Fingern.":"Tippe auf Dachrinne oder Fallrohr. Zoomen mit zwei Fingern.");
}

/* ---------- Pakete und Fotos ---------- */
function readZip(buf){
  var v=new DataView(buf),u=new Uint8Array(buf),e=-1,i;
  for(i=u.length-22;i>=Math.max(0,u.length-65558);i--)if(v.getUint32(i,true)===0x06054b50){e=i;break;}
  if(e<0)throw new Error("keine ZIP-Datei");
  var n=v.getUint16(e+10,true),off=v.getUint32(e+16,true),dec=new TextDecoder(),out={};
  for(i=0;i<n;i++){
    var m=v.getUint16(off+10,true),cs=v.getUint32(off+20,true),nl=v.getUint16(off+28,true),xl=v.getUint16(off+30,true),cl=v.getUint16(off+32,true),lo=v.getUint32(off+42,true);
    var name=dec.decode(u.subarray(off+46,off+46+nl)),ds=lo+30+v.getUint16(lo+26,true)+v.getUint16(lo+28,true);
    out[name]={method:m,data:u.subarray(ds,ds+cs)};off+=46+nl+xl+cl;
  }
  return out;
}
function blobOf(en,type){
  if(en.method===0)return Promise.resolve(new Blob([en.data],{type:type}));
  if(en.method===8&&window.DecompressionStream)return new Response(new Blob([en.data]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).blob().then(function(b){return new Blob([b],{type:type});});
  return Promise.reject(new Error("Komprimierung nicht unterstützt"));
}
function seen(){try{return JSON.parse(localStorage.getItem("hausprobe.label.pakete")||"[]");}catch(e){return [];}}
function markSeen(n){try{var s=seen();s.push(n);localStorage.setItem("hausprobe.label.pakete",JSON.stringify(s));}catch(e){}}
function loadPack(){
  if(loadingPack)return;loadingPack=true;if(!cur)msg("Fotos werden geladen …");
  fetch("https://api.github.com/repos/"+REPO+"/contents/pakete?ref=daten").then(function(r){if(!r.ok)throw new Error();return r.json();}).then(function(list){
    var s=seen(),zips=list.filter(function(f){return /\.zip$/.test(f.name);}),open=zips.filter(function(f){return s.indexOf(f.name)<0;});
    if(!open.length)open=zips;
    var f=open[Math.floor(Math.random()*open.length)];
    return fetch(f.download_url).then(function(r){if(!r.ok)throw new Error();return r.arrayBuffer();}).then(function(buf){
      markSeen(f.name);var z=readZip(buf);
      return blobOf(z["manifest.json"],"application/json").then(function(b){return b.text();}).then(function(t){
        var m=JSON.parse(t);
        (m.items||[]).forEach(function(it){
          if(!z["images/"+it.id+".jpg"]||(it.anteile&&it.anteile.roof||0)<.03)return;
          queue.push({id:it.id,name:it.name||it.id,meta:{license:it.license,author:it.author,url:it.url},
            img:function(){return blobOf(z["images/"+it.id+".jpg"],"image/jpeg");},
            pre:z["labels/"+it.id+".png"]?function(){return blobOf(z["labels/"+it.id+".png"],"image/png");}:null});
        });
        queue.sort(function(){return Math.random()-.5;});
      });
    });
  }).then(function(){loadingPack=false;if(!cur)next();})
    .catch(function(){loadingPack=false;if(!cur)msg("Fotos ließen sich nicht laden. Prüfe die Internetverbindung und lade die Seite neu.");});
}
function next(){
  cur=null;line=null;stroke=false;taps=[];cands=[];pick=0;undo=[];marked=0;ticket++;busy=false;ui();
  var q=queue.shift();
  if(!q){loadPack();return;}
  if(queue.length<3)setTimeout(loadPack,500);
  q.img().then(createImageBitmap).then(function(img){
    var sc=Math.min(1,MAXSIDE/Math.max(img.width,img.height)),c=document.createElement("canvas");
    c.width=Math.round(img.width*sc);c.height=Math.round(img.height*sc);c.getContext("2d").drawImage(img,0,0,c.width,c.height);
    var ls=Math.min(1,1024/Math.max(c.width,c.height));
    cur={q:q,canvas:c,w:c.width,h:c.height,lw:Math.round(c.width*ls),lh:Math.round(c.height*ls)};
    cur.label=new Uint8Array(cur.lw*cur.lh);
    cv.width=cur.w;cv.height=cur.h;cv.style.width=cur.w+"px";cv.style.height=cur.h+"px";
    return (q.pre?q.pre().then(createImageBitmap).then(function(pb){
      var t=document.createElement("canvas");t.width=cur.lw;t.height=cur.lh;var g=t.getContext("2d");g.imageSmoothingEnabled=false;
      g.drawImage(pb,0,0,cur.lw,cur.lh);var d=g.getImageData(0,0,cur.lw,cur.lh).data;
      for(var i=0;i<cur.label.length;i++){var v=d[i*4];cur.label[i]=v<=4?v:0;}
    }).catch(function(){}):Promise.resolve()).then(function(){paintOver();if(!poly())SEG.prepare(c);fit();ui();});
  }).catch(function(){next();});
}

/* ---------- Markieren ---------- */
function detect(){
  var t=++ticket;
  if(!taps.length){cands=[];pick=0;busy=false;ui();draw();return;}
  busy=true;ui();
  SEG.masks(taps.slice(),{}).then(function(c){
    if(t!==ticket)return;busy=false;cands=c;pick=0;
    for(var j=c.length-1;j>=0;j--)if(c[j].share>=.0015&&c[j].whole<=.62)pick=j;
    ui();draw();
  }).catch(function(){if(t!==ticket)return;busy=false;cands=[];ui();msg("Die Erkennung läuft auf diesem Gerät gerade nicht. Lade die Seite neu.");});
}
function applyCand(){
  if(!cur||!ready())return false;
  undo.push(cur.label.slice());
  var t=document.createElement("canvas");t.width=cur.lw;t.height=cur.lh;var g=t.getContext("2d");
  if(poly()){g.beginPath();shape().forEach(function(p,i){i?g.lineTo(p.x*cur.lw,p.y*cur.lh):g.moveTo(p.x*cur.lw,p.y*cur.lh);});g.closePath();g.fillStyle="#000";g.fill();}
  else g.drawImage(cands[pick].canvas,0,0,cur.lw,cur.lh);
  var d=g.getImageData(0,0,cur.lw,cur.lh).data,L=cur.label,i;
  for(i=0;i<L.length;i++)if(d[i*4+3]>=128&&L[i]!==3&&L[i]!==4)L[i]=cls;
  marked++;taps=[];cands=[];line=null;pick=0;ticket++;paintOver();ui();draw();return true;
}
$("apply").onclick=applyCand;
$("less").onclick=function(){pick=Math.max(0,pick-1);ui();draw();};
$("more").onclick=function(){pick=Math.min(cands.length-1,pick+1);ui();draw();};
$("undo").onclick=function(){
  if(line){line=null;ui();draw();return;}
  if(taps.length){taps.pop();if(poly()){ui();draw();}else detect();return;}
  if(undo.length){cur.label=undo.pop();marked=Math.max(0,marked-1);paintOver();ui();draw();}
};
Array.prototype.forEach.call(document.querySelectorAll("#cls button"),function(b){
  b.onclick=function(){if(ready())applyCand();cls=+b.dataset.c;line=null;taps=[];cands=[];ticket++;ui();draw();};
});
$("skip").onclick=next;
$("thick").value=thick;
$("thick").oninput=function(){thick=+this.value;try{localStorage.setItem("hausprobe.vorsprung.dicke",thick);}catch(e){}draw();};
Array.prototype.forEach.call(document.querySelectorAll("#mode button"),function(b){
  b.onclick=function(){mode=b.dataset.m;try{localStorage.setItem("hausprobe.vorsprung.mode2",mode);}catch(e){}taps=[];line=null;cands=[];pick=0;ticket++;busy=false;if(!poly()&&cur)SEG.prepare(cur.canvas);ui();draw();};
});
$("done").onclick=function(){
  if(!cur)return;
  if(ready())applyCand();
  var n5=0,n6=0;cur.label.forEach(function(v){if(v===5)n5++;else if(v===6)n6++;});
  if(!n5&&!n6){msg("Noch nichts markiert. Sieht man keinen Dachvorsprung, tippe auf „Nichts zu sehen“.");return;}
  var c=document.createElement("canvas");c.width=cur.lw;c.height=cur.lh;var g=c.getContext("2d"),im=g.createImageData(cur.lw,cur.lh),L=cur.label,i;
  for(i=0;i<L.length;i++){im.data[i*4]=im.data[i*4+1]=im.data[i*4+2]=L[i];im.data[i*4+3]=255;}
  g.putImageData(im,0,0);
  var q=cur.q,w=cur.w,h=cur.h,lw=cur.lw,lh=cur.lh,photo=cur.canvas;
  Promise.all([new Promise(function(r){photo.toBlob(r,"image/jpeg",.92);}),new Promise(function(r){c.toBlob(r,"image/png");})]).then(function(b){
    var meta={name:q.name,source:q.id,license:q.meta.license,author:q.meta.author||"",url:q.meta.url||"",thin:true,prelabel:"hausprobe_flaechen",
      complete:{roof:false,wall:false,window:false,door:false,eave:true,gutter:true},
      width:w,height:h,labelWidth:lw,labelHeight:lh,pixels:{eave:n5,gutter:n6},saved:new Date().toISOString()};
    var id=Date.now().toString(36)+Math.random().toString(36).slice(2,6);
    return tx("readwrite",function(s){return s.put({id:id,meta:meta,img:b[0],label:b[1]});});
  }).then(count).catch(function(){msg("Speichern ist fehlgeschlagen.");});
  next();
};

/* ---------- Gesten: ein Finger tippt (oder verschiebt im Zoom), zwei Finger zoomen ---------- */
var P={},g0=null,tap=null;
function pts(){return Object.keys(P).map(function(k){return P[k];});}
stage.addEventListener("pointerdown",function(e){
  if(!cur)return;e.preventDefault();stage.setPointerCapture(e.pointerId);
  P[e.pointerId]={x:e.clientX,y:e.clientY};var p=pts();
  if(p.length===1){tap={x:e.clientX,y:e.clientY,t:Date.now(),moved:false,vx:V.x,vy:V.y};g0=null;
    if(mode==="wisch"){if(ready())applyCand();var r=cv.getBoundingClientRect(),a={x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height};line={a:a,b:a};stroke=true;}}
  else{tap=null;if(stroke){stroke=false;line=null;ui();draw();}var a=p[0],b=p[1];g0={d:Math.hypot(a.x-b.x,a.y-b.y)||1,cx:(a.x+b.x)/2,cy:(a.y+b.y)/2,s:V.s,x:V.x,y:V.y};}
});
stage.addEventListener("pointermove",function(e){
  if(!P[e.pointerId])return;P[e.pointerId]={x:e.clientX,y:e.clientY};var p=pts(),r=stage.getBoundingClientRect();
  if(p.length>=2&&g0){
    var a=p[0],b=p[1],d=Math.hypot(a.x-b.x,a.y-b.y),cx=(a.x+b.x)/2,cy=(a.y+b.y)/2;
    var s=Math.max(V.min,Math.min(V.min*8,g0.s*d/g0.d)),ux=(g0.cx-r.left-g0.x)/g0.s,uy=(g0.cy-r.top-g0.y)/g0.s;
    V.s=s;V.x=cx-r.left-ux*s;V.y=cy-r.top-uy*s;apply();
  }else if(tap){
    var dx=e.clientX-tap.x,dy=e.clientY-tap.y;
    if(Math.hypot(dx,dy)>10)tap.moved=true;
    if(stroke){var r2=cv.getBoundingClientRect();line.b={x:Math.min(1,Math.max(0,(e.clientX-r2.left)/r2.width)),y:Math.min(1,Math.max(0,(e.clientY-r2.top)/r2.height))};if(tap.moved){draw();}}
    else if(tap.moved&&V.s>V.min*1.01){V.x=tap.vx+dx;V.y=tap.vy+dy;apply();}
  }
});
function up(e){
  if(!P[e.pointerId])return;delete P[e.pointerId];
  if(stroke){stroke=false;tap=null;if(!band())line=null;ui();draw();return;}
  if(tap&&!tap.moved&&!pts().length&&!busy){
    var r=cv.getBoundingClientRect(),x=(e.clientX-r.left)/r.width,y=(e.clientY-r.top)/r.height;
    if(x>=0&&x<=1&&y>=0&&y<=1){taps.push({x:x,y:y,add:true});if(poly()){ui();draw();}else detect();}
  }
  if(!pts().length){tap=null;g0=null;}
  else if(pts().length===1){var q=pts()[0];tap={x:q.x,y:q.y,t:Date.now(),moved:true,vx:V.x,vy:V.y};g0=null;}
}
stage.addEventListener("pointerup",up);stage.addEventListener("pointercancel",up);
window.addEventListener("resize",fit);

/* ---------- Ladeanzeige der Erkennung ---------- */
if(SEG&&SEG.onChange)SEG.onChange(function(st){
  var on=st.phase==="laden"||st.phase==="analyse";$("load").hidden=!on;
  $("load-t").textContent=st.phase==="laden"?"Erkennung wird geladen (einmalig rund 50 MB): "+Math.round(st.progress)+" %":"Foto wird analysiert …";
  $("load-b").style.width=st.phase==="laden"?st.progress+"%":"100%";
});

/* ---------- Senden: ZIP über das Teilen-Menü ---------- */
var CRC=(function(){var t=new Uint32Array(256);for(var n=0;n<256;n++){var c=n;for(var k=0;k<8;k++)c=c&1?0xEDB88320^(c>>>1):c>>>1;t[n]=c>>>0;}return t;})();
function crc32(u){var c=0xFFFFFFFF;for(var i=0;i<u.length;i++)c=CRC[(c^u[i])&255]^(c>>>8);return (c^0xFFFFFFFF)>>>0;}
function zip(files){
  var enc=new TextEncoder(),parts=[],central=[],off=0;
  files.forEach(function(f){
    var name=enc.encode(f.name),data=f.data,crc=crc32(data),h=new DataView(new ArrayBuffer(30));
    h.setUint32(0,0x04034b50,true);h.setUint16(4,20,true);h.setUint16(6,0x0800,true);
    h.setUint32(14,crc,true);h.setUint32(18,data.length,true);h.setUint32(22,data.length,true);h.setUint16(26,name.length,true);
    parts.push(new Uint8Array(h.buffer),name,data);
    var c=new DataView(new ArrayBuffer(46));
    c.setUint32(0,0x02014b50,true);c.setUint16(4,20,true);c.setUint16(6,20,true);c.setUint16(8,0x0800,true);
    c.setUint32(16,crc,true);c.setUint32(20,data.length,true);c.setUint32(24,data.length,true);c.setUint16(28,name.length,true);c.setUint32(42,off,true);
    central.push(new Uint8Array(c.buffer),name);off+=30+name.length+data.length;
  });
  var size=central.reduce(function(s,p){return s+p.length;},0),e=new DataView(new ArrayBuffer(22));
  e.setUint32(0,0x06054b50,true);e.setUint16(8,files.length,true);e.setUint16(10,files.length,true);e.setUint32(12,size,true);e.setUint32(16,off,true);
  return new Blob(parts.concat(central,[new Uint8Array(e.buffer)]),{type:"application/zip"});
}
function sheetText(){
  all().then(function(l){var m=mine(l),u=m.filter(function(it){return !it.meta.sent;}).length,s=m.length-u;
    $("sheet-t").textContent=u+" neue Fotos markiert"+(s?", "+s+" schon gesendet":"")+". Schick das Paket an Claude, dann kommt es ins Training.";
    $("share").disabled=!u;$("wipe").disabled=!s;});
}
$("menu").onclick=function(){$("sheet").hidden=false;sheetText();};
$("sheet-x").onclick=function(){$("sheet").hidden=true;};
$("share").onclick=function(){
  all().then(function(l){
    var items=mine(l).filter(function(it){return !it.meta.sent;});if(!items.length)return;
    var files=[],man={format:"hausprobe-label-2",classes:NAMES,items:[]};
    return Promise.all(items.map(function(it){return Promise.all([it.img.arrayBuffer(),it.label.arrayBuffer()]).then(function(b){
      files.push({name:"images/"+it.id+".jpg",data:new Uint8Array(b[0])},{name:"labels/"+it.id+".png",data:new Uint8Array(b[1])});
      man.items.push(Object.assign({id:it.id},it.meta));});})).then(function(){
      files.push({name:"manifest.json",data:new TextEncoder().encode(JSON.stringify(man,null,1))});
      var name="hausprobe-vorsprung-"+new Date().toISOString().slice(0,16).replace(/[:T]/g,"-")+".zip",blob=zip(files),file=new File([blob],name,{type:"application/zip"});
      function done(){return tx("readwrite",function(s){items.forEach(function(it){it.meta.sent=true;s.put(it);});}).then(count).then(sheetText);}
      if(navigator.canShare&&navigator.canShare({files:[file]}))return navigator.share({files:[file],title:"Hausprobe Markierungen"}).then(done).catch(function(){});
      var a=document.createElement("a"),u=URL.createObjectURL(blob);a.href=u;a.download=name;document.body.appendChild(a);a.click();a.remove();
      setTimeout(function(){URL.revokeObjectURL(u);},20000);return done();
    });
  });
};
$("wipe").onclick=function(){
  all().then(function(l){var s=mine(l).filter(function(it){return it.meta.sent;});
    return tx("readwrite",function(st){s.forEach(function(it){st.delete(it.id);});});}).then(sheetText);
};

count().catch(function(){});
ui();loadPack();
})();
