// Misst die echte App (segment.js im Browser) auf dem Prüfsatz. Aufruf: node app_messen.js <ordner mit images/ und labels/ aus korrigiert-1.zip>, danach python3 auswerten.py <ordner>
const {chromium}=require('playwright'),http=require('http'),fs=require('fs'),path=require('path');
const R=path.resolve(__dirname,'../..'),D=process.argv[2];
const T={'.js':'text/javascript','.mjs':'text/javascript','.wasm':'application/wasm','.html':'text/html','.jpg':'image/jpeg'};
http.createServer((q,r)=>{const u=decodeURIComponent(q.url.split('?')[0]);const H={'Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp'};
 if(u=='/t.html'){r.writeHead(200,{...H,'Content-Type':'text/html'});return r.end('<script src="vendor/ort/ort.wasm.min.js"></script><script src="segment.js"></script>');}
 const f=u.startsWith('/img/')?D+'/images/'+path.basename(u):path.join(R,u);
 try{let b=fs.readFileSync(f);
 if(u=='/segment.js')b=Buffer.from(b.toString().replace('  shadowToWall(lab,prob,I,W,H,NC);\n  eaveToRoof(lab,prob,W,H);','  var L0=lab.slice();shadowToWall(lab,prob,I,W,H,NC);var L1=lab.slice();eaveToRoof(lab,prob,W,H);window.STG=[L0,L1,lab];'));
 r.writeHead(200,{...H,'Content-Type':T[path.extname(f)]||'application/octet-stream'});r.end(b);}catch(e){r.writeHead(404);r.end();}}).listen(8123);
(async()=>{const b=await chromium.launch(),p=await b.newPage();p.on('pageerror',e=>console.log('ERR',e.message));await p.goto('http://localhost:8123/t.html');
fs.mkdirSync(D+'/app',{recursive:true});
for(const f of fs.readdirSync(D+'/images').sort()){const r=await p.evaluate(async u=>{const i=new Image();i.src=u;await i.decode();const c=document.createElement('canvas');c.width=i.width;c.height=i.height;c.getContext('2d').drawImage(i,0,0);HausSeg.prepare(c);const m=await HausSeg.classMap();return {w:m.w,h:m.h,s:window.STG.map(a=>Array.from(a).join(''))};},'/img/'+f);
 fs.writeFileSync(D+'/app/'+f.replace('.jpg','.json'),JSON.stringify(r));}
console.log('fertig');process.exit(0);})().catch(e=>{console.log('FEHLER',e.message);process.exit(1)});
