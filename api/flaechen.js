// Flächen-Dienst für die App: reicht das Foto an den Runpod-Serverless-Endpunkt weiter (ml/dienst/handler.py).
// Umgebungsvariablen in Vercel: RUNPOD_API_KEY (geheim, nur hier) und RUNPOD_ENDPOINT (Kennung des Endpunkts).
// POST {image: JPEG base64} -> Ergebnis oder {pending: id}; GET ?id=... fragt ein laufendes Ergebnis ab.
const API="https://api.runpod.ai/v2/";
module.exports=async function(req,res){
  const key=process.env.RUNPOD_API_KEY,ep=process.env.RUNPOD_ENDPOINT;
  res.setHeader("Cache-Control","no-store");
  if(!key||!ep)return res.status(503).json({error:"Dienst nicht eingerichtet"});
  // nur die eigene Seite (einfacher Schutz gegen fremde Nutzung)
  const org=req.headers.origin||req.headers.referer||"",host=req.headers.host||"";
  if(org&&!org.includes(host))return res.status(403).json({error:"nicht erlaubt"});
  const H={Authorization:"Bearer "+key,"Content-Type":"application/json"};
  let j;
  try{
    if(req.method==="GET"){
      const id=String(req.query.id||"");if(!/^[\w-]{4,80}$/.test(id))return res.status(400).json({error:"id"});
      j=await (await fetch(API+ep+"/status/"+id,{headers:H})).json();
    }else if(req.method==="POST"){
      const img=req.body&&req.body.image;
      if(typeof img!=="string"||img.length<100||img.length>3e6)return res.status(400).json({error:"kein Foto"});
      j=await (await fetch(API+ep+"/runsync?wait=45000",{method:"POST",headers:H,body:JSON.stringify({input:{image:img}})})).json();
    }else return res.status(405).end();
  }catch(e){return res.status(502).json({error:"Dienst nicht erreichbar"});}
  if(j&&j.status==="COMPLETED"&&j.output&&!j.output.error)return res.json(j.output);
  if(j&&(j.status==="IN_QUEUE"||j.status==="IN_PROGRESS")&&j.id)return res.json({pending:j.id});
  return res.status(502).json({error:"Dienst-Fehler",status:j&&j.status});
};
