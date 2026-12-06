(function application(){
"use strict";
const $=s=>document.querySelector(s),main=$("#main"),offline=Boolean(window.CT_BUNDLE);
const paths={overview:["Incident review","pulse"],graph:["Causal graph","graph"],lab:["What-if lab","sliders"],evidence:["Evidence","book"],drift:["Drift monitor","waves"],metrics:["Benchmarks","bars"]};
const icons={pulse:"M2 12h5l3-7 4 14 3-7h5",graph:"M6 6l11 5M6 18l11-6M5 6v12 M3 4h4v4H3z M3 16h4v4H3z M16 9h5v5h-5z",sliders:"M4 7h6m4 0h6M4 17h10m4 0h2 M10 4v6m4 4v6",book:"M3 5c3-1 6-1 9 1 3-2 6-2 9-1v14c-4-1-6-1-9 1-3-2-6-2-9-1z M12 6v14",waves:"M2 7q3-4 6 0t6 0t8 0 M2 13q3-4 6 0t6 0t8 0 M2 19q3-4 6 0t6 0t8 0",bars:"M4 20V10m7 10V4m7 16v-8",chip:"M6 6h12v12H6z M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4",arrow:"M4 12h15m-6-6 6 6-6 6",target:"M12 3a9 9 0 1 0 .1 0 M12 8a4 4 0 1 0 .1 0",layers:"m3 8 9-5 9 5-9 5z M4 12l8 5 8-5 M4 16l8 5 8-5"};
const ic=k=>`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[k]||icons.chip}"/></svg>`;
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct=v=>v==null?"—":(v*100).toFixed(1)+"%";
const pts=v=>v==null?"—":(v*100).toFixed(1)+" pp";
const f=(v,n=2)=>v==null?"—":Number(v).toFixed(n);
const cap=s=>s?s.charAt(0).toUpperCase()+s.slice(1):"";
let R,I,view,budget=3,target=.4,signal,filter="budget",activeNode="failure",renderId=0;
async function api(url,body){const res=await fetch(url,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{});if(!res.ok){let d={};try{d=await res.json()}catch{}throw Error(typeof d.detail==="string"?d.detail:`Request failed (${res.status})`)}return res.json()}
function toast(msg){$("#toast").textContent=msg;$("#toast").className="show";setTimeout(()=>$("#toast").className="",3500)}
function docButton(path,text){return `<button class="linkbtn" data-doc="${esc(path)}">${esc(text||path)} ${ic("arrow")}</button>`}
function goBtn(to,label,style="linkbtn"){return `<button class="${style}" data-go="${to}">${esc(label)} ${ic("arrow")}</button>`}
function decision(){
 const base=I.actions[0],can=I.actions.slice(1).filter(r=>r.path&&r.cost<=budget+1e-9&&r.risk<base.risk-1e-9);
 const best=[...can].sort((a,b)=>a.risk-b.risk||a.cost-b.cost)[0]||base;
 const hits=can.filter(r=>r.risk<=base.risk*(1-target)).sort((a,b)=>a.cost-b.cost||a.risk-b.risk);
 const row=hits[0]||best;
 const reason=R.ambiguous?"An intervention changed a proxy. Resolve hidden-state ambiguity first.":!can.length?"No supported causal action improves the baseline within this budget.":R.band==null?"No independent effect-calibration sample is available.":row.gain<=R.band?"The effect interval includes zero.":null;
 return {row,reason,hit:!!hits.length}
}
function header(title,desc,sel=true){return `<div class="heading"><div><h1>${esc(title)}</h1><p>${esc(desc)}</p></div>${sel?`<label class="incident-select">${ic("chip")}<select id="incident" aria-label="Select incident">${R.incidents.map(i=>`<option value="${esc(i.id)}" ${i.id===I.id?"selected":""}>${esc(i.machine)} · step ${i.minute.toLocaleString()}</option>`).join("")}</select></label>`:""}</div>`}
function metric(k,v,sub,icon="",color=""){return `<div class="metric"><div class="metric-top">${esc(k)}${ic(icon)}</div><strong class="${color}">${esc(v)}</strong><small>${esc(sub)}</small></div>`}
let rangeSteps=180, scenarioQuery="", incidentRequest=0;
const incidentRequests=new Map(), cachedDocs=new Map();
async function selectIncident(id){
 const request=++incidentRequest;
 const item=R.incidents.find(i=>i.id===id);
 if(!item)return;
 try{
  if(!item.traces){
   if($("#incident"))$("#incident").value=I.id;
   main.setAttribute("aria-busy","true");
   toast("Opening "+item.machine+"…");
   let pending=incidentRequests.get(id);
   if(!pending){
    pending=api("/api/incidents/"+encodeURIComponent(id)).finally(()=>incidentRequests.delete(id));
    incidentRequests.set(id,pending);
   }
   Object.assign(item,await pending);
  }
  if(request!==incidentRequest)return;
  I=item;scenarioQuery="";
  if(!(signal in I.current))signal=Object.keys(I.current)[0];
  render();
 }catch(error){
  if(request===incidentRequest){if($("#incident"))$("#incident").value=I.id;toast(error.message)}
 }finally{if(request===incidentRequest)main.removeAttribute("aria-busy")}
}
function telChart(){
 const a=I.traces[signal].slice(-rangeSteps),b=I.traces.detector.slice(-rangeSteps), w=680,h=206,l=48,right=18,t=14,bt=30;
 const normalized=signal in I.current&&(a.some(p=>p[1]<0||p[1]>1));
 const raw=a.map(p=>p[1]),lo=normalized?Math.min(...raw):0,hi=normalized?Math.max(...raw):1;
 const vals=a.map(p=>[p[0],normalized?(p[1]-lo)/Math.max(hi-lo,1e-8):p[1]]);
 const px=x=>l+(x-a[0][0])*(w-l-right)/Math.max(1,a[a.length-1][0]-a[0][0]);
 const py=y=>h-bt-y*(h-bt-t);
 const line=v=>v.map((p,i)=>(i?"L":"M")+px(p[0]).toFixed(1)+" "+py(p[1]).toFixed(1)).join(" ");
 const grid=[0,.25,.5,.75,1].map(y=>`<line x1="${l}" x2="${w-right}" y1="${py(y)}" y2="${py(y)}" stroke="#43465e" stroke-dasharray="3 4"/><text x="${l-8}" y="${py(y)+3}" text-anchor="end" class="axis">${y*100}</text>`).join("");
 const ticks=[0,.33,.66,1].map(fr=>{const x=a[Math.round(fr*(a.length-1))][0];return `<text x="${px(x)}" y="${h-7}" text-anchor="${fr===0?"start":fr===1?"end":"middle"}" class="axis">${x.toLocaleString()}</text>`}).join("");
 return `<div class="chart" tabindex="0" role="slider" aria-label="Inspect telemetry by step" aria-valuemin="${a[0][0]}" aria-valuemax="${a.at(-1)[0]}" aria-valuenow="${a.at(-1)[0]}"><svg role="img" aria-label="${esc(signal)} and detector risk for the last ${a.length} steps" viewBox="0 0 ${w} ${h}"><defs><linearGradient id="wash" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#b2a1ff" stop-opacity=".30"/><stop offset="1" stop-color="#b2a1ff" stop-opacity=".02"/></linearGradient></defs>${grid}<path d="${line(vals)} L${px(a.at(-1)[0])} ${py(0)} L${l} ${py(0)} Z" fill="url(#wash)"/><path d="${line(vals)}" fill="none" stroke="#b5a6ff" stroke-width="2.4"/><path d="${line(b)}" fill="none" stroke="#f6be79" stroke-width="2.2"/><circle cx="${px(b.at(-1)[0])}" cy="${py(b.at(-1)[1])}" r="3.5" fill="#f6be79"/><line class="cursorline" x1="${w-right}" x2="${w-right}" y1="${t}" y2="${h-bt}"/>${ticks}</svg></div><div id="chart-readout" class="readout"></div>
 <div class="chartfoot"><span>${normalized?esc(signal)+" scaled to its visible range":"Index × 100 and probability (%)"}</span><span>Machine step →</span></div>`
}
function table(rows){const picked=decision().row.id;return `<div class="tablewrap" tabindex="0" role="region" aria-label="Intervention comparison"><table><thead><tr><th>Intervention</th><th>Cost</th><th>Twin risk</th><th>Risk reduction</th><th>80% effect band</th>${R.synthetic?"<th>Oracle risk</th>":""}</tr></thead><tbody>${rows.map(r=>`<tr class="${r.id===picked?"picked":""}"><td class="rowname">${esc(r.name)} ${r.id==="damper"&&!r.path?'<span class="badge">No causal path</span>':""}</td><td class="num">${f(r.cost)}</td><td>${pct(r.risk)}</td><td class="delta">${pts(r.gain)}</td><td class="num">${r.interval?r.interval.map(v=>f(100*v,1)).join(" to ")+" pp":"—"}</td>${R.synthetic?`<td>${pct(r.oracle)}</td>`:""}</tr>`).join("")}</tbody></table></div>`}
function overview(){
 const d=decision(),parents=R.graph.edges.filter(e=>e.target==="failure").map(e=>e.source),base=I.actions[0];
 const sample=[base,d.row,...I.actions.filter(r=>r.id==="damper")].filter((r,j,a)=>a.findIndex(x=>x.id===r.id)===j);
 return header("Incident review","Investigate a failure alert and replay the available interventions.")+
 `<div class="kpis">${metric("Detector risk",pct(I.alert),`Next ${R.horizon} steps`,"pulse","warm")}${metric("Failure parent",parents.length===1?cap(parents[0]):parents.length?parents.length+" signals":"Unresolved","Direct edges after the decoy gate","graph")}${metric("Candidate reduction",pts(d.row.gain),"Against no intervention","target","green")}${metric("Scenarios",String(I.actions.length),`${R.replicas} rollouts per scenario`,"layers")}</div>
 <div class="grid"><section class="card telemetry-card"><div class="headrow"><div><h2>Telemetry replay</h2><p class="sub">Signals leading up to the selected step</p></div><select id="signal" aria-label="Telemetry signal">${Object.keys(I.current).map(n=>`<option ${n===signal?"selected":""}>${esc(n)}</option>`).join("")}</select></div>
 <div class="telemetry-top"><div class="legend"><span><i class="sw" style="background:#b5a6ff"></i>${esc(cap(signal))}</span><span><i class="sw" style="background:#f6be79"></i>Detector risk</span></div><div class="range-group" role="group" aria-label="Telemetry window in steps">${[30,90,180].map(n=>`<button data-range="${n}" aria-label="Last ${n} steps" aria-pressed="${rangeSteps===n}">${n}</button>`).join("")}</div></div><div id="chart-holder" class="chart-holder">${telChart()}</div></section>
 <section class="card action-card"><div class="actionicon">${ic("sliders")}</div><span class="tiny">${d.reason?"Recommendation withheld":d.hit?"Lowest-cost qualifying action":"Best action within budget"}</span><h2 class="actiontitle">${esc(d.reason?"Review the uncertainty":d.row.name)}</h2><p>${esc(d.reason||(d.hit?`Meets the ${Math.round(target*100)}% relative risk target within the ${f(budget,1)} cost budget.`:`Gives the lowest predicted risk within the ${f(budget,1)} cost budget. The target is still out of reach.`))}</p><div class="mini"><span>Baseline risk<b>${pct(base.risk)}</b></span><span>Candidate risk<b>${pct(d.row.risk)}</b></span></div><div class="risk-bars" aria-hidden="true"><i><b style="width:${base.risk*100}%"></b></i><i><b style="width:${d.row.risk*100}%"></b></i></div>${goBtn("lab","Open what-if lab","darkbtn")}</section></div>
 <section class="card below"><div class="headrow"><div><h2>Intervention comparison</h2><p class="sub">Replay each action from the same machine state.</p></div>${goBtn("lab","All scenarios")}</div>${table(sample)}</section>`
}
function graphDrawing(){
 const edges=R.graph.edges, nodes=[...new Set(edges.flatMap(e=>[e.source,e.target]))];
 if(!nodes.length)return '<p class="empty">No relationship passed the decoy gate in this run.</p>';
 const layers=[[],[],[],[],[]],dist={failure:0};let queue=["failure"];
 while(queue.length){const child=queue.shift();for(const e of edges)if(e.target===child&&!(e.source in dist)){dist[e.source]=dist[child]+1;queue.push(e.source)}}
 for(const n of nodes){let col=n==="failure"?4:n in dist?Math.max(0,4-dist[n]):R.variables[n]==="logged event"?0:3;layers[col].push(n)}
 const W=780,H=Math.max(...layers.map(x=>x.length))*57+35, pos={};
 layers.forEach((ns,j)=>ns.sort().forEach((n,k)=>{pos[n]=[74+j*157,(k+1)*H/(ns.length+1)]}));
 let lines="";
 for(const e of edges){const [ax,ay]=pos[e.source],[bx,by]=pos[e.target],right=bx>=ax,dx=right?1:-1;
 const x1=ax+dx*52,x2=bx-dx*55, near=e.source===activeNode||e.target===activeNode, mx=(x1+x2)/2;
 lines+=`<path d="${ax===bx?`M${ax} ${ay+12} Q${ax+83} ${(ay+by)/2} ${bx+20} ${by-14}`:`M${x1} ${ay} C${mx} ${ay} ${mx} ${by} ${x2} ${by}`}" fill="none" stroke="${near?"#26785a":"#a2b4a9"}" stroke-width="${near?2.4:1.2}" marker-end="url(#tip)"/>`}
 return `<div class="graphbox"><svg class="graphsvg" role="group" aria-label="Discovered directed graph" viewBox="0 0 ${W} ${H}"><defs><marker id="tip" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 10 5 0 10z" fill="#688a74"/></marker></defs>${lines}${nodes.map(n=>{const [x,y]=pos[n],ca=n===activeNode,lever=n in R.levers;return `<g role="button" tabindex="0" aria-label="Inspect ${esc(n)}" data-node="${esc(n)}" class="graphnode"><rect x="${x-52}" y="${y-14}" width="104" height="28" rx="6" stroke="${ca?"#15523d":"#bacbbc"}" fill="${ca?"#245742":lever?"#e2f1e1":"#fff"}"/><text x="${x}" y="${y+4}" text-anchor="middle" fill="${ca?"white":"#35493e"}">${esc(n)}</text></g>`}).join("")}</svg></div>`
}
function graph(){
 const g=R.graph,edges=g.edges.filter(e=>e.source===activeNode||e.target===activeNode);
 return header("Causal graph","Inspect the relationships that survived comparison with their phantom decoys.",false)+
 `<div class="card"><div class="headrow"><div><h2>Discovered relationships</h2><p class="sub">Select a node to inspect its incoming and outgoing edges.</p></div><span class="badge">${g.edges.length} edges</span></div>${graphDrawing()}<div class="legend graph-legend"><span><i class="sw" style="background:#abd3ae"></i>Actionable lever</span><span><i class="sw" style="background:#245742"></i>Selected node</span></div></div>
 <div class="split"><section class="card"><h2>${esc(cap(activeNode))} evidence</h2>${edges.map(e=>`<div class="kv"><span>${esc(e.source)} → ${esc(e.target)}<br><small>${esc(e.evidence)} · W ${f(e.w)} / gate ${f(e.threshold)}</small></span>${docButton("edges/"+e.source+"__"+e.target+".md","Inspect")}</div>`).join("")||'<p class="empty">No admitted edges.</p>'}</section>
 <section class="card"><h2>Logged actuation audit</h2>${g.audit.map(a=>`<div class="listitem"><b>${esc(a.actuation)} → ${esc(a.sensor)}</b><p>Observed sensor change ${f(a.delta[0],3)}. The 20-step endpoint difference was ${pts(a.endpoint_difference[0])}.</p><span class="badge">${a.equivalent?"Symptom quarantined":"Endpoint unresolved"}</span></div>`).join("")||'<p class="empty">No randomized actuation evidence available.</p>'}</section></div>
 <details class="card"><summary>Correlation with the failure endpoint</summary>${Object.entries(R.correlation).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1])).map(([n,v])=>`<div class="kv"><span>${esc(n)}</span><span class="num">${f(v,3)}</span></div>`).join("")}</details>
 <details class="card"><summary>Event lead–lag candidates</summary>${R.asymmetry.slice(0,10).map(e=>`<div class="kv"><span>${esc(e.source)} → ${esc(e.target)}</span><span class="num">z ${f(e.z)}</span></div>`).join("")||'<p class="empty">No event pairs.</p>'}</details>`
}
function scenarioRows(){
 let rows=I.actions.filter(r=>filter!=="budget"||r.cost<=budget+1e-9);
 if(filter==="gain")rows=[...rows].sort((a,b)=>b.gain-a.gain);
 const term=scenarioQuery.trim().toLowerCase();
 return rows.filter(r=>!term||r.name.toLowerCase().includes(term));
}
function lab(){
 const d=decision(),rows=scenarioRows(),levers=Object.keys(R.levers);
 return header("What-if lab","Compare sustained setpoints, intervention costs and uncertainty.")+
 `<section class="card"><div class="controls"><label>Cost budget<input id="budget" type="number" min="0" max="100" step=".1" value="${budget}"></label><label>Risk reduction target (%)<input id="target" type="number" min="1" max="100" value="${Math.round(target*100)}"></label><label>Show scenarios<select id="filter"><option value="budget">Within budget</option><option value="all">All scenarios</option><option value="gain">Highest reduction</option></select></label><button id="apply" class="darkbtn">Apply</button></div>
 <div class="notice"><b>${d.reason?"Recommendation withheld":d.hit?"Smallest qualifying action":"Best within budget"}.</b> ${esc(d.reason||d.row.name)} Candidate gain ${pts(d.row.gain)} at cost ${f(d.row.cost)}.</div><div class="search-controls"><input type="search" id="scenario-search" aria-label="Find an intervention" placeholder="Find an intervention…" value="${esc(scenarioQuery)}"><span id="scenario-count" class="scenario-count" aria-live="polite">${rows.length} scenarios</span></div><div id="scenario-table">${rows.length?table(rows):'<p class="empty">No matching interventions.</p>'}</div></section>
 <div class="split"><section class="card"><h2>Custom setpoint</h2><p class="sub">${offline?"Start the local server to simulate a new setting. The replay table above works offline.":"Enter an absolute setting inside the training range to simulate a new intervention."}</p>${levers.length&&!offline?`<form id="custom" class="controls topspace"><label>Lever<select id="lever">${levers.map(n=>`<option>${esc(n)}</option>`).join("")}</select></label><label>Setting<input type="number" id="value" step="any" required></label><button class="darkbtn">Simulate</button></form><div id="range" class="sub"></div><div id="custom-result" aria-live="polite"></div>`:""}</section>
 <section class="card"><h2>Operator log</h2><p class="sub">Record your verdict for ${esc(d.row.name)}.</p><form id="feedback" class="topspace"><div class="controls"><label>Verdict<select id="verdict"><option>observed</option><option>accepted</option><option>declined</option></select></label><label>Note<input id="note" maxlength="500" placeholder="Optional"></label><button>Save</button></div></form><div id="history"></div></section></div>`
}
function evidence(){
 return header("Evidence","Trace a claim to the incident, intervention or relationship that produced it.")+
 `<div class="split"><section class="card"><h2>Incident explanation</h2><p id="narrative-mode" class="sub">Grounded in the selected run</p><div id="narrative"></div></section><section class="card"><h2>Search the knowledge bundle</h2><label class="inputlabel topspace">Concept, signal or incident<input type="search" id="search" class="searchbox" placeholder="Search wear, failure, coolant…" value="failure"></label><div class="evidence-list" id="hits"></div></section></div>`
}
function drift(){
 const d=R.drift;if(!d)return header("Drift monitor","Review changes in the latest observation window.",false)+'<div class="card">Insufficient recent history.</div>';
 const counts=s=>d.lifecycle.filter(x=>x.status===s).length;
 return header("Drift monitor","Compare the training graph with a fresh gate on the latest window.",false)+
 `<div class="kpis">${metric("Retained edges",counts("retained"),"Both windows","graph")}${metric("Admitted edges",counts("admitted"),"Latest window only","layers","green")}${metric("Decaying edges",counts("decaying"),"Lost the latest gate","waves","warm")}${metric("Latest samples",d.recent_rows.toLocaleString(),"Shadow model refitted","pulse")}</div>
 <div class="card"><h2>Window diagnostics</h2><p class="sub">${esc(d.triggers?.join(" · ")||"No configured drift signal crossed its trigger.")}</p><div class="kv"><span>Absolute mean calibration error</span><b>${pct(d.reference_calibration_error)} → ${pct(d.latest_calibration_error)}</b></div><div class="kv"><span>Endpoint frequency</span><b>${pct(d.reference_failure_rate)} → ${pct(d.recent_failure_rate)}</b></div></div>
 <section class="card"><h2>Edge lifecycle</h2><div class="tablewrap topspace"><table><thead><tr><th>Relationship</th><th>Earlier W</th><th>Recent W</th><th>Status</th><th>Evidence</th></tr></thead><tbody>${d.lifecycle.map(e=>`<tr><td>${esc(e.source)} → ${esc(e.target)}</td><td>${f(e.old_w)}</td><td>${f(e.new_w)}</td><td><span class="${e.status==="decaying"?"kind":"badge"}">${e.status}</span></td><td>${docButton("revisions/"+e.source+"__"+e.target+".md","Open")}</td></tr>`).join("")}</tbody></table></div></section>`
}
function metrics(){
 const m=R.metrics, score=m.detector.rank_average_calibrated,p=m.policy,disc=m.discovery;
 return header("Benchmarks","Measured on the held-out period of this run.",false)+
 `<div class="kpis">${metric("Machines / segments",R.machines,"Independent sequences","chip")}${metric("Telemetry rows",R.samples.toLocaleString(),"Across all partitions","layers")}${metric("Endpoint events",R.failures.toLocaleString(),"Recorded in this run","pulse")}${metric("Detector PR-AUC",f(score.pr_auc,3),`Test prevalence ${pct(score.prevalence)}`,"bars")}</div>
 <div class="split"><section class="card"><h2>Detector comparison</h2><div class="tablewrap topspace"><table><thead><tr><th>Model</th><th>PR-AUC</th><th>Brier</th></tr></thead><tbody>${["single_all","rank_average_calibrated","logistic_stack"].map((n,j)=>`<tr><td>${["All features","Four-view ensemble","Logistic stack"][j]}</td><td>${f(m.detector[n].pr_auc,3)}</td><td>${f(m.detector[n].brier,3)}</td></tr>`).join("")}</tbody></table></div><p class="sub">${esc(m.detector.calibration||"Platt calibration")}</p></section>
 <section class="card"><h2>${disc?"Graph recovery":"Intervention evidence"}</h2>${disc?`<div class="tablewrap topspace"><table><thead><tr><th>Method</th><th>Precision</th><th>Recall</th></tr></thead><tbody>${Object.entries(disc).map(([k,v])=>`<tr><td>${esc(k.replaceAll("_"," "))}</td><td>${f(v.precision,3)}</td><td>${f(v.recall,3)}</td></tr>`).join("")}</tbody></table></div>`:"<p class='empty'>This trace supplies no independently verified intervention outcomes.</p>"}</section></div>
 ${p?`<section class="card"><h2>Oracle-verified policy comparison</h2><p class="sub">Mean change under the same cost budget, before the uncertainty filter.</p>${Object.entries(p.mean_gain).map(([k,v])=>`<div class="metricline"><div class="kv"><span>${({twin:"CausalTwin",naive:"Predictive what-if",best:"Best oracle action"})[k]}</span><b>${pts(v)}</b></div><div class="bar"><i style="width:${Math.max(0,Math.min(100,100*v))}%"></i></div></div>`).join("")}<p class="sub">${p.verified_claims} of ${p.claims} qualifying reduction claims held up. ${p.abstentions} of ${p.incidents.length} operational decisions abstained.</p></section>`:""}
 <section class="card"><h2>Evaluation partitions</h2><p class="sub">Training ends at step ${R.split[0]}. Detector calibration ends at ${R.split[1]}. Held-out testing starts at ${R.split[2]}. Labels are purged at each boundary.</p><div class="kv"><span>Effect calibration incidents</span><b>${R.calibration_incidents}</b></div><div class="kv"><span>80% band half-width</span><b>${pts(R.band)}</b></div></section>`
}
function offlineFacts(){
 const d=decision();return [{text:`The detector estimated ${pct(I.alert)} risk over ${R.horizon} steps.`,source:`incidents/${I.id}.md`},
 {text:`${d.row.name} has predicted risk ${pct(d.row.risk)} and costs ${f(d.row.cost)}.`,source:`interventions/${I.id}.md`},
 {text:d.reason||"The candidate clears the uncertainty check.",source:`interventions/${I.id}.md`}]
}
async function showDoc(path){
 let doc=offline?window.CT_BUNDLE.docs[path]:cachedDocs.get(path);
 if(!offline && doc===undefined){doc=(await api("/api/concept?path="+encodeURIComponent(path))).markdown;cachedDocs.set(path,doc)}
 if(doc==null)throw Error("Evidence file unavailable");
 $("#dialogtitle").textContent=path;$("#docbody").textContent=doc;$("#document").showModal()
}
async function populateEvidence(epoch){
 const v=offline?{mode:"Local evidence",facts:offlineFacts()}:await api(`/api/explanation/${encodeURIComponent(I.id)}?budget=${budget}&target=${target}`);
 if(epoch!==renderId)return;
 $("#narrative-mode").textContent=cap(v.mode);$("#narrative").innerHTML=v.facts.map(z=>`<div class="evidence-fact">${esc(z.text)}${docButton(z.source,"View evidence")}</div>`).join("");
 let seq=0;
 async function lookup(){
 const term=$("#search").value.trim(),ticket=++seq;
 if(!term){$("#hits").textContent="";return}
 const hits=offline?Object.entries(window.CT_BUNDLE.docs).map(([path,txt])=>({path,s:(path.includes(term.toLowerCase())?8:0)+(txt.toLowerCase().split(term.toLowerCase()).length-1)})).filter(a=>a.s).sort((a,b)=>b.s-a.s).slice(0,8):await api("/api/evidence?q="+encodeURIComponent(term));
 if(epoch!==renderId||ticket!==seq)return;
 $("#hits").innerHTML=hits.map(h=>`<button data-doc="${esc(h.path)}">${esc(h.path)} ${ic("book")}</button>`).join("")||'<p class="empty">No matching concepts.</p>'
 }
 let timer;
 $("#search").oninput=()=>{clearTimeout(timer);++seq;timer=setTimeout(()=>{if(epoch===renderId)lookup().catch(e=>toast(e.message))},110)};
 await lookup()
}
function logkey(){return `ct-feedback-${R.dataset}-${R.seed}-${I.id}`}
async function logs(epoch){
 const hist=offline?JSON.parse(localStorage.getItem(logkey())||"[]"):await api("/api/feedback/"+encodeURIComponent(I.id));
 if(epoch!==renderId)return;
 $("#history").innerHTML=hist.slice(0,3).map(x=>`<div class="listitem"><b>${esc(cap(x.verdict))}</b> · ${esc(x.action)} ${esc(x.note)}</div>`).join("")
}
function wireChart(){
 const chart=$(".chart"),a=I.traces[signal].slice(-rangeSteps),b=I.traces.detector.slice(-rangeSteps);
 let index=a.length-1;
 function inspect(i){
  index=Math.max(0,Math.min(a.length-1,i));
  const x=48+(680-48-18)*index/Math.max(1,a.length-1);
  const line=chart.querySelector(".cursorline");
  line.setAttribute("x1",x);line.setAttribute("x2",x);
  const readout=`Step ${a[index][0].toLocaleString()} · ${cap(signal)} ${f(a[index][1],3)} · Risk ${pct(b[index][1])}`;
  chart.setAttribute("aria-valuenow",a[index][0]);chart.setAttribute("aria-valuetext",readout);
  $("#chart-readout").textContent=readout;
 }
 chart.onpointermove=e=>{
  const svg=chart.querySelector("svg");
  const point=svg.createSVGPoint();point.x=e.clientX;point.y=e.clientY;
  const matrix=svg.getScreenCTM();if(!matrix)return;
  inspect(Math.round(((point.matrixTransform(matrix.inverse()).x-48)/(680-48-18))*(a.length-1)));
 };
 chart.onkeydown=e=>{if(["ArrowLeft","ArrowRight","Home","End"].includes(e.key)){e.preventDefault();inspect(e.key==="Home"?0:e.key==="End"?a.length-1:index+(e.key==="ArrowRight"?1:-1))}};
 inspect(index);
}
function updateChart(){
 $("#chart-holder").innerHTML=telChart();
 $(".legend span").lastChild.textContent=cap(signal);
 document.querySelectorAll("[data-range]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.range)===rangeSteps));
 wireChart();
}
function render(){
 const epoch=++renderId;view=location.hash.slice(1);if(!paths[view])view="overview";
 $("#crumb").textContent=paths[view][0];document.title=`${paths[view][0]} · CausalTwin`;
 $("#nav").innerHTML=Object.entries(paths).map(([k,v])=>`<a class="navlink ${k===view?"active":""}" ${k===view?'aria-current="page"':""} href="#${k}">${ic(v[1])}${v[0]}</a>`).join("");
 main.innerHTML=({overview,graph,lab,evidence,drift,metrics})[view]();
 if($("#incident"))$("#incident").onchange=e=>{selectIncident(e.target.value)};
 if($("#signal"))$("#signal").onchange=e=>{signal=e.target.value;updateChart()};
 if(view==="overview"){
  wireChart();
  document.querySelectorAll("[data-range]").forEach(b=>b.onclick=()=>{rangeSteps=Number(b.dataset.range);updateChart()});
 }
 if(view==="evidence")populateEvidence(epoch).catch(e=>toast(e.message));
 if(view==="lab"){
 const refreshTable=()=>{
  const rows=scenarioRows();
  $("#scenario-table").innerHTML=rows.length?table(rows):'<p class="empty">No matching interventions.</p>';
  $("#scenario-count").textContent=`${rows.length} scenarios`;
 };
 $("#scenario-search").oninput=e=>{scenarioQuery=e.target.value;refreshTable()};
 $("#filter").onchange=e=>{filter=e.target.value;refreshTable()};
 $("#filter").value=filter;$("#apply").onclick=()=>{const b=$("#budget"),t=$("#target");if(!b.reportValidity()||!t.reportValidity()||b.value===""||t.value==="")return;budget=+b.value;target=+t.value/100;filter=$("#filter").value;render()};
 if($("#lever")){
 function limits(){const n=$("#lever").value,[lo,hi]=R.support[n];$("#value").min=lo;$("#value").max=hi;$("#value").value=Math.min(hi,Math.max(lo,(I.current[n]+.03)*1)).toFixed(5);$("#range").textContent=`Observed range ${f(lo,3)}–${f(hi,3)}. Current setting ${f(I.current[n],3)}.`}limits();$("#lever").onchange=limits;
 $("#custom").onsubmit=async e=>{e.preventDefault();const button=e.target.querySelector("button");button.disabled=true;button.textContent="Simulating…";try{const r=await api("/api/whatif",{incident:I.id,settings:{[$("#lever").value]:Number($("#value").value)}});if(epoch===renderId)$("#custom-result").innerHTML=`<div class="notice">Predicted risk <b>${pct(r.risk)}</b> · gain ${pts(r.gain)} · cost ${f(r.cost)}. ${r.interval?"Menu effect band available.":"Custom effect interval unavailable."}</div>`}catch(e){toast(e.message)}finally{button.disabled=false;button.textContent="Simulate"}}
 }
 $("#feedback").onsubmit=async e=>{e.preventDefault();const btn=e.target.querySelector("button");btn.disabled=true;try{const data={request_id:crypto.randomUUID(),incident:I.id,action:decision().row.id,note:$("#note").value,verdict:$("#verdict").value};if(offline){const key=logkey();localStorage.setItem(key,JSON.stringify([data,...JSON.parse(localStorage.getItem(key)||"[]")]))}else await api("/api/feedback",data);if(epoch===renderId){$("#note").value="";await logs(epoch)}toast("Verdict saved")}catch(e){toast(e.message)}finally{btn.disabled=false}};
 logs(epoch).catch(e=>toast(e.message))
 }
}
document.addEventListener("click",e=>{const b=e.target.closest("[data-go],[data-doc],[data-node]");if(!b)return;if(b.dataset.go)location.hash=b.dataset.go;else if(b.dataset.node){activeNode=b.dataset.node;render()}else showDoc(b.dataset.doc).catch(e=>toast(e.message))});
document.addEventListener("keydown",e=>{if((e.key==="Enter"||e.key===" ")&&e.target.hasAttribute("data-node")){e.preventDefault();e.target.dispatchEvent(new MouseEvent("click",{bubbles:true}))}});
$("#close-dialog").onclick=()=>$("#document").close();
window.addEventListener("hashchange",()=>{if(R){render();window.scrollTo(0,0)}});
(async()=>{R=offline?window.CT_BUNDLE.report:await api("/api/workspace");I=R.incidents.find(i=>!i.decision.abstained)||R.incidents[0];
 if(!I)throw Error("This run contains no eligible review snapshots.");
 signal="wear" in I.current?"wear":Object.keys(I.current)[0];$("#run-name").textContent=R.dataset;$("#run-meta").textContent=`Seed ${R.seed} · ${R.machines} sequences`;$("#foot-meta").textContent=R.synthetic?"Synthetic benchmark":"Imported telemetry";$("#mode").textContent=offline?"Offline replay":"Local operator console";render()})().catch(e=>{main.textContent="Unable to open the run. "+e.message})
})();
