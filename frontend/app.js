const $ = id => document.getElementById(id);
const labels=[], current=[], predicted=[], floor=[];
const danger = [];
const chart = new Chart($("frequencyChart"), {
  type:"line",
  data:{labels,datasets:[
    {label:"Current frequency",data:current,borderColor:"#43d9df",borderWidth:2,pointRadius:0,tension:.25},
    {label:"Predicted +15s",data:predicted,borderColor:"#a58bff",borderWidth:1.7,pointRadius:0,borderDash:[5,4],tension:.25},
    {label:"95% conformal floor",data:floor,borderColor:"#ffbd59",borderWidth:1.7,pointRadius:0,tension:.25},
    {label:"49.50 Hz danger",data:danger,borderColor:"#ff5e70",borderWidth:1,pointRadius:0,borderDash:[3,5]}
  ]},
  options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{display:false}},
    scales:{x:{ticks:{color:"#71869a",maxTicksLimit:8},grid:{color:"#1b2a38"}},
      y:{min:48.8,max:50.5,ticks:{color:"#71869a"},grid:{color:"#1b2a38"}}}}
});
let latest = null;
function drawTopology(data){
  const c=$("topology"),ctx=c.getContext("2d"),w=c.width,h=c.height;
  ctx.clearRect(0,0,w,h);
  const nodes=[{x:95,y:145,label:"MAIN GRID",sub:"UTILITY"},{x:300,y:65,label:"SOLAR ARRAY",sub:data?data.solar_kw.toFixed(1)+" kW":"PV"},{x:505,y:145,label:"BATTERY BANK",sub:data&&data.breaker_state==="ISLANDED"?"BACKUP ACTIVE":"STANDBY"},{x:705,y:145,label:"BUILDING LOAD",sub:data?data.load_kw.toFixed(1)+" kW":"DEMAND"}];
  const island=data&&data.breaker_state==="ISLANDED";
  const paths=[[0,2],[1,2],[2,3]];
  paths.forEach(([a,b],idx)=>{
    const n1=nodes[a],n2=nodes[b],active=!(island&&idx===0);
    ctx.beginPath();ctx.moveTo(n1.x+42,n1.y);ctx.lineTo(n2.x-43,n2.y);
    ctx.strokeStyle=active?"#287c82":"#6b4d2c";ctx.lineWidth=2;ctx.setLineDash(active?[]:[5,6]);ctx.stroke();ctx.setLineDash([]);
    if(active){const t=(Date.now()/500+idx*.34)%1;const px=n1.x+42+(n2.x-n1.x-85)*t;
      ctx.beginPath();ctx.arc(px,n1.y,4,0,Math.PI*2);ctx.fillStyle="#55e7dd";ctx.shadowBlur=12;ctx.shadowColor="#43d9df";ctx.fill();ctx.shadowBlur=0;}
  });
  nodes.forEach((n,i)=>{
    ctx.beginPath();ctx.roundRect(n.x-43,n.y-30,86,60,8);ctx.fillStyle="#142535";ctx.fill();ctx.strokeStyle=(island&&i===0)?"#9b6331":"#28535d";ctx.lineWidth=1.5;ctx.stroke();
    ctx.textAlign="center";ctx.fillStyle="#e1edf5";ctx.font="bold 10px Manrope";ctx.fillText(n.label,n.x,n.y-2);
    ctx.fillStyle="#8da4b7";ctx.font="9px DM Mono";ctx.fillText(n.sub,n.x,n.y+15);
  });
  ctx.fillStyle=island?"#ffbd59":"#50e3a4";ctx.font="10px DM Mono";ctx.textAlign="center";
  ctx.fillText(island?"UTILITY TIE OPEN · ISLANDED MODE":"UTILITY TIE CLOSED · GRID PARALLEL",w/2,260);
}
function renderEvents(events){
  $("events").innerHTML=events.length?events.map(e=>`<tr><td>${new Date(e.timestamp).toLocaleTimeString()}</td><td class="trip">${e.event}</td><td>${e.reason}</td><td>${Number(e.frequency_hz).toFixed(3)} Hz</td><td>${Number(e.predicted_floor_hz).toFixed(3)} Hz</td><td>${e.scenario}</td></tr>`).join(""):'<tr><td colspan="6">No breaker trips recorded.</td></tr>';
}
async function poll(){
  try{
    const r=await fetch("/api/tick");if(!r.ok)throw new Error("API "+r.status);const d=await r.json();latest=d;
    $("freq").textContent=d.frequency_hz.toFixed(3);$("forecast").textContent=d.predicted_freq_15s.toFixed(3);
    $("floor").textContent=d.conformal_worst_case_floor.toFixed(3);$("rocof").textContent=d.rocof_hz_s.toFixed(3);
    $("solar").textContent=d.solar_kw.toFixed(1);$("load").textContent=d.load_kw.toFixed(1);
    $("thd").textContent=d.thd_percent.toFixed(1);$("voltage").textContent=d.voltage_v.toFixed(1);
    $("scenarioPill").textContent=d.scenario.toUpperCase().replace("_"," ");
    const badge=$("breakerBadge"),island=d.breaker_state==="ISLANDED";
    badge.className="status "+(island?"islanded":"connected");
    $("breakerText").textContent=island?"ISLANDED · BATTERY BACKUP":"GRID-CONNECTED";
    const label=new Date(d.timestamp).toLocaleTimeString();
    labels.push(label);current.push(d.frequency_hz);predicted.push(d.predicted_freq_15s);
    floor.push(d.conformal_worst_case_floor);danger.push(49.5);
    if(labels.length>60){[labels,current,predicted,floor,danger].forEach(a=>a.shift());}
    chart.update();renderEvents(d.recent_events);drawTopology(d);
    $("clock").textContent=new Date().toLocaleTimeString();
  }catch(e){console.error(e);$("clock").textContent="API DISCONNECTED";}
}
document.querySelectorAll("[data-mode]").forEach(btn=>btn.addEventListener("click",async()=>{
  await fetch("/api/scenario/"+btn.dataset.mode,{method:"POST"});
  document.querySelectorAll("[data-mode]").forEach(b=>b.classList.toggle("active",b===btn));
}));
$("reset").addEventListener("click",async()=>{
  await fetch("/api/reset",{method:"POST"});labels.length=0;current.length=0;predicted.length=0;floor.length=0;danger.length=0;chart.update();
  document.querySelectorAll("[data-mode]").forEach(b=>b.classList.toggle("active",b.dataset.mode==="normal"));
});
setInterval(()=>{if(latest)drawTopology(latest);},80);

async function loadHistoricalEvaluation(){
  const status = $("historicalStatus");

  try{
    const response = await fetch("/api/real-data/evaluation");
    if(!response.ok) throw new Error("Evaluation API returned HTTP " + response.status);

    const data = await response.json();
    const lightgbm = data.lightgbm;
    const baseline = data.persistence_baseline;
    const conformal = data.conformal;
    const period = data.data_period;

    if(!lightgbm || !baseline || !conformal || !period){
      throw new Error("Evaluation artifact is missing required metrics.");
    }

    const improvement = baseline.mae_hz > 0
      ? ((baseline.mae_hz - lightgbm.mae_hz) / baseline.mae_hz) * 100
      : 0;

    $("realMae").textContent = lightgbm.mae_hz.toFixed(5);
    $("baselineMae").textContent = baseline.mae_hz.toFixed(5);
    $("realRmse").textContent = lightgbm.rmse_hz.toFixed(5);
    $("realCoverage").textContent =
      (conformal.empirical_test_coverage * 100).toFixed(2) + "%";
    $("nominalCoverage").textContent =
      "Nominal target: " + (conformal.nominal_confidence * 100).toFixed(0) + "%";
    $("realPeriod").textContent =
      period.start.slice(0,10) + " to " + period.end.slice(0,10);
    $("realObservations").textContent =
      Number(data.raw_observations).toLocaleString();
    $("realSamples").textContent =
      Number(data.sample_count).toLocaleString();
    $("realHorizon").textContent =
      data.forecast_horizon_seconds + " seconds";
    $("realInterval").textContent =
      conformal.mean_interval_width_hz.toFixed(5) + " Hz";
    $("realImprovement").textContent =
      improvement.toFixed(2) + "%";

    status.textContent =
      "Historical evaluation loaded · Chronological 70/15/15 split · "
      + Number(data.split.test).toLocaleString() + " held-out test samples";
    status.className = "historical-status loaded";
  }catch(error){
    console.error("Historical evaluation could not be loaded:", error);
    status.textContent =
      "Historical evaluation unavailable. Check that models/neso/evaluation.json exists.";
    status.className = "historical-status unavailable";
  }
}

loadHistoricalEvaluation();

poll();setInterval(poll,1000);
