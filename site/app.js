/* Global: interactive display of saved study evidence. Local: Plotly renders data; it never changes statistical estimates. */
/* Sources: https://plotly.com/javascript/plotlyjs-function-reference/ and https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API. */
"use strict"; // Local: surface accidental global assignments instead of hiding interface bugs.
let study, selectedRollout, requestNumber = 0; // Ignore late responses after the user switches cases.
const el = id => document.getElementById(id); // Local: reuse a small DOM accessor for explicit element IDs.
const colors = ["#087d7c", "#d57542", "#5875b5", "#a35c93"]; // Local: stable contrasting colors identify comparable series.
const layout = title => ({title:{text:title,font:{size:16}},margin:{t:50,l:65,r:20,b:65},paper_bgcolor:"white",plot_bgcolor:"white",font:{family:"system-ui",color:"#182b39"},legend:{orientation:"h",y:-.25}}); // Local: consistent chart geometry keeps axes readable.
const draw = (id, traces, options) => Plotly.react(id, traces, options, {responsive:true,displaylogo:false}); // Global: a single plotting wrapper updates existing charts without creating duplicate canvases.
function empty(id, message) { draw(id, [], {...layout(""),xaxis:{visible:false},yaxis:{visible:false},annotations:[{text:message,showarrow:false,x:.5,y:.5,xref:"paper",yref:"paper"}]}); } // Global: missing measurements are explicit, never synthetic curves.
function options(id, values, label = value => value) { el(id).replaceChildren(...values.map(value => { const option=document.createElement("option"); option.value=value; option.textContent=label(value); return option; })); el(id).disabled=!values.length; } // Local: textContent avoids interpreting artifact labels as HTML.
function showErrors() { // Global: display full-test outcomes separately from diagnostic subsets.
  const rows=study.metrics.filter(row=>row.dataset===el("dataset").value && row.horizon===Number(el("horizon").value) && !row.intervention); // Local: retain the primary comparison's population.
  if (!rows.some(row=>Number.isFinite(row.nmse))) return empty("errors","No finite final-checkpoint measurements published yet."); // Local: never plot missing values as zero.
  draw("errors",[{x:rows.map(row=>row.run),y:rows.map(row=>row.nmse),mode:"markers",type:"scatter",marker:{size:10,color:colors[0]},name:"Measured NMSE"}],{...layout(`${el("horizon").value}-step autoregressive error`),yaxis:{title:{text:"Trajectory-averaged NMSE"},rangemode:"tozero"},xaxis:{tickangle:-50,automargin:true}}); // Local: zero baseline makes error magnitudes comparable.
} // Local: end the result-only display phase.
function showRun() { // Global: one selected experiment drives training, cost, and routing views.
  const name=el("run").value, rows=study.curves[name]||[], metric=el("curve").value; // Local: use the requested run without selecting by performance.
  const status=study.runs.find(row=>row.run===name); // Local: failed and pending runs remain selectable.
  el("run-status").textContent=status?`${status.status} · ${status.updates} completed updates · ${status.gpu_phase_seconds===null?"cost pending":(status.gpu_phase_seconds/3600).toFixed(3)+" GPU-phase hours"}`:"No experiment selected."; // Local: do not turn missing cost into zero training time.
  if(rows.length) draw("learning",[{x:rows.map(row=>row.step),y:rows.map(row=>row[metric]),mode:"lines",line:{color:colors[0]},name}],{...layout(`${name} · update means`),xaxis:{title:{text:"Optimizer updates"}},yaxis:{title:{text:metric},type:metric==="seconds"?"linear":"log"}}); else empty("learning","This experiment has no recorded training updates."); // Global: show all observed training intervals through fixed bins.
  const route=study.routing[name]; // Local: only actual diagnostic weights can appear.
  if(route) { const width=Math.max(...route.trace.map(row=>row.sources)); const z=route.trace.map(row=>Array.from({length:width},(_,index)=>row.weights[index]??null)); draw("routing",[{z,type:"heatmap",zmin:0,zmax:1,colorscale:"Viridis",colorbar:{title:{text:"Weight"}}}],{...layout(`${name} · step ${route.final_forecast_step}`),xaxis:{title:{text:"Available source index (0 = embedding)"}},yaxis:{title:{text:"Read site"},autorange:"reversed"}}); } else empty("routing","No routing trace for this experiment."); // Local: unavailable future sources stay blank.
} // Local: end the experiment inspection phase.
function showInterventions() { // Global: compare within-model interventions on matched trajectories only.
  const rows=study.interventions.filter(row=>row.horizon===12); // Local: show the diagnostic analogue of the primary horizon.
  if(!rows.length) return empty("interventions","Matched intervention results are pending."); // Local: no fabricated treatment effects.
  const traces=["uniform","shuffle"].map((kind,index)=>{const selected=rows.filter(row=>row.intervention===kind); return {x:selected.map(row=>`${row.run} / ${row.dataset==="rayleigh_benard_uniform"?"convection":"radiative"}`),y:selected.map(row=>row.ratio),name:kind,mode:"markers",marker:{size:9,color:colors[index]}};}); // Local: each marker remains an actual trained-model/dataset measurement.
  draw("interventions",traces,{...layout("12-step NMSE ratios"),yaxis:{title:{text:"Error ratio"},rangemode:"tozero"},xaxis:{tickangle:-35,automargin:true},shapes:[{type:"line",xref:"paper",x0:0,x1:1,y0:1,y1:1,line:{dash:"dot",color:"#777"}}]}); // Local: ratio one explicitly marks no change.
} // Local: end matched diagnostic rendering.
async function loadRollout() { // Global: fetch only the chosen actual forecast array.
  const request=++requestNumber;
  selectedRollout=null;
  for (const id of ["truth","prediction"]) empty(id,"Loading selected fields…");
  const item=study.rollouts.find(row=>row.name===el("rollout").value); // Local: URLs come from the generated allowlisted manifest.
  if(!item) { empty("truth","No saved evaluation fields yet."); empty("prediction","Predictions will appear after evaluation."); return; } // Local: handle the legitimate pre-results state.
  let fields;
  try {
    const response=await fetch(item.file);
    if(!response.ok) throw new Error(`Cannot load rollout (${response.status})`);
    fields=await response.json();
  } catch(error) {
    if(request!==requestNumber) return;
    for(const id of ["truth","prediction"]) empty(id,error.message);
    return;
  }
  if(request!==requestNumber) return;
  // Include all finite forecasts so overshoots stay visible. Compute limits once per case.
  let low=Infinity, high=-Infinity;
  for(const series of [fields.truth,fields.prediction]) for(const frame of series)
    for(const column of frame) for(const value of column) if(Number.isFinite(value)) {
      low=Math.min(low,value);
      high=Math.max(high,value);
    }
  if(!Number.isFinite(low)) {
    for(const id of ["truth","prediction"]) empty(id,"No finite field values.");
    return;
  }
  selectedRollout={...fields,low,high};
  showFields();
} // Local: end lazy field loading.
function showFields() { // The archive stores [x,y]. Plotly expects rows of y and columns of x.
  el("frame-label").textContent=el("frame").value; if(!selectedRollout) return; // Local: preserve a readable one-based frame label.
  const step=Number(el("frame").value)-1, {low,high}=selectedRollout;
  // Match the static comparison orientation. See https://plotly.com/javascript/reference/heatmap/
  for(const [id,title] of [["truth","Ground truth"],["prediction","Prediction"]]) {
    const frame=selectedRollout[id][step];
    const z=frame[0].map((_,y)=>frame.map(column=>column[y]));
    draw(id,[{z,type:"heatmap",zmin:low,zmax:high,colorscale:"Viridis",hoverongaps:false}],
      {...layout(`${title} · ${selectedRollout.field} · ${step+1}`),
       yaxis:{title:{text:"y grid index"},scaleanchor:"x",constrain:"domain"},
       xaxis:{title:{text:"x grid index"},constrain:"domain"}});
  }
} // Local: end field rendering.
function scoreTable(id, source, entries) { // Global: reuse measured aggregates while keeping full-test and diagnostic-subset tables separate.
  for (const [mode,label] of entries) { // Local: caller order identifies baseline, method, and controls explicitly.
    const rows=study.datasets.map(dataset=>(source||[]).find(row=>row.mode===mode && row.dataset===dataset && row.horizon===12)); // Local: use Python's saved reductions instead of recomputing statistics in the browser.
    const counts=rows.map(row=>row?`${row.n_finite}/${row.n_planned}`:"pending");
    const coverage=mode==="persistence"?"Deterministic":counts[0]===counts[1]?counts[0]:counts.join(" · ");
    const tr=document.createElement("tr"), values=[label,coverage,...rows.map(row=>Number.isFinite(row?.mean)?row.mean.toLocaleString("en-US",{maximumFractionDigits:5}):"undefined")];
    for (const value of values) { const td=document.createElement("td"); td.textContent=value; tr.append(td); } el(id).append(tr); // Local: artifact text remains inert HTML text.
  } // Local: finish the selected population's table.
} // Local: end shared score rendering.
function showInitialization() { // Global: descriptive zero-update comparisons never enter the original primary analysis.
  el("initialization-scores").replaceChildren(); // Local: changing dataset/horizon replaces rather than duplicates displayed rows.
  const order=["standard","block","full","uniform_block"]; // Local: show the no-Attention-Residuals baseline before the method and exploratory controls.
  const rows=(study.initialization_accuracy||[]).filter(row=>row.dataset===el("initialization-dataset").value && row.horizon===Number(el("initialization-horizon").value)).sort((a,b)=>order.indexOf(a.mode)-order.indexOf(b.mode)); // Local: all values come from the same generated CSV as the paper.
  for(const row of rows) { // Local: preserve exact architecture identity and matched seed denominators.
    const tr=document.createElement("tr"); // Local: artifact values are text, never executable HTML.
    const label={standard:"GPhyT without Attention Residuals",block:"Block Attention Residuals",full:"Full Attention Residuals",uniform_block:"Uniform Block (fixed averaging)"}[row.mode]||row.mode; // Local: baseline and control identities are explicit without requiring code names.
    for(const value of [label,`${row.n_finite_initial}/${row.n_planned_initial}`,`${row.n_finite_trained}/${row.n_planned_trained}`,row.mean_initial,row.mean_trained]) { const td=document.createElement("td"); td.textContent=typeof value==="number"?value.toLocaleString("en-US",{maximumSignificantDigits:6}):value??"undefined"; tr.append(td); } // Global: missing outcomes remain undefined instead of zero.
    el("initialization-scores").append(tr); // Local: each row compares the same initialized and trained architecture.
  } // Local: end the selected population's comparison table.
} // Local: end initialization control rendering.
function showAnimation(play=false) { // Global: animation and still modes use the same fixed measured case.
  const entry=(study.animations||[])[Number(el("animation-choice").value)]; if(!entry) return; // Local: unavailable media remains visibly unavailable.
  el("animation-image").src=play?entry.file:entry.poster; el("animation-image").hidden=false; el("animation-image").alt=`${entry.field}: ${entry.label}; matching ground truth and persistence`; // Local: switch source rather than simulate unmeasured intermediate forecasts.
  el("animation-toggle").disabled=false; el("animation-toggle").textContent=play?"Show frame 1":"Play 24 steps"; el("animation-toggle").setAttribute("aria-pressed",String(play)); // Local: users explicitly control motion, including with a keyboard.
  el("animation-caption").textContent=`${entry.field} · ${entry.label} · ${entry.frames} saved forecast steps · shared scale [${entry.vmin.toPrecision(4)}, ${entry.vmax.toPrecision(4)}] in training-standardized units. Magenta marks nonfinite values.`; // Global: scale and group identity remain visible beside every clip.
} // Local: end the saved animation display.
function canInterpret(snapshot) {
  // The text describes a specific completed release. Never carry it over to partial or reversed results.
  if (!snapshot.archive_note || snapshot.primary?.status!=="complete" || !(snapshot.primary.improvement>0)
      || snapshot.primary.n_pairs!==6 || snapshot.runs?.length!==18 || !Array.isArray(snapshot.accuracy)) return false;
  const expected={standard:6,block:6,full:3,uniform_block:3};
  const completed=new Set(snapshot.runs.filter(r=>r.status==="complete").map(r=>r.run));
  for (const [mode,count] of Object.entries(expected)) {
    for (let seed=0;seed<count;seed++) if (!completed.has(mode+"_seed"+seed)) return false;
  }
  for (const dataset of ["rayleigh_benard_uniform","turbulent_radiative_layer_2D"]) {
    const rows=snapshot.accuracy.filter(r=>r.dataset===dataset && r.horizon===12);
    if (rows.length!==5) return false;
    for (const [mode,count] of Object.entries({...expected,persistence:1})) {
      const row=rows.find(r=>r.mode===mode);
      if (row?.n_planned!==count || row.n_finite!==count || !Number.isFinite(row.mean)) return false;
    }
    if (dataset==="rayleigh_benard_uniform") {
      const persistence=rows.find(r=>r.mode==="persistence").mean;
      if (rows.some(r=>r.mode!=="persistence" && r.mean<=persistence)) return false;
    }
  }
  return true;
}
async function initialize() { // Global: load the published evidence before presenting any numerical claim.
  const response=await fetch("data/study.json"); if(!response.ok) throw new Error(`Cannot load study (${response.status})`); study=await response.json(); // Local: explicit HTTP checks distinguish missing deployment data.
  const highlight=study.radiative_highlight; // Global: the paper and viewer consume one evidence-checked descriptive headline.
  options("animation-choice",(study.animations||[]).map((_,index)=>index),index=>study.animations[index].field+" / "+study.animations[index].label); // Local: inventory order is fixed, with the radiative trained comparison first.
  el("animation-choice").addEventListener("change",()=>showAnimation(false)); el("animation-toggle").addEventListener("click",()=>showAnimation(el("animation-toggle").getAttribute("aria-pressed")!=="true")); showAnimation(); // Global: new selections begin still and require explicit playback.
  if(highlight) { el("radiative-title").textContent=highlight.title; el("radiative-summary").textContent=highlight.summary; el("radiative-scope").textContent=highlight.scope; document.title="Block Attention Residuals: lowest tested radiative-flow error · GPhyT"; } else el("radiative-summary").textContent="A lowest-error radiative-flow claim requires complete finite scores for every planned comparator."; // Local: missing or unfavorable evidence cannot retain a hard-coded positive result.
  const completed=study.runs.filter(row=>row.status==="complete").length; // Local: a launched process is not a completed experiment.
  el("status").textContent=`${completed} / 18 planned training runs complete. ${study.primary.status==="complete"?"Primary analysis available.":"Confirmatory results pending or undefined; no improvement is established."}`; // Global: availability and claims remain aligned.
  el("budget").textContent=`Recorded GPU time: ${study.gpu_hours.toFixed(3)} / 24 hours.`; el("updated").textContent=`Published snapshot: ${study.updated}. This public page is a saved snapshot, not a live training monitor.`; // Local: disclose staleness explicitly.
  const p=study.primary;
  el("effect").textContent=p.status==="complete"?
    `Estimated change for Block versus standard GPhyT is ${(100*Math.abs(p.improvement)).toFixed(2)}% ${p.improvement>=0?"lower":"higher"} error (95% CI for reduction [${p.improvement_ci95.map(v=>(100*v).toFixed(2)).join(", ")}]%, exact paired p=${p.permutation_p.toFixed(5)}, ${p.n_pairs} pairs).`:
    "The primary effect and confidence interval require all six finite paired endpoints.";
  el("interpretation").hidden=!canInterpret(study);
  el("archive-note").textContent=study.archive_note||"";
  scoreTable("baseline",study.accuracy,[["standard","GPhyT without Attention Residuals · trained baseline"],["block","Block Attention Residuals · tested method"],["full","Full Attention Residuals · exploratory"],["uniform_block","Uniform Block · trained averaging control"],["persistence","Persistence · parameter-free baseline"]]); // Global: all trained variants share the full test population; only six primary pairs support the preregistered two-dataset inference.
  scoreTable("control-scores",study.intervention_accuracy,[["block","Block · original on matched subset"],["block_uniform","Block · uniform routing intervention"],["block_shuffle","Block · shuffled routing (random control)"]]); // Global: interventions compare the same trained weights and same smaller population.
  if(study.comparison_image) { el("comparison-image").src=study.comparison_image; el("comparison").hidden=false; } // Global: show the all-model example only when the exporter has actual measured fields.
  if(study.control_image) { el("control-image").src=study.control_image; el("control-comparison").hidden=false; } // Global: random-control visuals are actual saved intervention forecasts.
  options("initialization-dataset",study.datasets); // Local: initialized evaluations use the same two official test populations.
  el("initialization-dataset").addEventListener("change",showInitialization); el("initialization-horizon").addEventListener("change",showInitialization); showInitialization(); // Global: user filtering cannot alter the saved reduction.
  for(const entry of study.initialization_images||[]) { const img=document.createElement("img"); img.src=entry.file; img.alt=`Ground truth, persistence, initialized and trained ${entry.mode}, matching convection and radiative cases`; el("initialization-images").append(img); } // Local: use the same scientifically checked static field panels as the paper.
  options("dataset",study.datasets); options("run",study.runs.map(row=>row.run)); options("rollout",study.rollouts.map(row=>row.name)); // Local: only actually planned/exported identifiers enter controls.
  for(const row of study.runs) { const tr=document.createElement("tr"); for(const value of [row.run,row.status,row.updates,row.gpu_phase_seconds===null?"pending":(row.gpu_phase_seconds/3600).toFixed(3)]) { const td=document.createElement("td"); td.textContent=value; tr.append(td); } el("runs").append(tr); } // Global: every planned seed remains visible, including failures.
  const traces=[.05,.1,.2].map((effect,index)=>{const rows=study.power.filter(row=>row.reduction===effect); return {x:rows.map(row=>row.seed_log_sd),y:rows.map(row=>row.sign_flip_power),mode:"lines+markers",name:`${100*effect}% assumed improvement`,line:{color:colors[index]}};}); // Local: prospective power curves retain their explicit effect assumptions.
  draw("power-chart",traces,{...layout("Simulated exact-test power"),xaxis:{title:{text:"Assumed SD of seed log-error ratio"}},yaxis:{title:{text:"Rejection probability"},range:[0,1]}}); // Global: probability axes use the full natural range.
  el("dataset").addEventListener("change",showErrors); el("horizon").addEventListener("change",showErrors); el("run").addEventListener("change",showRun); el("curve").addEventListener("change",showRun); // Local: native inputs update only their relevant charts.
  el("rollout").addEventListener("change",()=>loadRollout().catch(fail)); el("frame").addEventListener("input",showFields); // Local: errors from asynchronous field loads are visible.
  showErrors(); showRun(); showInterventions(); await loadRollout(); // Local: initial charts reflect the same selected controls.
} // Local: end the single initialization entry point.
function fail(error) { el("status").textContent=`Viewer could not load a published artifact: ${error.message}`; console.error(error); } // Global: failures cannot masquerade as zero error or successful loading.
initialize().catch(fail); // Global: run one explicit evidence-loading pipeline.
