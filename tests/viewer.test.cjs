// Exercise the published viewer with small synthetic arrays, no browser or model.
// https://nodejs.org/api/test.html and https://nodejs.org/api/vm.html
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

function viewer() {
  // Capture exactly what goes to Plotly and delay fetch responses until the test releases them.
  const charts = {}, nodes = {}, pending = {};
  const getElementById = id => nodes[id] ??= {value:"1", children:[], append(item){this.children.push(item);}};
  const context = vm.createContext({
    document:{getElementById, createElement:()=>({children:[], append(item){this.children.push(item);}})},
    Plotly:{react:(id,data,layout) => { charts[id]={data,layout}; }},
    fetch:url => new Promise(resolve => { pending[url]=data => resolve({ok:true,json:async()=>data}); })
  });
  vm.runInContext(fs.readFileSync(path.resolve(__dirname,"../site/app.js"),"utf8"),context);
  vm.runInContext('study={datasets:["a","b"],rollouts:[{name:"A",file:"a"},{name:"B",file:"b"}]}',context);
  return {context,charts,pending,get:getElementById};
}

test("the interpretation disappears on missing, incomplete or adverse results",()=>{
  const {context}=viewer();
  const s=JSON.parse(fs.readFileSync(path.resolve(__dirname,"../site/data/study.json"),"utf8"));
  assert.equal(context.canInterpret(s),true);
  assert.equal(context.canInterpret({...s,runs:s.runs.slice(1)}),false);
  assert.equal(context.canInterpret({...s,runs:s.runs.map(()=>s.runs[0])}),false);
  assert.equal(context.canInterpret({...s,accuracy:s.accuracy.map(x=>({...x,n_finite:0,n_planned:0}))}),false);
  assert.equal(context.canInterpret({...s,primary:{...s.primary,improvement:-.1}}),false);
  assert.equal(context.canInterpret({...s,accuracy:s.accuracy.map(x=>x.mode==="block"?{...x,mean:null}:x)}),false);
  assert.equal(context.canInterpret({...s,accuracy:s.accuracy.map(x=>x.mode==="persistence"?{...x,mean:1e9}:x)}),false);
});

test("rollout limits include predictions at every step and axes match the static figures", async()=>{
  const {context,charts,pending,get}=viewer();
  get("rollout").value="A";
  const request=context.loadRollout();
  pending.a({truth:[[[1,2],[3,4]],[[1,2],[3,4]]],prediction:[[[1,null],[3,4]],[[9,8],[-1,6]]]});
  await request;
  for(const name of ["truth","prediction"]) {
    const trace=charts[name].data[0];
    assert.equal(trace.zmin,-1);
    assert.equal(trace.zmax,9);
    assert.notEqual(charts[name].layout.yaxis.autorange,"reversed");
  }
  assert.equal(charts.truth.data[0].z[0][1],3);
  assert.equal(charts.prediction.data[0].z[1][0],null);
});

test("a slow previous request cannot replace the selected case",async()=>{
  const {context,charts,pending,get}=viewer();
  get("rollout").value="A";
  const old=context.loadRollout();
  get("rollout").value="B";
  const current=context.loadRollout();
  pending.b({truth:[[[3]]],prediction:[[[4]]]});
  await current;
  pending.a({truth:[[[1]]],prediction:[[[2]]]});
  await old;
  assert.equal(charts.prediction.data[0].z[0][0],4);
});

test("mixed dataset coverage stays visible and persistence has no seed count",()=>{
  const {context,get}=viewer();
  const scores=["a","b"].flatMap(dataset=>[
    {dataset,mode:"block",horizon:12,n_finite:dataset==="a"?6:5,n_planned:6,mean:dataset==="a"?2:null},
    {dataset,mode:"persistence",horizon:12,n_finite:1,n_planned:1,mean:1}
  ]);
  context.scoreTable("rows",scores,[["block","Block"],["persistence","Persistence"]]);
  const [block,persistence]=get("rows").children;
  assert.match(block.children[1].textContent,/6\/6.*5\/6/);
  assert.doesNotMatch(persistence.children[1].textContent,/1\/1/);
});
