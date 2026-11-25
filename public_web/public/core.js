/* Historical research only. All uploaded inputs are processed locally. */
const DAY = 86400000, HOUR = 3600000;
const nyDate = new Intl.DateTimeFormat('en-CA',{timeZone:'America/New_York',year:'numeric',month:'2-digit',day:'2-digit'});
const mean = a => a.reduce((s,x)=>s+x,0)/a.length;
const sigmoid = x => 1/(1+Math.exp(-Math.max(-40,Math.min(40,x))));
const unique = x => [...new Set(x)];
const iso = t => new Date(t).toISOString();
const dateKey = t => {const p=nyDate.formatToParts(t);return ['year','month','day'].map(k=>p.find(x=>x.type===k).value).join('-')};
export const defaults={capital:10000,edge:.05,cost:.01,tradeFraction:.005,maxOpen:.05,maxExpiry:.03,labelDelay:48};

export function parseCSV(text){
  let table=[],row=[],value='',quoted=false;
  for(let i=0;i<text.length;i++){
    let c=text[i];
    if(quoted){if(c==='"'&&text[i+1]==='"'){value+='"';i++;}else if(c==='"')quoted=false;else value+=c;}
    else if(c==='"'&&!value)quoted=true;
    else if(c===','){row.push(value);value='';}
    else if(c==='\n'){row.push(value.replace(/\r$/,''));if(row.some(x=>x!==''))table.push(row);row=[];value='';}
    else value+=c;
  }
  if(quoted)throw Error('Unclosed CSV quote');
  if(value||row.length){row.push(value.replace(/\r$/,''));table.push(row);}
  if(table.length<2)throw Error('CSV needs a header and data rows');
  const head=table.shift().map((c,i)=>i===0?c.replace(/^\uFEFF/,'').trim():c.trim());
  for(const k of ['market_id','prediction_timestamp','settlement_datetime','market_yes_price','outcome_yes'])if(!head.includes(k))throw Error('Missing required field: '+k);
  if(table.length>100000)throw Error('Maximum 100,000 rows');
  return table.filter(r=>r.length===head.length).map(r=>Object.fromEntries(head.map((k,i)=>[k,r[i]])));
}

function prepare(rows,delay){
  const d=[];for(const r of rows){if(String(r.api_err||'').toLowerCase()==='true'||String(r.api_err)==='1')continue;
    const a=Date.parse(r.prediction_timestamp),b=Date.parse(r.settlement_datetime),p=Number(r.market_yes_price),y=Number(r.outcome_yes),id=String(r.market_id??'');
    if(!id||!String(r.market_yes_price??'').trim()||!String(r.outcome_yes??'').trim()||!Number.isFinite(a)||!Number.isFinite(b)||p<.001||p>.999||![0,1].includes(y)||(b-a)/HOUR<23||(b-a)/HOUR>25)continue;
    d.push({id,a,b,s:dateKey(b),l:b+delay*HOUR,p,y,x:Math.log(p/(1-p))});
  }
  d.sort((a,b)=>a.a-b.a||a.id.localeCompare(b.id,'en',{numeric:false}));const seen=new Set();return d.filter(r=>{if(seen.has(r.id))return false;seen.add(r.id);return true});
}

function fit(train){
  // StandardScaler (population SD) and ridge logistic C=.5; Newton solver of
  // sum binary log-loss + beta^2/(2*C), unpenalized intercept.
  const m=mean(train.map(r=>r.x)),sd=Math.sqrt(mean(train.map(r=>(r.x-m)**2)))||1;
  let w=0,b=0;for(let it=0;it<100;it++){
    let g0=0,g1=2*w,h00=0,h01=0,h11=2;
    for(const r of train){const x=(r.x-m)/sd,p=sigmoid(b+w*x),q=p*(1-p);g0+=p-r.y;g1+=(p-r.y)*x;h00+=q;h01+=q*x;h11+=q*x*x;}
    const det=h00*h11-h01*h01;if(det<1e-12)break;const db=(h11*g0-h01*g1)/det,dw=(h00*g1-h01*g0)/det;b-=db;w-=dw;if(Math.max(Math.abs(db),Math.abs(dw))<1e-10)break;
  }return r=>sigmoid(b+w*(r.x-m)/sd);
}

function replay(rows,probs,cfg){
  const pending=new Map(),events=[],trades=[];let cash=cfg.capital;const by=new Map();
  rows.forEach((r,i)=>{if(!by.has(r.a))by.set(r.a,[]);by.get(r.a).push({...r,phat:probs[i]})});
  const times=unique(rows.flatMap(r=>[r.a,r.l])).sort((a,b)=>a-b);
  for(const t of times){
    for(const [id,v] of pending){if(v.resolved_at<=t){const win=v.outcome_yes===Number(v.side==='YES'),payout=win?v.shares:0;cash+=payout;trades.push({...v,payout,pnl:payout-v.cost,win,opened_at:iso(v.opened_at),resolved_at:iso(v.resolved_at)});pending.delete(id);}}
    for(const r of (by.get(t)||[]).sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)){
      if(pending.has(r.id))continue;const locked=[...pending.values()].reduce((s,x)=>s+x.cost,0),equity=cash+locked;
      const candidates=[['YES',r.phat,r.p],['NO',1-r.phat,1-r.p]].map(([side,prob,ask])=>({side,unit:ask+cfg.cost,edge:prob-ask-cfg.cost})).filter(x=>x.unit>0&&x.unit<1&&x.edge>=cfg.edge).sort((a,b)=>b.edge-a.edge||b.side.localeCompare(a.side));
      if(!candidates.length)continue;const f=candidates[0];const same=[...pending.values()].filter(p=>p.settlement_date===r.s).reduce((s,p)=>s+p.cost,0);
      const budget=Math.max(0,Math.min(cash,equity*cfg.maxOpen-locked,equity*cfg.maxExpiry-same));const shares=Math.min(equity*cfg.tradeFraction/f.unit,budget/f.unit);if(shares<.01)continue;const cost=shares*f.unit;cash-=cost;
      pending.set(r.id,{market_id:r.id,side:f.side,net_edge:f.edge,unit_cost:f.unit,quote_quality:'HISTORICAL_PRICE_PROXY',opened_at:t,resolved_at:r.l,settlement_date:r.s,shares,cost,probability:r.phat,outcome_yes:r.y});
    }
    const locked=[...pending.values()].reduce((s,p)=>s+p.cost,0);events.push({t,cash,locked,equity:cash+locked});
  }
  const byDay=new Map(events.map(x=>[Math.floor(x.t/DAY)*DAY,x.equity]));let equity=cfg.capital,prev=equity,peak=equity,daily=[];
  for(let t=Math.floor(times[0]/DAY)*DAY;t<=Math.floor(times.at(-1)/DAY)*DAY;t+=DAY){equity=byDay.get(t)??equity;peak=Math.max(peak,equity);daily.push({timestamp:iso(t),equity,return:equity/prev-1,drawdown:equity/peak-1});prev=equity;}
  const ret=daily.map(x=>x.return),avg=mean(ret),sd=ret.length>1?Math.sqrt(ret.reduce((s,x)=>s+(x-avg)**2,0)/(ret.length-1)):0,down=Math.sqrt(mean(ret.map(x=>Math.min(x,0)**2)));
  const profit=trades.filter(x=>x.pnl>0).reduce((s,x)=>s+x.pnl,0),loss=-trades.filter(x=>x.pnl<0).reduce((s,x)=>s+x.pnl,0);
  const stat={starting_capital:cfg.capital,ending_equity:equity,pnl:equity-cfg.capital,portfolio_roi_pct:100*(equity/cfg.capital-1),realized_mdd_pct:-100*Math.min(...daily.map(x=>x.drawdown)),sharpe_daily_365:sd>0?avg/sd*Math.sqrt(365):null,sortino_daily_365:down>0?avg/down*Math.sqrt(365):null,profit_factor:loss>0?profit/loss:null,win_rate_pct:trades.length?100*mean(trades.map(x=>Number(x.win))):null,n_trades:trades.length,calendar_days:daily.length,deployed_capital:trades.reduce((s,x)=>s+x.cost,0)};
  return {stat,daily,trades};
}

function scores(rows,probs){
  const brier=mean(rows.map((r,i)=>(r.y-probs[i])**2)),base=mean(rows.map(r=>(r.y-r.p)**2));
  return {brier,brier_skill_pct:base?100*(1-brier/base):null,log_loss:mean(rows.map((r,i)=>{let p=Math.min(1-1e-6,Math.max(1e-6,probs[i]));return -r.y*Math.log(p)-(1-r.y)*Math.log(1-p)})),accuracy_pct:100*mean(rows.map((r,i)=>Number((probs[i]>=.5)===Boolean(r.y))))};
}

export function backtest(raw,cfg=defaults,synthetic=false){
  const d=prepare(raw,cfg.labelDelay),days=unique(d.map(r=>r.s)).sort();if(days.length<15)throw Error('Need at least 15 distinct settlement dates.');
  const split=days[Math.floor(.7*days.length)],test=d.filter(r=>r.s>=split),cut=Math.min(...test.map(x=>x.a)),train=d.filter(r=>r.s<split&&r.l<cut);
  if(!train.length||unique(train.map(r=>r.y)).length<2)throw Error('Insufficient already-resolved training data.');
  const model=fit(train),p=test.map(model),name='Price-only logistic recalibration (NOT v3 RF)',base=mean(train.map(r=>r.y));
  const results={},strategies=[[name,p],['Polymarket price',test.map(r=>r.p)],['Historical base rate',test.map(()=>base)]];
  let primary;for(const [k,ps] of strategies){const r=replay(test,ps,cfg);results[k]={...r.stat,...scores(test,ps)};if(k===name)primary=r;}
  const cost_sensitivity=[0,.005,.01,.02,.03,.05].map(cost=>{const r=replay(test,p,{...cfg,cost});return {cost_per_share:cost,roi_pct:r.stat.portfolio_roi_pct,n_trades:r.stat.n_trades}});
  return {quality:synthetic?'SYNTHETIC DEMO — NOT MARKET DATA':'CACHE_PROVISIONAL — BROWSER REPLAY',model_name:name,columns:['market_logit'],cutoff:iso(cut),train_rows:train.length,train_dates:unique(train.map(r=>r.s)).length,test_rows:test.length,test_dates:unique(test.map(r=>r.s)).length,results,daily:primary.daily,trades:primary.trades,cost_sensitivity,parameters:cfg,input_rows:raw.length,accepted_rows:d.length};
}

export function demo(){
  let state=3360;const rand=()=>((state=(state*1664525+1013904223)>>>0)/4294967296),rows=[];
  // Deliberately artificial change in calibration illustrates regime risk.
  for(let day=0;day<110;day++){const expiry=Date.UTC(2025,1,1+day,21),z=rand(),shift=day<77?.45:-.25;for(let j=0;j<7;j++){const p=.14+j*.12;rows.push({market_id:`DEMO-${day}-${j}`,prediction_timestamp:iso(expiry-DAY),settlement_datetime:iso(expiry),market_yes_price:p,outcome_yes:z<Math.min(.98,Math.max(.02,p+(p-.5)*shift))?1:0,api_err:false});}}
  return rows;
}
