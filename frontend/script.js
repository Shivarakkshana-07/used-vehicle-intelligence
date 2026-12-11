const API_BASE = (window.API_BASE_URL || "https://used-vehicle-intelligence.onrender.com").replace(/\/$/, "");
const money = n => Number.isFinite(Number(n)) ? new Intl.NumberFormat("en-IN",{style:"currency",currency:"INR",maximumFractionDigits:0}).format(Number(n)) : "—";
const number = n => Number.isFinite(Number(n)) ? new Intl.NumberFormat("en-IN",{maximumFractionDigits:0}).format(Number(n)) : "—";
const el = id => document.getElementById(id);

async function api(path, options={}) {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {"Content-Type":"application/json", ...(options.headers || {})}
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`API ${response.status}: ${body.slice(0,220)}`);
  }
  return response.json();
}
function showBarChart(targetId, rows, labelKey, valueKey, limit=10) {
  const target=el(targetId);
  if(!Array.isArray(rows)||!rows.length){target.innerHTML='<p class="muted">No chart data returned by the API.</p>';return;}
  const items=rows.slice(0,limit), max=Math.max(...items.map(x=>Number(x[valueKey])||0),1);
  target.innerHTML=items.map(item=>{
    const value=Number(item[valueKey])||0, pct=Math.max(2,value/max*100);
    return `<div class="bar-row"><span class="bar-label" title="${String(item[labelKey]??"")}">${String(item[labelKey]??"")}</span><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div><strong class="bar-value">${money(value)}</strong></div>`;
  }).join("");
}
function showAgeChart(rows){
  const target=el("ageChart");
  if(!Array.isArray(rows)||!rows.length){target.innerHTML='<p class="muted">No age data returned by the API.</p>';return;}
  const max=Math.max(...rows.map(x=>Number(x.average_price)||0),1);
  target.innerHTML=rows.map(x=>`<div class="age-column" title="Age ${x.age}: ${money(x.average_price)}"><i style="height:${Math.max(3,(Number(x.average_price)||0)/max*100)}%"></i><small>${x.age}</small></div>`).join("");
}
async function loadHealth(){
  try{const data=await api("/health");el("healthDot").classList.add("online");el("healthText").textContent=`API connected · ${data.model||"Model ready"}`; if(el("healthDotTop")) el("healthDotTop").classList.add("online"); if(el("topStatusText")) el("topStatusText").textContent="API connected";}
  catch(e){el("healthText").textContent="API unavailable";el("healthDot").classList.remove("online"); if(el("healthDotTop")) el("healthDotTop").classList.remove("online"); if(el("topStatusText")) el("topStatusText").textContent="API unavailable";}
}
async function loadDashboard(){
  try{
    const d=await api("/dashboard");
    el("totalListings").textContent=number(d.total_listings);
    el("averagePrice").textContent=money(d.average_price);
    el("medianPrice").textContent=money(d.median_price);
    el("averageKm").textContent=number(d.average_km_driven)+" km";
    showBarChart("brandChart",d.brand_comparison,"brand","average_price",10);
    showBarChart("fuelChart",d.fuel_comparison,"fuel","average_price",10);
    showBarChart("transmissionChart",d.transmission_comparison,"transmission","average_price",10);
    showBarChart("distanceChart",d.driven_distance_comparison,"distance","average_price",10);
    showAgeChart(d.age_trend);
    el("dataStatus").textContent="Live dataset response";
  }catch(e){el("dataStatus").textContent="Dashboard data unavailable";["brandChart","fuelChart","transmissionChart","distanceChart","ageChart"].forEach(id=>el(id).innerHTML='<p class="muted">Could not load chart data. Refresh to retry.</p>');}
}
async function loadMetrics(){
  try{
    const d=await api("/metrics"), m=d.metrics||{};
    el("mae").textContent=money(m.MAE);el("rmse").textContent=money(m.RMSE);
    el("r2").textContent=Number.isFinite(Number(m.R2))?Number(m.R2).toFixed(4):"—";
    el("testRecords").textContent=number(d.testing_records);
    el("trainRecords").textContent=`Training records: ${number(d.training_records)}`;
    const comparison=d.model_comparison||{};
    const entries=Object.entries(comparison);
    el("modelComparison").innerHTML=entries.length?entries.map(([name,v])=>`<div class="model-row"><div><strong>${name}</strong><small>MAE ${money(v.MAE)} · RMSE ${money(v.RMSE)}</small></div><strong>R² ${Number(v.R2).toFixed(4)}</strong></div>`).join(""):'<p class="muted">No model comparison returned.</p>';
  }catch(e){el("modelComparison").innerHTML='<p class="muted">Model metrics could not be loaded.</p>';}
}
function escapeHTML(value){
  return String(value ?? "").replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;", "'":"&#39;"}[ch]));
}
function featureLabel(value){
  const labels={max_power:"Maximum power",fuel:"Fuel type",year:"Manufacturing year",km_driven:"Kilometres driven",mileage:"Mileage",engine:"Engine capacity",brand:"Brand",seller_type:"Seller type",transmission:"Transmission",owner:"Ownership",seats:"Number of seats"};
  return labels[value] || String(value ?? "Feature").replaceAll("_"," ").replace(/\b\w/g,c=>c.toUpperCase());
}
function renderPrediction(d){
  const r=d.price_range||{}, explanations=Array.isArray(d.explanations)?d.explanations:[];
  const sorted=[...explanations].sort((a,b)=>Math.abs(Number(b.impact)||0)-Math.abs(Number(a.impact)||0));
  const maxImpact=Math.max(1,...sorted.map(x=>Math.abs(Number(x.impact)||0)));
  const featureRows=sorted.map(x=>{
    const impact=Number(x.impact)||0, direction=String(x.direction||"neutral").toLowerCase();
    const neutral=direction==="neutral" || impact===0;
    const positive=direction==="increases";
    const width=neutral?0:Math.max(2,Math.abs(impact)/maxImpact*100);
    const directionText=neutral?"No measured change":positive?"Increases estimate":"Decreases estimate";
    const sign=neutral?"":positive?"+":"−";
    const tone=neutral?"neutral":positive?"positive":"negative";
    return `<div class="xai-row">
      <div class="xai-row-top"><div class="xai-feature"><strong>${escapeHTML(featureLabel(x.feature))}</strong><small>Input: ${escapeHTML(x.value)}</small></div>
      <div class="xai-impact ${tone}"><strong>${sign}${money(Math.abs(impact))}</strong><small>${directionText}</small></div></div>
      <div class="xai-track"><span class="xai-fill ${tone}" style="width:${width}%"></span></div>
    </div>`;
  }).join("");
  const method=escapeHTML(d.explanation_method||"Local feature analysis");
  el("predictionResult").innerHTML=`<div class="result-content">
    <p class="eyebrow">ESTIMATED RESALE VALUE</p>
    <div class="result-price">${money(d.predicted_price)}</div>
    <div class="range">Indicative range: ${money(r.lower)} – ${money(r.upper)}</div>
    <div class="result-meta"><span class="pill">${escapeHTML(d.model||"ML model")}</span><span class="pill">${escapeHTML(d.currency||"INR")}</span></div>
    <section class="xai-panel" aria-label="Explainable AI feature influence">
      <div class="xai-heading"><div><p class="eyebrow">MODEL INTERPRETABILITY</p><h3>Why this price?</h3></div><span class="xai-count">${explanations.length} features analysed</span></div>
      <p class="xai-intro">The model's estimate is compared with local reference profiles. The values below show how changing each feature in that analysis affected the model output.</p>
      <div class="xai-legend"><span><i class="legend-dot positive-dot"></i>Increases estimate</span><span><i class="legend-dot negative-dot"></i>Decreases estimate</span><span><i class="legend-dot neutral-dot"></i>Neutral</span></div>
      ${featureRows || '<p class="form-note">The API did not return feature explanation data for this prediction.</p>'}
      <div class="xai-method"><strong>Explanation method</strong><span>${method}</span></div>
      <p class="xai-disclaimer">These are local feature-ablation differences, not causal effects. They should not be added together as an exact breakdown of the predicted price. The estimated price range is indicative, not a guaranteed sale price.</p>
    </section>
  </div>`;
}
el("predictionForm").addEventListener("submit",async event=>{
  event.preventDefault();
  const form=event.currentTarget, data=new FormData(form), payload={
    brand:String(data.get("brand")).trim().toLowerCase(),
    year:Number(data.get("year")),km_driven:Number(data.get("km_driven")),
    fuel:String(data.get("fuel")),seller_type:String(data.get("seller_type")),
    transmission:String(data.get("transmission")),owner:String(data.get("owner")),
    mileage:Number(data.get("mileage")),engine:Number(data.get("engine")),
    max_power:Number(data.get("max_power")),seats:Number(data.get("seats"))
  };
  const button=el("predictButton");button.disabled=true;button.textContent="Calculating…";el("predictionError").textContent="";
  try{const result=await api("/predict",{method:"POST",body:JSON.stringify(payload)});if(!result.success)throw new Error("The API did not return a successful prediction.");renderPrediction(result);}
  catch(e){el("predictionError").textContent=`Prediction failed: ${e.message}. Check the entered details and try again.`;}
  finally{button.disabled=false;button.innerHTML='Calculate estimated price <span>→</span>';}
});
loadHealth();loadDashboard();loadMetrics();


// Sidebar page navigation: show one workspace section at a time.
const pageNames = {dashboard:"Dashboard", predict:"Price Prediction", market:"Market Insights", model:"Model Performance"};
function showPage(name) {
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p.id === `page-${name}`));
  document.querySelectorAll(".nav-item").forEach(b => b.classList.toggle("active", b.dataset.page === name));
  const title = document.getElementById("pageTitle");
  if (title) title.textContent = pageNames[name] || "Dashboard";
  window.scrollTo({top:0, behavior:"smooth"});
}
document.querySelectorAll(".nav-item").forEach(button => button.addEventListener("click", () => showPage(button.dataset.page)));
document.querySelectorAll("[data-go]").forEach(button => button.addEventListener("click", () => showPage(button.dataset.go)));
