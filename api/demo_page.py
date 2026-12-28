"""Single-page demo UI served at "/" (plain HTML + fetch, no extra dependencies)."""

DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thyroid ML System · Demo</title>
<style>
  :root { --ink:#1d2433; --muted:#3f4a5f; --line:#dfe3ea; --accent:#2457d6; --bg:#f6f7fa; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; color:var(--ink); background:var(--bg); }
  main { max-width: 980px; margin: 0 auto; padding: 32px 20px 60px; }
  h1 { font-size: 26px; margin: 0 0 4px; }
  .sub { color: var(--muted); margin: 0 0 8px; }
  .note { font-size: 13px; color: #8a4b00; background:#fff4e5; border:1px solid #ffd9a8; padding:8px 12px; border-radius:8px; margin: 12px 0 24px; }
  .grid { display:grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  .privacy { font-size:13px; background:#eef6ff; border:1px solid #b9d4ff; padding:10px 12px; border-radius:8px; margin:0 0 20px; }
  .hint { font-size:12px; color:var(--muted); margin-top:8px; }
  .checkrow { flex-direction:row !important; align-items:center; gap:8px; color:var(--ink); font-size:14px; margin-top:12px; }
  .checkrow input { width:20px; height:20px; flex:0 0 auto; }
  :focus-visible { outline:3px solid #f2b705; outline-offset:2px; }
  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; } th,td { border:1px solid var(--line); padding:6px; text-align:left; }
  #imgPreview { max-width:100%; max-height:320px; display:none; margin-top:10px; border-radius:8px; }
  .secondary { background:#eef2fb; color:var(--accent); }
  @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } .fields { grid-template-columns: repeat(2,1fr); } main{padding:20px 14px 44px} } @media (max-width:520px){.fields,.checks{grid-template-columns:1fr} .presets{flex-wrap:wrap}}
  section { background:#fff; border:1px solid var(--line); border-radius:12px; padding:20px; }
  h2 { font-size: 17px; margin: 0 0 14px; }
  .fields { display:grid; grid-template-columns: repeat(3, 1fr); gap: 10px 12px; }
  label { display:flex; flex-direction:column; font-size:12px; color:var(--muted); gap:3px; }
  input, select { font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px; color:var(--ink); }
  .checks { display:grid; grid-template-columns: repeat(2, 1fr); gap: 4px 12px; margin-top: 12px; font-size:13px; }
  .checks label { flex-direction:row; align-items:center; gap:6px; color:var(--ink); font-size:13px; }
  button { margin-top: 16px; width:100%; padding:10px; font:inherit; font-weight:600; color:#fff; background:var(--accent); border:0; border-radius:8px; cursor:pointer; }
  button:disabled { opacity:.6; cursor:wait; }
  .result { margin-top: 14px; padding: 12px; border-radius: 8px; background: var(--bg); min-height: 48px; font-size:14px; }
  .big { font-size: 20px; font-weight: 700; }
  .bar { height: 8px; background: var(--line); border-radius: 4px; overflow: hidden; margin-top: 6px; }
  .bar > div { height: 100%; background: var(--accent); }
  .presets { display:flex; gap:8px; margin-bottom:12px; }
  .presets button { margin:0; width:auto; padding:5px 10px; font-size:12px; background:#eef2fb; color:var(--accent); }
  footer { margin-top: 24px; font-size: 13px; color: var(--muted); }
  a { color: var(--accent); }
</style>
</head>
<body>
<main>
  <h1>Thyroid ML System</h1>
  <div id="banner" style="display:none;background:#fff4d6;border:1px solid #f0d58c;border-radius:8px;padding:8px 12px;margin:8px 0"></div>
  <p class="sub">Hypothyroidism risk from lab values (scikit-learn / XGBoost pipelines) and benign vs malignant
  classification of thyroid images (EfficientNet-B0), served with FastAPI.</p>
  <div class="note">Portfolio research demo. Not a medical device and not for clinical decisions.</div>
  <div class="privacy"><strong>Privacy:</strong> use synthetic/demo data only — do not enter real patient data. Uploaded images and CSVs are processed in memory and are not saved by the app. Prediction logs record model, outcome and score, but not lab values, image contents, CSV rows, names or identifiers. Operational logs may remain on the hosting instance until restart/redeploy; there is no user account or deletion control in this demo.</div>

  <div class="grid">
    <section>
      <h2>Clinical data → hypothyroidism model score</h2><p class="hint">Model score at a 0.50 threshold; not a diagnosis or calibrated personal risk. Typical reference intervals vary by laboratory/assay, so check units before scoring.</p>
      <div class="presets">
        <button type="button" onclick="preset('normal')">Example: normal labs</button>
        <button type="button" onclick="preset('hypo')">Example: hypothyroid labs</button>
      </div>
      <form id="tab">
        <div class="fields">
          <label>Age (years, 1–119)<input name="age" type="number" step="1" min="1" max="119" value="45" required></label>
          <label>Sex<select name="sex"><option>F</option><option>M</option></select></label>
          <label>Model<select name="model_name">
            <option>RandomForest</option><option>XGBoost</option><option>LogisticRegression</option></select></label>
          <label>TSH (mU/L, accepted 0–600)<input name="TSH" type="number" step="0.01" min="0" max="600" value="1.3" required></label>
          <label>T3 (nmol/L, accepted 0–20)<input name="T3" type="number" step="0.01" min="0" max="20" value="2.0" required></label>
          <label>TT4 (nmol/L, accepted 0–500)<input name="TT4" type="number" step="0.1" min="0" max="500" value="110" required></label>
          <label>T4U (unitless uptake ratio, 0–5)<input name="T4U" type="number" step="0.01" min="0" max="5" value="1.0" required></label>
          <label>FTI (unitless free-thyroxine index, 0–500)<input name="FTI" type="number" step="0.1" min="0" max="500" value="110" required></label>
          <label>Referral source<select name="referral_source">
            <option value="other">other / unknown</option><option value="SVI">SVI (dataset source code)</option><option value="SVHC">SVHC (dataset source code)</option><option value="SVHD">SVHD (dataset source code)</option><option value="STMW">STMW (dataset source code)</option></select></label>
        </div>
        <p class="hint">Referral codes are historical dataset source codes; their expansions are not documented in this repository. Choose “other / unknown” unless replicating the dataset.</p>
        <div class="checks">
          <label><input type="checkbox" name="on_thyroxine">On thyroxine</label>
          <label><input type="checkbox" name="on_antithyroid_medication">On antithyroid medication</label>
          <label><input type="checkbox" name="thyroid_surgery">Thyroid surgery</label>
          <label><input type="checkbox" name="I131_treatment">I131 treatment</label>
          <label><input type="checkbox" name="query_hypothyroid">Suspected hypothyroid</label>
          <label><input type="checkbox" name="query_hyperthyroid">Suspected hyperthyroid</label>
          <label><input type="checkbox" name="goitre">Goitre</label>
          <label><input type="checkbox" name="pregnant">Pregnant</label>
          <label><input type="checkbox" name="sick">Sick</label>
          <label><input type="checkbox" name="lithium">Lithium</label>
        </div>
        <button id="tabBtn" type="submit">Predict</button>
      </form>
      <div class="result" id="tabOut" role="status" aria-live="polite">Result appears here.</div>
    </section>

    <section>
      <h2>Thyroid image → benign / malignant model score</h2><p class="hint">Use a thyroid ultrasound JPG/PNG, max 10 MB. The model cannot verify that an image is an ultrasound; non-ultrasound or out-of-distribution images can still receive a label, so treat the score as a demo output only.</p>
      <form id="img">
        <label>Thyroid ultrasound image (JPG or PNG, max 10 MB)<input id="imgFile" name="file" type="file" accept=".jpg,.jpeg,.png,image/jpeg,image/png" required></label><img id="imgPreview" alt="Selected image preview"><button class="secondary" id="imgRemove" type="button">Remove image</button>
        <label class="checkrow"><input type="checkbox" name="explain" checked><span>Show Grad-CAM heatmap (where the model looked)</span></label>
        <button id="imgBtn" type="submit">Classify image</button>
      </form>
      <div class="result" id="imgOut" role="status" aria-live="polite">The first image request loads the model, so it can take ~30 seconds.</div>
    </section>
  </div>

  <section>
    <h2>Batch: score a synthetic CSV</h2>
    <p>One synthetic row per record, up to 1,000 rows / 2 MB. Start from the <a href="/predict/batch/template">CSV template</a>. Missing optional columns are defaulted and will be listed as a warning.</p>
    <form id="batch">
      <label>CSV file<input name="file" type="file" accept=".csv,text/csv" required></label><label>Model<select name="model_name"><option>RandomForest</option><option>XGBoost</option><option>LogisticRegression</option></select></label>
      <button id="batchBtn" type="submit">Score CSV</button>
    </form>
    <div class="result" id="batchOut" role="status" aria-live="polite">Results and a download link appear here.</div>
  </section>

  <footer>
    Model card & limitations (incl. tabular card + risk register): <a href="/model-card">/model-card</a> · Health: <a href="/health">/health</a> · Status: <a href="/status">/status</a> ·
    API docs: <a href="/docs">/docs</a> ·
    Code: <a href="https://github.com/lonewolf1621/thyroid-ml-system">github.com/lonewolf1621/thyroid-ml-system</a>
  </footer>
</main>
<script>
fetch('/status').then(r => r.json()).then(s => {
  if (s.maintenance_banner) { const b = document.getElementById('banner'); b.textContent = '📢 ' + s.maintenance_banner; b.style.display = 'block'; }
}).catch(() => {});
const BOOLS = ["on_thyroxine","on_antithyroid_medication","thyroid_surgery","I131_treatment",
  "query_hypothyroid","query_hyperthyroid","goitre","pregnant","sick","lithium"];
const PRESETS = {
  normal: {age:45, TSH:1.3, T3:2.0, TT4:110, T4U:1.0, FTI:110},
  hypo:   {age:55, TSH:60,  T3:0.5, TT4:40,  T4U:1.0, FTI:40}
};
function stale(id,msg){document.getElementById(id).textContent=msg||'Inputs changed — previous result cleared. Run again to update.';}
function preset(k){ const f=document.getElementById('tab'); f.reset(); for (const [n,v] of Object.entries(PRESETS[k])) f.elements[n].value=v; stale('tabOut','Example loaded — previous result cleared. Press Predict.'); }
function pct(x){ if(x<0.01)return '<1%'; if(x>0.99)return '>99%'; return (x*100).toFixed(1)+'%'; }
function bar(x){ return '<div class="bar" aria-hidden="true"><div style="width:' + Math.round(x*100) + '%"></div></div>'; }
function esc(x){return String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function plainError(j){ if(typeof j.detail==='string')return j.detail; if(Array.isArray(j.detail))return j.detail.map(e=>{const f=(e.loc||[]).filter(x=>x!=='body').join('.')||'input'; return f+': '+e.msg;}).join('; '); return 'Request failed'; }
for(const [form,out] of [['tab','tabOut'],['img','imgOut'],['batch','batchOut']]){
 const el=document.getElementById(form);
 el.addEventListener('input',()=>stale(out)); el.addEventListener('change',()=>stale(out));
}
let previewUrl=null;
const imgFile=document.getElementById('imgFile'), imgPreview=document.getElementById('imgPreview');
imgFile.addEventListener('change',()=>{ if(previewUrl)URL.revokeObjectURL(previewUrl); const f=imgFile.files[0]; if(f){previewUrl=URL.createObjectURL(f);imgPreview.src=previewUrl;imgPreview.style.display='block';}else{imgPreview.removeAttribute('src');imgPreview.style.display='none';} stale('imgOut','Image changed — previous result cleared. Classify again.'); });
document.getElementById('imgRemove').addEventListener('click',()=>{imgFile.value=''; if(previewUrl)URL.revokeObjectURL(previewUrl); previewUrl=null; imgPreview.removeAttribute('src'); imgPreview.style.display='none'; stale('imgOut','Image removed — previous result cleared.');});

document.getElementById('tab').addEventListener('submit', async (e) => {
  e.preventDefault();
  const f = e.target, out = document.getElementById('tabOut'), btn = document.getElementById('tabBtn');
  const body = { age:+f.age.value, sex:f.sex.value, referral_source:f.referral_source.value,
    TSH:+f.TSH.value, T3:+f.T3.value, TT4:+f.TT4.value, T4U:+f.T4U.value, FTI:+f.FTI.value };
  for (const b of BOOLS) body[b] = f.elements[b].checked ? 't' : 'f';
  btn.disabled = true; out.textContent = 'Predicting…';
  try {
    const r = await fetch('/predict?model_name=' + encodeURIComponent(f.model_name.value),
      {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error(plainError(j));
    out.innerHTML = '<div class="big">' + (j.prediction === 'hypothyroid' ? 'Hypothyroid model label' : 'Negative model label') + '</div>'
      + 'Hypothyroid model score: <b>' + pct(j.probability_hypothyroid) + '</b> (threshold 50%; not calibrated personal risk)' + bar(j.probability_hypothyroid)
      + (j.uncertainty?'<div class="hint"><strong>'+esc(j.assessment||'')+':</strong> '+esc(j.uncertainty.message)+'</div>':'') + ((j.data_quality_warnings||[]).length?'<div class="hint"><strong>Data-quality:</strong> '+j.data_quality_warnings.map(esc).join('<br>')+'</div>':'') + '<div class="hint">Scores are capped in display at &lt;1% / &gt;99%. Tabular AUC near 1.0 reflects a strongly separable historical dataset and may not generalise; see <a href="/model-card">model card</a>.</div>'
      + '<div style="margin-top:6px;color:var(--muted)">' + esc(j.model) + ' · model ' + esc(j.model_version) + '</div>';
  } catch (err) { out.textContent = 'Error: ' + err.message; }
  btn.disabled = false;
});

document.getElementById('img').addEventListener('submit', async (e) => {
  e.preventDefault();
  const out = document.getElementById('imgOut'), btn = document.getElementById('imgBtn');
  const fd = new FormData(); fd.append('file', e.target.file.files[0]);
  const explain = e.target.explain.checked;
  btn.disabled = true; out.textContent = 'Classifying… (first request loads the model)';
  try {
    const r = await fetch('/predict-image' + (explain ? '?explain=true' : ''), {method:'POST', body: fd});
    const j = await r.json();
    if (!r.ok) throw new Error(plainError(j));
    const probs=j.probabilities||{};
    out.innerHTML = '<div class="big">' + esc(j.prediction[0].toUpperCase() + j.prediction.slice(1)) + ' model label</div>'
      + 'Benign score: <b>' + pct(probs.benign ?? (j.prediction==='benign'?j.confidence:1-j.confidence)) + '</b> · Malignant score: <b>' + pct(probs.malignant ?? (j.prediction==='malignant'?j.confidence:1-j.confidence)) + '</b> (threshold 50%)' + bar(j.confidence)
      + (j.assessment?'<div class="hint"><strong>Assessment: '+esc(j.assessment)+'</strong>'+(j.uncertainty?' — '+esc(j.uncertainty.message):'')+((j.image_quality&&j.image_quality.flags.length)?' Flags: '+j.image_quality.flags.map(esc).join(', '):'')+'</div>':'') + '<div class="hint">' + esc(j.warning || 'The model cannot verify this is a thyroid ultrasound; non-ultrasound images may still receive a label.') + '</div>'
      + '<div style="margin-top:6px;color:var(--muted)">' + esc(j.model) + '</div>'
      + (j.gradcam_png_base64 ? '<img alt="Grad-CAM heatmap" style="max-width:100%;margin-top:10px;border-radius:6px" src="data:image/png;base64,'
         + j.gradcam_png_base64 + '"><div style="color:var(--muted);font-size:13px">' + esc(j.gradcam_note) + '</div>' : '');
  } catch (err) { out.textContent = 'Error: ' + err.message; }
  btn.disabled = false;
});

document.getElementById('batch').addEventListener('submit', async (e) => {
  e.preventDefault();
  const out = document.getElementById('batchOut'), btn = document.getElementById('batchBtn');
  const file = e.target.file.files[0], model=e.target.model_name.value;
  btn.disabled = true; out.textContent = 'Scoring…';
  try {
    const fd = new FormData(); fd.append('file', file);
    const r = await fetch('/predict/batch?model_name='+encodeURIComponent(model), {method:'POST', body: fd});
    const j = await r.json();
    if (!r.ok) throw new Error(plainError(j));
    const fd2 = new FormData(); fd2.append('file', file);
    const csvResp = await fetch('/predict/batch?output=csv&model_name='+encodeURIComponent(model), {method:'POST', body: fd2});
    if(!csvResp.ok) throw new Error(plainError(await csvResp.json()));
    const url = URL.createObjectURL(await csvResp.blob());
    const rows=(j.results||[]).map(x=>'<tr><td>'+x.row+'</td><td>'+esc(x.prediction)+'</td><td>'+pct(x.probability_hypothyroid)+'</td></tr>').join('');
    const errs=(j.errors||[]).map(x=>'<tr><td>'+x.row+'</td><td>error</td><td>'+esc(x.errors.join('; '))+'</td></tr>').join('');
    out.innerHTML = '<div class="big">' + j.scored + ' scored · ' + j.hypothyroid + ' flagged hypothyroid</div>'
      + '<div>Model: '+esc(j.model)+' · threshold 50%; scores capped at &lt;1% / &gt;99% in display.</div>'
      + ((j.warnings||[]).length ? '<div class="hint"><strong>Warning:</strong> '+j.warnings.map(esc).join('<br>')+'</div>' : '')
      + '<table><thead><tr><th>Row</th><th>Result</th><th>Model score / error</th></tr></thead><tbody>'+rows+errs+'</tbody></table>'
      + '<p><a download="thyroid_predictions.csv" href="' + url + '">Download predictions (CSV)</a></p>';
  } catch (err) { out.textContent = 'Error: ' + err.message; }
  btn.disabled = false;
});
</script>
</body>
</html>
"""
