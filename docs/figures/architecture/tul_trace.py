"""Build a private, standalone viewer for actual 768+128 TUL sampling traces.

Pass Parcae timings.json or samples.json, tokenizer.json and an HTML path.
No prompt or generated text is embedded in the tracked script.
"""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

NAMES = {
    "running": "Running balance · reset on revision",
    "intact": "Learned scores · reset on revision",
    "mean_lower": "Constant grouping score",
    "mean_upper": "Constant promotion score",
    "mean_both": "Both scores constant",
    "midpoint": "Fixed midpoint",
    "aligned": "Learned timing · reset on revision",
    "lottery_aligned": "Random timing · reset on revision",
    "joint": "Learned timing · periodic reset",
    "lottery_periodic": "Random timing · periodic reset",
    "mid": "Fixed midpoint",
}


def fragments(tokenizer, ids):
    # An incomplete UTF-8 character belongs to the final token of its byte sequence.
    text = tokenizer.decode(ids, skip_special_tokens=False)
    before = ""
    pieces = []
    for k in range(1, len(ids) + 1):
        prefix = tokenizer.decode(ids[:k], skip_special_tokens=False)
        while not text.startswith(prefix) and prefix.endswith("\ufffd"):
            prefix = prefix[:-1]
        if not prefix.startswith(before) or not text.startswith(prefix):
            raise ValueError("non-prefix tokenizer rendering")
        pieces.append(prefix[len(before):])
        before = prefix
    if "".join(pieces) != text:
        raise ValueError("decoding mismatch")
    return pieces


def build(source, vocab, target):
    tokenizer = Tokenizer.from_file(str(vocab))
    data = {}
    runs = json.loads(source.read_text())
    sampled = bool(runs) and all("events" in r and "rep" not in r for r in runs)
    repeats = 1 if sampled else 3
    raw = {(r["name"], r["row"], 0 if sampled else r["rep"]): r for r in runs}
    if len(raw) != len(runs):
        raise ValueError("duplicate trace")
    for name in NAMES:
        if (name, 0, 0) not in raw:
            continue
        rows = []
        for i in range(12):
            r = raw[name, i, 0]
            if any(raw[name, i, rep][k] != r[k] for rep in range(1, repeats) for k in ["tokens", "ends"]):
                raise ValueError("nonrepeatable sample or routing decision")
            ends = r["events" if sampled else "ends"]
            low, high = [[t - 768 for t in positions] for positions in ends]
            if len(r["tokens"]) != 128 or len(low) != 223 or len(high) != 111:
                raise ValueError("incomplete request")
            if name != "running" and (sum(t >= 0 for t in low) != 32 or sum(t >= 0 for t in high) != 16):
                raise ValueError("wrong block work")
            if any(sorted(set(a)) != a for a in ends) or ends[0][:2] != [4, 8] or ends[1][0] != 8:
                raise ValueError("invalid record order or warmup")
            if not set(high) <= set(low) or max(low) >= 128:
                raise ValueError("invalid promotion")
            if name == "running":
                closes = revisions = 0
                for t in range(9, 896):
                    closes += t in ends[0]
                    revisions += t in ends[1]
                    if abs(t-8-4*closes) > 8 or abs(closes-2*revisions) > 4:
                        raise ValueError("running account exceeded its limit")
            rows.append(dict(ids=r["tokens"], pieces=fragments(tokenizer, r["tokens"]),
                             events=low, deep=high))
        data[name] = dict(label=NAMES[name], rows=rows)
    if not data or len(data)*12*repeats != len(runs):
        raise ValueError("unexpected number of records")
    payload = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
    stamp = ("One sample per prompt and policy." if sampled else
             "All three timing repeats agreed on the sampled tokens and decisions.")
    target.write_text(PAGE.replace("REPEAT_NOTE", stamp).replace("DATA_HERE", payload).replace(
        "SOURCE_HASH", hashlib.sha256(source.read_bytes()).hexdigest()))
    print(target, 12*len(data), "full traces,", repeats, "trials per trace")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TUL · When a thought changes</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#172c41;font:16px/1.5 system-ui,sans-serif}
main{max-width:1040px;margin:auto;padding:36px 24px}h1{font-size:clamp(28px,4vw,42px);line-height:1.1;margin:.3em 0}
small,.hint{color:#4b6176;font-size:14px}b{font-weight:650}header small{letter-spacing:.15em;font-weight:bold}
nav,.key{display:flex;flex-wrap:wrap;gap:12px 22px;align-items:center}nav{margin:26px 0 16px}
select,button{background:white;color:inherit;border:1px solid #aabaca;padding:8px;font:inherit;border-radius:5px;max-width:100%}
label{min-width:0;display:grid;gap:4px}button{cursor:pointer}section{padding:24px;background:white;border:1px solid #d6dee8;border-radius:12px;margin-top:16px}
#strip{display:grid;grid-template-columns:repeat(64,1fr);gap:4px 2px;margin:18px 0}
#strip button{position:relative;height:34px;border:none;padding:0;border-radius:2px;background:#e3e9ef}
#strip .deep{background:#075c93}#strip .short{background:#df963d}#strip .reset{border-top:6px solid #20222d}
#strip .sel,button:focus-visible,select:focus-visible{outline:3px solid #773d99;outline-offset:1px;z-index:2}
#words{white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.97 Georgia,serif;padding:16px 0}
#words span{cursor:pointer}#words .sel{background:#efddff;box-shadow:0 1px #773d99}
i{font:600 14px/1 system-ui;color:#075c93;margin:0 1px;font-style:normal}i.short{color:#985400}
#readout{font:14px/1.55 ui-monospace,monospace;background:#f0f4f9;padding:12px;overflow-wrap:anywhere}
#position{width:100%;accent-color:#075c93}footer{overflow-wrap:anywhere;margin-top:18px}
@media(max-width:650px){main{padding:20px 12px}section{padding:14px}#strip{grid-template-columns:repeat(32,1fr)}}
</style>
<main><header><small>MORPH / TUL &nbsp; · &nbsp; 17 DEC 2026</small>
<h1>When a thought changes</h1>
<div>Inspect 128 sampled tokens after a 768-token prompt. Select a token to see what the model did immediately before predicting it.</div></header>
<nav><label>Policy<select id="policy"></select></label><label>Prompt<select id="prompt"></select></label>
<label style="display:flex;align-self:end;align-items:center"><input type="checkbox" id="markers" checked> Show boundaries</label></nav>
<section>
<div class="key"><span><i>◆</i> Full revision</span><span><i class="short">●</i> Short correction</span><span>Gray cell = reuse</span><span>Black cap = decoder reset</span></div>
<div id="strip" aria-label="One cell per output token"></div>
<input type="range" id="position" min="1" max="128" value="1" aria-label="Output token">
<div id="readout" aria-live="polite"></div>
<div id="words"></div>
<div id="summary" class="hint"></div></section>
<footer><p>The complete request uses 223 records, including 111 full revisions. Each cell shows work just before the next token. The first cell can inherit an interval that began in the prompt.</p>
<p class="hint">These are unedited generated continuations. REPEAT_NOTE Policies can generate different words after the same prompt. A marker describes computation and does not identify a semantic plan. The displayed text may contain errors.</p>
<small>Source file SHA-256 &nbsp; SOURCE_HASH</small></footer></main>
<script>
const data=DATA_HERE;
const el=id=>document.getElementById(id),policy=el('policy'),promptBox=el('prompt'),pos=el('position');
for(const [k,v] of Object.entries(data))policy.add(new Option(v.label,k));
for(let i=0;i<12;i++)promptBox.add(new Option(String(i+1).padStart(2,'0')+' / 12',i));
function display(){
 const k=policy.value,r=data[k].rows[+promptBox.value],aligned=!['joint','lottery_periodic'].includes(k);
 const strip=el('strip'),words=el('words');strip.replaceChildren();words.replaceChildren();
 let types=[],times=[];
 for(let i=0;i<128;i++){
  const d=r.deep.includes(i),low=r.events.includes(i),reset=aligned?d:i%8===0;
  const b=document.createElement('button'),w=document.createElement('span');
  const label=d?'Full revision':low?'Short correction':'Reused condition';
  types.push(label+(reset?' · decoder reset':' · decoder continues'));
  times.push(i-Math.max(...r.deep.filter(t=>t<=i)));
  b.className=(d?'deep':low?'short':'')+(reset?' reset':'');
  b.setAttribute('aria-label','Token '+(i+1)+' · '+types[i]);b.title=b.getAttribute('aria-label');
  b.tabIndex=-1;strip.append(b);
  if(low&&el('markers').checked){const s=document.createElement('i');s.textContent=d?'◆':'●';if(!d)s.className='short';w.append(s)}
  w.append(document.createTextNode(r.pieces[i]));words.append(w);
  b.onclick=w.onclick=()=>{pos.value=i+1;focusToken()};
 }
 function focusToken(){
  const i=pos.value-1;
  for(const holder of [strip,words]){holder.querySelector('.sel')?.classList.remove('sel');holder.children[i].classList.add('sel')}
  el('readout').textContent='Token '+(i+1)+' / 128   ·   ID '+r.ids[i]+'   ·   '+JSON.stringify(r.pieces[i])+'   ·   '+types[i]+'   ·   '+times[i]+' tokens since full revision';
  if(k==='running'){
   const n=r.events.filter(t=>t<=i).length-2, d=r.deep.filter(t=>t<=i).length-1;
   el('readout').textContent+='   ·   Available after decision '+((760+i)/4-n).toFixed(2)+' records and '+(n/2-d).toFixed(1)+' revisions. Negative means borrowed.';
  }
 }
 pos.oninput=focusToken;focusToken();
 el('summary').textContent=r.events.filter(t=>t>=0).length+' records in the continuation   ·   Full revisions by 32-token quarter   '+[0,32,64,96].map(a=>r.deep.filter(t=>t>=a&&t<a+32).length).join(' / ')+'   ·   Last full revision after '+Math.max(...r.deep)+' emitted tokens.';
}
for(const key of ['markers','policy','prompt'])el(key).onchange=display;display();
</script></html>"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "vocab", "target"]:
        p.add_argument(key, type=Path)
    args = p.parse_args()
    build(args.source, args.vocab, args.target)
