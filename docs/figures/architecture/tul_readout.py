"""Render cached samples locally. Give the tokenizer, output, bypass and horizon run directories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from tul_trace import fragments


def decode(root, tokenizer, timing):
    path = root / "scores.npz"
    summary = json.loads((root / "summary.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["sha"]:
        raise ValueError(f"Score archive changed in {root}")
    rows = []
    with np.load(path, allow_pickle=False) as data:
        for i in range(12):
            prompt = data["prompts" if timing else "tokens"][i, :768].tolist()
            pairs = {}
            for key in (("four", "one", "full", "hold") if timing else ("four", "one")):
                if timing:
                    ids, actions = (data[key + suffix][:, i] for suffix in ("_tokens", "_mask"))
                    if not np.all(ids == ids[0]) or not np.all(actions == actions[0]):
                        raise ValueError(f"Warm repeats differ on row {i}, {key}")
                    ids, actions = ids[0], actions[0]
                else:
                    ids, actions = data[key + "_sample"][i], data[key + "_mask"][i]
                if ids.shape != (128,) or actions.shape != (16,) or len(prompt) != 768:
                    raise ValueError(f"Incomplete trace on row {i}, {key}")
                pairs[key] = dict(ids=ids.tolist(), mask=actions.tolist(),
                                  text=fragments(tokenizer, ids.tolist()))
            rows.append(dict(tail=tokenizer.decode(prompt[-96:], skip_special_tokens=False), pairs=pairs))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer", "output", "bypass", "horizon"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    tok = Tokenizer.from_file(str(args.tokenizer))
    panels = [decode(args.bypass, tok, True), decode(args.horizon, tok, False)]
    payload = json.dumps(panels, ensure_ascii=True).replace("<", r"\u003c")
    args.output.write_text(PAGE.replace("__DATA__", payload), encoding="utf8")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TUL · Readout decisions</title>
<style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui;color:#16324a;background:#f6f6f2;margin:0 auto;padding:4vw;max-width:1280px}
h1{font:600 clamp(24px,4vw,42px)/1.2 Georgia;margin:.3em 0}h2{font-size:18px;margin:0}
small,footer{font-size:14px;color:#425669}header{letter-spacing:2px;font:bold 12px monospace}
button,select{font:inherit;color:inherit;border:1px solid #a1afb6;padding:.4em .7em;border-radius:5px;background:white;cursor:pointer}
label{display:grid;font-size:14px;font-weight:600;gap:.3em}
nav,.jump{display:flex;align-items:end;gap:12px;flex-wrap:wrap;margin:18px 0}
button:disabled{opacity:.6;cursor:default}summary{cursor:pointer}#tail,.words{white-space:pre-wrap;overflow-wrap:anywhere}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
article{padding:18px;background:white;border-top:4px solid #173450;min-width:0}
.words{font:17px/1.9 Georgia;margin-top:16px}
.rail{display:grid;grid-template-columns:repeat(16,1fr);gap:3px;margin-top:14px}
.rail button{font:bold 13px monospace;padding:9px 0;border:none}
.y{color:#08456f;background:#d9ebff}.n{color:#743503;background:#ffe0b8}
.rail button.active{outline:2px solid #182735;outline-offset:1px}
.first{border-bottom:3px solid #172c40} .here{box-shadow:0 0 0 1px #172c40}
footer{margin-top:18px}output{display:block;font:14px monospace;margin-top:15px;min-height:2.5em;overflow-wrap:anywhere}
@media(max-width:760px){main{grid-template-columns:1fr}article{padding:12px}.rail{gap:2px}nav{gap:8px}}
</style>
<header>TUL &nbsp; / &nbsp; LOCAL SAMPLE READER</header>
<h1>When does the text branch?</h1>
<div>One 768-token prompt, shared sampling seed, 128 new tokens. The left side uses four-token credit.</div>
<nav>
<label>Panel<select id="panel"><option value="0">Timing</option><option value="1">Unseen windows</option></select></label>
<label>Prompt<select id="prompt"></select></label><label>Compare with<select id="ref"></select></label>
</nav>
<details><summary>Last 96 tokens of the common prompt</summary><p id="tail"></p></details>
<div class="jump"><button id="choice"></button><button id="word"></button></div>
<p>Each block starts with four tokens in white. Select a block to inspect the next four.
<span class="y"> R = refresh </span> <span class="n"> H = hold </span> The first different token is underlined.</p>
<main><article id="a"></article><article id="b"></article></main>
<footer>Both paths still publish every cyclic update. After the first different token the histories can also differ.
The controls change the displayed records only. Samples are unedited model output.</footer>
<script>
const panels=__DATA__, $=id=>document.getElementById(id);
const names={four:'Four-token credit',one:'One-token credit',full:'Always refresh',hold:'Always hold'};
for(let i=0;i<12;i++) $('prompt').add(new Option(String(i+1),i));
function panel(){
 $('ref').replaceChildren();
 for(let k of Object.keys(panels[+$('panel').value][0].pairs))
  if(k!=='four') $('ref').add(new Option(names[k],k));
 render();
}
function render(){
 const row=panels[+$('panel').value][+$('prompt').value],keys=['four',$('ref').value];
 const [l,r]=keys.map(k=>row.pairs[k]);
 $('tail').textContent=row.tail;
 const diff=l.ids.findIndex((v,i)=>v!==r.ids[i]), choice=l.mask.findIndex((v,i)=>v!==r.mask[i]);
 function draw(at){
  keys.forEach((key,j)=>{
   const root=$(j?'b':'a'), data=row.pairs[key];
   root.replaceChildren();
   function add(tag,cls,text){const el=document.createElement(tag);el.className=cls;el.textContent=text;root.append(el);return el}
   add('h2','',names[key]);add('small','',data.mask.filter(Boolean).length+' of 16 midpoints refreshed');
   const rail=add('div','rail','');
   data.mask.forEach((u,i)=>{
    const el=document.createElement('button');el.className=(u?'y':'n')+(i===at?' active':'');
    el.textContent=u?'R':'H';el.title='After token '+(8*i+4);
    el.setAttribute('aria-label',el.title+(u?', refresh':', hold'));
    el.onclick=()=>draw(i);rail.append(el);
   });
   const start=at*8+4;
   add('output','',(data.mask[at]?'Refresh':'Hold')+' after token '+start+' · IDs '+data.ids.slice(start,start+4).join(' '));
   const words=add('div','words','');
   data.text.forEach((piece,i)=>{
    const span=document.createElement('span');span.textContent=piece;
    span.title='Token '+(i+1)+' · ID '+data.ids[i];
    if(i%8>=4)span.classList.add(data.mask[i>>3]?'y':'n');
    if(i===diff)span.classList.add('first');
    if(i>=start&&i<start+4)span.classList.add('here');
    words.append(span);
   });
  });
 }
 for(const [id,label,where,index,none] of [
  ['choice','First different decision after token ',8*choice+4,choice,'All decisions match'],
  ['word','First different token ',diff+1,diff>>3,'All token IDs match']]){
  $(id).textContent=index<0?none:label+where;$(id).disabled=index<0;$(id).onclick=()=>draw(index);
 }
 draw(choice>=0?choice:0);
}
$('panel').onchange=panel;$('prompt').onchange=$('ref').onchange=render;panel();
</script></html>"""


if __name__ == "__main__":
    main()
