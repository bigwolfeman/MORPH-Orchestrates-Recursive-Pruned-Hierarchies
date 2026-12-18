"""Build a local comparison of the measured storage samples. No network or model inference."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from tokenizers import Tokenizer
from tul_trace import fragments


def read(file):
    return json.loads(file.read_text())


def load(root, tok):
    report = read(root/"aggregate.json")
    content = {}
    prompts = []
    seed = None
    for pair,timing in report["timings"].items():
        run = root/report["jobs"][pair]["timing"]
        cfg = read(run/"config.json")["settings"]
        validation = cfg["validation"]
        n, p = validation["targets"],validation["prefix"]
        if (n,p,validation["samples"])!=(128,768,12):
            raise ValueError("unexpected prompt layout")
        manifest = read(Path(cfg["manifest"]))
        if seed is None:
            seed = (manifest["panel_sha"],validation["sample_seed"],cfg["policy"]["eval_draw_seed"])
            shard = np.memmap(cfg["fresh"],mode="r",dtype="<u2")
            data = np.stack([shard[i:i+p+n] for i in manifest["offsets"]])
            if hashlib.sha256(data).hexdigest()!=seed[0]:
                raise ValueError("web data drift")
            prompts = [tok.decode(row[:p].tolist(),skip_special_tokens=False) for row in data[:12]]
        if (manifest["panel_sha"],validation["sample_seed"],cfg["policy"]["eval_draw_seed"])!=seed:
            raise ValueError("prompt or RNG mismatch")
        source = run/"timings.json"
        if hashlib.sha256(source.read_bytes()).hexdigest()!=read(run/"summary.json")["sha"]:
            raise ValueError("timing archive changed")
        seen = set()
        for r in read(source):
            k,i = r["name"],r["row"]
            if (k,i,r["rep"]) in seen:
                raise ValueError("duplicate sample")
            seen.add((k,i,r["rep"]))
            samples = content.setdefault(k,[None]*12)
            ids = r["tokens"]
            ends = [j-p for j in r["ends"] if j>p]
            if len(ids)!=128 or any(j<=0 or j>=n for j in ends):
                raise ValueError("malformed trace")
            if samples[i] is None:
                samples[i] = dict(ids=ids,text=fragments(tok,ids),ends=ends,records=r["records"])
            if samples[i]["ids"]!=ids or samples[i]["ends"]!=ends:
                raise ValueError(f"trajectory drift in {k} sample {i}")
        if len(seen)!=12*3*3:
            raise ValueError("incomplete repeats")
    if any(None in v for v in content.values()):
        raise ValueError("missing sample")
    return dict(arms={k:dict(label=report["labels"][k],web=report["arms"][k]["web"],
                              edited=report["arms"][k]["edited_accuracy"],samples=s)
                      for k,s in content.items()},prompts=prompts)


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TUL · Paired generations</title>
<style>
*{box-sizing:border-box}body{color:#192e42;background:#f6f5ef;max-width:1220px;padding:3vw;margin:auto;font:16px/1.5 system-ui}
header{font:600 12px monospace;letter-spacing:2px}h1{font:500 clamp(30px,4vw,46px)/1.1 Georgia;margin:.35em 0}
select,button{font:inherit;background:white;color:inherit;border:1px solid #889fb0;border-radius:5px;padding:7px;max-width:100%;cursor:pointer}
nav{display:flex;flex-wrap:wrap;gap:14px;align-items:end;margin:1.2em 0}label{display:grid;font-size:14px;gap:4px;font-weight:600}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
article{padding:20px;background:white;border-top:4px solid #144766}article+article{border-color:#a9500f}
h2{font-size:20px;margin:0 0 5px}small,footer{font-size:14px;color:#465d6b}
#promptText,.text{white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.85 Georgia}
#promptText{max-height:14em;overflow:auto;background:#fff;padding:1em;margin-top:5px}
#selected{font:14px/1.5 monospace;margin:12px 0}summary{cursor:pointer}
.rail{margin:15px 0;display:grid;grid-template-columns:repeat(16,1fr);gap:3px}
.rail button{font:600 14px monospace;padding:8px 0;border:0;background:#d6ebfc}
.rail .shift{background:#ffdbaf;color:#602906}.rail .on{outline:2px solid #192e42;outline-offset:1px}
.text{margin-top:14px}.text span{cursor:pointer}.new{box-shadow:inset 0 -3px #1d2936}
.focus{background:#d6ebfc}.focus.second{background:#ffdbaf}.boundary{border-left:2px solid #7b8f9b}
.tokens{font:13px/1.6 monospace;overflow-wrap:anywhere}button:disabled{opacity:.6;cursor:default}
footer{margin:20px 0}@media(max-width:760px){main{grid-template-columns:minmax(0,1fr)}article{padding:12px}.rail{gap:2px}}
</style>
<header>TUL &nbsp; / &nbsp; STORAGE WAVE &nbsp; / &nbsp; LOCAL ONLY</header>
<h1>Where does the text change?</h1>
<div>Compare two trained models on a common 768-token prompt. Each sample uses the same seed and 128 new tokens.</div>
<nav><label>Prompt<select id="row"></select></label><label>Left model<select id="left"></select></label>
<label>Right model<select id="right"></select></label><button id="swap">Swap sides</button></nav>
<details><summary>Show the input text</summary><div id="promptText"></div></details>
<nav><button id="diff"></button><button id="move"></button></nav>
<div>Choose a block of eight. Its number shows how many words or word pieces the decoder emitted before its condition changed.
A dash means it held the same condition for all eight. Vertical ticks mark updates. The first different ID is underlined.</div>
<div id="selected"></div>
<main><article id="a"></article><article id="b"></article></main>
<footer>Loss and accuracy describe the held-out panels. The passages above are unedited samples. Weights and prompt processing can differ before the first generated word. A shared seed helps comparison but cannot isolate the cause of a change.</footer>
<script>
const data=__INPUT__, $=id=>document.getElementById(id);
for(let i=0;i<12;i++)$('row').add(new Option(String(i+1),i));
for(const id of ['left','right'])for(const [k,obj] of Object.entries(data.arms))$(id).add(new Option(obj.label,k));
$('left').value='contextual';$('right').value='token_hnet';
function render(){
 const r=+$('row').value,models=['left','right'].map(id=>data.arms[$(id).value]),samples=models.map(m=>m.samples[r]);
 $('promptText').textContent=data.prompts[r];
 const compare=(a,b)=>a.findIndex((val,i)=>val!==b[i]);
 const diff=compare(...samples.map(s=>s.ids));
 const offsets=samples.map(s=>Array.from({length:16},(_,i)=>s.ends.find(e=>e>8*i&&e<8*i+8)%8||0));
 const move=compare(...offsets);
 function paint(j){
  $('selected').textContent='Block '+(j+1)+' of 16 · Tokens '+(8*j+1)+' to '+(8*j+8);
  samples.forEach((sample,i)=>{
   const root=$(i?'b':'a'),arm=models[i];
   root.replaceChildren();
   function add(tag,cls,text){const node=document.createElement(tag);node.className=cls;node.textContent=text;root.append(node);return node}
   add('h2','',arm.label);
   add('small','',arm.web.toFixed(4)+' web loss · '+(100*arm.edited).toFixed(2)+'% edited accuracy · '+sample.records+' records including prompt');
   const rail=add('div','rail','');
   offsets[i].forEach((value,k)=>{
    const btn=document.createElement('button');btn.textContent=value||'–';
    btn.className=(value!==4?'shift ':'')+(j===k?'on':'');
    btn.title='Block '+(k+1)+(value?' · refresh after token '+(k*8+value):' · hold');
    btn.setAttribute('aria-label',btn.title);btn.onclick=()=>paint(k);rail.append(btn);
   });
   const off=offsets[i][j],start=8*j;
   add('div','tokens',(off?'Refresh after '+(start+off):'Hold')+' · IDs '+sample.ids.slice(start,start+8).join(' '));
   const words=add('div','text','');
   sample.text.forEach((text,k)=>{
    const node=document.createElement('span');node.textContent=text;node.title='Token '+(k+1)+' · ID '+sample.ids[k];
    if(sample.ends.includes(k))node.classList.add('boundary');
    if(k===diff)node.classList.add('new');
    if((k>>3)===j){node.classList.add('focus');if(off&&k>=start+off)node.classList.add('second')}
    node.onclick=()=>paint(k>>3);words.append(node);
   });
  });
 }
 $('diff').textContent=diff<0?'All token IDs match':'First different token '+(diff+1);$('diff').disabled=diff<0;
 $('diff').onclick=()=>paint(diff>>3);
 $('move').textContent=move<0?'Same output boundaries':'First different split in block '+(move+1);$('move').disabled=move<0;
 $('move').onclick=()=>paint(move);
 paint(move<0?Math.max(diff>>3,0):move);
}
$('swap').onclick=()=>{const key=$('left').value;$('left').value=$('right').value;$('right').value=key;render()};
for(const id of ['row','left','right'])$(id).onchange=render;
render();
</script></html>"""


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","tokenizer","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    data = load(args.root,Tokenizer.from_file(str(args.tokenizer)))
    payload = json.dumps(data,ensure_ascii=True).replace("<",r"\u003c")
    args.output.write_text(PAGE.replace("__INPUT__",payload),encoding="utf8")
    print(len(data["arms"]),"trained variants across",len(data["prompts"]),"paired prompts")
