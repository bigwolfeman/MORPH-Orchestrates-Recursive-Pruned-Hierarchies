"""Build an offline comparison of two requested lengths for the same prompt."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer
from tul_trace import fragments


def compare(source, vocab, target):
    samples = json.loads(source.read_text())
    rows = {(s["name"], s["row"], s["rep"]): s for s in samples}
    if len(rows) != 144 or len(samples) != 144:
        raise ValueError("Expected twelve prompts, four requests and three trials each")
    tokenizer = Tokenizer.from_file(str(vocab))
    data = []
    for i in range(12):
        item = {}
        for key in ("running", "mid"):
            sides = []
            for length in (128, 256):
                name = key + str(length)
                base = rows[name, i, 0]
                if any(base[k] != rows[name, i, rep][k] for k in ("tokens", "ends") for rep in (1, 2)):
                    raise ValueError("Repeated generations differ")
                ids = base["tokens"]
                low, deep = map(set, base["ends"])
                total = 768 + length
                if (len(ids) != length or len(low) != total//4-1 or len(deep) != total//8-1
                        or not deep <= low or max(low) >= total):
                    raise ValueError("Incomplete event history")
                moves = [2 if t in deep else int(t in low) for t in range(768, total)]
                sides.append(dict(tokens=ids, words=fragments(tokenizer, ids), moves=moves))
            item[key] = sides
        data.append(item)
    encoded = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
    target.write_text(PAGE.replace("CHECKSUM", hashlib.sha256(source.read_bytes()).hexdigest())
                      .replace("PAYLOAD", encoded))
    print("Compared all 144 trials and exported 24 matched pairs")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>TUL · What changes when generation continues?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#193047;font:16px/1.5 system-ui,sans-serif}
main{max-width:1140px;margin:auto;padding:32px 24px}h1{font-size:clamp(26px,4vw,38px);line-height:1.15;margin:10px 0}
small,footer{color:#476078}small{font-weight:700;letter-spacing:1px}footer{font-size:14px;overflow-wrap:anywhere}
nav,.choices,.key{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:16px 0}
label{display:grid;gap:4px;font-size:14px}select,button{border:1px solid #a4b4c3;background:white;
color:inherit;border-radius:5px;padding:8px 12px;font:inherit}button{cursor:pointer;font-size:14px}
button:disabled{opacity:.54;cursor:default}button:focus-visible,select:focus-visible{outline:3px solid #7549a8}
section,article{min-width:0;margin:8px 0 18px;background:white;border:1px solid #dbe1ec;padding:18px;border-radius:10px}
#verdict{font-weight:620}#rail{display:grid;grid-template-columns:repeat(128,1fr);height:54px;gap:1px}
#rail button{border:0;min-width:0;padding:0;border-radius:1px;background:#e1e8ee}
#rail .m1{background:#db8534}#rail .m2{background:#075993}#rail .different{border-bottom:5px solid #7a44a2}
#rail .current{outline:2px solid #19273b;z-index:2}#slider{width:100%;accent-color:#075993}
.key{font-size:13px}.key i{color:#075993}.key i.minor{color:#b25b04}.key b{color:#7642a3}
.compare{display:grid;grid-template-columns:1fr 1fr;gap:16px}
h2{font-size:18px;margin:0 0 8px}.detail{font:14px/1.5 ui-monospace,monospace;min-height:54px;overflow-wrap:anywhere}
.words{white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.75 Georgia,serif}
.words span{cursor:pointer}.changed{background:#f3e6ff}.words .current{outline:2px solid #7642a3;background:#ffd991}
summary{cursor:pointer;margin-bottom:12px}details{border-top:1px solid #dee5ee;padding-top:12px}
@media(max-width:760px){main{padding:18px 10px}article,section{padding:12px}.compare{grid-template-columns:1fr;gap:0}
#rail{height:48px;gap:0}.detail{min-height:0}nav{align-items:end}}
</style>
<main><small>MORPH / TUL &nbsp; · &nbsp; 17 DEC 2026</small>
<h1>What changes when generation continues?</h1>
<p>Same 768-token prompt. Same sampling seed. Only the requested length changes.
Compare the first 128 tokens. The longer request continues for another 128.</p>
<nav><label>Model<select id="model"><option value="running">Running budget</option>
<option value="mid">Fixed midpoint</option></select></label><label>Prompt<select id="prompt"></select></label>
<label>Text shown<select id="scope"><option value="96">Last 32 shared positions</option>
<option value="0">All 128 shared positions</option></select></label></nav>
<section><div id="verdict" aria-live="polite"></div>
<div class="key"><span><i>◆</i> Full revision</span><span><i class="minor">●</i> Short correction</span>
<span>Gray means reuse</span><b>Underline means different action</b></div>
<div id="rail" aria-label="Routing before tokens 1 through 128. Short request above, long below."></div>
<input type="range" id="slider" min="1" max="128" value="100" aria-label="Output token">
<div class="choices"><button id="route">First different action</button>
<button id="word">First different token</button><span id="pos"></span></div>
<div>Top row ends at 128. Bottom row continues to 256. Select a cell or use the slider.</div></section>
<div class="compare">
<article><h2>Ends at 128</h2><div class="detail" id="d0"></div><div class="words" id="w0"></div></article>
<article><h2>Continues to 256</h2><div class="detail" id="d1"></div><div class="words" id="w1"></div></article>
</div>
<details><summary>Read tokens 129 through 256 of the longer request</summary><div class="words" id="tail"></div></details>
<footer>Lavender marks different token IDs at the same position. Amber marks the selected token.
The actions describe computation before that token. These are unedited model samples and may contain errors.
All three repetitions agreed. A change in wording here follows a change in the requested length.
It does not demonstrate multiple plans inside one latent.<p>Timing file SHA-256 &nbsp; CHECKSUM</p></footer></main>
<script>
const rows=PAYLOAD, el=k=>document.getElementById(k), moves=['Reuse','Short correction','Full revision'];
for(let i=0;i<rows.length;i++)el('prompt').add(new Option(String(i+1).padStart(2,'0')+' / 12',i));
function paint(reset){
 const sides=rows[+el('prompt').value][el('model').value];
 const first=k=>sides[0][k].findIndex((v,i)=>sides[1][k][i]!==v);
 const a=first('moves'),b=first('tokens');
 const message=(j,kind)=>j<0?'Same '+kind+' through 128':'First different '+kind+' at '+(j+1);
 el('verdict').textContent=message(a,'action')+'   ·   '+message(b,'token');
 el('route').disabled=a<0;el('word').disabled=b<0;
 el('route').onclick=()=>select(a);el('word').onclick=()=>select(b);
 const rail=el('rail');rail.replaceChildren();
 for(let j=0;j<2;j++){
  const side=sides[j], words=el('w'+j);words.replaceChildren();
  for(let i=0;i<128;i++){
   const cell=document.createElement('button'),s=document.createElement('span');
   cell.tabIndex=-1;cell.className='m'+side.moves[i]+(side.moves[i]!==sides[1-j].moves[i]?' different':'');
   cell.title=(j?'Long':'Short')+' request, token '+(i+1)+' · '+moves[side.moves[i]];
   cell.setAttribute('aria-label',cell.title);rail.append(cell);
   s.textContent=side.words[i];s.className=side.tokens[i]!==sides[1-j].tokens[i]?'changed':'';
   s.hidden=i<+el('scope').value;words.append(s);cell.onclick=s.onclick=()=>select(i);
  }
 }
 el('tail').textContent=sides[1].words.slice(128).join('');
 function select(i){
  if(i<0)return;
  if(i<+el('scope').value){
   el('scope').value='0';document.querySelectorAll('.words span').forEach(s=>s.hidden=false);
  }
  el('slider').value=i+1;el('pos').textContent='Token '+(i+1)+' of 128';
  document.querySelectorAll('.current').forEach(s=>s.classList.remove('current'));
  sides.forEach((side,j)=>{
   rail.children[i+128*j].classList.add('current');el('w'+j).children[i].classList.add('current');
   el('d'+j).textContent=moves[side.moves[i]]+' · ID '+side.tokens[i]+' · '+JSON.stringify(side.words[i]);
  });
 }
 el('slider').oninput=()=>select(+el('slider').value-1);
 select(reset?(a>=0?a:104):Math.max(+el('scope').value,+el('slider').value-1));
}
el('model').onchange=el('prompt').onchange=()=>paint(true);el('scope').onchange=()=>paint(false);paint(true);
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source","vocab","target"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    compare(args.source,args.vocab,args.target)
