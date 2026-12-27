"""
visualize.py — Train a small nanoGPT and emit visualizer.html.

This script actually trains the model in nanogpt.model on data/shakespeare.txt
with the BPE tokenizer in tokenizer.json, captures what changed during
training (loss, weights, attention, predictions, generations, embeddings),
and writes a single self-contained visualizer.html (no CDN, no server —
just open it in a browser).

    python -m nanogpt.visualize              # ~700 steps, a few minutes on CPU
    python -m nanogpt.visualize --steps 300  # quicker, rougher model

Re-running regenerates visualizer.html from a fresh training run.
"""

import argparse
import copy
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import get_batch
from .evaluate import estimate_loss
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer
from .train import lr_at

HERE = Path(__file__).resolve().parents[2]  # repo root
PROMPT = "First Citizen:\n"
ATTN_PROMPT = "First Citizen: Before we proceed any further, hear me"
PRED_PROMPT = "First Citizen:\nBefore we proceed any further, hear me"


def snapshot_weights(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@torch.no_grad()
def generate_text(model, tok, seed=7, n=140):
    torch.manual_seed(seed)
    start = torch.tensor([tok.encode(PROMPT)], dtype=torch.long)
    out = model.generate(start, max_new_tokens=n, temperature=0.8, top_k=40)
    model.train()
    return tok.decode(out[0].tolist())


@torch.no_grad()
def capture_attention(model, tok, prompt):
    """Re-run the forward pass manually, saving each head's attention matrix."""
    model.eval()
    ids = tok.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long)
    B, T = x.shape
    cfg = model.cfg
    h = model.tok_emb(x) + model.pos_emb(torch.arange(T))
    layers = []
    for block in model.blocks:
        a = block.attn
        inp = block.ln1(h)
        q, k, v = a.qkv(inp).chunk(3, dim=-1)
        q = q.view(B, T, a.n_head, a.head_dim).transpose(1, 2)
        k = k.view(B, T, a.n_head, a.head_dim).transpose(1, 2)
        v = v.view(B, T, a.n_head, a.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(a.head_dim)
        att = att.masked_fill(a.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        layers.append([[[round(float(z), 3) for z in row]
                        for row in head] for head in att[0]])
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, cfg.n_embd)
        h = h + a.resid_drop(a.proj(y))
        h = h + block.mlp(block.ln2(h))
    model.train()
    labels = [tok.decode([i]).replace("\n", "\\n") for i in ids]
    return {"prompt": prompt, "tokens": labels, "layers": layers}


def pool(mat, rows, cols):
    """Block-mean-pool a 2D array down to rows x cols for a heatmap."""
    r = np.array_split(mat, rows, axis=0)
    pooled = np.stack([x.mean(axis=0) for x in r])
    c = np.array_split(pooled, cols, axis=1)
    pooled = np.stack([x.mean(axis=1) for x in c], axis=1)
    return [[round(float(z), 4) for z in row] for row in pooled]


def pca2(mat):
    """Top-2 principal components via SVD. Returns (basis, mean, var_explained)."""
    mean = mat.mean(axis=0)
    _, s, vt = np.linalg.svd(mat - mean, full_matrices=False)
    var = (s ** 2) / (s ** 2).sum()
    return vt[:2], mean, [round(float(var[0]), 3), round(float(var[1]), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--block-size", type=int, default=96)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default=str(HERE / "visualizer.html"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    t0 = time.time()

    text = (HERE / "data" / "shakespeare.txt").read_text(encoding="utf-8")
    tok = BPETokenizer.load(HERE / "tokenizer.json")
    ids = tok.encode(text)
    data = torch.tensor(ids, dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"corpus {len(text)} chars -> {len(ids)} tokens, vocab {tok.vocab_size}")

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    model = GPT(cfg)
    before = snapshot_weights(model)
    gen0 = generate_text(model, tok)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.95), weight_decay=0.1)
    losses = []
    gen_mid = None
    mid_step = args.steps // 2
    model.train()
    for step in range(args.steps + 1):
        if step % 25 == 0 or step == args.steps:
            tr = estimate_loss(model, train_data, args.batch_size,
                               args.block_size, "cpu", eval_iters=12)
            va = estimate_loss(model, val_data, args.batch_size,
                               args.block_size, "cpu", eval_iters=12)
            losses.append({"step": step, "train": round(tr, 3), "val": round(va, 3)})
            print(f"step {step:4d} | train {tr:.3f} | val {va:.3f} | {time.time()-t0:.0f}s")
        if step == mid_step:
            gen_mid = generate_text(model, tok)
        if step == args.steps:
            break
        lr = lr_at(step, 40, args.steps, args.lr, args.lr * 0.1)
        for g in optimizer.param_groups:
            g["lr"] = lr
        x, y = get_batch(train_data, args.batch_size, args.block_size, "cpu")
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    gen_end = generate_text(model, tok)
    after = snapshot_weights(model)

    # ---- weight deltas -------------------------------------------------
    freq = Counter(ids)
    top_tokens = [t for t, _ in freq.most_common(96)]
    emb_delta = (after["tok_emb.weight"] - before["tok_emb.weight"]).numpy()
    qkv_delta = (after["blocks.0.attn.qkv.weight"]
                 - before["blocks.0.attn.qkv.weight"]).numpy()

    groups = [("tok_emb", "tok_emb"), ("pos_emb", "pos_emb")]
    for i in range(cfg.n_layer):
        groups += [(f"L{i} attn", f"blocks.{i}.attn"),
                   (f"L{i} mlp", f"blocks.{i}.mlp")]
    groups.append(("ln_f", "ln_f"))
    per_layer = []
    for label, prefix in groups:
        deltas = [(after[k] - before[k]).abs().mean().item()
                  for k in after if k.startswith(prefix)]
        per_layer.append({"label": label,
                          "mean_abs_delta": round(float(np.mean(deltas)), 5)})

    # ---- attention + next-token logits ---------------------------------
    attn = capture_attention(model, tok, ATTN_PROMPT)
    model.eval()
    with torch.no_grad():
        pids = torch.tensor([tok.encode(PRED_PROMPT)], dtype=torch.long)
        logits, _ = model(pids)
        last = logits[0, -1].tolist()
    model.train()
    token_labels = [tok.decode([i]).replace("\n", "\\n") for i in range(tok.vocab_size)]

    # ---- embedding PCA (after-basis, before projected onto same axes) --
    emb_after = after["tok_emb.weight"].numpy()
    emb_before = before["tok_emb.weight"].numpy()
    basis, mean, var = pca2(emb_after)
    proj_after = (emb_after - mean) @ basis.T
    proj_before = (emb_before - mean) @ basis.T
    readable = []
    for i in range(tok.vocab_size):
        s = tok.decode([i]).strip()
        if len(s) >= 3 and s.isalpha():
            readable.append(i)
    label_ids = readable[:: max(1, len(readable) // 36)][:36]

    payload = {
        "config": {"steps": args.steps, "batch": args.batch_size,
                   "block": args.block_size, "layers": cfg.n_layer,
                   "heads": cfg.n_head, "embd": cfg.n_embd,
                   "vocab": tok.vocab_size, "params": model.num_params(),
                   "corpus_chars": len(text), "corpus_tokens": len(ids),
                   "seconds": round(time.time() - t0)},
        "losses": losses,
        "emb_delta_heat": pool(emb_delta[top_tokens], 96, 64),
        "emb_delta_tokens": [token_labels[t] for t in top_tokens],
        "qkv_delta_heat": pool(qkv_delta, 96, 64),
        "per_layer": per_layer,
        "attention": attn,
        "pred": {"prompt": PRED_PROMPT, "logits": [round(float(z), 3) for z in last],
                 "labels": token_labels},
        "generations": [{"step": 0, "text": gen0},
                        {"step": mid_step, "text": gen_mid},
                        {"step": args.steps, "text": gen_end}],
        "pca": {"var": var,
                "before": [[round(float(a), 3), round(float(b), 3)] for a, b in proj_before],
                "after": [[round(float(a), 3), round(float(b), 3)] for a, b in proj_after],
                "labels": {str(i): token_labels[i].strip() for i in label_ids}},
    }
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(payload))
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"\nwrote {args.out} ({len(html)/1024:.0f} KB) in {time.time()-t0:.0f}s")
    print(f"final train {losses[-1]['train']} | val {losses[-1]['val']}")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>nanoGPT Visualizer — watching a model learn</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--line:#30363d;--fg:#e6edf3;--mut:#8b949e;--acc:#f0883e;--acc2:#58a6ff;--good:#3fb950}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:28px;margin:8px 0 4px}h2{font-size:20px;margin:0 0 4px}
.sub{color:var(--mut);margin:0 0 8px}.cap{color:var(--mut);font-size:14px;margin:2px 0 14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin:18px 0}
canvas{width:100%;height:auto;display:block}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px}
.stat b{display:block;font-size:20px}.stat span{color:var(--mut);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.gen{background:#0d1117;border:1px solid var(--line);border-radius:10px;padding:12px;
white-space:pre-wrap;word-break:break-word;font:13px/1.5 ui-monospace,Menlo,monospace;min-height:180px}
.gen h3{margin:0 0 8px;font:600 13px -apple-system,sans-serif;color:var(--acc)}
select,input[type=range]{accent-color:var(--acc)}
label{color:var(--mut);font-size:14px;margin-right:14px}
.bar-row{display:grid;grid-template-columns:110px 1fr 64px;gap:10px;align-items:center;margin:5px 0;font-size:14px}
.bar-track{background:#0d1117;border-radius:6px;height:18px;overflow:hidden}
.bar-fill{height:100%;background:linear-gradient(90deg,var(--acc),#f0b35e)}
.tok{font-family:ui-monospace,Menlo,monospace;text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.legend{color:var(--mut);font-size:13px}.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin:0 4px 0 12px}
footer{color:var(--mut);font-size:13px;margin-top:28px}
</style></head><body><main>
<h1>🔥 nanoGPT Visualizer</h1>
<p class="sub">One real training run, opened up. Every chart below is measured from the model
that trained when this page was generated — not a simulation.</p>
<div class="stats" id="stats"></div>

<section class="card"><h2>1 · Loss curve — the one number pretraining optimizes</h2>
<p class="cap">What to notice: loss starts near ln(vocab) ≈ 6.24 (pure guessing) and falls as the model
gets less surprised by the next token. Validation (held-out text) tracking training loss = learning, not memorizing.</p>
<canvas id="loss" width="920" height="340"></canvas>
<p class="legend"><span class="sw" style="background:#f0883e"></span>train loss
<span class="sw" style="background:#58a6ff"></span>validation loss</p></section>

<section class="card"><h2>2 · Generation snapshots — gibberish → Shakespeare-ish</h2>
<p class="cap">What to notice: same prompt, same sampling settings at three points in training.
Structure (speaker names, line breaks, real words) emerges before meaning does.</p>
<div class="grid" id="gens"></div></section>

<section class="card"><h2>3 · Next-token predictions — the model's whole job, one step</h2>
<p class="cap">What to notice: the model outputs a probability for every token in the vocabulary.
Drag temperature: low = sharp and safe, high = flat and wild. Bars recompute live from the real logits.</p>
<p class="sub" id="predPrompt"></p>
<label>Temperature <input type="range" id="temp" min="0.2" max="2" step="0.05" value="1">
<b id="tempVal">1.00</b></label>
<div id="bars" style="margin-top:14px"></div></section>

<section class="card"><h2>4 · Attention maps — who looks at whom</h2>
<p class="cap">What to notice: each row is a token deciding where to gather information from earlier tokens
(only the lower triangle is allowed — no peeking at the future). Different heads learn different patterns:
some stare at the previous token, some at the speaker name, some spread out.</p>
<p class="sub" id="attnPrompt"></p>
<label>Layer <select id="attnLayer"></select></label>
<label>Head <select id="attnHead"></select></label>
<canvas id="attn" width="920" height="560" style="margin-top:12px"></canvas></section>

<section class="card"><h2>5 · Weight changes — what training actually moved</h2>
<p class="cap">What to notice: bright cells = weights that changed most between step 0 and the end.
Left: token embeddings for the 96 most frequent tokens. Right: layer-0 attention QKV projection (pooled).
Below: average change per part of the network — embeddings and early layers usually move most.</p>
<div class="grid">
<div><p class="sub">Token embedding Δ (96 frequent tokens × 128 dims, pooled)</p>
<canvas id="embHeat" width="440" height="440"></canvas></div>
<div><p class="sub">Layer-0 attention QKV Δ (pooled)</p>
<canvas id="qkvHeat" width="440" height="440"></canvas></div></div>
<canvas id="perLayer" width="920" height="300" style="margin-top:16px"></canvas></section>

<section class="card"><h2>6 · Embedding space — tokens finding their neighbors</h2>
<p class="cap">What to notice: each dot is a token's embedding squeezed to 2D (PCA). Before training it's a
random blob; after, tokens used in similar contexts drift together. Toggle to compare.</p>
<label>Show <select id="pcaWhich"><option value="after">after training</option>
<option value="before">before training (step 0)</option></select></label>
<canvas id="pca" width="920" height="520" style="margin-top:12px"></canvas>
<p class="legend" id="pcaVar"></p></section>

<footer>Generated by <code>visualize.py</code> — re-run it to regenerate this page from a fresh training run.
Model: <span id="footCfg"></span></footer>
</main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const C = D.config;
$("stats").innerHTML = [
 [C.params.toLocaleString(),"parameters"],[C.steps,"training steps"],
 [D.losses[D.losses.length-1].train,"final train loss"],
 [D.losses[D.losses.length-1].val,"final val loss"],
 [C.layers+" layers · "+C.heads+" heads","architecture"],
 [C.vocab,"BPE vocab"],[C.corpus_tokens.toLocaleString(),"corpus tokens"],
 [C.seconds+"s","training time"]
].map(([v,l])=>`<div class="stat"><b>${v}</b><span>${l}</span></div>`).join("");
$("footCfg").textContent = `${C.layers} layers, ${C.heads} heads, width ${C.embd}, context ${C.block}, batch ${C.batch}.`;

// ---- loss chart
(function(){const cv=$("loss"),x=cv.getContext("2d"),W=cv.width,H=cv.height,P=46;
const L=D.losses,maxS=L[L.length-1].step,maxY=Math.ceil(Math.max(...L.map(d=>d.val))*1.05);
x.strokeStyle="#30363d";x.fillStyle="#8b949e";x.font="13px sans-serif";
for(let i=0;i<=4;i++){const y=P+(H-2*P)*i/4,v=maxY*(1-i/4);
x.beginPath();x.moveTo(P,y);x.lineTo(W-14,y);x.stroke();x.fillText(v.toFixed(1),10,y+4);}
x.fillText("step 0",P,H-14);x.fillText("step "+maxS,W-90,H-14);
const line=(key,col)=>{x.strokeStyle=col;x.lineWidth=2.5;x.beginPath();
L.forEach((d,i)=>{const px=P+(W-P-14)*d.step/maxS,py=P+(H-2*P)*(1-d[key]/maxY);
i?x.lineTo(px,py):x.moveTo(px,py);});x.stroke();};
line("val","#58a6ff");line("train","#f0883e");})();

// ---- generations
$("gens").innerHTML = D.generations.map(g=>
`<div class="gen"><h3>step ${g.step}</h3>${g.text.replace(/&/g,"&amp;").replace(/</g,"&lt;")}</div>`).join("");

// ---- next-token bars with temperature
$("predPrompt").textContent = "Prompt: “"+D.pred.prompt.replace(/\n/g,"↵ ")+" …” — predicting the next token:";
function drawBars(){const T=parseFloat($("temp").value);$("tempVal").textContent=T.toFixed(2);
const scaled=D.pred.logits.map(z=>z/T),m=Math.max(...scaled);
const ex=scaled.map(z=>Math.exp(z-m)),sum=ex.reduce((a,b)=>a+b,0);
const probs=ex.map(z=>z/sum);
const top=probs.map((p,i)=>[p,i]).sort((a,b)=>b[0]-a[0]).slice(0,10);
$("bars").innerHTML=top.map(([p,i])=>
`<div class="bar-row"><span class="tok">${JSON.stringify(D.pred.labels[i])}</span>
<div class="bar-track"><div class="bar-fill" style="width:${(p*100).toFixed(1)}%"></div></div>
<span>${(p*100).toFixed(1)}%</span></div>`).join("");}
$("temp").addEventListener("input",drawBars);drawBars();

// ---- attention
const A=D.attention;
$("attnPrompt").textContent="Prompt tokens: "+A.tokens.map(t=>JSON.stringify(t)).join(" ");
A.layers.forEach((_,i)=>$("attnLayer").add(new Option("Layer "+i,i)));
A.layers[0].forEach((_,i)=>$("attnHead").add(new Option("Head "+i,i)));
function drawAttn(){const cv=$("attn"),x=cv.getContext("2d");
const mat=A.layers[+$("attnLayer").value][+$("attnHead").value];
const T=mat.length,lab=120,cell=Math.min((cv.width-lab)/T,(cv.height-30)/T);
x.clearRect(0,0,cv.width,cv.height);x.font="12px ui-monospace,monospace";
for(let r=0;r<T;r++){x.fillStyle="#8b949e";x.textAlign="right";
x.fillText(A.tokens[r].slice(0,14),lab-8,20+r*cell+cell*0.7);
for(let c=0;c<T;c++){const v=mat[r][c];
x.fillStyle=`rgba(240,136,62,${Math.min(1,v*1.15)})`;
x.fillRect(lab+c*cell,20+r*cell,cell-1,cell-1);}}
x.fillStyle="#8b949e";x.textAlign="left";
x.fillText("rows = token asking · columns = token being looked at · brightness = attention weight",lab,cv.height-4);}
$("attnLayer").addEventListener("change",drawAttn);
$("attnHead").addEventListener("change",drawAttn);drawAttn();

// ---- heatmaps
function heat(id,mat){const cv=$(id),x=cv.getContext("2d");
const R=mat.length,Co=mat[0].length,cw=cv.width/Co,ch=cv.height/R;
let mx=0;mat.forEach(r=>r.forEach(v=>mx=Math.max(mx,Math.abs(v))));
mat.forEach((row,r)=>row.forEach((v,c)=>{const t=v/mx;
x.fillStyle=t>=0?`rgba(240,136,62,${Math.abs(t)})`:`rgba(88,166,255,${Math.abs(t)})`;
x.fillRect(c*cw,r*ch,cw+0.5,ch+0.5);}));}
heat("embHeat",D.emb_delta_heat);heat("qkvHeat",D.qkv_delta_heat);

// ---- per-layer bars
(function(){const cv=$("perLayer"),x=cv.getContext("2d"),P=D.per_layer;
const mx=Math.max(...P.map(d=>d.mean_abs_delta)),bw=(cv.width-30)/P.length;
x.font="12px sans-serif";
P.forEach((d,i)=>{const h=(cv.height-60)*d.mean_abs_delta/mx;
x.fillStyle="#f0883e";x.fillRect(20+i*bw,cv.height-36-h,bw-10,h);
x.fillStyle="#8b949e";x.save();x.translate(24+i*bw,cv.height-30);
x.rotate(-0.5);x.textAlign="right";x.fillText(d.label,0,10);x.restore();
x.fillStyle="#e6edf3";x.textAlign="center";
x.fillText(d.mean_abs_delta.toFixed(3),20+i*bw+(bw-10)/2,cv.height-42-h);});
x.fillStyle="#8b949e";x.textAlign="left";
x.fillText("mean |Δ weight| per part of the network",20,18);})();

// ---- PCA scatter
$("pcaVar").textContent=`PCA axes capture ${(D.pca.var[0]*100).toFixed(0)}% + ${(D.pca.var[1]*100).toFixed(0)}% of embedding variance. Labels: a sample of readable word-tokens.`;
function drawPca(){const cv=$("pca"),x=cv.getContext("2d"),pts=D.pca[$("pcaWhich").value];
const all=[...D.pca.before,...D.pca.after];
const xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
const [x0,x1,y0,y1]=[Math.min(...xs),Math.max(...xs),Math.min(...ys),Math.max(...ys)];
const px=v=>40+(cv.width-80)*(v-x0)/(x1-x0),py=v=>cv.height-30-(cv.height-60)*(v-y0)/(y1-y0);
x.clearRect(0,0,cv.width,cv.height);
pts.forEach(p=>{x.fillStyle="rgba(88,166,255,0.55)";x.beginPath();
x.arc(px(p[0]),py(p[1]),3,0,7);x.fill();});
x.font="13px sans-serif";
Object.entries(D.pca.labels).forEach(([i,s])=>{const p=pts[+i];
x.fillStyle="#f0883e";x.beginPath();x.arc(px(p[0]),py(p[1]),3.5,0,7);x.fill();
x.fillStyle="#e6edf3";x.fillText(s,px(p[0])+6,py(p[1])+4);});}
$("pcaWhich").addEventListener("change",drawPca);drawPca();
</script></body></html>
"""

if __name__ == "__main__":
    main()
