"""Generate visualizer.html: replay a recorded student game move by move,
with the model's action probabilities per turn, the training loss curve,
and an eval comparison table. Single self-contained file, no CDN.

    python -m game2048.visualize
"""
from __future__ import annotations

import argparse
import json
import random

from .engine import ACTION_NAMES, game_over, max_tile, move, new_game, spawn
from .evaluate import evaluate_policy, load_student
from .model import predict_probs
from .teacher import heuristic_move, random_move


def record_game(model, seed: int) -> dict:
    rng = random.Random(seed)
    board = new_game(rng)
    score = 0
    frames = []
    while not game_over(board):
        probs = predict_probs(model, board)
        action = max(range(4), key=lambda a: probs[a])
        frames.append({"board": list(board), "action": action,
                       "probs": [round(p, 4) for p in probs], "score": score})
        board, gained, _ = move(board, action)
        score += gained
        board = spawn(board, rng)
    frames.append({"board": list(board), "action": None, "probs": None,
                   "score": score})
    return {"seed": seed, "frames": frames, "final_score": score,
            "max_tile": max_tile(board), "moves": len(frames) - 1}


HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2048 student transformer — game replay</title>
<style>
 body{font-family:system-ui,sans-serif;background:#faf8ef;color:#776e65;margin:0;padding:20px}
 .wrap{max-width:760px;margin:auto}
 h1{font-size:26px;margin:0 0 4px} .sub{color:#a89f91;margin-bottom:16px}
 #board{display:grid;grid-template-columns:repeat(4,84px);gap:8px;background:#bbada0;
   padding:8px;border-radius:8px;width:max-content;margin:12px auto}
 .cell{height:84px;border-radius:6px;display:flex;align-items:center;justify-content:center;
   font-size:26px;font-weight:700;background:#cdc1b4;color:#776e65}
 .t2{background:#eee4da}.t4{background:#ede0c8}.t8{background:#f2b179;color:#fff}
 .t16{background:#f59563;color:#fff}.t32{background:#f67c5f;color:#fff}
 .t64{background:#f65e3b;color:#fff}.t128{background:#edcf72;color:#fff;font-size:22px}
 .t256{background:#edcc61;color:#fff;font-size:22px}.t512{background:#edc850;color:#fff;font-size:22px}
 .t1024{background:#edc53f;color:#fff;font-size:19px}.t2048{background:#edc22e;color:#fff;font-size:19px}
 .big{background:#3c3a32;color:#fff;font-size:19px}
 .controls{text-align:center;margin:10px 0}
 button{font-size:16px;padding:8px 16px;margin:0 4px;border:0;border-radius:6px;
   background:#8f7a66;color:#fff;cursor:pointer}
 input[type=range]{width:80%}
 #meta{text-align:center;font-size:18px;font-weight:600}
 #probs{max-width:420px;margin:12px auto;font-family:monospace}
 .prow{display:flex;align-items:center;gap:8px;margin:3px 0}
 .pbar{height:14px;background:#f2b179;border-radius:3px;min-width:0}
 .chosen{font-weight:700}
 table{border-collapse:collapse;margin:16px auto;background:#fff}
 td,th{padding:6px 14px;border:1px solid #d8d0c3;text-align:right}
 th{background:#eee4da} td:first-child,th:first-child{text-align:left}
 canvas{display:block;margin:8px auto;background:#fff;border:1px solid #d8d0c3}
 .note{color:#a89f91;font-size:14px;text-align:center}
</style></head><body><div class="wrap">
<h1>2048 student transformer</h1>
<div class="sub" id="subtitle"></div>
<div id="meta"></div>
<div id="board"></div>
<div id="probs"></div>
<div class="controls">
 <button id="prev">◀ step</button><button id="play">▶ play</button>
 <button id="next">step ▶</button>
</div>
<div class="controls"><input type="range" id="scrub" min="0" value="0"></div>
<h2>Training loss (cross-entropy vs teacher move)</h2>
<canvas id="loss" width="700" height="220"></canvas>
<p class="note">Same loss as next-token prediction — the "token" is a move.
Watch val accuracy: how often the student's top move equals the teacher's.</p>
<h2>Evaluation (seeded games, same seeds for every policy)</h2>
<div id="eval"></div>
<p class="note">20-turn challenge = score / max tile after exactly 20 moves.</p>
</div>
<script>
const DATA = __DATA__;
const NAMES = ["up","down","left","right"], ARROWS = ["↑","↓","←","→"];
const frames = DATA.game.frames;
let i = 0, timer = null;
const boardEl = document.getElementById('board');
for (let k = 0; k < 16; k++) { const d = document.createElement('div');
  d.className = 'cell'; boardEl.appendChild(d); }
document.getElementById('subtitle').textContent =
  `Round ${DATA.round} · trained on ${DATA.total_teacher_games} teacher games · ` +
  `replay seed ${DATA.game.seed} · final score ${DATA.game.final_score} · ` +
  `max tile ${DATA.game.max_tile} in ${DATA.game.moves} moves`;
const scrub = document.getElementById('scrub');
scrub.max = frames.length - 1;
function tileVal(e){ return e === 0 ? 0 : Math.pow(2, e); }
function render(){
  const f = frames[i];
  [...boardEl.children].forEach((cell, k) => {
    const v = tileVal(f.board[k]);
    cell.textContent = v || '';
    cell.className = 'cell' + (v ? (v > 2048 ? ' big' : ' t' + v) : '');
  });
  document.getElementById('meta').textContent =
    `Turn ${Math.min(i + 1, DATA.game.moves)} / ${DATA.game.moves} · score ${f.score}` +
    (f.action === null ? ' · GAME OVER' : ` · move ${ARROWS[f.action]} ${NAMES[f.action]}`);
  const probsEl = document.getElementById('probs');
  if (f.probs) {
    probsEl.innerHTML = f.probs.map((p, a) =>
      `<div class="prow${a === f.action ? ' chosen' : ''}">` +
      `<span style="width:70px">${ARROWS[a]} ${NAMES[a]}</span>` +
      `<div class="pbar" style="width:${Math.round(p * 220)}px"></div>` +
      `<span>${(p * 100).toFixed(1)}%</span></div>`).join('');
  } else probsEl.innerHTML = '';
  scrub.value = i;
}
function step(d){ i = Math.max(0, Math.min(frames.length - 1, i + d)); render(); }
document.getElementById('prev').onclick = () => step(-1);
document.getElementById('next').onclick = () => step(1);
scrub.oninput = () => { i = +scrub.value; render(); };
document.getElementById('play').onclick = (e) => {
  if (timer) { clearInterval(timer); timer = null; e.target.textContent = '▶ play'; }
  else { timer = setInterval(() => { if (i >= frames.length - 1) {
      clearInterval(timer); timer = null;
      document.getElementById('play').textContent = '▶ play'; }
    else step(1); }, 350); e.target.textContent = '⏸ pause'; }
};
render();
// loss curve
const hist = DATA.history;
const cv = document.getElementById('loss'), ctx = cv.getContext('2d');
if (hist.length) {
  const maxL = Math.max(...hist.map(h => Math.max(h.train_loss, h.val_loss))) * 1.1;
  const X = k => 40 + k * (cv.width - 60) / Math.max(1, hist.length - 1);
  const Y = v => cv.height - 25 - v / maxL * (cv.height - 45);
  ctx.strokeStyle = '#ccc'; ctx.beginPath();
  ctx.moveTo(40, 10); ctx.lineTo(40, cv.height - 25);
  ctx.lineTo(cv.width - 20, cv.height - 25); ctx.stroke();
  ctx.fillStyle = '#776e65'; ctx.font = '12px sans-serif';
  ctx.fillText(maxL.toFixed(1), 8, 18); ctx.fillText('0', 24, cv.height - 22);
  for (const [key, color, label] of [['train_loss','#f59563','train'],
                                     ['val_loss','#8f7a66','val']]) {
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
    hist.forEach((h, k) => k ? ctx.lineTo(X(k), Y(h[key]))
                             : ctx.moveTo(X(k), Y(h[key])));
    ctx.stroke(); ctx.fillStyle = color;
    ctx.fillText(label, cv.width - 90, key === 'train_loss' ? 22 : 38);
  }
  const last = hist[hist.length - 1];
  ctx.fillStyle = '#776e65';
  ctx.fillText(`final val loss ${last.val_loss.toFixed(3)} · val acc ` +
    `${(last.val_acc * 100).toFixed(1)}%`, 46, 22);
}
// eval table
const rows = Object.entries(DATA.eval).map(([name, e]) =>
  `<tr><td>${name}</td><td>${e.games}</td><td>${Math.round(e.avg_score)}</td>` +
  `<td>${Math.round(e.avg_moves)}</td><td>${e.best_max_tile}</td>` +
  `<td>${Math.round(e.challenge20_avg_score)}</td>` +
  `<td>${Math.round(e.challenge20_avg_max_tile)}</td></tr>`).join('');
document.getElementById('eval').innerHTML =
  '<table><tr><th>policy</th><th>games</th><th>avg score</th><th>avg moves</th>' +
  '<th>best tile</th><th>20-turn score</th><th>20-turn max tile</th></tr>' +
  rows + '</table>';
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Build visualizer.html")
    ap.add_argument("--checkpoint", default="checkpoint.pt")
    ap.add_argument("--seed", type=int, default=7, help="replay game seed")
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--out", default="visualizer.html")
    args = ap.parse_args()

    model, student_policy, ckpt = load_student(args.checkpoint)
    game = record_game(model, args.seed)
    print(f"Recorded student game: score {game['final_score']}, "
          f"max tile {game['max_tile']}, {game['moves']} moves")
    print("Evaluating baselines for comparison table...")
    evals = {
        "random": evaluate_policy(lambda b, r: random_move(b, r), args.eval_games),
        "heuristic": evaluate_policy(lambda b, r: heuristic_move(b), args.eval_games),
        "student": evaluate_policy(student_policy, args.eval_games),
    }
    data = {"game": game, "history": ckpt.get("history", []),
            "round": ckpt.get("round", 1),
            "total_teacher_games": ckpt.get("total_teacher_games", 0),
            "eval": evals}
    html = HTML.replace("__DATA__", json.dumps(data))
    with open(args.out, "w") as f:
        f.write(html)
    print(f"Wrote {args.out} ({len(html) // 1024} KB, self-contained)")


if __name__ == "__main__":
    main()
