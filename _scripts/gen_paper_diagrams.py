"""Generate one consistent-style SVG diagram per paper for the publications list.

Usage:  python3 _scripts/gen_paper_diagrams.py images/papers
Add a new paper by adding a `Fig(...)` block below; then set `thumb:` in its _research/*.md file.
"""
import os, sys

OUT = sys.argv[1]
W, H = 960, 600

INK = "#0f2f3a"; MUTED = "#5b6b75"
TEAL, TEAL_S = "#13708a", "#e1f0f3"
GOLD, GOLD_S = "#b8860b", "#fbecc4"
CORAL, CORAL_S = "#c2553d", "#f8e1db"
GREY_S = "#eef0ee"
SERIF = "Georgia, 'Times New Roman', serif"
SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"

def esc(s): return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

class Fig:
    def __init__(self, title, caption):
        self.p = []
        self.title, self.caption = title, caption
    def add(self, s): self.p.append(s)
    def text(self, x, y, s, size=22, weight=600, color=INK, font=SANS, anchor="middle", italic=False):
        st = ' font-style="italic"' if italic else ''
        self.add(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{st}>{esc(s)}</text>')
    def box(self, cx, cy, w, h, label=None, sub=None, kind="teal", size=23, dashed=False, r=14):
        fill, stroke = {"teal": (TEAL_S, TEAL), "gold": (GOLD_S, GOLD), "coral": (CORAL_S, CORAL), "grey": (GREY_S, "#9aa6ad"), "white": ("#ffffff", "#9aa6ad")}[kind]
        da = ' stroke-dasharray="8 6"' if dashed else ''
        self.add(f'<rect x="{cx-w/2}" y="{cy-h/2}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2.5"{da}/>')
        if label:
            if sub:
                self.text(cx, cy - 4, label, size)
                self.text(cx, cy + 24, sub, 17, 400, MUTED)
            else:
                self.text(cx, cy + size * 0.35, label, size)
    def arrow(self, x1, y1, x2, y2, color=INK, dashed=False, width=3):
        da = ' stroke-dasharray="7 6"' if dashed else ''
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" marker-end="url(#ah)"{da}/>')
    def path(self, d, color=INK, width=3, arrow=True, dashed=False, fill="none"):
        da = ' stroke-dasharray="7 6"' if dashed else ''
        me = ' marker-end="url(#ah)"' if arrow else ''
        self.add(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{me}{da}/>')
    def svg(self):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(self.title)}">'
                f'<defs><marker id="ah" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker></defs>'
                f'<rect width="{W}" height="{H}" fill="#fdfbf5"/>')
        title = f'<text x="{W/2}" y="74" font-family="{SERIF}" font-size="50" font-weight="700" fill="{INK}" text-anchor="middle">{esc(self.title)}</text>'
        cap = (f'<text x="{W/2}" y="{H-34}" font-family="{SANS}" font-size="20" font-weight="500" fill="{MUTED}" text-anchor="middle">{esc(self.caption)}</text>')
        return head + title + "".join(self.p) + cap + "</svg>"

def chip(f, x, y, s, kind="gold", w=54):
    f.box(x, y, w, 36, None, kind=kind, r=8)
    f.text(x, y + 7, s, 18, 600, INK, "'SFMono-Regular', Menlo, Consolas, monospace")

figs = {}

# 1. CFA
f = Fig("CFA", "Worst-benchmark forgetting ≤ 9.1% · no curated data needed")
f.box(480, 160, 420, 104, kind="gold")
f.text(480, 145, "Content-free anchors", 23)
for i, t in enumerate(["k3", "#v", "Qz", "@1", "τm", "8x"]):
    chip(f, 480 - 175 + i * 70, 185, t, kind="white")
f.box(230, 315, 300, 88, "Reference model", "frozen")
f.box(730, 315, 300, 88, "RL-trained policy", "single-domain RL")
f.arrow(360, 212, 270, 266); f.arrow(600, 212, 690, 266)
f.box(480, 450, 470, 80, "Fisher-weighted MMD penalty", "between next-token distributions", kind="teal")
f.arrow(230, 360, 330, 405); f.arrow(730, 360, 630, 405)
figs["cfa"] = f

# 2. FastLane
f = Fig("FastLane", "One token per query · up to 30× less compute · ANNS-ready")
f.text(140, 140, "Query tokens", 19, 600, MUTED)
for i in range(6):
    f.box(140, 180 + i * 56, 74, 40, None, kind="teal", r=8)
f.box(380, 320, 220, 130, "Learned router", "picks exactly one token", kind="gold")
for i in range(6):
    f.arrow(178, 180 + i * 56, 268, 320, color="#9aa6ad", width=2)
f.text(600, 140, "Routed token", 19, 600, MUTED)
sel = {3}
for i in range(6):
    f.box(600, 180 + i * 56, 74, 40, None, kind="gold" if i in sel else "grey", dashed=i not in sel, r=8)
f.arrow(492, 320, 560, 320)
f.box(820, 320, 200, 130, "ANNS search", "single-vector lookup", kind="teal")
for i in sel:
    f.arrow(638, 180 + i * 56, 724, 320)
figs["fastlane"] = f

# 3. MIRAGE
def photo(f, cx, cy, w=130, h=104, kind="white"):
    f.box(cx, cy, w, h, None, kind=kind, r=10)
    f.path(f"M{cx-w/2+12},{cy+h/2-14} L{cx-18},{cy-6} L{cx+6},{cy+18} L{cx+22},{cy+2} L{cx+w/2-12},{cy+h/2-14} Z", color=TEAL, width=2.5, arrow=False, fill=TEAL_S)
    f.add(f'<circle cx="{cx+w/2-30}" cy="{cy-h/2+26}" r="11" fill="{GOLD_S}" stroke="{GOLD}" stroke-width="2.5"/>')
f = Fig("MIRAGE", "Prompt-agnostic image immunization · >88% success on closed APIs")
photo(f, 130, 290); f.text(130, 372, "Your photo", 18, 600, MUTED)
f.text(232, 300, "+", 40, 700)
f.box(320, 290, 104, 104, None, kind="white", r=10)
import random; random.seed(3)
for gx in range(6):
    for gy in range(6):
        c = random.choice(["#d8e6ea", "#f1e6c8", "#e9ecef", "#cfdde2"])
        f.add(f'<rect x="{272+gx*16}" y="{242+gy*16}" width="16" height="16" fill="{c}"/>')
f.text(320, 372, "tiny perturbation", 18, 600, MUTED)
f.arrow(380, 290, 430, 290)
photo(f, 510, 290, kind="gold"); f.text(510, 372, "Immunized", 18, 600, GOLD)
f.box(790, 250, 250, 150, None, kind="teal")
f.text(790, 205, "Image-editing API", 21)
f.box(790, 268, 200, 58, "Safety moderation", None, kind="white", size=19)
f.arrow(578, 290, 660, 270)
f.arrow(790, 328, 790, 400)
f.box(790, 445, 250, 72, "Edit refused", "flagged as policy-violating", kind="coral", size=22)
figs["mirage"] = f

# 4. Flex-Act
def mini_act(f, cx, cy, name, pts, kind="white", w=170, h=70):
    f.box(cx, cy, w, h, None, kind=kind, r=10)
    x0, y0 = cx - w / 2 + 14, cy + h / 2 - 14
    d = "M" + " L".join(f"{x0 + px * 64:.1f},{y0 - py * 42:.1f}" for px, py in pts)
    f.path(d, color=GOLD if kind == "gold" else TEAL, width=3, arrow=False)
    f.text(cx + 6, cy + 7, name, 17, 600, INK, anchor="start")
acts = {
    "ReLU": [(0, 0.1), (0.5, 0.1), (1, 1)],
    "Tanh": [(0, 0.05), (0.3, 0.12), (0.5, 0.5), (0.7, 0.88), (1, 0.95)],
    "Sigmoid": [(0, 0.08), (0.25, 0.15), (0.5, 0.5), (0.75, 0.85), (1, 0.92)],
    "Identity": [(0, 0), (1, 1)],
    "Leaky": [(0, 0.2), (0.5, 0.3), (1, 1)],
}
f = Fig("Flex-Act", "Pick the right activation instead of learning a new one")
f.text(170, 128, "Activation library", 19, 600, MUTED)
for i, (n, pts) in enumerate(acts.items()):
    mini_act(f, 170, 170 + i * 80, n, pts)
    f.arrow(257, 170 + i * 80, 368, 330, color="#9aa6ad", width=2)
f.box(480, 330, 220, 120, "Gumbel-Softmax", "discrete yet differentiable", kind="gold", size=22)
f.arrow(592, 330, 660, 330)
f.box(790, 330, 230, 170, None, kind="teal")
f.text(790, 280, "Selected for the task", 19, 600, MUTED)
x0, y0 = 700, 385
f.path(f"M{x0},{y0} L{x0+90},{y0} L{x0+180},{y0-80}", color=GOLD, width=5, arrow=False)
f.text(790, 405, "ReLU", 20)
figs["flexact"] = f

# 5. RGD
def bars(f, x0, base, vals, kind, maxh=150, bw=34, gap=16):
    for i, v in enumerate(vals):
        h = v * maxh
        fill, stroke = (TEAL_S, TEAL) if kind == "teal" else (GOLD_S, GOLD)
        f.add(f'<rect x="{x0 + i * (bw + gap)}" y="{base - h}" width="{bw}" height="{h}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>')
    f.add(f'<line x1="{x0-10}" y1="{base}" x2="{x0 + len(vals) * (bw + gap)}" y2="{base}" stroke="{INK}" stroke-width="2"/>')
import math
losses = [0.3, 0.75, 0.45, 1.0, 0.2]
w = [math.exp(2.2 * l) for l in losses]; w = [x / max(w) for x in w]
f = Fig("RGD", "Drop-in for SGD / Adam · +1.01% for ViT on ImageNet-1K")
bars(f, 90, 330, [l for l in losses], "teal")
f.text(205, 365, "Per-sample losses ℓᵢ", 19, 600, MUTED)
f.box(480, 260, 230, 100, "wᵢ ∝ exp(ℓᵢ / τ)", "KL-DRO weights", kind="gold", size=24)
f.arrow(340, 260, 360, 260); f.arrow(600, 260, 640, 260)
bars(f, 655, 330, w, "gold")
f.text(770, 365, "Re-weighted samples", 19, 600, MUTED)
f.box(480, 460, 520, 70, "θ ← θ − η Σᵢ wᵢ ∇ℓᵢ", None, kind="teal", size=24)
f.path("M770,380 C770,440 760,460 745,460", arrow=True)
figs["rgd"] = f

# 6. EHI
f = Fig("EHI", "+1.45% MRR@10 on MS MARCO at the same compute")
f.box(120, 230, 150, 64, "Query", None, kind="white", size=21)
f.box(120, 400, 150, 64, "Document", None, kind="white", size=21)
f.box(330, 315, 170, 190, None, kind="teal")
f.text(330, 308, "Dual", 23)
f.text(330, 338, "encoder", 23)
f.arrow(196, 230, 243, 280); f.arrow(196, 400, 243, 350)
f.add(f'<rect x="228" y="150" width="690" height="330" rx="22" fill="none" stroke="{GOLD}" stroke-width="2.5" stroke-dasharray="9 7"/>')
f.add(f'<rect x="470" y="136" width="230" height="30" rx="8" fill="#fdfbf5"/>')
f.text(585, 158, "jointly optimized end-to-end", 17, 600, GOLD)
f.arrow(416, 315, 520, 315)
nodes = {"r": (700, 215), "a": (610, 315), "b": (790, 315), "a1": (560, 415), "a2": (660, 415), "b1": (740, 415), "b2": (840, 415)}
edges = [("r", "a"), ("r", "b"), ("a", "a1"), ("a", "a2"), ("b", "b1"), ("b", "b2")]
hot = {("r", "a"), ("a", "a2")}
for u, v in edges:
    (x1, y1), (x2, y2) = nodes[u], nodes[v]
    f.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{GOLD if (u, v) in hot else "#9aa6ad"}" stroke-width="{5 if (u, v) in hot else 2.5}"/>')
for k, (x, y) in nodes.items():
    on = k in ("r", "a", "a2")
    f.add(f'<circle cx="{x}" cy="{y}" r="22" fill="{GOLD_S if on else TEAL_S}" stroke="{GOLD if on else TEAL}" stroke-width="2.5"/>')
f.text(700, 465, "learned tree index + path embeddings", 18, 600, MUTED)
figs["ehi"] = f

# 7. IER
f = Fig("IER", "Sample the experience leading up to surprising events")
n, x0, cw, y = 22, 70, 37, 330
piv = [6, 13, 20]
for i in range(n):
    kind = "gold" if i in piv else "teal"
    f.box(x0 + i * cw + cw / 2, y, cw - 6, 54, None, kind=kind, r=6)
for p in piv:
    cx = x0 + p * cw + cw / 2
    f.path(f"M{cx},{y-34} L{cx},{y-110}", color=GOLD, width=3, arrow=False)
    f.add(f'<polygon points="{cx-14},{y-110} {cx+14},{y-110} {cx},{y-136}" fill="{GOLD}"/>')
    x_end = x0 + (p - 4) * cw + 6
    f.path(f"M{cx - cw/2 + 4},{y+50} L{cx - cw/2 + 4},{y+70} L{x_end},{y+70} L{x_end},{y+50}", color=TEAL, width=3, arrow=False)
    f.arrow(cx - 6, y + 98, x_end + 30, y + 98, color=TEAL)
f.text(x0 + 6 * cw + 18, y - 150, "surprise", 18, 600, GOLD)
f.text(x0 + 6 * cw - 60, y + 128, "batch", 18, 600, TEAL)
f.text(x0 - 6, y - 50, "Replay buffer", 19, 600, MUTED, anchor="start")
f.arrow(x0 + n * cw - 120, y + 160, x0 + n * cw - 4, y + 160, color=MUTED, width=2)
f.text(x0 + n * cw - 130, y + 166, "time", 18, 500, MUTED, anchor="end")
figs["ier"] = f

# 8. Diversity in meta-learning
f = Fig("Diversity in Meta-Learning", "More task diversity is not always better")
pal_low = [TEAL_S] * 9
pal_mid = [TEAL_S, GOLD_S, TEAL_S, GREY_S, TEAL_S, GOLD_S, GREY_S, TEAL_S, TEAL_S]
pal_high = [TEAL_S, GOLD_S, CORAL_S, GREY_S, "#dfe8d3", GOLD_S, CORAL_S, TEAL_S, "#e6dcef"]
for j, (lab, pal) in enumerate([("Low diversity", pal_low), ("Uniform", pal_mid), ("High diversity", pal_high)]):
    cx = 200 + j * 280
    f.box(cx, 225, 200, 160, None, kind="white")
    for k, c in enumerate(pal):
        gx, gy = k % 3, k // 3
        f.add(f'<rect x="{cx-66+gx*46}" y="{170+gy*38}" width="38" height="30" rx="5" fill="{c}" stroke="#9aa6ad" stroke-width="1.5"/>')
    f.text(cx, 330, lab, 19, 600, MUTED)
    f.arrow(cx, 345, 480 + (cx - 480) * 0.35, 400)
f.box(480, 445, 380, 80, "Meta-learner", "similar performance across samplers", kind="gold")
figs["diversity"] = f

# 9. Adversarial MT-RL
f = Fig("Adversarial Multi-Task RL", "An adversary drives better exploration")
f.box(110, 315, 150, 80, "New task", None, kind="white", size=21)
f.box(300, 315, 150, 80, "Encoder", None, kind="teal", size=21)
f.arrow(185, 315, 225, 315)
f.box(540, 205, 250, 92, "Adversarial skill", "tries to make it fail", kind="coral", size=21)
f.box(540, 425, 250, 92, "Protagonist skill", "learns to succeed", kind="teal", size=21)
f.arrow(375, 300, 415, 225); f.arrow(375, 330, 415, 405)
f.path("M540,251 L540,379", color=CORAL, dashed=True)
f.text(555, 322, "challenges", 17, 600, CORAL, anchor="start")
f.box(820, 315, 150, 80, "Policy", None, kind="gold", size=21)
f.arrow(665, 225, 745, 300); f.arrow(665, 405, 745, 330)
figs["adversarial"] = f

# 10. eDarkFind
f = Fig("eDarkFind", "Unsupervised Sybil-account linking · 98% accuracy")
views = [("Text (BERT)", 160), ("Stylometry", 245), ("Location", 330), ("Drug ontology", 415)]
for lab, y in views:
    f.box(150, y, 200, 62, lab, None, kind="white", size=19)
    f.arrow(252, y, 335, 290 + (y - 290) * 0.2)
f.box(430, 290, 180, 130, None, kind="gold")
f.text(430, 284, "Multi-view", 23)
f.text(430, 314, "embedding", 23)
f.arrow(522, 290, 590, 290)
f.add(f'<ellipse cx="760" cy="215" rx="140" ry="70" fill="{TEAL_S}" stroke="{TEAL}" stroke-width="2.5"/>')
f.add(f'<ellipse cx="760" cy="395" rx="140" ry="70" fill="{GOLD_S}" stroke="{GOLD}" stroke-width="2.5"/>')
def acct(x, y, shape, color):
    if shape == "c": f.add(f'<circle cx="{x}" cy="{y}" r="15" fill="#fff" stroke="{color}" stroke-width="3"/>')
    elif shape == "s": f.add(f'<rect x="{x-14}" y="{y-14}" width="28" height="28" rx="4" fill="#fff" stroke="{color}" stroke-width="3"/>')
    else: f.add(f'<polygon points="{x},{y-17} {x+16},{y+12} {x-16},{y+12}" fill="#fff" stroke="{color}" stroke-width="3"/>')
for (x, y, s) in [(690, 205, "c"), (760, 235, "s"), (830, 200, "t")]: acct(x, y, s, TEAL)
for (x, y, s) in [(700, 395, "s"), (770, 375, "t"), (830, 410, "c")]: acct(x, y, s, GOLD)
f.text(760, 162, "Vendor A", 18, 600, TEAL); f.text(760, 485, "Vendor B", 18, 600, GOLD)
figs["edarkfind"] = f

# 11. IoT malware
f = Fig("IoT Malware Detection", "Raw bytes in, no domain knowledge · 99.01% accuracy")
bytes_ = ["7F", "45", "4C", "46", "02", "01", "01", "00", "B4", "9C"]
f.text(250, 170, "Raw binary byte sequence", 19, 600, MUTED)
for i, b in enumerate(bytes_):
    chip(f, 70 + i * 40, 215, b, kind="white" if i % 3 else "teal", w=36)
f.arrow(250, 245, 250, 290)
f.box(250, 350, 400, 110, None, kind="teal")
f.text(250, 340, "Neural network", 23)
f.text(250, 368, "temporal dynamics + spatial content", 17, 400, MUTED)
f.arrow(452, 330, 630, 245); f.arrow(452, 370, 630, 445)
f.box(760, 235, 230, 80, "Malware", None, kind="coral", size=23)
f.box(760, 455, 230, 80, "Benign", None, kind="teal", size=23)
figs["iot"] = f

os.makedirs(OUT, exist_ok=True)
for k, fig in figs.items():
    open(os.path.join(OUT, k + ".svg"), "w").write(fig.svg())
print("wrote", len(figs))
