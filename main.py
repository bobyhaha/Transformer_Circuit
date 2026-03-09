"""
Replication of:
  "A Mathematical Framework for Transformer Circuits"
  Elhage, Nanda, Olsson et al. — Anthropic, 2021
  https://transformer-circuits.pub/2021/framework/index.html

Dataset: TinyShakespeare — real natural language with genuine repetition
patterns (character names, phrases, dialogue) that actually reward
induction head formation, unlike random token sequences.

Key insight: induction heads only form because they are genuinely useful
on real text. Shakespeare has heavy repetition of character names, speech
patterns, and phrases — exactly the structure induction heads exploit.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
import math, copy, os, urllib.request

torch.manual_seed(42); np.random.seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


# ═════════════════════════════════════════════════════════════════════════════
# 1.  TINESHAKESPEARE  — character-level tokenisation
# ═════════════════════════════════════════════════════════════════════════════

def get_shakespeare(seq_len=128, batch_size=64, train_frac=0.9):
    url  = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    path = "/tmp/shakespeare.txt"
    if not os.path.exists(path):
        print("  Downloading TinyShakespeare...")
        urllib.request.urlretrieve(url, path)
    with open(path) as f:
        text = f.read()

    chars      = sorted(set(text))
    vocab      = {c: i for i, c in enumerate(chars)}
    inv_vocab  = {i: c for c, i in vocab.items()}
    vocab_size = len(chars)
    print(f"  {len(text):,} chars | vocab_size={vocab_size}")
    print(f"  Sample: {repr(text[:80])}")

    data = torch.tensor([vocab[c] for c in text], dtype=torch.long)
    n    = int(len(data) * train_frac)

    class CharDS(Dataset):
        def __init__(self, d):
            self.d = d
        def __len__(self):
            return len(self.d) - seq_len
        def __getitem__(self, i):
            return self.d[i : i + seq_len + 1]

    tr = DataLoader(CharDS(data[:n]), batch_size=batch_size, shuffle=True,  num_workers=0)
    va = DataLoader(CharDS(data[n:]), batch_size=batch_size, shuffle=False, num_workers=0)
    return tr, va, vocab_size, vocab, inv_vocab


# ═════════════════════════════════════════════════════════════════════════════
# 2.  MODEL — explicit circuit matrices
# ═════════════════════════════════════════════════════════════════════════════

class AttentionHead(nn.Module):
    """
    W_Q, W_K, W_V, W_O kept separate so we can read off:
      W_QK = W_Q^T W_K   (query-key circuit)
      W_OV = W_V  W_O^T  (output-value circuit)
    directly without any surgery.
    """
    def __init__(self, d_model, d_head):
        super().__init__()
        self.d_head = d_head
        self.W_Q = nn.Linear(d_model, d_head, bias=False)
        self.W_K = nn.Linear(d_model, d_head, bias=False)
        self.W_V = nn.Linear(d_model, d_head, bias=False)
        self.W_O = nn.Linear(d_head,  d_model, bias=False)

    @property
    def W_QK(self):   # (d_model, d_model)
        return self.W_Q.weight.T @ self.W_K.weight

    @property
    def W_OV(self):   # (d_model, d_model)
        return self.W_V.weight.T @ self.W_O.weight.T

    def forward(self, x, mask=None):
        Q = self.W_Q(x); K = self.W_K(x); V = self.W_V(x)
        scores = torch.einsum("btd,bsd->bts", Q, K) / math.sqrt(self.d_head)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        return self.W_O(attn @ V), attn


class AttentionOnlyTransformer(nn.Module):
    """
    Residual stream framework:
      x = W_E(tok) + W_pos(pos)
      each layer: x += sum_h head_h(x)
      logits: W_U(x)  [W_U tied to W_E]
    No MLP layers — isolates all computation to attention circuits.
    """
    def __init__(self, vocab_size, d_model, n_heads, n_layers,
                 max_seq=512, d_head=None):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers   = n_layers
        self.n_heads    = n_heads
        self.d_head     = d_head or d_model // n_heads

        self.W_E   = nn.Embedding(vocab_size, d_model)
        self.W_pos = nn.Embedding(max_seq, d_model)
        self.W_U   = nn.Linear(d_model, vocab_size, bias=False)
        self.W_U.weight = self.W_E.weight   # weight tying

        self.layers = nn.ModuleList([
            nn.ModuleList([AttentionHead(d_model, self.d_head)
                           for _ in range(n_heads)])
            for _ in range(n_layers)
        ])
        self._init()

    def _init(self):
        nn.init.normal_(self.W_E.weight,   std=0.02)
        nn.init.normal_(self.W_pos.weight, std=0.01)
        for layer in self.layers:
            for h in layer:
                nn.init.normal_(h.W_Q.weight, std=0.02)
                nn.init.normal_(h.W_K.weight, std=0.02)
                nn.init.normal_(h.W_V.weight, std=0.02)
                nn.init.zeros_(h.W_O.weight)

    def forward(self, tokens, return_cache=False):
        B, T = tokens.shape
        mask = torch.tril(torch.ones(T, T, device=tokens.device)).unsqueeze(0)
        x    = self.W_E(tokens) + self.W_pos(torch.arange(T, device=tokens.device))

        cache = {"attn_patterns": [], "resid_pre": []}
        for layer in self.layers:
            cache["resid_pre"].append(x.detach())
            pats  = []
            h_out = torch.zeros_like(x)
            for head in layer:
                out, attn = head(x, mask)
                h_out += out
                pats.append(attn.detach())
            x = x + h_out
            cache["attn_patterns"].append(pats)

        logits = self.W_U(x)
        return (logits, cache) if return_cache else logits


# ═════════════════════════════════════════════════════════════════════════════
# 3.  CIRCUIT ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

def virtual_weights(model):
    """
    End-to-end virtual weight matrices.
    OV_full[i,j]: attending to token i boosts logit of token j by this amount
    QK_full[i,j]: token i at query pos attends to token j at key pos by this amount
    """
    W_E = model.W_E.weight
    W_U = model.W_U.weight
    out = {}
    for l, layer in enumerate(model.layers):
        for h, head in enumerate(layer):
            out[f"L{l}H{h}"] = {
                "W_OV":    head.W_OV.detach(),
                "W_QK":    head.W_QK.detach(),
                "OV_full": (W_E @ head.W_OV @ W_U.T).detach(),
                "QK_full": (W_E @ head.W_QK @ W_E.T).detach(),
            }
    return out


def prefix_matching_score(model, seq_len=50, n_trials=50):
    """
    Induction score: on a repeated sequence [A1..An A1..An],
    measures how much position i attends to position i - seq_len + 1
    (one after the first occurrence of the same token).
    High = induction head.
    """
    model.eval()
    scores = {f"L{l}H{h}": [] for l in range(model.n_layers)
                               for h in range(model.n_heads)}
    with torch.no_grad():
        for _ in range(n_trials):
            seq = torch.randint(0, model.vocab_size, (1, seq_len), device=DEVICE)
            rep = seq.repeat(1, 2)
            _, cache = model(rep, return_cache=True)
            for l in range(model.n_layers):
                for h in range(model.n_heads):
                    attn  = cache["attn_patterns"][l][h][0]
                    score = attn.diagonal(-(seq_len - 1))[seq_len:].mean().item()
                    scores[f"L{l}H{h}"].append(score)
    return {k: float(np.mean(v)) for k, v in scores.items()}


def prev_token_score(model, seq_len=64, n_trials=50):
    """
    Previous-token score: how much does each position attend to position i-1.
    High = previous-token head (first component of the induction circuit).
    """
    model.eval()
    scores = {f"L{l}H{h}": [] for l in range(model.n_layers)
                               for h in range(model.n_heads)}
    with torch.no_grad():
        for _ in range(n_trials):
            seq = torch.randint(0, model.vocab_size, (1, seq_len), device=DEVICE)
            _, cache = model(seq, return_cache=True)
            for l in range(model.n_layers):
                for h in range(model.n_heads):
                    attn  = cache["attn_patterns"][l][h][0]
                    score = attn.diagonal(-1).mean().item()
                    scores[f"L{l}H{h}"].append(score)
    return {k: float(np.mean(v)) for k, v in scores.items()}


def composition_scores(model):
    """
    Composition between L0 and L1 heads.
    High K-composition between a prev-token head (L0) and an induction head (L1)
    is the mechanistic signature of the induction circuit.
    """
    if model.n_layers < 2:
        return {}
    out = {}
    for h0, head0 in enumerate(model.layers[0]):
        OV0 = head0.W_OV.detach()
        for h1, head1 in enumerate(model.layers[1]):
            def cs(W):
                c = OV0 @ W
                return (c.norm() / (OV0.norm() * W.norm() + 1e-8)).item()
            out[f"L0H{h0}→L1H{h1}"] = {
                "Q": cs(head1.W_Q.weight.T),
                "K": cs(head1.W_K.weight.T),
                "V": cs(head1.W_V.weight.T),
            }
    return out


def ov_copying_score(model):
    """Diagonal mean of OV_full. Positive = copying head."""
    vw = virtual_weights(model)
    return {name: mats["OV_full"].diagonal().mean().item()
            for name, mats in vw.items()}


def ablation_study(model, val_loader):
    baseline = evaluate_loss(model, val_loader)
    results  = {"baseline": baseline}
    for l in range(model.n_layers):
        for h in range(model.n_heads):
            m = copy.deepcopy(model)
            with torch.no_grad():
                m.layers[l][h].W_O.weight.zero_()
            loss = evaluate_loss(m, val_loader)
            results[f"L{l}H{h}"] = {"loss": loss, "delta": loss - baseline}
            print(f"  Ablate L{l}H{h}: Δloss = +{loss - baseline:.4f}")
    return results


# ═════════════════════════════════════════════════════════════════════════════
# 4.  [A]...[B] → [C]  INDUCTION PATTERN
# ═════════════════════════════════════════════════════════════════════════════

def make_abc_sequence(vocab, inv_vocab, A, B, n_filler=8):
    """
    Construct the explicit [A]...[B] → [C] sequence:

      [A] [filler...] [B] [A] [filler...] [B] →
                                               ↑
                              model should predict [C] = whatever followed [B]
                              the FIRST time, i.e. the token after first [B].

    In the induction head framework:
      - [A] is the "trigger" token (e.g. 'H')
      - [B] is what followed [A] the first time (e.g. 'a')
      - [C] is the prediction — should equal [B] again if induction works

    Here we use the repeated-sequence formulation:
      seq = [A B filler...] repeated twice
      at position len(seq)+1 (second occurrence of A), the model should
      predict B — that is the [A]→[B] induction completing to [C]=B.
    """
    a_tok = vocab[A]
    b_tok = vocab[B]

    # pick random filler tokens (not A or B)
    other = [i for c, i in vocab.items() if c not in (A, B)]
    filler = [other[i % len(other)] for i in range(n_filler)]

    # base pattern: [A, B, filler...]
    base = [a_tok, b_tok] + filler          # length = 2 + n_filler
    # repeated: [A B filler A B filler]
    seq  = base + base                       # length = 2*(2+n_filler)

    return torch.tensor([seq], dtype=torch.long), base, a_tok, b_tok


def test_abc_prediction(model, vocab, inv_vocab, pairs=None, n_filler=8, verbose=True):
    """
    For a set of (A, B) token pairs, construct [A]...[B] → [C] sequences
    and test whether the model predicts [C] = B at the correct position.

    The induction position is:
      pos = len(base) + 1   (position right after the second [A])
      expected prediction = B

    Returns accuracy across all pairs.
    """
    model.eval()
    if pairs is None:
        # Use common Shakespeare bigrams as natural test cases
        pairs = [
            ('H', 'A'), ('t', 'h'), ('a', 'n'), ('i', 'n'),
            ('o', 'u'), ('e', 'r'), ('s', 't'), ('r', 'e'),
            ('C', 'i'), ('w', 'i'),
        ]
        pairs = [(a, b) for a, b in pairs if a in vocab and b in vocab]

    results = []
    with torch.no_grad():
        for A, B in pairs:
            seq, base, a_tok, b_tok = make_abc_sequence(
                vocab, inv_vocab, A, B, n_filler)
            seq = seq.to(DEVICE)

            logits, cache = model(seq, return_cache=True)

            # induction fires at position len(base) (0-indexed) — right after second A
            induction_pos = len(base)          # second occurrence of A
            pred_pos      = induction_pos      # we look at logits HERE to predict next token
            pred_tok      = logits[0, pred_pos].argmax().item()
            pred_char     = inv_vocab[pred_tok]
            correct       = (pred_tok == b_tok)
            top5          = logits[0, pred_pos].topk(5).indices.tolist()
            top5_chars    = [inv_vocab[t] for t in top5]

            results.append({
                "A": A, "B": B,
                "pred": pred_char,
                "correct": correct,
                "top5": top5_chars,
                "seq": seq,
                "cache": cache,
                "base_len": len(base),
            })

            if verbose:
                mark = "✓" if correct else "✗"
                print(f"  [{mark}] [{repr(A)}]...→[{repr(B)}]  "
                      f"predicted: {repr(pred_char)}  "
                      f"top5: {top5_chars}")

    acc = np.mean([r["correct"] for r in results])
    print(f"\n  Induction accuracy: {acc*100:.1f}%  ({sum(r['correct'] for r in results)}/{len(results)})")
    return results, acc


def make_word_abc_sequence(vocab, word_A, word_B, n_filler=12):
    """
    [word_A][word_B][filler...][word_A][word_B][filler...]
    e.g.  A-p-p-l-e-S-w-e-e-t...A-p-p-l-e → S

    The induction position is the first char of the second word_A.
    The model should predict the first char of word_B.
    """
    def enc(w):
        return [vocab[c] for c in w if c in vocab]

    toks_A  = enc(word_A)
    toks_B  = enc(word_B)
    ab_chars = set(word_A + word_B)
    other   = [i for c, i in vocab.items() if c not in ab_chars]
    filler  = [other[i % len(other)] for i in range(n_filler)]

    base          = toks_A + toks_B + filler
    seq           = base + base
    induction_pos = len(base)        # start of second word_A
    expected_tok  = toks_B[0]        # first char of word_B

    return torch.tensor([seq], dtype=torch.long), induction_pos, expected_tok


def test_word_abc_prediction(model, vocab, inv_vocab, word_pairs=None):
    """
    Test [Apple][Sweet]...[Apple] → [Sweet] style induction.
    The induction head matches the first char of word_A to its prior occurrence
    and predicts the first char of word_B — exactly the [A]...[B]→[C] mechanism
    but operating over multi-character words.
    """
    model.eval()
    if word_pairs is None:
        word_pairs = [
            ("Apple",  "Sweet"),
            ("Hello",  "World"),
            ("HAMLET", "speaks"),
            ("the",    "king"),
            ("Enter",  "Romeo"),
            ("my",     "lord"),
        ]
    word_pairs = [(a, b) for a, b in word_pairs
                  if all(c in vocab for c in a + b)]

    results = []
    with torch.no_grad():
        for word_A, word_B in word_pairs:
            seq, ind_pos, exp_tok = make_word_abc_sequence(vocab, word_A, word_B)
            seq = seq.to(DEVICE)
            logits, cache = model(seq, return_cache=True)

            pred_tok  = logits[0, ind_pos].argmax().item()
            correct   = (pred_tok == exp_tok)
            top5      = [inv_vocab[t] for t in logits[0, ind_pos].topk(5).indices.tolist()]

            results.append({
                "word_A": word_A, "word_B": word_B,
                "expected": inv_vocab[exp_tok],
                "predicted": inv_vocab[pred_tok],
                "correct": correct,
                "top5": top5,
                "seq": seq, "cache": cache,
                "ind_pos": ind_pos,
            })

            mark = "✓" if correct else "✗"
            print(f"  [{mark}] [{word_A}][{word_B}]...→  "
                  f"expected {repr(inv_vocab[exp_tok])}, "
                  f"got {repr(inv_vocab[pred_tok])}  "
                  f"top5={top5}")

    acc = np.mean([r["correct"] for r in results])
    print(f"\n  Word-level induction accuracy: {acc*100:.1f}%")
    return results, acc


def plot_abc_patterns(results, inv_vocab, n_show=4):
    """
    For the first n_show (A,B) pairs, plot:
      - The full attention pattern of all heads at the induction position
      - Highlight: where does each head attend when positioned at second [A]?
      - Mark [A] positions and [B] positions on the x-axis
    """
    n_show   = min(n_show, len(results))
    examples = results[:n_show]

    for ex in examples:
        A, B    = ex["A"], ex["B"]
        cache   = ex["cache"]
        seq     = ex["seq"][0].tolist()
        base_len= ex["base_len"]
        T       = len(seq)
        n_layers= len(cache["attn_patterns"])
        n_heads = len(cache["attn_patterns"][0])

        fig, axes = plt.subplots(n_layers, n_heads,
                                 figsize=(4 * n_heads, 4 * n_layers))
        if n_layers == 1: axes = [axes]
        if n_heads  == 1: axes = [[ax] for ax in axes]

        # label each position
        labels = []
        for i, tok in enumerate(seq):
            c = inv_vocab[tok]
            if i == 0:               labels.append(f"[A]={repr(c)}")
            elif i == 1:             labels.append(f"[B]={repr(c)}")
            elif i == base_len:      labels.append(f"[A]2={repr(c)}")
            elif i == base_len + 1:  labels.append(f"[B]2={repr(c)}")
            else:                    labels.append(repr(c))

        fig.suptitle(
            f"[A]={repr(A)} ... [B]={repr(B)} → predict [C]={repr(B)}\n"
            f"Predicted: {repr(ex['pred'])}  {'✓' if ex['correct'] else '✗'}\n"
            f"Red row = induction position (second [A] at pos {base_len})",
            fontsize=10
        )

        for l in range(n_layers):
            for h in range(n_heads):
                ax   = axes[l][h]
                attn = cache["attn_patterns"][l][h][0].cpu().numpy()  # (T, T)

                im = ax.imshow(attn, cmap="Blues", vmin=0, vmax=1, aspect="auto")

                # highlight the induction row in red
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.axhline(base_len - 0.5, color="red", lw=1.5, alpha=0.7)
                ax.axhline(base_len + 0.5, color="red", lw=1.5, alpha=0.7)

                # mark [A] and [B] columns
                ax.axvline(0        - 0.5, color="green",  lw=1, ls="--", alpha=0.6)
                ax.axvline(0        + 0.5, color="green",  lw=1, ls="--", alpha=0.6)
                ax.axvline(1        - 0.5, color="orange", lw=1, ls="--", alpha=0.6)
                ax.axvline(1        + 0.5, color="orange", lw=1, ls="--", alpha=0.6)

                ax.set_xticks(range(T))
                ax.set_xticklabels(labels, fontsize=5, rotation=90)
                ax.set_yticks(range(T))
                ax.set_yticklabels(labels, fontsize=5)
                ax.set_title(f"L{l}H{h}", fontsize=9)
                plt.colorbar(im, ax=ax, fraction=0.046)

        plt.tight_layout()
        safe = f"{A}_{B}".replace('\n', 'NL').replace(' ', 'SP')
        fname = f"circuits_abc_{safe}.png"
        fig.savefig(f"/mnt/user-data/outputs/{fname}", dpi=120)
        plt.close()
        print(f"  Saved {fname}")


def plot_abc_summary(results_1L, results_2L, inv_vocab):
    """
    Summary bar chart: per-pair induction accuracy for 1L vs 2L model.
    Shows that 2L model (with induction heads) dramatically outperforms 1L.
    """
    pairs    = [f"{r['A']}→{r['B']}" for r in results_1L]
    acc_1L   = [float(r["correct"]) for r in results_1L]
    acc_2L   = [float(r["correct"]) for r in results_2L]

    x    = np.arange(len(pairs))
    w    = 0.35
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(x - w/2, acc_1L, w, label="1-Layer", color="steelblue", alpha=0.8)
    ax.bar(x + w/2, acc_2L, w, label="2-Layer", color="tomato",    alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(pairs, fontsize=9)
    ax.set_ylabel("Correct prediction of [C]")
    ax.set_title("[A]...[B] → [C] Induction Test\n"
                 "2-Layer model (with induction heads) should outperform 1-Layer",
                 fontsize=11)
    ax.set_ylim(0, 1.2); ax.legend()
    ax.axhline(1.0, color="black", lw=0.8, ls="--")

    # overall accuracy annotation
    ax.text(len(pairs) - 1, 1.1,
            f"2L avg: {np.mean(acc_2L)*100:.0f}%\n1L avg: {np.mean(acc_1L)*100:.0f}%",
            ha="right", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    fig.savefig("/mnt/user-data/outputs/circuits_abc_summary.png", dpi=130)
    plt.close()
    print("Saved circuits_abc_summary.png")


# ═════════════════════════════════════════════════════════════════════════════
# 5.  TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def evaluate_loss(model, loader, max_batches=30):
    model.eval()
    total_loss = total_tok = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= max_batches: break
            t = batch.to(DEVICE); x, y = t[:, :-1], t[:, 1:]
            logits = model(x)
            total_loss += F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1), reduction="sum").item()
            total_tok += y.numel()
    return total_loss / total_tok


def train(model, tr, va, n_steps=10_000, lr=1e-3, log_every=500):
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    hist  = {"train": [], "val_steps": [], "val": []}
    it    = iter(tr)

    for step in range(n_steps):
        model.train()
        try:    batch = next(it)
        except StopIteration:
            it = iter(tr); batch = next(it)
        t = batch.to(DEVICE); x, y = t[:, :-1], t[:, 1:]
        loss = F.cross_entropy(
            model(x).reshape(-1, model.vocab_size), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        hist["train"].append(loss.item())

        if step % log_every == 0:
            vl = evaluate_loss(model, va)
            hist["val_steps"].append(step)
            hist["val"].append(vl)
            print(f"  step {step:>6} | train={loss.item():.4f} | val={vl:.4f}")

    return hist


# ═════════════════════════════════════════════════════════════════════════════
# 5.  PLOTS
# ═════════════════════════════════════════════════════════════════════════════

def smooth(x, w=100):
    return np.convolve(x, np.ones(w)/w, mode="valid")


def plot_loss_curves(h0, h1, h2, vocab_size):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(smooth(h0["train"]), color="grey",      lw=1.5, label="0-Layer (bigram)")
    ax.plot(smooth(h1["train"]), color="steelblue", lw=1.5, label="1-Layer attn-only")
    ax.plot(smooth(h2["train"]), color="tomato",    lw=1.5, label="2-Layer attn-only")
    ax.axhline(math.log(vocab_size), color="black", lw=0.8, ls="--",
               label=f"uniform baseline ≈ {math.log(vocab_size):.2f}")
    ax.set_xlabel("Step"); ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Shakespeare: 0L vs 1L vs 2L Attention-Only Transformers\n"
                 "2L learns induction → lower loss via in-context copying")
    ax.legend(); plt.tight_layout()
    fig.savefig("/mnt/user-data/outputs/circuits_loss.png", dpi=130); plt.close()
    print("Saved circuits_loss.png")


def plot_attn_on_shakespeare(cache, layer, text_snippet, title, fname):
    heads = cache["attn_patterns"][layer]
    n_h   = len(heads)
    T     = heads[0].shape[1]
    chars = list(text_snippet)[:T]

    fig, axes = plt.subplots(1, n_h, figsize=(5 * n_h, 5))
    if n_h == 1: axes = [axes]
    for h, ax in enumerate(axes):
        attn = heads[h][0, :T, :T].cpu().numpy()
        im   = ax.imshow(attn, cmap="Blues", vmin=0, vmax=1)
        ticks = [c if i % 5 == 0 else "" for i, c in enumerate(chars)]
        ax.set_xticks(range(len(chars))); ax.set_xticklabels(ticks, fontsize=6, rotation=90)
        ax.set_yticks(range(len(chars))); ax.set_yticklabels(ticks, fontsize=6)
        ax.set_title(f"Head {h}", fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(f"/mnt/user-data/outputs/{fname}", dpi=130); plt.close()
    print(f"Saved {fname}")


def plot_head_scores(ind_1L, ind_2L, prev_1L, prev_2L):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("Head Role Detection on Shakespeare\n"
                 "Induction score (left)  |  Previous-token score (right)", fontsize=12)
    for row, (ind, prev, title) in enumerate([
        (ind_1L, prev_1L, "1-Layer"), (ind_2L, prev_2L, "2-Layer"),
    ]):
        ax = axes[row, 0]
        names = list(ind.keys()); vals = [ind[n] for n in names]
        ax.bar(names, vals, color=["tomato" if v > 0.2 else "steelblue" for v in vals])
        ax.axhline(0.2, color="red", ls="--", lw=1, label="threshold 0.2")
        ax.set_title(f"{title}: Induction Score"); ax.legend()
        ax.set_ylim(0, max(vals) * 1.3 + 0.01)

        ax = axes[row, 1]
        names = list(prev.keys()); vals = [prev[n] for n in names]
        ax.bar(names, vals, color=["darkorange" if v > 0.4 else "steelblue" for v in vals])
        ax.axhline(0.4, color="darkorange", ls="--", lw=1, label="threshold 0.4")
        ax.set_title(f"{title}: Prev-Token Score"); ax.legend()
        ax.set_ylim(0, max(vals) * 1.3 + 0.01)

    plt.tight_layout()
    fig.savefig("/mnt/user-data/outputs/circuits_head_scores.png", dpi=130); plt.close()
    print("Saved circuits_head_scores.png")


def plot_virtual_weights(vw, head_name, inv_vocab):
    V  = len(inv_vocab)
    chars = [inv_vocab[i] for i in range(V)]
    OV = vw[head_name]["OV_full"].cpu().numpy()
    QK = vw[head_name]["QK_full"].cpu().numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    lim = np.abs(OV).max()
    im1 = ax1.imshow(OV, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax1.set_xticks(range(V)); ax1.set_xticklabels(chars, fontsize=6, rotation=90)
    ax1.set_yticks(range(V)); ax1.set_yticklabels(chars, fontsize=6)
    ax1.set_title(f"{head_name}: W_E · W_OV · W_U^T\nPositive diagonal = copying head")
    plt.colorbar(im1, ax=ax1)

    lim = np.abs(QK).max()
    im2 = ax2.imshow(QK, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    ax2.set_xticks(range(V)); ax2.set_xticklabels(chars, fontsize=6, rotation=90)
    ax2.set_yticks(range(V)); ax2.set_yticklabels(chars, fontsize=6)
    ax2.set_title(f"{head_name}: W_E · W_QK · W_E^T\nWhich chars does head attend between?")
    plt.colorbar(im2, ax=ax2)

    plt.tight_layout()
    fname = f"circuits_vw_{head_name}.png"
    fig.savefig(f"/mnt/user-data/outputs/{fname}", dpi=130); plt.close()
    print(f"Saved {fname}")


def plot_composition(comp):
    keys = list(comp.keys())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle("Q/K/V Composition Scores L0→L1\n"
                 "High K-composition: prev-token head (L0) feeds into induction head (L1)", fontsize=11)
    for ax, typ in zip(axes, ["Q", "K", "V"]):
        vals = [comp[k][typ] for k in keys]
        ax.bar(range(len(keys)), vals, color="steelblue")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{typ}-Composition"); ax.set_ylabel("Score")
    plt.tight_layout()
    fig.savefig("/mnt/user-data/outputs/circuits_composition.png", dpi=130); plt.close()
    print("Saved circuits_composition.png")


def plot_ablation(abl):
    names  = [k for k in abl if k != "baseline"]
    deltas = [abl[k]["delta"] for k in names]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(names, deltas, color=["tomato" if d > 0.05 else "steelblue" for d in deltas])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Δ Loss after ablation")
    ax.set_title(f"Causal Ablation — 2L Model  (baseline loss={abl['baseline']:.4f})\n"
                 "Red heads are causally important for performance")
    plt.tight_layout()
    fig.savefig("/mnt/user-data/outputs/circuits_ablation.png", dpi=130); plt.close()
    print("Saved circuits_ablation.png")


def plot_induction_patterns(model_2L, vocab, seq_len=25):
    """Attention on REPEATED real Shakespeare text — shows induction stripe."""
    with open("/tmp/shakespeare.txt") as f:
        text = f.read()
    snippet = text[200 : 200 + seq_len]
    tokens  = torch.tensor([[vocab[c] for c in snippet]], device=DEVICE)
    rep_tok = tokens.repeat(1, 2)
    chars   = list(snippet + snippet)
    T       = rep_tok.shape[1]

    model_2L.eval()
    with torch.no_grad():
        _, cache = model_2L(rep_tok, return_cache=True)

    n_h = model_2L.n_heads
    fig, axes = plt.subplots(2, n_h, figsize=(5 * n_h, 9))
    fig.suptitle(f"Attention on REPEATED Shakespeare snippet (len={seq_len})\n"
                 "Induction heads show off-diagonal stripe at offset -seq_len+1", fontsize=11)
    for l in range(2):
        for h in range(n_h):
            ax   = axes[l, h] if n_h > 1 else axes[l]
            attn = cache["attn_patterns"][l][h][0].cpu().numpy()
            im   = ax.imshow(attn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ticks = [c if i % 5 == 0 else "" for i, c in enumerate(chars)]
            ax.set_xticks(range(T)); ax.set_xticklabels(ticks, fontsize=5, rotation=90)
            ax.set_yticks(range(T)); ax.set_yticklabels(ticks, fontsize=5)
            ax.set_title(f"L{l}H{h}", fontsize=9)
            plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    fig.savefig("/mnt/user-data/outputs/circuits_induction_patterns.png", dpi=130)
    plt.close()
    print("Saved circuits_induction_patterns.png")


# ═════════════════════════════════════════════════════════════════════════════
# 6.  MAIN
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    SEQ_LEN    = 128
    BATCH_SIZE = 64
    D_MODEL    = 128
    D_HEAD     = 32
    N_STEPS    = 10_000

    tr, va, V, vocab, inv_vocab = get_shakespeare(SEQ_LEN, BATCH_SIZE)

    # ── 0-Layer: bigram model ─────────────────────────────────────────────────
    print("\n=== 0-Layer (bigram) ===")
    class ZeroLayer(nn.Module):
        def __init__(self, V, D):
            super().__init__()
            self.W_E = nn.Embedding(V, D); self.W_U = nn.Linear(D, V, bias=False)
            self.W_U.weight = self.W_E.weight
            self.vocab_size = V
        def forward(self, x):
            return self.W_U(self.W_E(x))

    m0 = ZeroLayer(V, D_MODEL).to(DEVICE)
    h0 = train(m0, tr, va, n_steps=N_STEPS, lr=1e-2)

    # ── 1-Layer ───────────────────────────────────────────────────────────────
    print("\n=== 1-Layer ===")
    m1 = AttentionOnlyTransformer(V, D_MODEL, n_heads=4, n_layers=1, d_head=D_HEAD).to(DEVICE)
    print(f"  Params: {sum(p.numel() for p in m1.parameters()):,}")
    h1 = train(m1, tr, va, n_steps=N_STEPS, lr=1e-3)

    # ── 2-Layer ───────────────────────────────────────────────────────────────
    print("\n=== 2-Layer ===")
    m2 = AttentionOnlyTransformer(V, D_MODEL, n_heads=4, n_layers=2, d_head=D_HEAD).to(DEVICE)
    print(f"  Params: {sum(p.numel() for p in m2.parameters()):,}")
    h2 = train(m2, tr, va, n_steps=N_STEPS, lr=1e-3)

    # ── Loss curves ───────────────────────────────────────────────────────────
    plot_loss_curves(h0, h1, h2, V)

    # ── Attention patterns on real Shakespeare ────────────────────────────────
    snippet = "First Citizen:\nBefore we proceed any further"
    tok_ids = torch.tensor([[vocab[c] for c in snippet[:SEQ_LEN]]], device=DEVICE)
    m1.eval(); m2.eval()
    with torch.no_grad():
        _, c1 = m1(tok_ids, return_cache=True)
        _, c2 = m2(tok_ids, return_cache=True)
    plot_attn_on_shakespeare(c1, 0, snippet, "1L — Attention on Shakespeare", "circuits_attn_1L.png")
    plot_attn_on_shakespeare(c2, 0, snippet, "2L — Layer 0 Attention", "circuits_attn_2L_L0.png")
    plot_attn_on_shakespeare(c2, 1, snippet, "2L — Layer 1 Attention", "circuits_attn_2L_L1.png")

    # ── Induction & prev-token scores ─────────────────────────────────────────
    print("\nComputing head scores...")
    ind_1L  = prefix_matching_score(m1)
    ind_2L  = prefix_matching_score(m2)
    prev_1L = prev_token_score(m1)
    prev_2L = prev_token_score(m2)

    print("\n2L induction scores:")
    for k, v in sorted(ind_2L.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v:.4f}" + (" ← induction head" if v > 0.2 else ""))
    print("2L prev-token scores:")
    for k, v in sorted(prev_2L.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v:.4f}" + (" ← prev-token head" if v > 0.4 else ""))

    plot_head_scores(ind_1L, ind_2L, prev_1L, prev_2L)

    # ── Virtual weights ───────────────────────────────────────────────────────
    print("\nComputing virtual weights...")
    vw2 = virtual_weights(m2)
    for name in vw2:
        plot_virtual_weights(vw2, name, inv_vocab)
    print("OV copying scores:", {n: f"{ov_copying_score(m2)[n]:+.4f}" for n in vw2})

    # ── Composition ───────────────────────────────────────────────────────────
    print("\nComposition scores:")
    comp = composition_scores(m2)
    for k, v in comp.items():
        print(f"  {k}: Q={v['Q']:.4f}  K={v['K']:.4f}  V={v['V']:.4f}")
    plot_composition(comp)

    # ── Ablation ──────────────────────────────────────────────────────────────
    print("\nAblation study...")
    abl = ablation_study(m2, va)
    plot_ablation(abl)

    # ── Induction patterns on repeated Shakespeare ────────────────────────────
    plot_induction_patterns(m2, vocab, seq_len=25)

    # ── [A]...[B] → [C] explicit induction test ───────────────────────────────
    print("\n" + "="*55)
    print("[A]...[B] → [C] Explicit Induction Pattern Test")
    print("="*55)
    print("""
    We construct sequences of the form:
      [A] [filler...] [B] [A] [filler...] [B] ...
                           ↑
      At the second [A], an induction head should:
        1. Match [A] to its first occurrence via the QK circuit
        2. Attend to the token AFTER the first [A] (which is [B])
        3. Copy [B] into the residual stream via the OV circuit
        4. Model predicts [C] = [B]
    """)

    # Common Shakespeare bigrams as test pairs
    test_pairs = [
        ('H', 'A'), ('t', 'h'), ('a', 'n'), ('i', 'n'),
        ('o', 'u'), ('e', 'r'), ('s', 't'), ('r', 'e'),
        ('C', 'i'), ('w', 'i'),
    ]
    test_pairs = [(a, b) for a, b in test_pairs if a in vocab and b in vocab]

    print("\n--- 1-Layer model ---")
    res_1L, acc_1L = test_abc_prediction(m1, vocab, inv_vocab, test_pairs)

    print("\n--- 2-Layer model ---")
    res_2L, acc_2L = test_abc_prediction(m2, vocab, inv_vocab, test_pairs)

    # Attention pattern plots for first 4 pairs on the 2L model
    print("\nPlotting attention patterns for [A]...[B]→[C] sequences...")
    plot_abc_patterns(res_2L, inv_vocab, n_show=4)

    # Summary comparison
    plot_abc_summary(res_1L, res_2L, inv_vocab)

    # ── Word-level [Apple][Sweet]...[Apple] → [Sweet] test ────────────────────
    print("\n" + "="*55)
    print("Word-level [Apple][Sweet]...[Apple] → [Sweet] Test")
    print("="*55)

    word_pairs = [
        ("Apple",  "Sweet"),
        ("Hello",  "World"),
        ("HAMLET", "speaks"),
        ("the",    "king"),
        ("Enter",  "Romeo"),
        ("my",     "lord"),
    ]

    print("\n--- 1-Layer model ---")
    wres_1L, wacc_1L = test_word_abc_prediction(m1, vocab, inv_vocab, word_pairs)

    print("\n--- 2-Layer model ---")
    wres_2L, wacc_2L = test_word_abc_prediction(m2, vocab, inv_vocab, word_pairs)

    print("\n✓ Done. Outputs:")
    for f in [
        "circuits_loss.png              — 0L vs 1L vs 2L training loss",
        "circuits_attn_1L.png           — attention on real Shakespeare, 1L",
        "circuits_attn_2L_L0/L1.png     — 2L model attention per layer",
        "circuits_head_scores.png       — induction + prev-token scores",
        "circuits_vw_L*.png             — QK/OV virtual weight matrices",
        "circuits_composition.png       — Q/K/V composition L0→L1",
        "circuits_ablation.png          — causal ablation study",
        "circuits_induction_patterns.png— attn on repeated Shakespeare",
        "circuits_abc_*.png             — [A]...[B]→[C] attention patterns",
        "circuits_abc_summary.png       — 1L vs 2L induction accuracy",
    ]:
        print(f"  {f}")