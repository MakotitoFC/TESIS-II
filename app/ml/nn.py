"""LSTM y LSTM-Attention (CPU, ligeros). Ventanas construidas por lotes para no ocupar RAM.

Atencion aditiva: e_j = v^T tanh(W h_t + U h_j); alpha = softmax(e); contexto = sum_j alpha_j h_j;
salida multihorizonte de 72 valores (una sola cabeza).
"""
import copy

import numpy as np


def _build(kind, n_in, p, n_out=72):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            h, L, d = p["hidden"], p["layers"], p["dropout"]
            s.lstm = nn.LSTM(n_in, h, L, batch_first=True, dropout=d if L > 1 else 0.0)
            s.attn = kind == "lstm_attn"
            if s.attn:
                s.W, s.U, s.v = nn.Linear(h, h, bias=False), nn.Linear(h, h), nn.Linear(h, 1, bias=False)
            s.drop, s.out = nn.Dropout(d), nn.Linear(h, n_out)

        def forward(s, x):
            H, _ = s.lstm(x)
            ht = H[:, -1]
            if s.attn:
                a = torch.softmax(s.v(torch.tanh(s.W(ht).unsqueeze(1) + s.U(H))).squeeze(-1), dim=1)
                return s.out(s.drop((a.unsqueeze(-1) * H).sum(1))), a
            return s.out(s.drop(ht)), None

    return Net()


def _scaler(prep, train_end_h):
    rows = []
    for s, arr in enumerate(prep.seq):
        n = int(min(len(arr), max(0, np.floor(train_end_h - prep.seq_start_h[s]) + 1)))
        rows.append(arr[:n])
    A = np.concatenate(rows)
    mu, sd = np.nanmean(A, 0), np.nanstd(A, 0)
    sd[sd < 1e-6] = 1.0
    return mu.astype("float32"), sd.astype("float32")


def _batch(prep, rows, mu, sd):
    W = prep.window_h
    X = np.empty((len(rows), W, len(prep.seq_cols)), np.float32)
    for i, r in enumerate(rows):
        p = prep.pos[r]
        X[i] = prep.seq[prep.st[r]][p - W + 1:p + 1]
    return np.nan_to_num((X - mu) / sd, nan=0.0)


def _loss(pred, y):
    import torch

    m = torch.isfinite(y)
    l = torch.nn.functional.huber_loss(pred, torch.where(m, y, torch.zeros_like(y)), reduction="none", delta=1.0)
    return (l * m).sum() / m.sum().clamp(min=1)


def predict_nn(prep, fit, idx, bs=256):
    import torch

    net = fit["net"]
    net.eval()
    out, att = [], []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            p, a = net(torch.from_numpy(_batch(prep, idx[i:i + bs], fit["mu"], fit["sd"])))
            out.append(p.numpy())
            if a is not None:
                att.append(a.numpy())
    P = np.concatenate(out) * fit["ysd"] + fit["ymu"] + prep.y0[idx][:, None]  # delta -> nivel absoluto
    return P, (np.concatenate(att).mean(0) if att else None)


def fit_nn(prep, kind, p, tr, va, max_epochs, patience, threads, seed, fixed_epochs=None):
    """fixed_epochs: entrena exactamente esas epocas (sin tocar val). Si no, early stopping sobre va."""
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = _scaler(prep, float(prep.ot[tr].max()))
    delta = prep.Y[tr] - prep.y0[tr][:, None]  # objetivo = cambio de humedad respecto a hoy
    dsd = float(np.nanstd(delta))
    fit = {"mu": mu, "sd": sd, "ymu": 0.0, "ysd": dsd if dsd > 1e-6 else 1.0}
    net = _build(kind, len(prep.seq_cols), p)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["wd"])
    Y = ((delta - fit["ymu"]) / fit["ysd"]).astype("float32")
    fit["net"] = net
    epochs = fixed_epochs or max_epochs
    best, best_state, best_ep, bad, curve = float("inf"), None, 0, 0, []
    for ep in range(1, epochs + 1):
        net.train()
        perm, tl = rng.permutation(len(tr)), 0.0
        for i in range(0, len(tr), p["batch"]):
            ix = perm[i:i + p["batch"]]
            pred, _ = net(torch.from_numpy(_batch(prep, tr[ix], mu, sd)))
            loss = _loss(pred, torch.from_numpy(Y[ix]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(ix)
        vr = None
        if fixed_epochs is None and va is not None and len(va):
            P, _ = predict_nn(prep, fit, va)
            vr = float(np.sqrt(np.mean((P[:, prep.hcols] - prep.Y[va][:, prep.hcols]) ** 2)))
            if vr < best:
                best, best_state, best_ep, bad = vr, copy.deepcopy(net.state_dict()), ep, 0
            else:
                bad += 1
        curve.append({"epoch": ep, "train_loss": tl / len(tr), "val_rmse": vr})
        if fixed_epochs is None and bad >= patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    fit.update(best_epoch=best_ep or epochs, curve=curve)
    return fit
