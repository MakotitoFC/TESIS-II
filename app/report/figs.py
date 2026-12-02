"""Figuras a 600 DPI. matplotlib (backend Agg) se importa SOLO aqui, al exportar; una figura a la vez."""
from pathlib import Path

DPI = 600
W, H = 6.3, 3.3  # pulgadas: ancho de texto en papel Carta con margenes de 1 in
PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]  # Okabe-Ito (apto daltonismo)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 100})
    return plt


def _save(fig, plt, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return str(path)


def f_cv_rmse(runs, out: Path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(W, H))
    for i, r in enumerate(runs):
        hs = r["horizons"]
        m = [r["aggregate"][str(h)]["rmse"]["mean"] for h in hs]
        ci = [r["aggregate"][str(h)]["rmse"]["ci95"] or 0 for h in hs]
        ax.errorbar([h + (i - len(runs) / 2) * 0.6 for h in hs], m, yerr=ci, marker="o", ms=3, lw=1.2, capsize=2, color=PAL[i % 7], label=r["model"])
    ax.set_xlabel("Horizonte de pronóstico (h)")
    ax.set_ylabel("RMSE (m³ m⁻³)")
    ax.legend(title="Modelo (media ± IC95 %, pliegues externos)")
    return _save(fig, plt, out)


def f_test_rmse(ev, out: Path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(W, H))
    hs = ev["horizons"]
    for i, m in enumerate(ev["models"]):
        y = [ev["metrics"][m][str(h)]["rmse"] for h in hs]
        lo = [ev["metrics"][m][str(h)]["rmse_ci95"][0] for h in hs]
        hi = [ev["metrics"][m][str(h)]["rmse_ci95"][1] for h in hs]
        ax.plot(hs, y, marker="o", ms=3, lw=1.4, color=PAL[i % 7], ls="--" if m == "persistencia" else "-", label=m)
        ax.fill_between(hs, lo, hi, color=PAL[i % 7], alpha=0.15)
    ax.set_xlabel("Horizonte de pronóstico (h)")
    ax.set_ylabel("RMSE en prueba (m³ m⁻³)")
    ax.legend(title="Modelo (banda: IC95 % bootstrap)")
    return _save(fig, plt, out)


def f_roc_pr(ev, out: Path, h="24"):
    plt = _plt()
    e = ev["classification"]["by_horizon"].get(h)
    if not e or e.get("note"):
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, H))
    for i, (m, d) in enumerate(e["models"].items()):
        a.plot(d["roc"]["fpr"], d["roc"]["tpr"], color=PAL[i % 7], lw=1.3, label=f"{m} (AUC {d['auc']:.2f})")
        b.plot(d["pr"]["recall"], d["pr"]["precision"], color=PAL[i % 7], lw=1.3, label=f"{m} (AP {d['ap']:.2f})")
    a.plot([0, 1], [0, 1], color="#999", lw=0.8, ls=":")
    a.set(xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos", title=f"ROC, t+{h} h")
    b.set(xlabel="Recall", ylabel="Precisión", title=f"Precisión-Recall, t+{h} h")
    a.legend(fontsize=6)
    b.legend(fontsize=6)
    return _save(fig, plt, out)


def f_importance(ex, out: Path):
    import numpy as np
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, H))
    imp = ex["importance"][::-1]
    mx = max((abs(x["importance"]) for x in imp), default=0) or 1.0
    exp = int(np.floor(np.log10(mx)))  # escala explicita en el rotulo (evita el '1e-5' suelto del eje)
    a.barh([x["group"] for x in imp], [x["importance"] / 10 ** exp for x in imp], xerr=[x["sd"] / 10 ** exp for x in imp], color=PAL[0], error_kw={"lw": 0.8})
    a.set(xlabel=f"Δ RMSE al permutar (×10$^{{{exp}}}$ m³ m⁻³)", title="Importancia por permutación")
    a.ticklabel_format(axis="x", style="plain")
    d = ex["deletion"]
    for i, (k, lab) in enumerate((("most_important_first", "más importantes primero"), ("least_important_first", "menos importantes primero"))):
        b.plot([c["k"] for c in d[k]], [c["rmse"] for c in d[k]], marker="o", ms=3, color=PAL[i + 1], label=lab)
    b.axhline(d["base_rmse"], color="#999", ls=":", lw=0.8)
    b.set(xlabel="Grupos reemplazados por su media (k)", ylabel="RMSE (m³ m⁻³)", title="Fidelidad (curvas de borrado)")
    b.legend(fontsize=6, loc="center right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    return _save(fig, plt, out)


def f_attention(ex, out: Path):
    a_ = ex.get("attention")
    if not a_:
        return None
    import numpy as np
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1, 1.2]})
    a.plot(a_["lags"], a_["mean"], color=PAL[0], lw=1.2)
    a.axhline(1 / len(a_["mean"]), color="#999", ls=":", lw=0.8)
    a.set(xlabel="Rezago (h; 0 = ahora)", ylabel="Peso de atención medio", title="Atención por rezago")
    im = b.imshow(np.array(a_["heat"]), aspect="auto", cmap="Blues", extent=[-len(a_["mean"]), 0, 24, 0])
    b.set(xlabel="Rezago (h)", ylabel="Hora del día", title="Hora del día × rezago")
    b.grid(False)
    fig.colorbar(im, ax=b, label="peso (bins de 3 h)")
    return _save(fig, plt, out)


SIM_NAMES = {"calendario": "Calendario", "umbral": "Umbral de humedad", "etc100": "ETc 100 %", "mpc": "MPC (AG)", "xgb_ga": "XGBoost + AG", "mpc_lstm": "MPC + LSTM-Attention"}
SIM_COL = {"calendario": "#999999", "umbral": "#E69F00", "etc100": "#0072B2", "mpc": "#D55E00", "xgb_ga": "#009E73", "mpc_lstm": "#CC79A7"}
ADV = ("mpc", "xgb_ga", "mpc_lstm")  # estrategias avanzadas (las que se comparan con las referencias convencionales)


def f_sim_cum(sc, out: Path):
    """Riego acumulado por estrategia durante el ciclo."""
    import numpy as np
    plt = _plt()
    fig, ax = plt.subplots(figsize=(W, H))
    for k in sc["strategies"]:
        n = SIM_NAMES.get(k, k)
        ax.plot(np.arange(1, len(sc["daily"][k]["riego"]) + 1), np.cumsum(sc["daily"][k]["riego"]), color=SIM_COL.get(k, "#000"), lw=1.4, label=n)
    ax.set_xlabel("Día del ciclo")
    ax.set_ylabel("Riego bruto acumulado (mm)")
    ax.legend()
    return _save(fig, plt, out)


def f_sim_theta(sm, sc, out: Path):
    """Humedad de la zona radicular durante 72 h con los limites CC, MAD y PMP."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(W, H))
    L = sm["limits"]
    for k in sc["strategies"]:
        ax.plot(range(len(sc["detail72_theta"][k])), sc["detail72_theta"][k], color=SIM_COL.get(k, "#000"), lw=1.2, label=SIM_NAMES.get(k, k))
    for key, lab, ls in (("cc", "CC", "--"), ("mad", "MAD", "--"), ("pmp", "PMP", ":")):
        ax.axhline(L[key], color="k", ls=ls, lw=0.8)
        ax.text(71, L[key], lab, ha="right", va="bottom", fontsize=7)
    ax.set_xlabel("Horas (mitad del ciclo)")
    ax.set_ylabel("Humedad de la zona radicular (m³ m⁻³)")
    ax.legend(ncol=2, fontsize=6)
    return _save(fig, plt, out)


def f_sim_scenarios(sm, out: Path):
    """Ahorro de agua de las estrategias avanzadas por escenario (negativo = usa MAS agua): izquierda frente a la referencia exigente
    (umbral de humedad), derecha frente al calendario (que depende del sobre-riego supuesto)."""
    import numpy as np
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=False)
    sc = sm["scenarios"]
    adv = [k for k in ADV if k in sm["strategies"]]
    x, w = np.arange(len(sc)), 0.8 / len(adv)
    for ax, base, ttl in zip(axes, ("umbral", "calendario"), ("vs umbral de humedad (referencia exigente)", "vs calendario (sobre-riego supuesto)")):
        for i, k in enumerate(adv):
            ax.bar(x + (i - (len(adv) - 1) / 2) * w, [s["savings_pct"][base][k] for s in sc], w, color=SIM_COL[k], label=SIM_NAMES[k])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([s["name"].replace(" | ", "\n") for s in sc], fontsize=5)
        ax.set_title(ttl, fontsize=7)
        ax.set_ylabel("Ahorro de agua (%)")
    axes[0].legend(fontsize=5)
    return _save(fig, plt, out)


def f_masks(ex, out: Path):
    plt = _plt()
    m = ex["masks"]
    fig, ax = plt.subplots(figsize=(W, H))
    x = [t / 24 for t in m["t_target_h"]]
    ax.plot(x, m["obs"], color="#888", lw=0.9, label="observada")
    ax.plot(x, m["pred"], color=PAL[0], lw=0.9, label=f"predicha t+{m['h']} h")
    ax.plot(x, m["thr"], color="k", ls="--", lw=0.8, label="umbral de riego")
    xs = [(a, b) for a, b, s in zip(x, m["obs"], m["stress"]) if s]
    xa = [(a, b) for a, b, s in zip(x, m["pred"], m["alert"]) if s]
    if xs:
        ax.scatter(*zip(*xs), s=5, color=PAL[1], label="estrés observado", zorder=3)
    if xa:
        ax.scatter(*zip(*xa), s=5, marker="x", color=PAL[4], label="alerta predicha", zorder=3)
    ax.set_xlabel("Tiempo desde el inicio de la serie (días)")
    ax.set_ylabel("Humedad volumétrica (m³ m⁻³)")
    ax.legend(ncol=3, fontsize=6)
    return _save(fig, plt, out)
