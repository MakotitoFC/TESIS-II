"""KPIs de una simulacion. TODOS llevan provenance 'simulado'; nada de aqui es ahorro medido."""
import numpy as np

PROVENANCE = "simulado"


def kpis(rec, par, ky, ym_kg_ha=None, kwh_m3=0.4, price_kwh=0.12):
    """Balance: dS = I*eff + P_ef - ETa - DP (error de cierre incluido). Rendimiento relativo por Stewart/FAO-33."""
    irr, dp, ro = float(rec["u"].sum()), float(rec["dp"].sum()), float(rec["ro"].sum())
    eta, etp = float(rec["etc"].sum()), float(rec["etp"].sum())
    ds = (float(rec["theta"][-1]) - float(rec["theta0"])) * 1000 * par["zr"]
    closure = ds - (irr * par["eff"] + float(rec["pe"].sum()) - eta - dp)  # debe ser ~0 (conservacion de agua)
    stress = int(np.sum((rec["ks"] < 0.7) & (rec["etp"] > 0.05)))
    rel = float(max(0.0, 1.0 - ky * (1.0 - eta / etp))) if etp > 0 else 1.0
    # Riego ajustado = riego bruto corregido por el agua que queda de mas (o de menos) almacenada al terminar el ciclo (misma humedad inicial).
    # Compara estrategias con igual estado final del suelo: ETa + DP - P_efectiva, expresado como riego bruto.
    out = {"riego_mm": irr, "riego_ajustado_mm": irr - ds / par["eff"], "percolacion_mm": dp, "escorrentia_mm": ro, "eta_mm": eta, "etc_pot_mm": etp, "delta_almacenamiento_mm": ds,
           "rendimiento_relativo": rel, "horas_estres_severo": stress, "eficiencia_riego": (eta / (irr * par["eff"])) if irr > 0 else None,
           "wue_relativo_por_mm": rel / irr if irr > 0 else None, "costo_bombeo_usd_ha": irr * 10 * kwh_m3 * price_kwh,
           "provenance": PROVENANCE, "supuestos_costo": {"kwh_por_m3": kwh_m3, "usd_por_kwh": price_kwh}}
    if ym_kg_ha:
        out["wue_kg_m3"] = ym_kg_ha * rel / (irr * 10) if irr > 0 else None
    out["productividad_agua"] = rel / out["riego_ajustado_mm"] if out["riego_ajustado_mm"] > 0 else None  # rendimiento relativo por mm de riego ajustado
    out["error_cierre_balance_mm"] = closure
    return out


def savings(base, other, key="riego_ajustado_mm"):
    """% de agua ahorrado por `other` frente a `base` (positivo = ahorra). Por defecto usa el riego AJUSTADO por el agua almacenada al final."""
    return 100.0 * (base[key] - other[key]) / base[key] if base[key] > 0 else None
