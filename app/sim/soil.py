"""Suelo: capacidad de campo y punto de marchitez (Saxton y Rawls, 2006) y lectura de SoilGrids.

OM por defecto 1,5 % (suelos agricolas aridos): es un SUPUESTO; ajustelo si conoce la materia organica.
"""
import math

DEPTH_W = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15, "30-60cm": 30}  # espesor (cm): promedio ponderado de 0-60 cm


def saxton_rawls(sand_pct: float, clay_pct: float, om_pct: float = 1.5) -> dict:
    """theta a 33 kPa (CC) y 1500 kPa (PMP) en m3/m3. sand y clay en %, om en % de peso."""
    if not (0 <= sand_pct <= 100 and 0 <= clay_pct <= 100 and sand_pct + clay_pct <= 100.0001):
        raise ValueError("arena y arcilla deben sumar <= 100 %")
    if not 0 <= om_pct <= 12:
        raise ValueError("materia organica fuera de rango (0-12 %)")
    S, C, OM = sand_pct / 100.0, clay_pct / 100.0, om_pct
    t1500 = -0.024 * S + 0.487 * C + 0.006 * OM + 0.005 * S * OM - 0.013 * C * OM + 0.068 * S * C + 0.031
    pmp = t1500 + (0.14 * t1500 - 0.02)
    t33 = -0.251 * S + 0.195 * C + 0.011 * OM + 0.006 * S * OM - 0.027 * C * OM + 0.452 * S * C + 0.299
    fc = t33 + (1.283 * t33 ** 2 - 0.374 * t33 - 0.015)
    return {"theta_fc": round(fc, 4), "theta_pmp": round(pmp, 4)}


def parse_soilgrids(js: dict) -> dict:
    """Textura media 0-60 cm (ponderada por espesor). Aplica d_factor (SoilGrids guarda g/kg x10 -> %). Lanza ValueError si no hay datos."""
    out = {}
    for layer in js["properties"]["layers"]:
        f = layer["unit_measure"]["d_factor"] or 1
        num = den = 0.0
        for d in layer["depths"]:
            m = d["values"].get("mean")
            if m is not None and d["label"] in DEPTH_W:
                num += DEPTH_W[d["label"]] * m / f
                den += DEPTH_W[d["label"]]
        out[layer["name"]] = num / den if den else None
    if out.get("sand") is None or out.get("clay") is None:
        raise ValueError("SoilGrids no tiene datos en este punto (zona urbana, agua o sin suelo mapeado): ingrese la textura a mano o use otro punto")
    return {"sand": round(out["sand"], 2), "clay": round(out["clay"], 2), "silt": round(out.get("silt") or max(0.0, 100 - out["sand"] - out["clay"]), 2),
            "bdod": None if out.get("bdod") is None else round(out["bdod"], 3)}


def fetch_soilgrids(lat: float, lon: float) -> dict:
    import httpx

    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or math.isnan(lat + lon):
        raise ValueError("coordenadas invalidas")
    params = [("lon", lon), ("lat", lat), ("value", "mean")] + [("property", p) for p in ("clay", "sand", "silt", "bdod")] + [("depth", d) for d in DEPTH_W]
    r = httpx.get("https://rest.isric.org/soilgrids/v2.0/properties/query", params=params, timeout=60)
    if r.status_code == 429:
        raise ValueError("SoilGrids limita las consultas (espere un minuto y reintente)")
    r.raise_for_status()
    return parse_soilgrids(r.json())
