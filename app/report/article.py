"""Plantillas del articulo (Word) en el formato de Ingeniare, generadas con los resultados del motor.

- plantilla.docx          : estructura del articulo original (2.1-2.4 y 3.1-3.5).
- plantilla mejorada.docx : estructura del articulo mejorado (2.5-2.7, 3.6-3.7, limitaciones, disponibilidad de datos) + notas para el autor.

Reglas: ninguna cifra de campo del borrador original se reutiliza (el motor no las produce). Los resultados se rellenan SOLO con corridas
del motor, rotuladas con su provenance; lo demas queda como [campo por completar]. Citas numericas en superindice entre parentesis.
Formato Ingeniare: Carta, Calibri 12, titulo 16 pt (EN 14 pt), secciones 16 pt en mayusculas centradas, subsecciones 14 pt y 13 pt centradas,
leyenda de tabla arriba, 'Fuente' (10 pt) al pie de la tabla y ENCIMA de la figura, leyenda de figura abajo (12 pt).
"""
import re
from pathlib import Path

from . import figs

TITLE_ES = "Optimización del riego de precisión con inteligencia artificial híbrida, sensores IoT y restricciones hídricas"
TITLE_EN = "Hybrid AI and IoT-based precision irrigation optimization under water scarcity conditions"
KW_ES = "balance hídrico FAO-56, control predictivo basado en modelo, algoritmos genéticos, validación cronológica anidada, humedad del suelo"
KW_EN = "FAO-56 water balance, model predictive control, genetic algorithms, nested temporal validation, soil moisture"

# Solo referencias que el motor realmente usa y que se pueden verificar. Las del borrador original que no se citan aqui van en las notas.
REFS = {
    "FAO56": "R.G. Allen, L.S. Pereira, D. Raes y M. Smith, “Crop evapotranspiration: guidelines for computing crop water requirements”, FAO Irrigation and Drainage Paper 56, Roma, Italia: FAO, 1998.",
    "FAO33": "J. Doorenbos y A.H. Kassam, “Yield response to water”, FAO Irrigation and Drainage Paper 33, Roma, Italia: FAO, 1979.",
    "SAXTON": "K.E. Saxton y W.J. Rawls, “Soil water characteristic estimates by texture and organic matter for hydrologic solutions”, Soil Science Society of America Journal, vol. 70, no. 5, pp. 1569–1578, 2006.",
    "BREIMAN": "L. Breiman, “Random forests”, Machine Learning, vol. 45, no. 1, pp. 5–32, oct. 2001, doi: 10.1023/A:1010933404324.",
    "CHEN": "T. Chen y C. Guestrin, “XGBoost: a scalable tree boosting system”, in Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, San Francisco, CA, USA, ago. 2016, pp. 785–794, doi: 10.1145/2939672.2939785.",
    "HOCH": "S. Hochreiter y J. Schmidhuber, “Long short-term memory”, Neural Computation, vol. 9, no. 8, pp. 1735–1780, nov. 1997, doi: 10.1162/neco.1997.9.8.1735.",
    "BAHD": "D. Bahdanau, K. Cho y Y. Bengio, “Neural machine translation by jointly learning to align and translate”, in 3rd International Conference on Learning Representations (ICLR), San Diego, CA, USA, may. 2015.",
    "VASW": "A. Vaswani et al., “Attention is all you need”, in Advances in Neural Information Processing Systems 30 (NeurIPS), Long Beach, CA, USA, dic. 2017, pp. 5998–6008.",
    "ADAMW": "I. Loshchilov y F. Hutter, “Decoupled weight decay regularization”, in 7th International Conference on Learning Representations (ICLR), New Orleans, LA, USA, may. 2019.",
    "CAMACHO": "E.F. Camacho y C. Bordons, Model Predictive Control, 2nd ed. London, UK: Springer, 2007.",
    "HOLLAND": "J.H. Holland, Adaptation in Natural and Artificial Systems. Ann Arbor, MI, USA: University of Michigan Press, 1975.",
    "OPTUNA": "T. Akiba, S. Sano, T. Yanase, T. Ohta y M. Koyama, “Optuna: a next-generation hyperparameter optimization framework”, in Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, Anchorage, AK, USA, ago. 2019, pp. 2623–2631, doi: 10.1145/3292500.3330701.",
    "DEMSAR": "J. Demšar, “Statistical comparisons of classifiers over multiple data sets”, Journal of Machine Learning Research, vol. 7, pp. 1–30, ene. 2006.",
    "HOLM": "S. Holm, “A simple sequentially rejective multiple test procedure”, Scandinavian Journal of Statistics, vol. 6, no. 2, pp. 65–70, 1979.",
    "DM": "F.X. Diebold y R.S. Mariano, “Comparing predictive accuracy”, Journal of Business & Economic Statistics, vol. 13, no. 3, pp. 253–263, jul. 1995, doi: 10.1080/07350015.1995.10524599.",
    "HLN": "D. Harvey, S. Leybourne y P. Newbold, “Testing the equality of prediction mean squared errors”, International Journal of Forecasting, vol. 13, no. 2, pp. 281–291, 1997.",
    "KUNSCH": "H.R. Künsch, “The jackknife and the bootstrap for general stationary observations”, The Annals of Statistics, vol. 17, no. 3, pp. 1217–1241, 1989.",
    "LEI": "J. Lei, M. G’Sell, A. Rinaldo, R.J. Tibshirani y L. Wasserman, “Distribution-free predictive inference for regression”, Journal of the American Statistical Association, vol. 113, no. 523, pp. 1094–1111, 2018.",
    "ERA5L": "J. Muñoz-Sabater et al., “ERA5-Land: a state-of-the-art global reanalysis dataset for land applications”, Earth System Science Data, vol. 13, no. 9, pp. 4349–4383, 2021.",
    "SOILGRIDS": "L. Poggio et al., “SoilGrids 2.0: producing soil information for the globe with quantified spatial uncertainty”, SOIL, vol. 7, no. 1, pp. 217–240, 2021.",
}

# Referencias del borrador original que NO se usan en las plantillas: se listan en las notas para que el autor decida (no se pudo verificar su pertinencia).
UNVERIFIED = ["[2] Rockström y Falkenmark, Nature 519 (2015): citada para el 70 % de extracciones de agua dulce; verifique que respalda esa cifra.",
              "[3] Kahil, Dinar y Albiac, J. Hydrol. 522 (2015): citada para percolación y lixiviación; la relación es indirecta.",
              "[9] Conesa-Muñoz et al. (2015), plataforma robótica en invernaderos: no trata de MPC de riego; no se reutiliza.",
              "[10] Mirás-Avalos y Pérez-Latorre (2014), goteo en viñedo de Galicia: no respalda reducciones de MPC ni retorno de inversión; no se reutiliza.",
              "[12] Linker et al. (2004), fertilización foliar: no se cita en el texto original; no se reutiliza.",
              "[13] Deb et al. (2002), NSGA-II: no se usa en el motor (el AG es de un solo objetivo).",
              "[14] Mousavi et al. (2013), riego deficitario de tomate con AG: verifique volumen, páginas y DOI antes de usarla.",
              "[16] Graves (2008), tesis doctoral sobre RNN: reemplazada por Hochreiter y Schmidhuber."]


class Art:
    def __init__(self, variant, banner):
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Inches, Pt, RGBColor
        self.variant, self.refs, self.nT, self.nF, self.nE = variant, [], 0, 0, 0
        self.d = Document()
        s = self.d.sections[0]
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
        n = self.d.styles["Normal"]
        n.font.name, n.font.size = "Calibri", Pt(12)
        n.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        n.paragraph_format.space_after, n.paragraph_format.line_spacing, n.paragraph_format.first_line_indent = Pt(6), 1.0, Pt(0)
        self._pt, self._rgb, self._inch, self._qn, self._el = Pt, RGBColor, Inches, qn, OxmlElement
        hp = s.header.paragraphs[0]
        r = hp.add_run(banner)
        r.font.size, r.bold, r.font.color.rgb = Pt(9), True, RGBColor(0xB4, 0x23, 0x18)
        fp = s.footer.paragraphs[0]
        fp.alignment = 1
        run = fp.add_run()
        for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                e = OxmlElement("w:fldChar")
                e.set(qn("w:fldCharType"), tag)
            else:
                e = OxmlElement("w:instrText")
                e.text = txt
            run._r.append(e)

    # ---- texto ----
    def _cite(self, key):
        if key not in REFS:
            raise KeyError(f"referencia no definida: {key}")
        if key not in self.refs:
            self.refs.append(key)
        return self.refs.index(key) + 1

    def _runs(self, p, text, size=12, bold=False, italic=False, color=None):
        """Agrega texto con citas {CLAVE}{CLAVE2} -> superindice (n,m) y **negrita**."""
        pos = 0
        for m in re.finditer(r"(?:\{[A-Z][A-Z0-9]*\})+|\*\*[^*]+\*\*", text):
            self._plain(p, text[pos:m.start()], size, bold, italic, color)
            tok = m.group(0)
            if tok.startswith("**"):
                self._plain(p, tok[2:-2], size, True, italic, color)
            else:
                nums = sorted({self._cite(k) for k in re.findall(r"\{([A-Z][A-Z0-9]*)\}", tok)})
                r = p.add_run("(" + ",".join(str(x) for x in nums) + ")")
                r.font.size, r.font.superscript = self._pt(size), True
            pos = m.end()
        self._plain(p, text[pos:], size, bold, italic, color)

    def _plain(self, p, t, size, bold, italic, color):
        if t:
            r = p.add_run(t)
            r.font.size, r.bold, r.italic = self._pt(size), bold, italic
            if color:
                r.font.color.rgb = self._rgb(*color)

    def p(self, text, size=12, bold=False, italic=False, align="j", color=None, after=6):
        p = self.d.add_paragraph()
        p.alignment = {"j": 3, "c": 1, "l": 0}[align]
        p.paragraph_format.space_after = self._pt(after)
        self._runs(p, text, size, bold, italic, color)
        return p

    def h1(self, t):
        self.p(t.upper(), 16, True, align="c")

    def h2(self, t):
        self.p(t, 14, True, align="c")

    def h3(self, t):
        self.p(t, 13, True, align="c")

    def note(self, t):
        self.p(t, 10, align="j", color=(0x55, 0x55, 0x55))

    # ---- objetos ----
    def equation(self, latex, path):
        """Ecuacion como imagen (600 DPI) con numero a la derecha. Reemplace por MathType si la revista lo exige."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.nE += 1
        fig = plt.figure(figsize=(5.6, 0.7))
        fig.text(0.5, 0.5, f"${latex}$", ha="center", va="center", fontsize=13)
        fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.04, transparent=False, facecolor="white")
        plt.close(fig)
        t = self.d.add_table(rows=1, cols=2)
        t.alignment = 1
        t.autofit = False
        a, b = t.rows[0].cells
        a.width, b.width = self._inch(5.6), self._inch(0.8)
        a.paragraphs[0].alignment = 1
        a.paragraphs[0].add_run().add_picture(str(path), width=self._inch(min(5.4, 0.62 * len(latex) ** 0.5 + 1.2)))
        b.paragraphs[0].alignment = 2
        self._plain(b.paragraphs[0], f"({self.nE})", 12, False, False, None)

    def figure(self, path, caption, source):
        if not path:
            return
        self.nF += 1
        self.p(source, 10, align="c", after=2)  # Ingeniare: 'Fuente' en el encabezado de la figura
        self.d.add_picture(str(path), width=self._inch(6.3))
        self.d.paragraphs[-1].alignment = 1
        p = self.d.add_paragraph()
        p.alignment = 1
        r = p.add_run(f"Figura {self.nF}. ")
        r.bold = True
        self._runs(p, caption)

    def table(self, caption, cols, rows, source, fs=9):
        self.nT += 1
        p = self.d.add_paragraph()
        p.alignment = 1
        p.paragraph_format.space_after = self._pt(2)
        r = p.add_run(f"Tabla {self.nT}. ")
        r.bold = True
        self._runs(p, caption)
        t = self.d.add_table(rows=1, cols=len(cols))
        t.style, t.alignment = "Table Grid", 1
        for i, c in enumerate(cols):
            r = t.rows[0].cells[i].paragraphs[0].add_run(c)
            r.bold, r.font.size = True, self._pt(fs)
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].paragraphs[0].add_run(str(v)).font.size = self._pt(fs)
        self.p(source, 10, align="c")

    def references(self):
        self.h1("Referencias")
        for i, k in enumerate(self.refs, 1):
            self.p(f"[{i}] {REFS[k]}", 11, align="j", after=3)


def _words(t):
    return len(re.findall(r"\S+", re.sub(r"\{[A-Z][A-Z0-9]*\}", "", t)))


ABS_ES = ("En este trabajo se presenta un motor ligero de código abierto para optimizar el riego de precisión bajo restricciones hídricas, que integra el pronóstico de la humedad del suelo, "
          "el balance hídrico FAO-56, el control predictivo basado en modelo (MPC) resuelto con algoritmos genéticos y una evaluación que distingue de forma explícita el ahorro simulado del medido. "
          "Se compararon Random Forest, XGBoost, LSTM y LSTM-Attention en horizontes de 1 a 72 h con validación cronológica anidada (5 pliegues externos y 3 internos, con brechas de 240 y 72 h), "
          "optimización de hiperparámetros con Optuna y pruebas de Diebold-Mariano, Friedman y Wilcoxon con corrección de Holm. Las estrategias de riego (calendario, umbral de humedad, reposición del 100 % de la ETc, "
          "MPC e híbridos con LSTM y XGBoost) se evaluaron en escenarios climáticos y de cuota mediante un riego ajustado por el agua almacenada al final del ciclo, de modo que todas terminan con igual estado del suelo. "
          "[Completar: datos, sitio, cultivo, periodo y provenance simulado, retrospectivo o experimental.] [Completar: resultado principal del pronóstico frente a la persistencia.] "
          "[Completar: resultado principal del riego, indicando la referencia y si el ahorro es simulado o medido.] "
          "El motor informa además la lectura de cada comparación en agua y rendimiento, y opera en un equipo de 8 GB de RAM sin GPU. Se discuten las limitaciones del modelo de una capa y la ausencia de un ensayo de campo.")
ABS_EN = ("This paper presents a lightweight open-source engine to optimize precision irrigation under water constraints, integrating soil moisture forecasting, the FAO-56 water balance, "
          "model predictive control (MPC) solved with genetic algorithms, and an evaluation that explicitly separates simulated from measured savings. Random Forest, XGBoost, LSTM and LSTM-Attention were compared "
          "at 1 to 72 h horizons using nested chronological validation (5 outer and 3 inner folds, with gaps of 240 and 72 h), Optuna hyperparameter search, and Diebold-Mariano, Friedman and Wilcoxon tests with Holm correction. "
          "Irrigation strategies (calendar, moisture threshold, 100 % ETc replacement, MPC and LSTM/XGBoost hybrids) were evaluated under climate and quota scenarios using an irrigation depth adjusted for the water stored at the end of the cycle, "
          "so that all strategies end with the same soil state. [To complete: data, site, crop, period and simulated, retrospective or experimental provenance.] [To complete: main forecasting result against persistence.] "
          "[To complete: main irrigation result, stating the reference and whether the saving is simulated or measured.] The engine also reports the reading of each comparison in water and yield, and runs on an 8 GB RAM machine without a GPU. "
          "Limitations of the single-layer model and the absence of a field trial are discussed.")


def _f(v, d=2):
    return "–" if v is None or v != v else f"{v:.{d}f}".replace(".", ",")


def _es(t):
    """Texto del motor -> español tipográfico: coma decimal y sin barras verticales de las etiquetas."""
    return re.sub(r"(?<=\d)\.(?=\d)", ",", str(t)).replace(" | ", ", ").replace(" -> ", ": ").replace("que variables más influyentes:", "que las variables más influyentes son")


def _sin_hibridos(items):
    return [x for x in items if "LSTM" not in x and "XGBoost" not in x and "frente a" not in x or x.startswith("MPC (")]


def build_article(variant, ctx, out_path: Path, work: Path):
    """variant: 'plantilla' | 'mejorada'. ctx: {'ev','runs','ex','sm'} (cualquiera puede faltar)."""
    imp = variant == "mejorada"
    ev, runs, exs, sm = ctx.get("ev"), ctx.get("runs") or [], ctx.get("ex") or [], ctx.get("sm")
    provs = sorted({*(x["provenance"] for x in (ev, sm) if x)}) or ["sin corridas"]
    prov_txt = " + ".join(provs)
    demo = any(x == "simulado" for x in provs)
    banner = ("BORRADOR – plantilla con resultados de DEMOSTRACIÓN (provenance: " + prov_txt + "). Reemplace con corridas sobre datos reales y elimine este encabezado."
              if demo else f"BORRADOR – provenance de las corridas: {prov_txt}. Verifique cada cifra antes de enviar.")
    a = Art(variant, banner)
    work.mkdir(parents=True, exist_ok=True)
    src_sim = f"Fuente: elaboración propia con el motor AP-03; provenance: {sm['provenance'] if sm else 'simulado'}."
    src_ml = f"Fuente: elaboración propia con el motor AP-03; provenance de los datos: {ev['provenance'] if ev else '[completar]'}."

    # ---------- portada ----------
    a.p(TITLE_ES, 16, True, align="c")
    a.p(TITLE_EN, 14, True, italic=True, align="c")
    a.p("[Nombre del autor 1]¹* [ORCID]", align="c", after=0)
    a.p("[Nombre del autor 2]² [ORCID]", align="c")
    a.p("¹ [Institución del autor 1, sin abreviar]. [Departamento o escuela]. [Ciudad], [País]. E-mail: [correo]", 11, align="l", after=0)
    a.p("² [Institución del autor 2, sin abreviar]. [Departamento o escuela]. [Ciudad], [País]. E-mail: [correo]", 11, align="l")
    a.p("* Autor de correspondencia: [correo]  (no incluir títulos, grados ni cargos)", 11, align="l")
    for t in (ABS_ES, ABS_EN):
        assert _words(t) <= 250, f"el resumen supera 250 palabras ({_words(t)})"
    a.p("RESUMEN:", bold=True, align="l", after=2)
    a.p(ABS_ES)
    a.p("**Palabras clave:** " + KW_ES + ".", align="l")
    a.p("ABSTRACT:", bold=True, align="l", after=2)
    a.p(ABS_EN)
    a.p("**Keywords:** " + KW_EN + ".", align="l")
    a.p("Recibido [día] de [mes] de 20##    Aceptado [día] de [mes] de 20##", 11, align="l")

    # ---------- introduccion ----------
    a.h1("Introducción")
    a.p("El riego agrícola es el principal usuario de agua dulce y su eficiencia condiciona la seguridad hídrica y alimentaria bajo escasez creciente {FAO56}. "
        "Los sistemas de riego por goteo operados con calendarios fijos ignoran la dinámica real de la humedad del suelo y la variabilidad de la demanda atmosférica, y pueden perder agua por percolación profunda. "
        "Muchos sistemas llamados inteligentes reaccionan a mediciones puntuales de humedad, sin integrar de forma explícita el pronóstico meteorológico, la evapotranspiración, las propiedades del suelo ni las restricciones de cuota hídrica.")
    a.p("El aprendizaje automático permite pronosticar la humedad del suelo con modelos de árboles {BREIMAN}{CHEN} y redes recurrentes {HOCH}; el mecanismo de atención {BAHD}{VASW} pondera los instantes pasados más informativos. "
        "El control predictivo basado en modelo (MPC) {CAMACHO} optimiza decisiones sobre un horizonte con restricciones, y los algoritmos genéticos {HOLLAND} permiten resolver el problema mixto de válvulas con caudal mínimo y máximo.")
    a.p("Persisten, sin embargo, ambigüedades metodológicas recurrentes: se confunde el ahorro estimado por simulación con el medido experimentalmente; se compara con calendarios ingenuos y no con controles reactivos por umbral de humedad; "
        "se mide el agua sin corregir por el agua que queda almacenada en el suelo al terminar el ciclo; y se evalúan series temporales con particiones que filtran información. "
        "Este trabajo propone y documenta un motor ligero que corrige esos puntos. El objetivo es evaluar si un pronosticador y un MPC híbridos reducen el consumo de agua y las pérdidas por percolación frente a estrategias convencionales "
        "comparables en rendimiento, separando explícitamente el ahorro simulado del medido (provenance). Las contribuciones son: (i) un protocolo de validación cronológica anidada sin fuga de datos; "
        "(ii) una métrica de riego ajustada por el almacenamiento final y una comparación que considera agua y rendimiento; (iii) la evaluación de un MPC con modelo FAO-56 y de dos híbridos con inteligencia artificial frente a referencias exigentes; y (iv) un motor reproducible que funciona en un equipo de 8 GB de RAM sin GPU.")

    # ---------- metodos ----------
    a.h1("Materiales y métodos")
    a.h2("2.1 Balance hídrico de la zona radicular")
    a.p("La zona radicular se modeló con una capa de espesor Zr y paso horario, según el método de coeficiente de cultivo {FAO56}. El agua disponible total (TAW), el agua de fácil extracción (RAW) y el umbral de riego (MAD) son:")
    a.equation(r"TAW = 1000\,(\theta_{CC}-\theta_{PMP})\,Z_r", work / "e1.png")
    a.equation(r"RAW = p\cdot TAW,\qquad \theta_{MAD} = \theta_{CC}-\frac{RAW}{1000\,Z_r}", work / "e2.png")
    a.p("donde θCC y θPMP son la capacidad de campo y el punto de marchitez (m³ m⁻³) y p la fracción de agotamiento permisible. Cuando no se dispone de mediciones, θCC y θPMP se estiman por pedotransferencia {SAXTON} con la textura (SoilGrids {SOILGRIDS} o valores manuales) y una materia orgánica supuesta de 1,5 %. "
        "El coeficiente de estrés Ks y el balance horario, con riego bruto u de eficiencia η y lluvia efectiva Pef, son:")
    a.equation(r"K_s=\min\left\{1,\ \frac{1-D_r}{1-p}\right\},\qquad D_r=\frac{\theta_{CC}-\theta}{\theta_{CC}-\theta_{PMP}}", work / "e3.png")
    a.equation(r"\theta_{t+1}=\min\left\{\theta_{CC},\ \theta_t+\frac{\eta\,u_t+P^{ef}_t-K_s\,K_c\,ET_{0,t}}{1000\,Z_r}\right\}", work / "e4.png")
    a.p("El exceso sobre θCC se contabiliza como percolación profunda (DP) y la lluvia que supera 20 mm h⁻¹ como escorrentía. El rendimiento relativo se estima con la función de respuesta al agua de {FAO33} a escala estacional. "
        "El modelo es de una sola capa y su Zr es constante; no representa la estratificación a 10, 30 y 60 cm.")
    a.h2("2.2 Evapotranspiración de referencia")
    a.p("La evapotranspiración de referencia se calculó con Penman-Monteith FAO-56 {FAO56} a escala diaria y se repartió entre las horas del día en proporción a la radiación (90 %) y de forma uniforme (10 %). "
        "Cuando el proveedor del clima entrega ETo horaria (Open-Meteo con ERA5-Land {ERA5L}), se usa tal cual.")
    a.equation(r"ET_0=\frac{0.408\,\Delta\,(R_n-G)+\gamma\,\frac{900}{T+273}\,u_2\,(e_s-e_a)}{\Delta+\gamma\,(1+0.34\,u_2)}", work / "e5.png")
    a.h2("2.3 Pronóstico de la humedad del suelo")
    a.p("Se compararon Random Forest {BREIMAN}, XGBoost {CHEN}, LSTM {HOCH} y LSTM-Attention con atención aditiva {BAHD}. Los modelos predicen el cambio de humedad respecto de la humedad actual a los horizontes de 1 a 72 h, y se suma luego la humedad actual; "
        "así los árboles no necesitan extrapolar el nivel absoluto. Las variables son retardos de humedad, humedad de otras profundidades, clima, sumas de lluvia y variables de calendario; la red usa una ventana de 168 h. "
        "La atención pondera los estados ocultos hj mediante:")
    a.equation(r"e_{t,j}=v^{\top}\tanh\left(W h_t+U h_j\right),\qquad \alpha_{t,j}=\frac{\exp(e_{t,j})}{\sum_k \exp(e_{t,k})},\qquad \tilde h_t=\sum_j \alpha_{t,j}h_j", work / "e6.png")
    a.p("Las redes se entrenaron con pérdida de Huber y AdamW {ADAMW}, con parada temprana, en CPU. Los pronosticadores no reciben el riego como entrada, por lo que no pueden evaluar planes de riego; esa función la cumplen los modelos de la sección 2.4.")
    a.h2("2.4 Estrategias de riego y control predictivo")
    a.p("Se simularon cuatro estrategias base: (i) un calendario que repone cada dos días la ETc media estacional multiplicada por un factor de sobre-riego supuesto; (ii) un umbral de humedad que riega hasta capacidad de campo cuando la humedad medida cae bajo el MAD; "
        "(iii) la reposición del 100 % de la ETc del día anterior neta de lluvia; y (iv) un MPC con horizonte de 24 h que replanifica cada 6 h y minimiza:")
    a.equation(r"J=\sum_{k}w_q\left[\max\left(0,\theta_{ref}-\hat\theta_{t+k}\right)1000Z_r\right]^2+w_{dp}\sum_k DP_{t+k}+w_w\sum_k u_{t+k}+w_r\sum_k\left(\Delta u_{t+k}\right)^2", work / "e7.png")
    a.p("sujeto a u ∈ {0} ∪ [Imin, Imax] por hora y a una cuota diaria dura. El problema se resuelve con un algoritmo genético {HOLLAND} (cruce SBX, mutación polinomial; población de 60 y 40 generaciones en modo ligero, 120 y 80 en modo completo). "
        "El MPC predice con el balance FAO-56 afectado por un desajuste deliberado respecto de la planta simulada (sesgo de Kc, ETo con ruido, lluvia subestimada y sensor con ruido), para no suponer un modelo perfecto. "
        "Todas las estrategias ven el mismo ruido de sensor y el mismo retardo del actuador. El pronóstico del MPC se deriva de la serie climática real.")
    if imp:
        a.p("Dos híbridos con inteligencia artificial se entrenaron con trayectorias de la propia simulación, porque los pronosticadores de la sección 2.3 no reciben el riego: "
            "(a) MPC + LSTM-Attention, donde la red aprende el error del modelo FAO-56 a 24 h y lo corrige de forma aditiva; y (b) XGBoost + AG, donde un XGBoost entrenado con planes aleatorios aprende la respuesta de la humedad, la percolación y el déficit, y sustituye al modelo físico dentro del algoritmo genético. "
            "En este mundo simulado, la ventaja del LSTM solo puede provenir de corregir el desajuste inyectado, y el XGBoost es un sustituto de la física de la propia simulación.")
        a.h2("2.5 Protocolo de validación y optimización de hiperparámetros")
        a.p("Las series se hicieron horarias y se dividieron cronológicamente (70 % desarrollo, 15 % validación, 15 % prueba) con una brecha de 240 h (ventana de 168 h más horizonte de 72 h). La validación cruzada externa usó 5 pliegues de ventana expansiva y 3 internos con purga de 72 h; "
            "los pliegues con muy pocas muestras tras la brecha se descartan y se informa. Los escaladores y la imputación se ajustaron solo con entrenamiento. La búsqueda con Optuna {OPTUNA} (TPE y poda por mediana) se ejecutó solo en los pliegues internos, "
            "con 15 ensayos para los modelos de árboles y 5 para las redes en equipos de 8 GB; el pliegue externo se evaluó una sola vez. Un espacio de búsqueda afinado se reutiliza como espacio de partida, no como valores fijos, para no filtrar información a la validación anidada.")
        a.h2("2.6 Métricas y evaluación estadística")
        a.p("El pronóstico se evaluó con RMSE, MAE, R² y PBias por horizonte, con intervalos de confianza del 95 % por bootstrap de bloques de 24 h {KUNSCH} (500 réplicas). La comparación pareada usó la prueba de Diebold-Mariano con la corrección de Harvey, Leybourne y Newbold "
            "{DM}{HLN}; la comparación global entre modelos, la prueba de Friedman {DEMSAR} y Wilcoxon con corrección de Holm {HOLM} sobre los pliegues externos, cuya potencia es baja con pocos pliegues. Los intervalos de predicción son conformes de tipo split {LEI}, calibrados en validación. "
            "La importancia de variables se estimó por permutación de grupos {BREIMAN} y se contrastó con curvas de borrado por reemplazo con la media. Para el riego se definió el riego ajustado:")
        a.equation(r"I^{*}=I-\frac{(\theta_{fin}-\theta_{0})\,1000\,Z_r}{\eta},\qquad A_x=100\,\frac{I^{*}_{ref}-I^{*}_{x}}{I^{*}_{ref}}", work / "e8.png")
        a.p("de modo que las estrategias se comparan con igual estado final del suelo. Cada comparación considera agua y rendimiento (tolerancias de ±0,5 % de agua y ±0,01 de rendimiento relativo): se clasifica como mejor, equivalente, peor o compromiso, "
            "donde el compromiso es ahorrar agua perdiendo rendimiento, que no constituye un ahorro.")
        a.h2("2.7 Arquitectura de software, recursos y trazabilidad")
        a.p("El motor es una aplicación FastAPI de un solo proceso con SQLite y Parquet. Los entrenamientos, evaluaciones, simulaciones e informes se ejecutan como subprocesos de a uno, con tope de 2 GB de RAM y módulos en lista blanca. "
            "Cada métrica y KPI se guarda con su provenance (simulado, retrospectivo o experimental), la semilla y el hash del dataset. En las pruebas de demostración (Windows, 8 GB de RAM, sin GPU) la aplicación ocupó entre 56 y 134 MB en reposo y los trabajos entre 188 y 518 MB.")

    # ---------- resultados ----------
    a.h1("Resultados y discusión")
    ph = "[Insertar aquí los resultados cuando se ejecute el motor con datos reales; esta sección se rellena automáticamente al generar la plantilla con una corrida.]"
    a.h2("3.1 Desempeño predictivo multihorizonte")
    if ev:
        hs = [h for h in (1, 24, 72) if str(h) in ev["metrics"][ev["models"][0]]]
        rows = [[m, *[f"{_f(ev['metrics'][m][str(h)]['rmse'], 4)} [{_f(ev['metrics'][m][str(h)]['rmse_ci95'][0], 4)}, {_f(ev['metrics'][m][str(h)]['rmse_ci95'][1], 4)}]" for h in hs],
                 _f(ev["metrics"][m][str(hs[-1])]["r2"], 3)] for m in ev["models"]]
        r24 = {m: ev["metrics"][m]["24"]["rmse"] for m in ev["models"]} if "24" in ev["metrics"][ev["models"][0]] else {}
        best = min(r24, key=r24.get) if r24 else None
        a.p(f"La Tabla {a.nT + 1} resume el RMSE en la partición de prueba (n = {ev['n_test']}) con intervalos del 95 % por bootstrap de bloques. "
            + (f"A t+24 h el menor RMSE corresponde a {best} ({_f(r24[best], 4)} m³ m⁻³); la persistencia, que repite la última humedad, obtiene {_f(r24['persistencia'], 4)}. "
               + ("Ningún modelo supera a la persistencia, por lo que el pronóstico no aporta valor sobre ella en estos datos." if best == "persistencia" else
                  "La mejora frente a la persistencia debe leerse junto con los intervalos de confianza y la prueba de Diebold-Mariano.") if best else ""))
        a.table(f"RMSE en la partición de prueba por modelo y horizonte (m³ m⁻³; intervalo del 95 %). Datos con provenance {ev['provenance']}.", ["Modelo", *[f"t+{h} h" for h in hs], f"R² t+{hs[-1]} h"], rows, src_ml)
        a.figure(figs.f_test_rmse(ev, work / "f_test.png"), "RMSE en la partición de prueba frente al horizonte de pronóstico (banda: IC95 % por bootstrap de bloques).", src_ml)
    else:
        a.p(ph)
    a.h2("3.2 Balance hídrico acumulado: ahorro simulado frente a ahorro medido")
    sc0 = sm["scenarios"][0] if sm else None
    if sc0:
        names = figs.SIM_NAMES
        rows = [[names.get(k, k), _f(v["riego_mm"], 0), _f(v["riego_ajustado_mm"], 0), _f(v["rendimiento_relativo"], 3), _f(sc0["savings_pct"]["umbral"].get(k) if k != "umbral" else None, 1) if k != "umbral" else "—",
                 _f(sc0["savings_pct"]["etc100"].get(k) if k != "etc100" else None, 1) if k != "etc100" else "—", _f(sc0["savings_pct"]["calendario"].get(k) if k != "calendario" else None, 1) if k != "calendario" else "—"]
                for k, v in sc0["strategies"].items()]
        a.p(f"La Tabla {a.nT + 1} presenta el balance del escenario «{_es(sc0['name'])}» sobre el sitio simulado ({sm['site']['crop']}; provenance simulado). **Todos los ahorros de esta sección son simulados;** el ahorro medido requiere un ensayo de campo con parcela control, "
            "que este trabajo no incluye. " + _es(" ".join(_sin_hibridos(sc0["interpretation"])[:2])))
        a.table(f"Riego bruto y ajustado (mm), rendimiento relativo y ahorro de agua ajustado de cada estrategia ({_es(sc0['name'])}). Provenance: simulado.",
                ["Estrategia", "Riego bruto (mm)", "Riego ajustado (mm)", "Rend. relativo", "Ahorro vs umbral (%)", "Ahorro vs ETc 100 % (%)", "Ahorro vs calendario (%)"], rows, src_sim)
        a.figure(figs.f_sim_cum(sc0, work / "f_cum.png"), f"Riego bruto acumulado por estrategia durante el ciclo ({_es(sc0['name'])}).", src_sim)
    else:
        a.p(ph)
    a.h2("3.3 Percolación profunda y almacenamiento de agua" if True else "")
    if sc0:
        rows = [[figs.SIM_NAMES.get(k, k), _f(v["percolacion_mm"], 1), _f(v["escorrentia_mm"], 1), _f(v["delta_almacenamiento_mm"], 0), _f(v["eta_mm"], 0)] for k, v in sc0["strategies"].items()]
        a.p("La Tabla " + str(a.nT + 1) + " separa la percolación profunda, la escorrentía y la variación del agua almacenada. Una estrategia puede terminar el ciclo con el suelo más húmedo que otra sin haber perdido ese agua; por eso las comparaciones usan el riego ajustado. "
            "La Figura " + str(a.nF + 1) + " muestra la humedad de la zona radicular con los límites CC, MAD y PMP. El modelo es de una capa, por lo que no se reporta estratificación vertical.")
        a.table("Percolación profunda, escorrentía, variación del almacenamiento (ΔS) y evapotranspiración real (ETa) por estrategia. Provenance: simulado.", ["Estrategia", "Percolación (mm)", "Escorrentía (mm)", "ΔS (mm)", "ETa (mm)"], rows, src_sim)
        a.figure(figs.f_sim_theta(sm, sc0, work / "f_theta.png"), "Humedad de la zona radicular durante 72 h con los límites de capacidad de campo (CC), umbral de riego (MAD) y marchitez (PMP).", src_sim)
    else:
        a.p(ph)
    a.h2("3.4 Productividad del agua y costos de bombeo")
    if sc0:
        rows = [[figs.SIM_NAMES.get(k, k), _f(v["rendimiento_relativo"], 3), _f(1000 * (v.get("productividad_agua") or 0), 3), _f(v["costo_bombeo_usd_ha"], 0)] for k, v in sc0["strategies"].items()]
        kw, pk = sc0["strategies"]["mpc"]["supuestos_costo"]["kwh_por_m3"], sc0["strategies"]["mpc"]["supuestos_costo"]["usd_por_kwh"]
        a.p(f"La productividad del agua se expresa como rendimiento relativo por 1000 mm de riego ajustado, porque no se dispone de un rendimiento absoluto medido. El costo de bombeo usa supuestos paramétricos ({_es(kw)} kWh m⁻³ y {_es(pk)} USD kWh⁻¹) que deben reemplazarse por los del predio. "
            "Cuando las estrategias terminan con rendimientos distintos, la productividad indica si el menor riego es un ahorro o solo un desplazamiento sobre la misma curva agua-rendimiento.")
        a.table("Productividad del agua (rendimiento relativo por 1000 mm de riego ajustado) y costo de bombeo supuesto (USD ha⁻¹). Provenance: simulado.", ["Estrategia", "Rend. relativo", "Productividad (×10³ por mm)", "Costo de bombeo (USD/ha)"], rows, src_sim)
    else:
        a.p(ph)
    a.h2("3.5 Resiliencia ante escenarios climáticos y restricciones de cuota")
    rs = sm.get("resumen_condiciones") if sm else None
    if sm and len(sm["scenarios"]) >= 1:
        rows = []
        for s in sm["scenarios"]:
            st = s["strategies"]
            rows.append([_es(s["name"]), _f(s["quota_mm_day"], 1), *[f"{_f(st[k]['riego_ajustado_mm'], 0)} / {_f(st[k]['rendimiento_relativo'], 3)}" for k in ("umbral", "etc100", "mpc")]])
        txt = _es(" ".join(x for x in _sin_hibridos(sm["scenarios"][-1]["interpretation"]) if x.startswith("La cuota") or x.startswith("El control por umbral") or x.startswith("Aun con"))) if sm["scenarios"] else ""
        extra = ""
        if rs and rs["n"] >= 2 and "categoria" in rs["filas"][0]:
            c = rs["conteo"]
            extra = (f" Frente a la referencia comparable, el MPC resultó mejor en {c['mejor']}, equivalente en {c['equivalente']}, peor en {c['peor']} y de compromiso en {c['compromiso']} de {rs['n']} condiciones; "
                     "un compromiso es un menor riego con menor rendimiento, no un ahorro.")
        a.p(f"La Tabla {a.nT + 1} compara el riego ajustado y el rendimiento relativo de las estrategias principales en cada escenario." + extra + " " + txt)
        a.table("Riego ajustado (mm) y rendimiento relativo por escenario y estrategia. Provenance: simulado.", ["Escenario", "Cuota (mm/día)", "Umbral", "ETc 100 %", "MPC"], rows, src_sim)
        if len(sm["scenarios"]) >= 2:
            a.figure(figs.f_sim_scenarios(sm, work / "f_esc.png"), "Ahorro de agua ajustado de las estrategias avanzadas por escenario: frente al umbral de humedad (referencia exigente) y frente al calendario (sobre-riego supuesto).", src_sim)
    else:
        a.p(ph)
    if imp:
        a.h2("3.6 Evaluación estadística e interpretabilidad")
        if ev:
            dm = ev["stats"]["dm"].get("24", {})
            rows = [[k, _f(v["stat"], 2), _f(v["p"], 3)] for k, v in dm.items()]
            a.p("La Tabla " + str(a.nT + 1) + " muestra la prueba de Diebold-Mariano a 24 h (estadístico positivo indica que el primer modelo es peor). " +
                " Con pocos pliegues externos, la prueba de Wilcoxon exacta no puede alcanzar p < 0,0625 y la de Friedman tiene baja potencia.")
            a.table(f"Prueba de Diebold-Mariano (corrección HLN) a t+24 h. Provenance: {ev['provenance']}.", ["Comparación", "Estadístico", "p"], rows, src_ml)
            if exs:
                ex = exs[0]
                a.p(f"La importancia por permutación ({ex['model']}) indica que " + _es(ex["interpretation"][0][0].lower() + ex["interpretation"][0][1:] + " " + (ex["interpretation"][1] if len(ex["interpretation"]) > 1 else "")) +
                    " Esta importancia mide dependencia del modelo, no causalidad, y como el modelo predice el cambio de humedad, expresa lo que cada variable aporta sobre la persistencia.")
                a.figure(figs.f_importance(ex, work / "f_imp.png"), f"Importancia por permutación y curvas de fidelidad ({ex['model']}).", src_ml)
        else:
            a.p(ph)
        a.h2("3.7 Híbridos con inteligencia artificial")
        h = (sm or {}).get("hybrids") or {}
        if h:
            rows = []
            if "mpc_lstm" in h:
                i = h["mpc_lstm"]
                rows += [["MPC + LSTM-Attention", "Error del modelo físico a 24 h (mm de agua)", _f(i["error_tipico_mm"], 2)], ["MPC + LSTM-Attention", "Reducción del error con el LSTM (%)" if i["mejora_pct"] >= 0 else "Cambio del error con el LSTM (%; negativo = empeora)", _f(i["mejora_pct"], 0)]]
            if "xgb_ga" in h:
                i = h["xgb_ga"]
                rows += [["XGBoost + AG", "R² de validación (θ a 24 h)", _f(i["r2_validacion"]["theta_24h"], 3)], ["XGBoost + AG", "R² de validación (déficit)", _f(i["r2_validacion"]["deficit"], 3)]]
            lectura = _es(" ".join(x for x in sc0["interpretation"] if x.startswith(("MPC + LSTM:", "XGBoost + AG:"))))
            a.p("Los híbridos se entrenaron con trayectorias simuladas (Tabla " + str(a.nT + 1) + "). Un buen ajuste del sustituto o del corrector no equivale a utilidad en campo. " + lectura)
            a.table("Entrenamiento de los híbridos con trayectorias simuladas. Provenance: simulado.", ["Híbrido", "Medida", "Valor"], rows, src_sim)
        else:
            a.p("[No se incluyeron híbridos en esta corrida: active MPC + LSTM-Attention y/o XGBoost + AG en el simulador y regenere la plantilla.]")
        a.h1("Limitaciones y amenazas a la validez")
        for t in ["El balance hídrico es de una sola capa con Zr constante y drenaje instantáneo; no reproduce la estratificación a 10, 30 y 60 cm.",
                  "El MPC y la planta comparten la estructura del modelo (FAO-56); solo difieren por el desajuste inyectado. Una ventaja de un híbrido en este mundo no se traslada automáticamente al campo.",
                  "Los modelos de los híbridos se entrenaron con la propia simulación; el XGBoost es un sustituto de esa física y el LSTM solo puede corregir el desajuste inyectado.",
                  "El calendario incluye un factor de sobre-riego supuesto; el ahorro frente a él depende de ese supuesto. La referencia exigente es el umbral de humedad y la comparación neutral es el riego ajustado.",
                  "El clima de reanálisis (ERA5-Land, ~11 km) no incluye riego ni el microclima del predio, y SoilGrids no tiene datos en zonas urbanas o sin suelo mapeado.",
                  "Con pocos pliegues externos las pruebas por bloques tienen baja potencia; la brecha de 240 h reduce las muestras útiles en series cortas.",
                  "Un solo sitio y una sola temporada no permiten generalizar. No existe ensayo de campo, por lo que no se reporta ahorro medido."]:
            a.p("• " + t, align="l", after=3)

    # ---------- cierre ----------
    a.h1("Conclusiones")
    a.p("Se presentó un motor ligero y reproducible que integra pronóstico de humedad, balance hídrico FAO-56, MPC con algoritmos genéticos e híbridos con inteligencia artificial, con validación cronológica anidada y con trazabilidad del origen de cada cifra. "
        "Su aporte metodológico es evaluar el riego con agua ajustada por el almacenamiento final, considerar agua y rendimiento en cada comparación y separar de forma explícita el ahorro simulado del medido. "
        "[Completar: conclusión sobre el pronóstico con los datos reales (modelo, horizonte, comparación con la persistencia).] [Completar: conclusión sobre el riego, indicando la referencia, la condición y si el resultado es simulado o medido.] "
        + ("En la demostración con datos simulados, ninguna estrategia avanzada ahorró agua frente al control por umbral de humedad una vez ajustado el almacenamiento y considerado el rendimiento; [reemplazar por el hallazgo de la corrida real]. " if demo else "")
        + "Como trabajo futuro se propone un balance de tres capas, un ensayo de campo con parcela control y la evaluación en climas áridos sin lluvia con cuota restrictiva.")
    a.h1("Agradecimientos")
    a.p("[Completar: financiamiento, instituciones y personas.]")
    if imp:
        a.h1("Disponibilidad de datos y código")
        a.p("El código del motor, los archivos de configuración, las semillas y los registros de las corridas están disponibles en [URL o DOI del repositorio], junto con el diccionario de datos y las versiones de las librerías. "
            "Los datos de [fuente, licencia y forma de citar] se describen en [sección]. Los resultados simulados no contienen datos personales.")
    a.references()

    # ---------- notas para el autor ----------
    a.p("", after=0)
    a.h1("Notas para el autor (eliminar antes de enviar)")
    a.p("Esta plantilla no reutiliza las cifras de campo del borrador original (ahorro de 36,8 % y 32,4 %, percolación −44,2 %, WUE +52 %, rendimiento de 93,1 %, latencia de 171 ms, ensayo de 2,4 ha, retorno de 2,1 temporadas, costos −29,7 % y −32,1 %): "
        "ningún módulo del motor las produce. Solo pueden citarse si provienen de un ensayo o de una corrida registrada, con su provenance.", 11)
    a.p("Campos por completar: autores, afiliaciones y ORCID; datos, sitio, cultivo y periodo; resultados principales del resumen y de las conclusiones; agradecimientos; URL o DOI del repositorio. "
        "Las ecuaciones están como imagen: reemplácelas por MathType si Ingeniare lo exige. Tablas y figuras se numeran solas y las citas usan superíndice entre paréntesis, como pide la guía.", 11)
    a.p("Referencias del borrador original no reutilizadas (verifique su pertinencia antes de recuperarlas):", 11, bold=True, after=2)
    for t in UNVERIFIED:
        a.p("• " + t, 10, align="l", after=1)
    a.p("Lista de envío a Ingeniare: carta de presentación firmada por todos los autores; 5 evaluadores potenciales (doctores, con afiliación, ORCID y correo, sin vínculo con la institución de los autores); "
        "manuscrito en Word y PDF; máximo 25 páginas y unas 50 citas; resumen de hasta 250 palabras en tercera persona; al menos tres palabras clave distintas de las del título.", 11)
    a.d.save(out_path)
    return {"tablas": a.nT, "figuras": a.nF, "ecuaciones": a.nE, "referencias": len(a.refs), "palabras_resumen": [_words(ABS_ES), _words(ABS_EN)]}
