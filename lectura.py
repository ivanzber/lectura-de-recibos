"""Lee recibos de pago (fotos o capturas) y exporta los campos a un CSV.

Uso:
    python lectura.py                          # carpeta recibos -> recibos.csv
    python lectura.py otra_carpeta -o pagos.csv
    python lectura.py recibos/recibo41.jpeg --texto   # muestra el texto leído

Instalación:
    pip install onnxruntime omegaconf
    pip install --no-deps rapidocr     # --no-deps: no reemplaza el OpenCV instalado
"""
import argparse
import csv
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
COLUMNAS = ["archivo", "formato", "fecha", "hora", "valor", "referencia", "convenio",
            "nombre_convenio", "comercio", "comprobante", "rrn", "aprobacion", "terminal",
            "codigo_unico", "id_pagador", "cuenta_destino", "confianza", "revisar", "motivo"]
MESES = {m: i for i, m in enumerate(
    "ENE FEB MAR ABR MAY JUN JUL AGO SEP OCT NOV DIC".split(), 1)}
MESES.update(JAN=1, APR=4, AUG=8, DEC=12)


# ---------- Imagen ----------
def cargar(ruta):
    """Abre la imagen respetando la rotación EXIF del celular."""
    img = ImageOps.exif_transpose(Image.open(ruta)).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def quitar_sombras(img):
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(31, (min(gris.shape) // 20) | 1)
    fondo = cv2.morphologyEx(gris, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    plano = cv2.divide(gris, cv2.GaussianBlur(fondo, (k, k), 0), scale=255)
    return cv2.cvtColor(plano, cv2.COLOR_GRAY2BGR)


def intentos(img):
    """Lo normal es que baste el primero; los demás solo se usan si faltan datos."""
    yield img
    yield cv2.resize(img, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    yield quitar_sombras(img)
    for giro in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_180):
        yield cv2.rotate(img, giro)


# ---------- OCR ----------
def crear_motor():
    from rapidocr import RapidOCR
    return RapidOCR(params={"Global.log_level": "error", "Global.use_cls": False,
                            "Global.text_score": 0.3, "Global.max_side_len": 3000})


def normalizar(t):
    return unicodedata.normalize("NFKC", t).replace("Ñ", "N").upper().translate(
        str.maketrans("ÁÉÍÓÚÜ", "AEIOUU"))


def releer(motor, img, caja, estirar=1.5):
    """Lee otra vez una sola línea, estirada a lo ancho.

    Con letra angosta el OCR se come dígitos repetidos (0000 -> 000); al
    estirar la línea los separa. También sirve como segunda opinión.
    """
    tl, tr, br, bl = np.float32(caja)
    alto = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    ancho = np.linalg.norm(tr - tl)
    if alto < 1 or ancho < 1:
        return "", 0.0
    v, h = (bl - tl) / alto, (tr - tl) / ancho
    m = alto * 0.12
    q = np.float32([tl - v * m, tr - v * m + h * alto * 0.6,
                    br + v * m + h * alto * 0.6, bl + v * m])
    W, H = max(16, int((ancho / alto + 0.6) * 64 * estirar)), 64
    destino = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    linea = cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, destino), (W, H),
                                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    r = motor(linea, use_det=False, use_cls=False, use_rec=True)
    return (normalizar(r.txts[0]), float(r.scores[0])) if r.txts else ("", 0.0)


class Linea:
    """Un fragmento de texto con sus dos lecturas (la más segura va primero)."""

    def __init__(self, texto, conf, caja):
        self.caja = np.asarray(caja, dtype=float)
        self.original = normalizar(texto)
        self.lecturas = [(self.original, float(conf))]

    @property
    def texto(self):
        return self.lecturas[0][0]

    @property
    def conf(self):
        return self.lecturas[0][1]


def leer(motor, img):
    r = motor(img, use_det=True, use_cls=False, use_rec=True)  # el motor recuerda la última opción
    lineas = [Linea(*x) for x in zip(r.txts or [], r.scores or [],
                                     r.boxes if r.boxes is not None else [])]
    for l in lineas:
        if len(re.findall(r"\d", l.texto)) >= 4 or re.match(r"REF|FACT", l.texto):
            l.lecturas.append(releer(motor, img, l.caja))
            l.lecturas.sort(key=lambda x: -x[1])
    return ordenar(lineas)


def ordenar(lineas):
    """De arriba a abajo, descontando la inclinación del recibo en la foto."""
    if not lineas:
        return lineas
    d = np.array([l.caja[1] - l.caja[0] for l in lineas])
    largas = d[d[:, 0] >= np.median(d[:, 0])]
    m = np.median(largas[:, 1] / np.maximum(largas[:, 0], 1))
    return sorted(lineas, key=lambda l: l.caja[:, 1].mean() - m * l.caja[:, 0].mean())


# ---------- Conversión de valores ----------
def a_monto(s):
    """1.500.000,00 | 9,000,000.00 | 2.920.000 | 9.000.000.00 -> entero en pesos"""
    s = re.sub(r"[^\d.,]", "", s).strip(".,")
    s = re.sub(r"[.,]\d{2}$", "", s)
    return int(re.sub(r"\D", "", s)) if re.search(r"\d", s) else None


def a_fecha(t):
    m = re.search(r"([A-Z]{3})\s*(\d{2})\s*(20\d{2})", t)
    if m and m[1] in MESES:
        a, me, d = int(m[3]), MESES[m[1]], int(m[2])
    elif (m := re.search(r"(\d{1,2})\s*([A-Z]{3})\s*(20\d{2})", t)) and m[2] in MESES:
        a, me, d = int(m[3]), MESES[m[2]], int(m[1])
    elif m := re.search(r"(\d{1,2})[/-](\d{1,2})[/-](20\d{2})", t):
        a, me, d = int(m[3]), int(m[2]), int(m[1])
    else:
        return None
    return f"{a}-{me:02}-{d:02}" if 1 <= me <= 12 and 1 <= d <= 31 else None


def a_hora(t):
    t = re.sub(r"20\d{2}", "    ", t, count=1)  # quita el año
    m = re.search(r"(?<!\d)(\d{1,2})\s*:\s*(\d{2})(?:\s*:\s*(\d{2}))?(?!\d)\s*([AP])?", t)
    if not m or int(m[1]) > 23 or int(m[2]) > 59 or int(m[3] or 0) > 59:
        return None
    if re.match(r"\s*[/.]\s*\d", t[m.end():]):  # segundos ilegibles: 15:15/59
        return None
    h = int(m[1])
    if m[4]:
        h = h % 12 + (12 if m[4] == "P" else 0)
    return f"{h:02}:{m[2]}:{m[3] or '00'}"


# ---------- Extracción ----------
class Extractor:
    def __init__(self, lineas):
        self.lineas = lineas
        self.dudas = []

    def _elegir(self, linea, campo, f):
        """Aplica f a ambas lecturas; si se contradicen, deja constancia."""
        vals = [(v, c) for v, c in ((f(t), c) for t, c in linea.lecturas) if v is not None]
        if not vals:
            return None
        # Una segunda lectura mucho menos segura no cuenta como contradicción
        if campo and len(vals) > 1 and vals[0][0] != vals[1][0] and vals[0][1] - vals[1][1] < 0.05:
            self.dudas.append(f"{campo}: {vals[0][0]} o {vals[1][0]}")
        elif campo == "terminal" and vals[0][1] < 0.96:  # mezcla letras y números: 0/O/C
            self.dudas.append(f"terminal poco legible: {vals[0][0]}")
        return vals[0][0]

    def buscar(self, patron, campo=None, conv=lambda s: s):
        def f(t):
            m = re.search(patron, t)
            return conv(m[1]) if m else None
        for l in self.lineas:
            v = self._elegir(l, campo, f)
            if v is not None:
                return v
        return None

    def indice(self, patron, desde=0):
        return next((i for i, l in enumerate(self.lineas[desde:], desde)
                     if re.search(patron, l.texto)), None)

    def derecha(self, etiqueta, campo, conv=lambda s: s):
        """Valor en la misma fila de la etiqueta, siguiendo su inclinación."""
        i = self.indice(etiqueta)
        if i is None:
            return None
        tl, tr, br, bl = self.lineas[i].caja
        cen, u = (tr + br) / 2, (tr - tl + br - bl)
        u = u / np.linalg.norm(u)
        alto = np.linalg.norm(bl - tl)
        cand = []
        for l in self.lineas:
            d = (l.caja[0] + l.caja[3]) / 2 - cen
            if l is not self.lineas[i] and d @ u > 0:
                cand.append((abs(d[1] * u[0] - d[0] * u[1]), l))
        cand = [c for c in cand if c[0] < alto]
        for _, l in sorted(cand, key=lambda c: c[0]):  # la más alineada que sirva
            v = self._elegir(l, campo, conv)
            if v is not None:
                return v
        return None

    def entre(self, i, j, minimo=1):
        """Texto entre las líneas i y j, sin lo que haya fuera del papel."""
        if i is None or j is None:
            return None
        x0, x1 = self.lineas[i].caja[:, 0].min(), self.lineas[i].caja[:, 0].max()
        margen = (x1 - x0) * 0.25
        partes = [l for l in self.lineas[i + 1:j]
                  if x0 - margen < l.caja[:, 0].mean() < x1 + margen]
        if len(partes) < minimo or any(l.conf < 0.93 for l in partes):
            self.dudas.append("comercio incompleto o poco legible")
        return " ".join(l.original for l in partes) or None

    def fecha_hora(self):
        for l in self.lineas:
            f = self._elegir(l, "fecha", a_fecha)
            if f:
                return {"fecha": f, "hora": self._elegir(l, "hora", a_hora)}
        return {"fecha": None, "hora": None}


def digitos(s):
    s = re.sub(r"\D", "", s)
    return s or None


def solo_numero(s):
    return s if re.fullmatch(r"\d+", s) else None


def codigo(s):
    return s.replace("S", "5").replace("O", "0")


def comunes(x):
    c = {
        "comprobante": x.buscar(r"^REC\w{0,3}[:.]?\s*(\d{6})$", "comprobante"),
        "rrn": x.buscar(r"RR[NA][:.]?\s*(\d{6,12})", "rrn"),
        "aprobacion": x.buscar(r"\bAP[A-Z]{2,4}\W*(\d{4,6})\b", "aprobacion"),
        "terminal": x.buscar(r"\bTER[:.]?\s*([A-Z0-9]{8,10})$", "terminal"),
    }
    # A veces la etiqueta y el número quedan en fragmentos separados
    c["rrn"] = c["rrn"] or x.derecha(r"^RRN\W*$", "rrn", solo_numero)
    c["aprobacion"] = c["aprobacion"] or x.derecha(r"^APRO\w?\W*$", "aprobacion", solo_numero)
    return c


def wompi(x):
    # La foto puede traer pedazos de otro recibo: se toma el que tiene "Monto".
    im = x.indice(r"MONTO")
    if im is None:
        return {}
    enc = [i for i in range(im) if re.search(r"^CORRESPONSAL.*BANCOL", x.lineas[i].texto)]
    fin = x.indice(r"TRANSACC\w+ EXIT", enc[-1] if enc else 0)
    sig = x.indice(r"^W+OMPI|\bMONTO", im + 1)
    c = {"comercio": x.entre(enc[-1], fin, minimo=3) if enc else None,
         "valor": x.buscar(r"MONTO\D*([\d.,]+)", "valor", a_monto) or
         x.buscar(r"\$\s*([\d.,]{5,})", "valor", a_monto)}
    x.lineas = x.lineas[im:sig]
    c.update(x.fecha_hora())
    c.update(comunes(x))
    # Referencia y convenio son las dos primeras líneas que son solo un número.
    nums = [l for l in x.lineas if re.fullmatch(r"\d{4,}", l.texto)]
    if len(nums) >= 2:
        c["referencia"] = x._elegir(nums[0], "referencia", solo_numero)
        c["convenio"] = x._elegir(nums[1], "convenio", solo_numero)
    c["nombre_convenio"] = x.buscar(r"^(COM(?!PRO|ERC)[A-Z ]{3,})$") or \
        x.derecha(r"^NOMBRE", None)
    c["id_pagador"] = x.buscar(r"^C\.?\s?C\.?\s*(\d{5,})", "id_pagador")
    c["codigo_unico"] = x.buscar(r"^C\W*UN[A-Z]{1,3}\W*([\dSO]{4,})$", "codigo_unico", codigo)
    if c["rrn"] and c["comprobante"] and not c["rrn"].endswith(c["comprobante"]):
        x.dudas.append("el RRN no termina en el número de recibo")
    return c


def redeban(x):
    i, j = x.indice(r"^BANCOL"), x.indice(r"^C\.?\s?U\w{2,4}|\bTER:")
    c = {"valor": x.buscar(r"\$\s*([\d.,]{5,})", "valor", a_monto),
         "comercio": x.entre(i, j),
         "convenio": x.buscar(r"^CON\w+[:.]?\s*(\d{4,})$", "convenio"),
         "nombre_convenio": x.buscar(r"^(COM\w+ DEL .*)$"),
         "referencia": x.buscar(r"^REF\W*([\d ]{10,})$", None, digitos),
         "codigo_unico": x.buscar(r"^C\W*U\w{2,4}\W*(\d{10})$", "codigo_unico")}
    k = x.indice(r"^CC$")
    if k is not None:
        c["id_pagador"] = x.derecha(r"^CC$", "id_pagador", solo_numero)
    c.update(x.fecha_hora())
    c.update(comunes(x))
    if c["referencia"] and len(c["referencia"]) != 24:
        x.dudas.append(f"referencia con {len(c['referencia'])} dígitos (deben ser 24)")
    return c


def banco_bogota(x):
    i, j = x.indice(r"^CORRESPONSAL"), x.indice(r"^BANCO")
    c = {"valor": x.buscar(r"\$\s*([\d.,]{5,})", "valor", a_monto),
         "comercio": x.entre(i, j),
         "convenio": x.buscar(r"^S\w{5,7}\W*([\d ]{10,})$", None, digitos),
         "referencia": x.buscar(r"^FACTU\w*\W*([\d ]{8,})$", "referencia", digitos),
         "codigo_unico": x.buscar(r"^C\W*U\w{2,4}\W*([\d ]{10,})$", "codigo_unico", digitos)}
    c.update(x.fecha_hora())
    c.update(comunes(x))
    return c


def cuadrar(x, total, efectivo, cheque):
    if total and efectivo and total != efectivo + (cheque or 0):
        x.dudas.append(f"total {total} no cuadra con efectivo {efectivo}")


def bancolombia_sucursal(x):
    c = {"valor": x.buscar(r"VAL\w+ TOTAL\W*([\d.,]{5,})", "valor", a_monto),
         "comercio": x.buscar(r"^SUCUR\w*\W*(.+)$"),
         "convenio": x.buscar(r"^C\w{4,6}\s*CONVEN\w+\W*(\d{4,})\W*$", "convenio"),
         "nombre_convenio": x.buscar(r"NOMBRE CONV\w+\W*(.+)$"),
         "comprobante": x.buscar(r"SECUENCIA\W*(\d+)", "comprobante"),
         "referencia": x.buscar(r"REFERENCIA 1\W*(\d{6,})", "referencia"),
         "id_pagador": x.buscar(r"ION PAGADOR\W*(\d{6,})", "id_pagador")}
    if c["referencia"] and c["referencia"] == c["id_pagador"]:
        # Aparece dos veces igual en el recibo: la lectura queda confirmada
        x.dudas = [d for d in x.dudas if not d.startswith(("referencia", "id_pagador"))]
    c.update(x.fecha_hora())
    cuadrar(x, c["valor"], x.buscar(r"EFECTIV\w\W*([\d.,]{5,})", None, a_monto), 0)
    return c


def davivienda(x):
    monto = lambda s: a_monto(s) if "$" in s else None

    def campo(etiqueta, nombre, conv):
        return x.derecha(etiqueta, nombre, conv) or \
            x.buscar(etiqueta + r"\W*(\$?\s*\d.*)$", nombre, conv)
    c = {"valor": campo(r"VR\W*TOTAL", "valor", monto),
         "comercio": campo(r"^OFICINA", None, digitos),
         "terminal": x.derecha(r"^TERMINAL", None) or x.buscar(r"TERMINAL\W*(\w+)"),
         "comprobante": campo(r"^NO TRANSACC\w*", "comprobante", solo_numero),
         "id_pagador": campo(r"^NO ID", "id_pagador", solo_numero),
         "cuenta_destino": campo(r"^NO CUENTA", "cuenta_destino", solo_numero),
         "nombre_convenio": x.buscar(r"^(COM\w+ DEL .*)$")}
    # El terminal contiene el número de oficina: CJ0857W103 -> 0857
    m = re.match(r"CJ(\d{4})", c["terminal"] or "")
    c["comercio"] = f"OFICINA {m[1] if m else c['comercio']}"
    c.update(x.fecha_hora())
    cuadrar(x, c["valor"], campo(r"VR\W*EFECTIVO", None, monto), 0)
    return c


def transferencia(x):
    i = x.indice(r"PRODUCTO DESTINO")
    c = {"valor": x.buscar(r"\$\s*([\d.,]{4,})", "valor", a_monto),
         "comprobante": x.buscar(r"COMPROBANTE\D*(\d+)", "comprobante"),
         "cuenta_destino": x.buscar(r"^(\d{3}\s*-\s*\d{6}\s*-\s*\d{2})$", "cuenta_destino",
                                    lambda s: re.sub(r"\s", "", s)),
         "nombre_convenio": x.lineas[i + 1].texto if i and i + 1 < len(x.lineas) else None}
    c.update(x.fecha_hora())
    return c


# (nombre, texto que lo identifica, extractor, campos obligatorios además de fecha/hora/valor)
FORMATOS = [
    ("Transferencia app", r"TRANSFERENCIA EXITOSA", transferencia,
     ["comprobante", "cuenta_destino"]),
    ("Davivienda", r"DAVIVI|VR\W*EFECTIVO", davivienda, ["comprobante", "cuenta_destino"]),
    ("Bancolombia sucursal", r"IDENTIFICACION PAGADOR|SUCURSAL:", bancolombia_sucursal,
     ["referencia", "convenio", "comprobante"]),
    ("Banco de Bogota", r"BANCO DE BOGOTA", banco_bogota, ["referencia", "comprobante"]),
    ("Wompi", r"WOMPI|MONTO", wompi, ["referencia", "convenio", "comprobante"]),
    ("Redeban", r"REDEBAN|CORRESPONSAL", redeban, ["referencia", "convenio", "comprobante"]),
]


def extraer(lineas):
    todo = "\n".join(l.texto for l in lineas)
    for nombre, patron, funcion, obligatorios in FORMATOS:
        if re.search(patron, todo):
            x = Extractor(list(lineas))
            c = funcion(x)
            faltan = [k for k in ["fecha", "hora", "valor"] + obligatorios if not c.get(k)]
            c["formato"] = nombre
            if c.get("nombre_convenio"):
                c["nombre_convenio"] = re.sub(r" DEL\W?C$", " DEL C", c["nombre_convenio"])
            return c, faltan, x.dudas
    return {"formato": "desconocido"}, ["formato"], []


def procesar(motor, ruta):
    img, mejor = cargar(ruta), None
    for v in intentos(img):
        lineas = leer(motor, v)
        campos, faltan, dudas = extraer(lineas)
        # Primero que no falten datos, luego que no haya contradicciones
        nota = (-len(faltan), -len(dudas), sum(bool(x) for x in campos.values()))
        if campos["formato"] == "desconocido":
            nota = (-99, 0, 0)
        if mejor is None or nota > mejor[0]:
            mejor = (nota, campos, faltan, dudas, lineas)
        if not mejor[2]:
            break
        # Reconocido y con el valor leído: girar la foto no va a ayudar
        if mejor[1].get("valor") and v.shape[0] > img.shape[0]:
            break
    _, campos, faltan, dudas, lineas = mejor
    motivo = ([f"falta {', '.join(faltan)}"] if faltan else []) + dudas
    campos.update(archivo=Path(ruta).name, revisar="SI" if motivo else "NO",
                  motivo="; ".join(motivo),
                  confianza=round(float(np.mean([l.conf for l in lineas])), 3) if lineas else 0)
    return campos, lineas


def orden_natural(p):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.stem)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entradas", nargs="*", default=["recibos"], help="carpetas o imágenes")
    ap.add_argument("-o", "--salida", default="recibos.csv")
    ap.add_argument("--texto", action="store_true", help="muestra el texto leído")
    args = ap.parse_args()

    rutas = []
    for e in map(Path, args.entradas):
        rutas += sorted((p for p in e.iterdir() if p.suffix.lower() in EXTENSIONES),
                        key=orden_natural) if e.is_dir() else [e]
    if not rutas:
        raise SystemExit("No encontré imágenes")

    motor, filas, inicio = crear_motor(), [], time.time()
    for i, ruta in enumerate(rutas, 1):
        t = time.time()
        try:
            campos, lineas = procesar(motor, ruta)
        except Exception as e:  # una foto dañada no debe detener el lote
            campos, lineas = {"archivo": ruta.name, "revisar": "SI", "motivo": f"error: {e}"}, []
        filas.append(campos)
        print(f"[{i}/{len(rutas)}] {ruta.name}: {campos.get('formato')} "
              f"${campos.get('valor') or 0:,} ({time.time() - t:.1f}s) {campos['motivo']}",
              flush=True)
        if args.texto:
            print("\n".join(f"    {l.texto}" for l in lineas))

    # ';' y BOM: así Excel en español lo abre en columnas y con tildes
    with open(args.salida, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, COLUMNAS, delimiter=";", extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)
    seg = time.time() - inicio
    cuenta = Counter(f["revisar"] for f in filas)
    print(f"\n{len(filas)} recibos en {seg:.0f}s ({seg / len(filas):.1f}s c/u) -> {args.salida}"
          f" | por revisar: {cuenta['SI']}")


if __name__ == "__main__":
    main()
