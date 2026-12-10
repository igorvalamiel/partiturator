"""
Etapa 4: quantização rítmica + partitura.

Entrada : etapa3/notas_segmentadas.json  (lista de notas com "nota_midi" e "duracao";
          "inicio" é opcional; nota_midi = 0 significa pausa)
Saída   : partitura.musicxml, partitura.svg e partitura.png

O que o código faz:
  1. Estima o andamento (BPM) por mínimos quadrados com penalidade de complexidade.
  2. Quantiza início e duração numa grade de semicolcheias.
  3. Organiza em compassos, quebrando notas longas em figuras com ligadura.
  4. Escolhe a armadura de clave pelas notas que aparecem.
  5. Escreve MusicXML e desenha com Verovio (gravura de partitura de verdade).

Instalação: pip install verovio resvg-py numpy
"""
import argparse
import json
import xml.sax.saxutils as sx 
from pathlib import Path

import numpy as np

DIR_ETAPA3 = Path(__file__).resolve().parent / "etapa3"
UNIDADES_POR_SEMINIMA = 4  # grade de semicolcheias
UNIDADES_COMPASSO = 16     # compasso 4/4

# unidades (semicolcheias) -> (tipo MusicXML, pontos)
FIGURAS = {
    1: ("16th", 0), 2: ("eighth", 0), 3: ("eighth", 1), 4: ("quarter", 0),
    6: ("quarter", 1), 8: ("half", 0), 12: ("half", 1), 16: ("whole", 0),
}
PERMITIDAS = sorted(FIGURAS, reverse=True)

# nome das notas com sustenidos / bemóis
SUSTENIDOS = [("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
              ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0)]
BEMOIS = [("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
          ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0)]
ESCALA_MAIOR = [0, 2, 4, 5, 7, 9, 11]


# ----------------------------------------------------------------------------
# 1. Leitura
# ----------------------------------------------------------------------------
def carregar_notas(caminho):
    with open(caminho, "r", encoding="utf-8") as f:
        brutas = json.load(f)
    midi, inicio, dur = [], [], []
    t = 0.0
    for n in brutas:
        d = float(n["duracao"])
        i = float(n["inicio"]) if "inicio" in n else t
        midi.append(int(n["nota_midi"]))
        inicio.append(i)
        dur.append(d)
        t = i + d
    return np.array(midi), np.array(inicio), np.array(dur)


# ----------------------------------------------------------------------------
# 2. Andamento: mínimos quadrados + penalidade de complexidade
# ----------------------------------------------------------------------------
def intervalos_entre_inicios(inicio, dur):
    ioi = np.diff(inicio, append=inicio[-1] + dur[-1])
    ioi[-1] = dur[-1]
    return np.maximum(ioi, 1e-3)


def custo_andamento(bpm, ioi, sigma=0.04, lam=1.0, mu=6.0):
    """
    J(T) = soma (erro / sigma)^2  +  lam * soma log2(1 + k)  +  mu * log2(mediana em tempos)^2
      erro: distância de cada duração à grade;
      k   : número de unidades de grade da nota (grade fina demais custa caro);
      último termo: prefere o andamento em que a nota típica vale cerca de 1 tempo.
    """
    T = 60.0 / bpm
    g = T / UNIDADES_POR_SEMINIMA
    k = np.maximum(1, np.round(ioi / g))
    erro = ioi - k * g
    tempos_med = np.median(ioi) / T
    return (np.sum((erro / sigma) ** 2) + lam * np.sum(np.log2(1 + k))
            + mu * np.log2(tempos_med) ** 2)


def estimar_bpm(ioi, bpm_min=40, bpm_max=200, passo=0.25):
    candidatos = np.arange(bpm_min, bpm_max + passo, passo)
    custos = [custo_andamento(b, ioi) for b in candidatos]
    return float(candidatos[int(np.argmin(custos))])


def custo_inicios(bpm, inicio, ioi, sigma=0.05, lam=1.0, mu=6.0):
    """Mesmo custo, mas medido nos inícios das notas (o erro não 'esconde' deriva)."""
    T = 60.0 / bpm
    g = T / UNIDADES_POR_SEMINIMA
    p = np.round((inicio - inicio[0]) / g)
    r = inicio - inicio[0] - g * p
    ultimo = p[-1] + max(1, round(ioi[-1] / g))
    dp = np.maximum(1, np.diff(np.append(p, ultimo)))
    return (np.sum((r / sigma) ** 2) + lam * np.sum(np.log2(1 + dp))
            + mu * np.log2(np.median(ioi) / T) ** 2)


def ranking_andamentos(inicio, dur, n=3):
    """
    Estágio 1: custo nas durações escolhe os melhores mínimos locais de BPM.
    Estágio 2: cada um é refinado e reclassificado pelo custo nos inícios.
    Retorna [(custo, bpm, g, t0), ...] do melhor para o pior.
    """
    ioi = intervalos_entre_inicios(inicio, dur)
    candidatos = np.arange(40, 200.01, 0.25)
    c = np.array([custo_andamento(b, ioi) for b in candidatos])
    minimos = [i for i in range(len(c))
               if (i == 0 or c[i] <= c[i - 1]) and (i == len(c) - 1 or c[i] <= c[i + 1])]
    minimos = sorted(minimos, key=lambda i: c[i])[:8]
    lista = []
    for i in minimos:
        g, t0 = refinar_grade(inicio, candidatos[i], faixa=0.08)
        bpm = 60.0 / (g * UNIDADES_POR_SEMINIMA)
        lista.append((custo_inicios(bpm, inicio, ioi), bpm, g, t0))
    lista.sort(key=lambda x: x[0])
    final = []
    for item in lista:  # tira candidatos quase iguais
        if all(abs(item[1] - f[1]) / f[1] > 0.03 for f in final):
            final.append(item)
    return final[:n]


# ----------------------------------------------------------------------------
# 3. Quantização em unidades de semicolcheia
# ----------------------------------------------------------------------------
def refinar_grade(inicio, bpm, faixa=0.06, passo=0.02):
    """
    Ajuste fino do andamento por mínimos quadrados dos inícios das notas.
    Para cada BPM candidato (perto da estimativa), mede
        R(g) = soma ( t_i - t0 - g * round((t_i - t0) / g) )^2
    e fica com o menor. Depois faz uma regressão linear t_i ~ t0 + g * p_i.
    Corrige o erro que, senão, se acumularia ao longo da música.
    """
    t0 = inicio[0]
    melhor_bpm, melhor_r = bpm, np.inf
    for b in np.arange(bpm * (1 - faixa), bpm * (1 + faixa) + passo, passo):
        g = (60.0 / b) / UNIDADES_POR_SEMINIMA
        r = np.sum((inicio - t0 - g * np.round((inicio - t0) / g)) ** 2)
        if r < melhor_r - 1e-12:
            melhor_bpm, melhor_r = b, r
    g = (60.0 / melhor_bpm) / UNIDADES_POR_SEMINIMA
    p = np.round((inicio - t0) / g)
    if len(np.unique(p)) >= 2:
        g, t0 = np.polyfit(p, inicio, 1)
    return g, t0


def quantizar(midi, inicio, dur, g, t0):
    pos = np.round((inicio - t0) / g).astype(int)
    pos = pos - pos[0]
    eventos = []  # (nota_midi ou None, unidades)
    for i in range(len(midi)):
        if i + 1 < len(midi):
            total = max(1, pos[i + 1] - pos[i])
            fim_nota = inicio[i] + dur[i]
            lacuna = (inicio[i + 1] - fim_nota) / g
        else:
            total = max(1, int(round(dur[i] / g)))
            lacuna = 0.0
        pausa_extra = int(round(lacuna)) if lacuna >= 1.5 else 0
        nota_un = max(1, total - pausa_extra)
        eventos.append((midi[i] if midi[i] > 0 else None, nota_un))
        if pausa_extra > 0:
            eventos.append((None, pausa_extra))
    # a última nota não tem "próximo início": se falta pouco para fechar o
    # compasso, ela provavelmente vai até o fim dele
    total = sum(u for _, u in eventos)
    falta = (-total) % UNIDADES_COMPASSO
    if 0 < falta <= 3:
        nota, un = eventos[-1]
        eventos[-1] = (nota, un + falta)
    return eventos


# ----------------------------------------------------------------------------
# 4. Armadura de clave
# ----------------------------------------------------------------------------
def escolher_armadura(eventos):
    """Escolhe o número de sustenidos (+) ou bemóis (-) que cobre mais as notas."""
    peso = np.zeros(12)
    for nota, un in eventos:
        if nota is not None:
            peso[nota % 12] += un
    melhor, melhor_score = 0, -1
    for fifths in sorted(range(-7, 8), key=abs):
        tonica = (fifths * 7) % 12
        escala = {(tonica + s) % 12 for s in ESCALA_MAIOR}
        score = sum(peso[pc] for pc in escala)
        if score > melhor_score + 1e-9:
            melhor, melhor_score = fifths, score
    return melhor


def alteracoes_da_armadura(fifths):
    """Alteração (+1, -1, 0) de cada letra pela armadura."""
    ordem_sust = ["F", "C", "G", "D", "A", "E", "B"]
    ordem_bemol = ["B", "E", "A", "D", "G", "C", "F"]
    alt = {l: 0 for l in "CDEFGAB"}
    if fifths > 0:
        for l in ordem_sust[:fifths]:
            alt[l] = 1
    elif fifths < 0:
        for l in ordem_bemol[:-fifths]:
            alt[l] = -1
    return alt


# ----------------------------------------------------------------------------
# 5. Compassos, figuras e ligaduras
# ----------------------------------------------------------------------------
def decompor(inicio_no_compasso, comprimento):
    """Divide um trecho em figuras simples, respeitando os tempos do compasso."""
    partes, s, resto = [], inicio_no_compasso, comprimento
    while resto > 0:
        ate_tempo = UNIDADES_POR_SEMINIMA - (s % UNIDADES_POR_SEMINIMA)
        if s % UNIDADES_POR_SEMINIMA != 0:
            # começou fora do tempo: completa o tempo, exceto semínima sincopada
            if resto > ate_tempo and not (s % 4 == 2 and resto == 4):
                p = ate_tempo
            else:
                p = resto
        else:
            p = next(f for f in PERMITIDAS if f <= resto)
        if p not in FIGURAS:
            p = next(f for f in PERMITIDAS if f <= p)
        partes.append(p)
        s += p
        resto -= p
    return partes


def montar_compassos(eventos, un_compasso=UNIDADES_COMPASSO):
    """Retorna lista de compassos; cada nota: dict(midi, un, inicio, liga_ant, liga_prox)."""
    compassos, atual, pos = [], [], 0
    for nota, un in eventos:
        resto, primeira = un, True
        while resto > 0:
            livre = un_compasso - pos
            trecho = min(resto, livre)
            for p in decompor(pos, trecho):
                atual.append(dict(midi=nota, un=p, inicio=pos, liga_ant=False, liga_prox=False))
                pos += p
            resto -= trecho
            if pos >= un_compasso:
                compassos.append(atual)
                atual, pos = [], 0
    if atual:
        faltam = un_compasso - pos
        for p in decompor(pos, faltam):
            atual.append(dict(midi=None, un=p, inicio=pos, liga_ant=False, liga_prox=False))
            pos += p
        compassos.append(atual)
    return compassos


def marcar_ligaduras(compassos, eventos):
    """Liga os pedaços que vieram da mesma nota (ordem preservada)."""
    plano = [n for c in compassos for n in c]
    idx = 0
    for nota, un in eventos:
        total, pedacos = 0, []
        while total < un and idx < len(plano):
            pedacos.append(plano[idx])
            total += plano[idx]["un"]
            idx += 1
        if nota is not None:
            for a, b in zip(pedacos, pedacos[1:]):
                a["liga_prox"] = True
                b["liga_ant"] = True


# ----------------------------------------------------------------------------
# 6. MusicXML
# ----------------------------------------------------------------------------
def vigas_do_compasso(notas):
    """Atribui níveis de viga (1 = colcheia, 2 = semicolcheia) por tempo do compasso."""
    for n in notas:
        n["vigas"] = {}
    i = 0
    while i < len(notas):
        n = notas[i]
        if n["midi"] is None or n["un"] > 3:
            i += 1
            continue
        tempo = n["inicio"] // UNIDADES_POR_SEMINIMA
        grupo = [i]
        j = i + 1
        while (j < len(notas) and notas[j]["midi"] is not None and notas[j]["un"] <= 3
               and notas[j]["inicio"] // UNIDADES_POR_SEMINIMA == tempo):
            grupo.append(j)
            j += 1
        if len(grupo) >= 2:
            for pos_g, k in enumerate(grupo):
                if pos_g == 0:
                    notas[k]["vigas"][1] = "begin"
                elif pos_g == len(grupo) - 1:
                    notas[k]["vigas"][1] = "end"
                else:
                    notas[k]["vigas"][1] = "continue"
            # segundo nível: semicolcheias (un == 1 ou 3 com ponto -> 16ª no fim)
            semis = [pos_g for pos_g, k in enumerate(grupo) if notas[k]["un"] == 1]
            for pos_g in semis:
                k = grupo[pos_g]
                ant = pos_g - 1 in semis
                prox = pos_g + 1 in semis
                if ant and prox:
                    notas[k]["vigas"][2] = "continue"
                elif prox:
                    notas[k]["vigas"][2] = "begin"
                elif ant:
                    notas[k]["vigas"][2] = "end"
                else:
                    notas[k]["vigas"][2] = ("forward hook" if pos_g == 0 else "backward hook")
        i = j
    return notas


def nota_para_xml(n, fifths, acid_ativos):
    tipo, pontos = FIGURAS[n["un"]]
    partes = ["<note>"]
    if n["midi"] is None:
        partes.append("<rest/>")
    else:
        tabela = SUSTENIDOS if fifths >= 0 else BEMOIS
        letra, alt = tabela[n["midi"] % 12]
        oitava = n["midi"] // 12 - 1
        partes.append(f"<pitch><step>{letra}</step>"
                      + (f"<alter>{alt}</alter>" if alt else "")
                      + f"<octave>{oitava}</octave></pitch>")
    partes.append(f"<duration>{n['un']}</duration>")
    if n["liga_ant"]:
        partes.append('<tie type="stop"/>')
    if n["liga_prox"]:
        partes.append('<tie type="start"/>')
    partes.append("<voice>1</voice>")
    partes.append(f"<type>{tipo}</type>")
    partes.extend(["<dot/>"] * pontos)
    if n["midi"] is not None:
        chave = (letra, oitava)
        atual = acid_ativos.get(chave, alteracoes_da_armadura(fifths)[letra])
        if alt != atual and not n["liga_ant"]:
            nome = {1: "sharp", -1: "flat", 0: "natural"}[alt]
            partes.append(f"<accidental>{nome}</accidental>")
        acid_ativos[chave] = alt
    for nivel, estado in sorted(n.get("vigas", {}).items()):
        partes.append(f'<beam number="{nivel}">{estado}</beam>')
    notacoes = []
    if n["liga_ant"]:
        notacoes.append('<tied type="stop"/>')
    if n["liga_prox"]:
        notacoes.append('<tied type="start"/>')
    if notacoes:
        partes.append("<notations>" + "".join(notacoes) + "</notations>")
    partes.append("</note>")
    return "".join(partes)


def escrever_musicxml(compassos, fifths, bpm, caminho, titulo):
    corpo = []
    for num, notas in enumerate(compassos, start=1):
        vigas_do_compasso(notas)
        acid = {}
        xml = [f'<measure number="{num}">']
        if num == 1:
            xml.append(f"<attributes><divisions>{UNIDADES_POR_SEMINIMA}</divisions>"
                       f"<key><fifths>{fifths}</fifths></key>"
                       "<time><beats>4</beats><beat-type>4</beat-type></time>"
                       "<clef><sign>G</sign><line>2</line></clef></attributes>")
            xml.append('<direction placement="above"><direction-type>'
                       f"<words>{int(round(bpm))} BPM</words>"
                       "</direction-type></direction>")
        for n in notas:
            xml.append(nota_para_xml(n, fifths, acid))
        xml.append("</measure>")
        corpo.append("".join(xml))
    doc = ('<?xml version="1.0" encoding="UTF-8"?>'
           '<score-partwise version="3.1">'
           f"<work><work-title>{sx.escape(titulo)}</work-title></work>"
           '<part-list><score-part id="P1"><part-name></part-name></score-part></part-list>'
           '<part id="P1">' + "".join(corpo) + "</part></score-partwise>")
    Path(caminho).write_text(doc, encoding="utf-8")
    return doc


# ----------------------------------------------------------------------------
# 7. Desenho com Verovio
# ----------------------------------------------------------------------------
def renderizar(musicxml, saida_svg, saida_png, n_compassos, largura=1800):
    import verovio

    tk = verovio.toolkit()
    tk.setOptions({
        "pageWidth": largura, "pageHeight": 600, "scale": 60,
        "adjustPageHeight": True, "adjustPageWidth": n_compassos <= 6,
        "breaks": "auto",
        "header": "none", "footer": "none", "pageMarginTop": 30,
        "pageMarginBottom": 30, "pageMarginLeft": 40, "pageMarginRight": 40,
    })
    tk.loadData(musicxml)
    svg = tk.renderToSVG(1)
    Path(saida_svg).write_text(svg, encoding="utf-8")
    try:
        import resvg_py
        png = resvg_py.svg_to_bytes(svg_string=svg, width=2400, background="white")
        Path(saida_png).write_bytes(bytes(png))
        print(f"PNG salvo em {saida_png}")
    except ImportError:
        try:
            import cairosvg
            cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=str(saida_png),
                             output_width=2400, background_color="white")
            print(f"PNG salvo em {saida_png}")
        except ImportError:
            print("Sem conversor de PNG. Instale: pip install resvg-py  (o SVG já foi salvo)")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(DIR_ETAPA3 / "notas_segmentadas.json"))
    ap.add_argument("--bpm", type=float, default=None, help="força o andamento (padrão: estima)")
    ap.add_argument("--armadura", type=int, default=None,
                    help="sustenidos (+) ou bemóis (-); padrão: automático")
    ap.add_argument("--saida", default="partitura")
    ap.add_argument("--titulo", default="Transcrição")
    a = ap.parse_args()

    midi, inicio, dur = carregar_notas(a.json)
    if a.bpm:
        g, t0 = refinar_grade(inicio, a.bpm, faixa=0.03)
        print(f"Andamento informado: {a.bpm:.1f} BPM (refinado: {60 / (g * UNIDADES_POR_SEMINIMA):.1f})")
    else:
        ranking = ranking_andamentos(inicio, dur)
        _, bpm, g, t0 = ranking[0]
        print(f"Andamento estimado: {bpm:.1f} BPM")
        if len(ranking) > 1:
            outros = ", ".join(f"{r[1]:.0f}" for r in ranking[1:])
            print(f"  outros candidatos: {outros} BPM  (se souber o certo, use --bpm)")
    bpm = 60.0 / (g * UNIDADES_POR_SEMINIMA)
    eventos = quantizar(midi, inicio, dur, g, t0)
    fifths = a.armadura if a.armadura is not None else escolher_armadura(eventos)
    print(f"Armadura de clave: {fifths:+d}")

    compassos = montar_compassos(eventos)
    marcar_ligaduras(compassos, eventos)
    print(f"{len(compassos)} compassos")

    xml = escrever_musicxml(compassos, fifths, bpm, f"{a.saida}.musicxml", a.titulo)
    renderizar(xml, f"{a.saida}.svg", f"{a.saida}.png", len(compassos))


if __name__ == "__main__":
    main()
