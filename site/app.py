"""
Simulador de torneios entre seleções · Grupo 1 · Mineração de Dados (A2)

Usa o modelo treinado no notebook (modelo.joblib) e o estado das seleções exportado
na seção 8 do notebook (estado_selecoes.json) para prever:
  - uma partida avulsa (vitória de A, empate, vitória de B);
  - um torneio inteiro: fase de grupos, chaves do mata-mata e campeão, com a chance
    de cada seleção chegar a cada fase (simulação de Monte Carlo).

Regras de um jogo hipotético (iguais às do notebook):
  - a sede joga como mandante, em casa;
  - em campo neutro, o modelo vê o jogo nas duas ordens e a probabilidade é a média;
  - empate no mata-mata vai para os pênaltis: avança com chance proporcional às
    probabilidades de vitória de cada lado.

Rodar sem Docker:
    pip install flask joblib pandas numpy scikit-learn==<versão de ambiente.json>
    python app.py            # http://localhost:8000
"""
import json
import os
import random
import warnings
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_file

PASTA = Path(__file__).resolve().parent
ESTADO = json.loads((PASTA / "estado_selecoes.json").read_text(encoding="utf-8"))

with warnings.catch_warnings(record=True) as avisos:
    warnings.simplefilter("always")
    MODELO = joblib.load(PASTA / "modelo.joblib")
for aviso in avisos:
    if "InconsistentVersionWarning" in type(aviso.message).__name__:
        print("ATENÇÃO: o modelo foi salvo com outra versão do scikit-learn. "
              "Use a mesma versão do ambiente.json do notebook.\n", aviso.message)

SELECOES = ESTADO["selecoes"]
CONFRONTOS = ESTADO["confrontos"]
COLUNAS = ESTADO["colunas_entrada"]
CATEGORICAS = set(ESTADO["categoricas"])
CLASSE = {c: i for i, c in enumerate(MODELO.classes_)}
VM, EM, VV = CLASSE["vitoria_mandante"], CLASSE["empate"], CLASSE["vitoria_visitante"]

TORNEIOS = {"copa_do_mundo": "Copa do Mundo", "continental": "Torneio continental",
            "eliminatoria": "Eliminatórias", "amistoso": "Amistoso", "outros": "Outros"}
NOMES_FASE = {32: "16 avos", 16: "Oitavas", 8: "Quartas", 4: "Semifinal", 2: "Final"}

PRESETS = {
    "copa2022": {"nome": "Copa do Mundo 2022", "sede": "Qatar", "torneio": "copa_do_mundo", "grupos": [
        ["Qatar", "Ecuador", "Senegal", "Netherlands"], ["England", "Iran", "United States", "Wales"],
        ["Argentina", "Saudi Arabia", "Mexico", "Poland"], ["France", "Australia", "Denmark", "Tunisia"],
        ["Spain", "Costa Rica", "Germany", "Japan"], ["Belgium", "Canada", "Morocco", "Croatia"],
        ["Brazil", "Serbia", "Switzerland", "Cameroon"], ["Portugal", "Ghana", "Uruguay", "South Korea"]]},
    "copaamerica2024": {"nome": "Copa América 2024", "sede": "United States", "torneio": "continental", "grupos": [
        ["Argentina", "Peru", "Chile", "Canada"], ["Mexico", "Ecuador", "Venezuela", "Jamaica"],
        ["United States", "Uruguay", "Panama", "Bolivia"], ["Brazil", "Colombia", "Paraguay", "Costa Rica"]]},
}

app = Flask(__name__)


# ---------------------------------------------------------------- atributos e previsão

def atributos_jogo(mandante, visitante, pais_sede, torneio):
    """Mesma construção da seção 8 do notebook."""
    a, b = SELECOES[mandante], SELECOES[visitante]
    par = sorted((mandante, visitante))
    n, saldo = CONFRONTOS.get(f"{par[0]}|{par[1]}", [0, 0])
    linha = {"torneio": torneio, "pais_sede": pais_sede,
             "campo_neutro": "nao" if pais_sede == mandante else "sim",
             "confrontos_anteriores": n,
             "saldo_confrontos_mandante": saldo if mandante == par[0] else -saldo,
             "mandante_em_casa": int(pais_sede == mandante)}
    for lado, s in (("mandante", a), ("visitante", b)):
        for k in ("aproveitamento_ult10", "saldo_gols_ult10", "jogos_ult365d", "dias_desde_ultimo_jogo",
                  "ranking_posicao", "populacao", "pib_per_capita_usd"):
            linha[f"{k}_{lado}"] = s[k]
        linha[f"pontos_z_{lado}"] = s["pontos_z"]
    linha["vantagem_posicao"] = b["ranking_posicao"] - a["ranking_posicao"]
    ap_a, ap_b = a["aproveitamento_ult10"], b["aproveitamento_ult10"]
    linha["diferenca_aproveitamento"] = None if None in (ap_a, ap_b) else ap_a - ap_b
    pib_a, pib_b = a["pib_per_capita_usd"], b["pib_per_capita_usd"]
    linha["razao_pib_per_capita"] = None if not pib_a or not pib_b else pib_a / pib_b
    return linha


def probabilidades(times, sede, torneio):
    """{(a, b): (vitória de a, empate, vitória de b)} para todos os pares de `times`."""
    pares = [(a, b) for a in times for b in times if a != b and (sede not in (a, b) or a == sede)]
    linhas = [atributos_jogo(a, b, sede or "neutro", torneio) for a, b in pares]
    X = pd.DataFrame(linhas)[COLUNAS].astype({c: float for c in COLUNAS if c not in CATEGORICAS})
    bruto = dict(zip(pares, MODELO.predict_proba(X)))
    saida = {}
    for a in times:
        for b in times:
            if a == b:
                continue
            if sede == a:
                p = bruto[(a, b)]
                saida[(a, b)] = (p[VM], p[EM], p[VV])
            elif sede == b:
                p = bruto[(b, a)]
                saida[(a, b)] = (p[VV], p[EM], p[VM])
            else:
                p, q = bruto[(a, b)], bruto[(b, a)]
                saida[(a, b)] = ((p[VM] + q[VV]) / 2, (p[EM] + q[EM]) / 2, (p[VV] + q[VM]) / 2)
    return saida


def chance_avancar(p):
    """Mata-mata: vitória direta ou empate decidido nos pênaltis."""
    va, e, vb = p
    return va + e * va / (va + vb)


# ---------------------------------------------------------------- torneio

def ordem_sementes(n):
    ordem = [1]
    while len(ordem) < n:
        m = 2 * len(ordem)
        ordem = [x for s in ordem for x in (s, m + 1 - s)]
    return ordem


def montar_grupos(times, sede, semente):
    """Potes pelo ranking (sede no pote 1, grupo A), sorteio dentro de cada pote."""
    g = len(times) // 4
    rng = random.Random(semente)
    ordem = sorted(times, key=lambda t: (t != sede, SELECOES[t]["ranking_posicao"]))
    grupos = [[] for _ in range(g)]
    for k in range(4):
        pote = ordem[k * g:(k + 1) * g]
        if k == 0 and sede in pote:
            resto = [t for t in pote if t != sede]
            rng.shuffle(resto)
            pote = [sede] + resto
        else:
            rng.shuffle(pote)
        for i, t in enumerate(pote):
            grupos[i].append(t)
    return grupos


def jogos_grupo(grupo):
    return [(grupo[i], grupo[j]) for i in range(len(grupo)) for j in range(i + 1, len(grupo))]


def cruzamentos(classificados):
    """classificados[g] = (1º, 2º). Cruzamento clássico de Copa: 1A x 2B, 1C x 2D... e 1B x 2A..."""
    g = len(classificados)
    if g == 1:
        return [classificados[0][0], classificados[0][1]]
    lado1, lado2 = [], []
    for i in range(0, g, 2):
        lado1 += [classificados[i][0], classificados[i + 1][1]]
        lado2 += [classificados[i + 1][0], classificados[i][1]]
    return lado1 + lado2


def tabela_grupo(grupo, resultados, extra):
    linhas = {t: {"selecao": t, "pts": 0, "v": 0, "e": 0, "d": 0} for t in grupo}
    for (a, b), r in resultados.items():
        if r == 0:
            linhas[a]["v"] += 1; linhas[b]["d"] += 1; linhas[a]["pts"] += 3
        elif r == 1:
            linhas[a]["e"] += 1; linhas[b]["e"] += 1; linhas[a]["pts"] += 1; linhas[b]["pts"] += 1
        else:
            linhas[b]["v"] += 1; linhas[a]["d"] += 1; linhas[b]["pts"] += 3
    return sorted(linhas.values(), key=lambda l: (-l["pts"], -extra[l["selecao"]],
                                                  SELECOES[l["selecao"]]["ranking_posicao"]))


def simular_mata_mata(chave, P, sorteio=None):
    """Joga a chave até o campeão. Sem `sorteio`: avança quem tem mais chance."""
    rodadas = []
    while len(chave) > 1:
        jogos, prox = [], []
        for i in range(0, len(chave), 2):
            a, b = chave[i], chave[i + 1]
            pa = chance_avancar(P[(a, b)])
            if sorteio is None:
                venceu_a = pa > 0.5 or (pa == 0.5 and SELECOES[a]["ranking_posicao"] < SELECOES[b]["ranking_posicao"])
            else:
                venceu_a = sorteio() < pa
            jogos.append((a, b, pa, venceu_a))
            prox.append(a if venceu_a else b)
        rodadas.append((len(chave), jogos))
        chave = prox
    return rodadas, chave[0]


def simular_torneio(times, formato, grupos, sede, torneio, n_sim, semente):
    P = probabilidades(times, sede, torneio)
    rng = random.Random(semente)
    sorteio = rng.random
    resposta = {"formato": formato, "sede": sede, "torneio": torneio, "simulacoes": n_sim}

    # ----- previsão principal (resultado mais provável de cada jogo)
    if formato == "grupos":
        classificados, saida_grupos = [], []
        for nome, grupo in zip("ABCDEFGH", grupos):
            resultados, jogos, esperado = {}, [], {t: 0.0 for t in grupo}
            for a, b in jogos_grupo(grupo):
                p = P[(a, b)]
                r = max(range(3), key=lambda i: p[i])
                resultados[(a, b)] = r
                esperado[a] += 3 * p[0] + p[1]
                esperado[b] += 3 * p[2] + p[1]
                jogos.append({"a": a, "b": b, "p": [round(x, 4) for x in p],
                              "palpite": ["a", "empate", "b"][r]})
            tabela = tabela_grupo(grupo, resultados, esperado)
            classificados.append((tabela[0]["selecao"], tabela[1]["selecao"]))
            saida_grupos.append({"nome": nome, "tabela": tabela, "jogos": jogos})
        chave = cruzamentos(classificados)
        resposta["grupos"] = saida_grupos
    else:
        semeados = sorted(times, key=lambda t: SELECOES[t]["ranking_posicao"])
        chave = [semeados[s - 1] for s in ordem_sementes(len(times))]
        resposta["grupos"] = []

    rodadas, campeao = simular_mata_mata(chave, P)
    resposta["rodadas"] = [{"nome": NOMES_FASE[n], "jogos": [
        {"a": a, "b": b, "p": [round(x, 4) for x in P[(a, b)]], "chance_a": round(pa, 4),
         "vencedor": a if va else b} for a, b, pa, va in jogos]} for n, jogos in rodadas]
    resposta["campeao"] = campeao

    # ----- Monte Carlo: chance de cada seleção chegar a cada fase
    fases = [NOMES_FASE[n] for n, _ in rodadas] + ["Campeão"]
    contagem = {t: {f: 0 for f in fases} for t in times}
    for _ in range(n_sim):
        if formato == "grupos":
            classificados = []
            for grupo in grupos:
                pts = {t: 0 for t in grupo}
                for a, b in jogos_grupo(grupo):
                    va, e, _vb = P[(a, b)]
                    u = sorteio()
                    if u < va:
                        pts[a] += 3
                    elif u < va + e:
                        pts[a] += 1; pts[b] += 1
                    else:
                        pts[b] += 3
                ordem = sorted(grupo, key=lambda t: (-pts[t], sorteio()))
                classificados.append((ordem[0], ordem[1]))
            chave_sim = cruzamentos(classificados)
        else:
            chave_sim = chave
        rod, camp = simular_mata_mata(chave_sim, P, sorteio)
        for (n, jogos) in rod:
            for a, b, _pa, _va in jogos:
                contagem[a][NOMES_FASE[n]] += 1
                contagem[b][NOMES_FASE[n]] += 1
        contagem[camp]["Campeão"] += 1
    resposta["fases"] = fases
    resposta["chances"] = sorted(
        [{"selecao": t, **{f: round(c[f] / n_sim, 4) for f in fases}} for t, c in contagem.items()],
        key=lambda d: (-d["Campeão"], -d[fases[0]]))
    if formato == "grupos":
        avanca = {d["selecao"]: d[fases[0]] for d in resposta["chances"]}
        for g in resposta["grupos"]:
            for linha in g["tabela"]:
                linha["avanca"] = avanca[linha["selecao"]]
    return resposta


# ---------------------------------------------------------------- rotas

def erro(msg, status=400):
    return jsonify({"erro": msg}), status


@app.get("/")
def pagina():
    return send_file(PASTA / "index.html")


@app.get("/api/info")
def info():
    teste = {m["modelo"]: m for m in ESTADO["metricas_teste"]}
    return jsonify({
        "modelo": ESTADO["modelo"], "metricas": teste.get(ESTADO["modelo"]), "referencia": teste.get("Referência"),
        "data_referencia": ESTADO["data_referencia"], "ultima_divulgacao": ESTADO["ultima_divulgacao_ranking"],
        "torneios": TORNEIOS, "presets": PRESETS,
        "selecoes": sorted([{"nome": n, "posicao": s["ranking_posicao"]} for n, s in SELECOES.items()],
                           key=lambda d: d["posicao"])})


@app.post("/api/partida")
def partida():
    d = request.get_json(force=True)
    a, b, local = d.get("a"), d.get("b"), d.get("local", "neutro")
    torneio = d.get("torneio", "copa_do_mundo")
    if a not in SELECOES or b not in SELECOES or a == b:
        return erro("Escolha duas seleções diferentes da lista.")
    if torneio not in TORNEIOS:
        return erro("Tipo de torneio inválido.")
    sede = {"a": a, "b": b}.get(local)
    p = probabilidades([a, b], sede, torneio)[(a, b)]
    palpite = ["a", "empate", "b"][max(range(3), key=lambda i: p[i])]
    return jsonify({"a": a, "b": b, "p": [round(x, 4) for x in p], "palpite": palpite,
                    "chance_avancar_a": round(chance_avancar(p), 4)})


@app.post("/api/torneio")
def torneio():
    d = request.get_json(force=True)
    formato = d.get("formato", "grupos")
    tipo = d.get("torneio", "copa_do_mundo")
    sede = d.get("sede") or None
    n_sim = int(d.get("simulacoes", 3000))
    semente = int(d.get("semente", 2026))
    grupos = d.get("grupos")
    times = [g for grupo in grupos for g in grupo] if grupos else d.get("selecoes", [])

    if formato not in ("grupos", "mata_mata") or tipo not in TORNEIOS:
        return erro("Formato ou tipo de torneio inválido.")
    desconhecidas = [t for t in times if t not in SELECOES]
    if desconhecidas:
        return erro(f"Seleções fora da base: {', '.join(desconhecidas)}")
    if len(set(times)) != len(times):
        return erro("Há seleções repetidas.")
    if len(times) not in (4, 8, 16, 32):
        return erro("O torneio precisa de 4, 8, 16 ou 32 seleções.")
    if sede and sede not in SELECOES:
        return erro("Sede inválida.")
    if not 100 <= n_sim <= 20000:
        return erro("Use entre 100 e 20.000 simulações.")
    if formato == "grupos":
        if grupos:
            if any(len(g) != 4 for g in grupos):
                return erro("Cada grupo precisa de 4 seleções.")
        else:
            grupos = montar_grupos(times, sede if sede in times else None, semente)
    return jsonify(simular_torneio(times, formato, grupos, sede, tipo, n_sim, semente))


@app.post("/api/sortear")
def sortear():
    d = request.get_json(force=True)
    times = d.get("selecoes", [])
    sede = d.get("sede") or None
    if len(times) not in (4, 8, 16, 32) or any(t not in SELECOES for t in times):
        return erro("Escolha 4, 8, 16 ou 32 seleções da lista.")
    return jsonify({"grupos": montar_grupos(times, sede if sede in times else None,
                                            int(d.get("semente", random.randrange(10**6))))})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
