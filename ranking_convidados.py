"""
ranking_convidados.py
=====================
Streamlit: ranking de convidados com DOIS métodos.

1) DIRETO (par a par) — portado de ranking_ZP_interativo_otimizado.m
   Merge sort interativo, reaproveitamento de julgamentos, transitividade
   (Warshall), empates, autosave/retomada, botão "Decisão difícil" (3 notas
   com pesos globais) e recálculo das decisões difíceis.

2) SIPREM (notas + fuzzy) — estrutura do SIPREM / E-PROM
   - cada avaliador dá notas 0–10 em 3 critérios para TODAS as pessoas;
   - fuzzificação: nota -> número triangular (nota-δ, nota, nota+δ), com
     imprecisão δ por avaliador/critério;
   - agregação fuzzy dos avaliadores (média ponderada);
   - pesos dos critérios: manual (fuzzificado por ±ρ) ou FAHP-Express
     (comparações reduzidas contra o critério-chave + Buckley fuzzy);
   - Fuzzy PROMETHEE com limiares de indiferença q e preferência p;
     fluxo líquido fuzzy -> defuzzificação (centroide) -> ranking;
   - Monte Carlo: probabilidade de entrar no corte e faixa de posição;
   - classificação: Seguro / Zona cinza / Improvável.

Nos dois métodos: +1 (ocupa 2 lugares), capacidade em lugares, corte pelo
ranking, lista copiável, adicionar/remover pessoas e exportação Excel.

Executar:
    pip install -r requirements.txt
    streamlit run ranking_convidados.py
"""

import copy
import io
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

s = st.session_state

ARQ_SESSAO = Path("sessao_convidados.json")
INVERSO = {1: 2, 2: 1, 0: 0}
_RE_MAIS1 = re.compile(r"\s*\+\s*1\s*$")

CRITERIOS = [
    ("passado", "Passado", "Quão importante essa pessoa foi no seu passado?"),
    ("essencial", "Essencial", "Quão essencial é ela estar na festa?"),
    ("futuro", "Futuro", "Quanto você a vê no seu futuro?"),
]
IDS = [c for c, _, _ in CRITERIOS]
NOMES = {c: nome for c, nome, _ in CRITERIOS}

DEFAULTS = {
    "pessoas": [], "ordem": [], "historico": [], "iniciado": False,
    "pesos": {c: 1 for c in IDS},
    "mais_um": [], "vagas": 0, "preencher": False,
    "modo": "direto",
    # SIPREM
    "avaliadores": ["Eu"], "aval_peso": {"Eu": 1.0},
    "notas": {}, "prec": {"Eu": [1.0, 1.0, 1.0]},
    "q": 0.5, "p": 3.0, "rho": 0.2,
    "peso_modo": "manual", "fahp_chave": "essencial", "fahp_comp": {},
    "mc_on": True, "mc_n": 500,
    # pesos por exemplos (estilo FITradeoff): [[melhor, pior], ...]
    "exemplos": [], "tol_ex": 0.0,
    "ex_objetivo": "decisao", "tol_w": 0.10, "ex_pulados": [],
    # rede de dependências: [[X, Y, "exige"|"juntos"], ...]
    "regras": [],
}


# ======================================================================
# MÉTODO DIRETO: NÚCLEO (merge sort + transitividade + empates)
# ======================================================================
class Pendente(Exception):
    """Sinaliza que o merge sort precisa de um julgamento do usuário."""

    def __init__(self, a, b):
        super().__init__()
        self.par = (a, b)


class Relacoes:
    """Julgamentos diretos + empates + fechamento transitivo."""

    def __init__(self, n, historico):
        self.n = n

        # Julgamentos diretos (o último prevalece), nos dois sentidos
        self.direto = {}
        for a, b, r, *_ in historico:
            self.direto[(a, b)] = r
            self.direto[(b, a)] = INVERSO[r]

        # Classes de empate (union-find)
        pai = list(range(n))

        def achar(x):
            while pai[x] != x:
                pai[x] = pai[pai[x]]
                x = pai[x]
            return x

        for a, b, r, *_ in historico:
            if r == 0:
                pai[achar(a)] = achar(b)
        self.grupo = [achar(i) for i in range(n)]

        # Grafo de preferência entre classes + fechamento de Warshall
        alc = np.zeros((n, n), dtype=bool)
        for a, b, r, *_ in historico:
            if r == 0:
                continue
            melhor, pior = (a, b) if r == 1 else (b, a)
            gm, gp = self.grupo[melhor], self.grupo[pior]
            if gm != gp:
                alc[gm, gp] = True
        for k in range(n):
            alc |= np.outer(alc[:, k], alc[k, :])
        self.alcance = alc

    def consultar(self, a, b):
        """Devolve (r, fonte) ou (None, None) se for preciso perguntar.
        r: 1 = a melhor | 2 = b melhor | 0 = empate."""
        if (a, b) in self.direto:
            return self.direto[(a, b)], "direto"

        ga, gb = self.grupo[a], self.grupo[b]
        if ga == gb:
            return 0, "empate inferido"

        a_melhor = self.alcance[ga, gb]
        b_melhor = self.alcance[gb, ga]
        if a_melhor and not b_melhor:
            return 1, "transitividade"
        if b_melhor and not a_melhor:
            return 2, "transitividade"
        return None, None  # sem relação (ou inconsistência) -> pergunta


def merge_sort(lista, rel):
    if len(lista) <= 1:
        return lista
    meio = len(lista) // 2
    esq = merge_sort(lista[:meio], rel)
    dir_ = merge_sort(lista[meio:], rel)
    return mesclar(esq, dir_, rel)


def mesclar(esq, dir_, rel):
    i = j = 0
    res = []
    while i < len(esq) and j < len(dir_):
        a, b = esq[i], dir_[j]
        r, _ = rel.consultar(a, b)
        if r is None:
            raise Pendente(a, b)
        if r == 1:
            res.append(a)
            i += 1
        elif r == 2:
            res.append(b)
            j += 1
        else:  # empate: mantém os dois juntos
            res += [a, b]
            i += 1
            j += 1
    res += esq[i:]
    res += dir_[j:]
    return res


def max_comparacoes_merge(n):
    if n <= 1:
        return 0
    k = math.ceil(math.log2(n))
    return n * k - 2**k + 1


def calcular_ranks(ranking, rel):
    """Mesma posição para empatados (ex.: 1, 1, 3, 4, 4, 6)."""
    rank_grupo = {}
    ranks = []
    for pos, alt in enumerate(ranking, start=1):
        g = rel.grupo[alt]
        rank_grupo.setdefault(g, pos)
        ranks.append(rank_grupo[g])
    return ranks


def proximo_passo(n, ordem, historico):
    """Retorna ('pergunta', (a,b), rel) ou ('fim', ranking, rel)."""
    rel = Relacoes(n, historico)
    try:
        return "fim", merge_sort(list(ordem), rel), rel
    except Pendente as p:
        return "pergunta", p.par, rel



# ======================================================================
# MÉTODO SIPREM: NÚCLEO (fuzzificação, FAHP-Express, Fuzzy PROMETHEE, MC)
# ======================================================================
def pref(d, q, p):
    """Função de preferência linear com indiferença (q) e preferência (p).
    Não decrescente: pode ser aplicada componente a componente a (l, m, u)."""
    return np.clip((d - q) / (p - q), 0.0, 1.0)


def fuzzificar(notas, delta):
    """Nota crisp 0–10 -> triangular (nota-δ, nota, nota+δ), truncado."""
    return np.clip(notas - delta, 0, 10), notas, np.clip(notas + delta, 0, 10)


def saaty_fuzzy(m):
    """Escala de Saaty fuzzy triangular."""
    return (1.0, 1.0, 1.0) if m == 1 else (max(1.0, m - 1.0), float(m), min(9.0, m + 1.0))


def fahp_express(chave, comps):
    """FAHP-Express (comparações reduzidas) + Buckley.
    chave: índice do critério mais importante; comps[j]: quantas vezes a
    chave é mais importante que j (1–9). Só n-1 julgamentos; os demais pares
    são derivados: a(i,j) = a(chave,j) / a(chave,i) (divisão fuzzy).
    Retorna (Wl, Wm, Wu), cada um com n pesos."""
    n = len(comps)
    A = np.ones((n, n, 3))
    for j in range(n):
        if j == chave:
            continue
        l, m, u = saaty_fuzzy(comps[j])
        A[chave, j] = (l, m, u)
        A[j, chave] = (1 / u, 1 / m, 1 / l)
    for i in range(n):
        for j in range(n):
            if i == j or chave in (i, j):
                continue
            li, mi, ui = A[chave, i]
            lj, mj, uj = A[chave, j]
            A[i, j] = (lj / ui, mj / mi, uj / li)
    r = np.prod(A, axis=1) ** (1.0 / n)          # média geométrica (Buckley)
    sl, sm, su = r.sum(axis=0)
    return r[:, 0] / su, r[:, 1] / sm, r[:, 2] / sl


def agregar_notas():
    """Notas fuzzy agregadas dos avaliadores: (Xl, Xm, Xu) ou None se faltar nota."""
    if faltantes():
        return None
    ls, ms, us, ws = [], [], [], []
    for a in s.avaliadores:
        M = np.array([[float(v) for v in s.notas[a][p]] for p in s.pessoas])
        l, m, u = fuzzificar(M, np.array(s.prec[a], float))
        ls.append(l); ms.append(m); us.append(u); ws.append(s.aval_peso[a])
    w = np.array(ws, float)
    w = np.ones(len(w)) / len(w) if w.sum() == 0 else w / w.sum()
    return (sum(wi * x for wi, x in zip(w, ls)),
            sum(wi * x for wi, x in zip(w, ms)),
            sum(wi * x for wi, x in zip(w, us)))


@st.cache_data(show_spinner=False)
def espaco_viavel(Xn, pares, tol, n_amostras=200000):
    """Região de pesos compatível com os exemplos (estilo FITradeoff).
    Cada exemplo 'A melhor que B' impõe  w·(x_A − x_B) ≥ −tol  (x em 0–1).
    Amostra o simplex (Dirichlet uniforme) e mantém os pesos que cumprem
    todas as restrições. Retorna faixa (mín, média, máx) e uma amostra."""
    rng = np.random.default_rng(2026)
    k = Xn.shape[1]
    W = rng.dirichlet(np.ones(k), n_amostras)
    ok = np.ones(n_amostras, bool)
    for a, b in pares:
        ok &= (W @ (Xn[a] - Xn[b])) >= -tol
    V = W[ok]
    nv = len(V)
    if nv == 0:
        return {"n_viavel": 0, "frac": 0.0, "pool": None,
                "wmin": None, "wmean": None, "wmax": None}
    pool = V if nv <= 3000 else V[rng.choice(nv, 3000, replace=False)]
    return {"n_viavel": nv, "frac": nv / n_amostras, "pool": pool,
            "wmin": V.min(0), "wmean": V.mean(0), "wmax": V.max(0)}


def fluxos_unicriterio(Xm, q, p):
    """Fluxo líquido PROMETHEE de cada pessoa em cada critério isolado (n, k).
    O fluxo líquido global é EXATAMENTE a soma ponderada desses fluxos:
        φ_i = Σ_c w_c · φ_i^c,
    então as comparações do usuário viram restrições lineares nos pesos
    sem trocar de modelo (o ranking final é o mesmo PROMETHEE)."""
    Xm = np.asarray(Xm, float)
    n = Xm.shape[0]
    D = Xm[:, None, :] - Xm[None, :, :]
    P = pref(D, q, p) - pref(-D, q, p)           # P_c(i,j) - P_c(j,i)
    for c in range(Xm.shape[1]):
        np.fill_diagonal(P[:, :, c], 0)
    return P.sum(axis=1) / max(n - 1, 1)


def valor_exemplos(Xm):
    return fluxos_unicriterio(Xm, float(s.q), float(s.p))


def pares_de_exemplos():
    idx = {p: i for i, p in enumerate(s.pessoas)}
    return tuple((idx[a], idx[b]) for a, b in s.exemplos if a in idx and b in idx)


def pesos_por_exemplos(Xm):
    if Xm is None:
        return None
    return espaco_viavel(valor_exemplos(Xm), pares_de_exemplos(), float(s.tol_ex))


def analise_pares(Xn, pool, excluir):
    """Para cada par (i, j): fração dos pesos viáveis em que i >= j.
    Retorna (nº de pares ainda indeterminados, melhor par a perguntar).
    Melhor par = o que divide a região viável mais perto de 50/50."""
    pool = pool[:1000]
    S = pool @ Xn.T                                   # (K, n)
    n = Xn.shape[0]
    indet, melhor, dist = 0, None, 9.0
    for i in range(n):
        f = (S[:, [i]] >= S).mean(0)                  # fração em que i >= j
        for j in range(i + 1, n):
            if np.allclose(Xn[i], Xn[j]) or (i, j) in excluir or (j, i) in excluir:
                continue
            if 0.02 < f[j] < 0.98:
                indet += 1
                d = abs(f[j] - 0.5)
                if d < dist:
                    dist, melhor = d, (i, j, float(f[j]))
    return indet, melhor


@st.cache_data(show_spinner=False)
def melhor_pergunta(Xn, pool, excluir, objetivo, mais_um, capacidade, preencher, fechos):
    """Escolhe a próxima comparação que mais rápido encerra o processo.
    objetivo 'decisao': maximiza a pureza esperada do conjunto de convidados
                        (menos perguntas até a decisão ficar determinada);
    objetivo 'pesos'  : minimiza a largura esperada da região de pesos.
    Só considera pares cuja resposta ainda é incerta (2%–98% dos pesos viáveis)
    e avalia (lookahead de 1 passo, sim/não) os 80 mais equilibrados."""
    pool = pool[:1000]
    K, n = len(pool), Xn.shape[0]
    S = pool @ Xn.T                                   # valor de cada pessoa em cada peso
    # decisão (conjunto de convidados) sob cada vetor de pesos viável
    ids, sid = {}, np.zeros(K, int)
    for k in range(K):
        ordem = np.argsort(-S[k], kind="stable")
        status, _, _ = calcular_corte(ordem, mais_um, capacidade, preencher, fechos)
        conj = frozenset(int(a) for a, x in zip(ordem, status) if x in ("conv", "arrasto"))
        sid[k] = ids.setdefault(conj, len(ids))
    conjuntos = list(ids)
    cont = np.bincount(sid, minlength=len(ids))
    pureza = float(cont.max() / K)
    modal = sorted(conjuntos[int(cont.argmax())])

    ex = set(excluir) | {(b, a) for a, b in excluir}
    cand = []
    for i in range(n):
        f = (S[:, [i]] >= S).mean(0)                  # fração em que i >= j
        for j in range(i + 1, n):
            if (i, j) in ex or np.allclose(Xn[i], Xn[j]):
                continue
            if 0.02 < f[j] < 0.98:
                cand.append((abs(f[j] - 0.5), i, j, float(f[j])))
    cand.sort()
    melhor = None
    for _, i, j, f in cand[:80]:
        yes = S[:, i] >= S[:, j]
        if objetivo == "pesos":
            def diam(m):
                return float((pool[m].max(0) - pool[m].min(0)).sum()) if m.any() else 0.0
            chave = (yes.sum() * diam(yes) + (~yes).sum() * diam(~yes)) / K
        else:
            my = np.bincount(sid[yes], minlength=len(ids)).max() if yes.any() else 0
            mn = np.bincount(sid[~yes], minlength=len(ids)).max() if (~yes).any() else 0
            chave = -(my + mn) / K
        if melhor is None or chave < melhor[0]:
            melhor = (chave, i, j, f)
    return {"pureza": pureza, "modal": modal, "n_conjuntos": len(ids),
            "par": None if melhor is None else (melhor[1], melhor[2], melhor[3]),
            "pool_n": K}


@st.cache_data(show_spinner=False)
def exemplos_redundantes(Xn, pares, tol, n_amostras=200000):
    """Marca (True) os exemplos que não mudam a região viável (redundantes),
    removendo-os um a um: sobra o conjunto mínimo que define os mesmos pesos."""
    rng = np.random.default_rng(2026)
    W = rng.dirichlet(np.ones(Xn.shape[1]), n_amostras)
    viol = np.zeros(n_amostras, np.int16)
    masks = []
    for a, b in pares:
        m = (W @ (Xn[a] - Xn[b])) < -tol              # True = viola o exemplo
        masks.append(m)
        viol += m
    red = []
    for m in masks:
        unico = bool(np.any((viol == 1) & m))         # só ele exclui alguma amostra?
        red.append(not unico)
        if not unico:
            viol -= m
    return tuple(red)


def pesos_fuzzy(Xm=None, modo=None):
    modo = modo or s.peso_modo
    if modo == "exemplos":
        ev = pesos_por_exemplos(Xm)
        if ev is not None and ev["n_viavel"] > 0:
            return ev["wmin"], ev["wmean"], ev["wmax"]
        w = np.ones(len(IDS)) / len(IDS)  # sem notas completas / inviável
        return w.copy(), w, w.copy()
    if modo == "fahp":
        k = IDS.index(s.fahp_chave)
        comps = [1 if i == k else int(s.fahp_comp.get(IDS[i], 1)) for i in range(len(IDS))]
        return fahp_express(k, comps)
    w = np.array([s.pesos[c] for c in IDS], float)
    w = np.ones(len(IDS)) if w.sum() == 0 else w
    w = w / w.sum()
    return w * (1 - s.rho), w, w * (1 + s.rho)


def promethee_fuzzy(Xl, Xm, Xu, Wl, Wm, Wu, q, p):
    """Fuzzy PROMETHEE. Retorna fluxo líquido fuzzy (n, 3) = (l, m, u)."""
    n = len(Xm)
    Dl = Xl[:, None, :] - Xu[None, :, :]
    Dm = Xm[:, None, :] - Xm[None, :, :]
    Du = Xu[:, None, :] - Xl[None, :, :]
    pil = (pref(Dl, q, p) * Wl).sum(-1)
    pim = (pref(Dm, q, p) * Wm).sum(-1)
    piu = (pref(Du, q, p) * Wu).sum(-1)
    for a in (pil, pim, piu):
        np.fill_diagonal(a, 0)
    d = max(n - 1, 1)
    # φ+(i) = Σ_j π(i,j)/d ; φ-(i) = Σ_j π(j,i)/d ; φ = φ+ ⊖ φ- (fuzzy)
    phi_l = pil.sum(1) / d - piu.sum(0) / d
    phi_m = pim.sum(1) / d - pim.sum(0) / d
    phi_u = piu.sum(1) / d - pil.sum(0) / d
    return np.stack([phi_l, phi_m, phi_u], axis=1)


def ranks_de_scores(order, score, tol=1e-9):
    ranks, prev, r = [], None, 0
    for pos, i in enumerate(order, start=1):
        if prev is None or abs(score[i] - prev) > tol:
            r = pos
        ranks.append(r)
        prev = score[i]
    return ranks


def amostrar_tri(rng, l, m, u):
    """Amostra de triangular (l, m, u) por inversão da CDF (aceita l == u)."""
    larg = u - l
    seguro = np.where(larg > 0, larg, 1.0)
    fc = np.where(larg > 0, (m - l) / seguro, 0.5)
    uu = rng.random(np.shape(l))
    esq = l + np.sqrt(np.maximum(uu * larg * (m - l), 0))
    dir_ = u - np.sqrt(np.maximum((1 - uu) * larg * (u - m), 0))
    return np.where(uu < fc, esq, dir_)


@st.cache_data(show_spinner=False)
def monte_carlo(Xl, Xm, Xu, Wl, Wm, Wu, q, p, mais_um, capacidade, preencher, n_iter, Wpool=None, fechos=None):
    """Sorteia notas e pesos dentro dos números fuzzy, refaz o PROMETHEE e o
    corte. Retorna P(convidar) e faixa de posição (5%–95%) por pessoa."""
    rng = np.random.default_rng(2026)
    n = len(Xm)
    pos = np.zeros((n_iter, n))
    conv = np.zeros(n)
    for t in range(n_iter):
        X = amostrar_tri(rng, Xl, Xm, Xu)
        if Wpool is not None:      # pesos sorteados da região viável (exemplos)
            w = Wpool[rng.integers(len(Wpool))]
        else:
            w = amostrar_tri(rng, Wl, Wm, Wu)
            w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
        pi = (pref(X[:, None, :] - X[None, :, :], q, p) * w).sum(-1)
        np.fill_diagonal(pi, 0)
        phi = (pi.sum(1) - pi.sum(0)) / max(n - 1, 1)
        order = np.argsort(-phi, kind="stable")
        pos[t, order] = np.arange(1, n + 1)
        status, _, _ = calcular_corte(order, mais_um, capacidade, preencher, fechos)
        for alt, st_ in zip(order, status):
            if st_ in ("conv", "arrasto"):
                conv[alt] += 1
    return {
        "prob": conv / n_iter,
        "p5": np.percentile(pos, 5, axis=0).round().astype(int),
        "p95": np.percentile(pos, 95, axis=0).round().astype(int),
    }


def confianca(prob):
    if prob >= 0.8:
        return "🟢 Seguro"
    if prob <= 0.2:
        return "🔴 Improvável"
    return "🟡 Zona cinza"


def calcular_siprem(modo=None):
    """Pipeline completo. Retorna dict com ranking, ranks, fuzzy etc."""
    modo = modo or s.peso_modo
    Xl, Xm, Xu = agregar_notas()
    Wl, Wm, Wu = pesos_fuzzy(Xm, modo)
    Wpool = None
    if modo == "exemplos":
        ev = pesos_por_exemplos(Xm)
        if ev is not None and ev["n_viavel"] > 0:
            Wpool = ev["pool"]
    phi = promethee_fuzzy(Xl, Xm, Xu, Wl, Wm, Wu, s.q, s.p)
    # centroide (l+m+u)/3; no modo "exemplos" usa o fluxo central (m), que é o
    # fluxo calculado com os pesos médios da região viável e, por isso,
    # respeita todas as comparações do usuário
    score = phi[:, 1].copy() if modo == "exemplos" else phi.mean(axis=1)
    order = [int(i) for i in np.argsort(-score, kind="stable")]
    return {
        "X": (Xl, Xm, Xu), "W": (Wl, Wm, Wu), "Wpool": Wpool, "phi": phi,
        "score": score, "ranking": order, "ranks": ranks_de_scores(order, score),
    }


# ======================================================================
# ESTADO E PERSISTÊNCIA
# ======================================================================
PERSIST = list(DEFAULTS.keys())


def estado_para_dict():
    return {k: s[k] for k in PERSIST}


def salvar_sessao():
    try:
        ARQ_SESSAO.write_text(
            json.dumps(estado_para_dict(), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    except OSError:
        pass  # ex.: disco somente leitura na nuvem; use o botão de download


def _set(chave, valor):
    """Atualiza o estado só se mudou (e salva a sessão se já iniciada)."""
    if s[chave] != valor:
        s[chave] = valor
        if s.iniciado:
            salvar_sessao()


def sincronizar_estrutura():
    """Garante notas/pesos/precisões para cada avaliador × pessoa."""
    s.avaliadores = [a for a in s.avaliadores if a] or ["Eu"]
    for a in s.avaliadores:
        s.aval_peso.setdefault(a, 1.0)
        s.prec.setdefault(a, [1.0, 1.0, 1.0])
        d = s.notas.setdefault(a, {})
        for p in s.pessoas:
            v = d.get(p) or [None] * len(IDS)
            d[p] = [None if x is None else float(x) for x in v][: len(IDS)]
        for p in [p for p in d if p not in s.pessoas]:
            del d[p]
    for k in ("notas", "aval_peso", "prec"):
        for a in [a for a in s[k] if a not in s.avaliadores]:
            del s[k][a]


def carregar_dict(d):
    for k, v in DEFAULTS.items():
        s[k] = copy.deepcopy(v if d.get(k) is None else d[k])
    s.historico = [tuple(h) for h in s.historico]
    s.pesos = {c: int(s.pesos.get(c, 1)) for c in IDS}
    n = len(s.pessoas)
    s.mais_um = ([bool(x) for x in s.mais_um] + [False] * n)[:n]
    s.vagas, s.preencher = int(s.vagas or 0), bool(s.preencher)
    s.q, s.p, s.rho = float(s.q), float(s.p), float(s.rho)
    s.mc_n, s.mc_on = int(s.mc_n), bool(s.mc_on)
    if s.modo not in ("direto", "siprem", "completo"):
        s.modo = "direto"
    if s.peso_modo not in ("manual", "fahp", "exemplos"):
        s.peso_modo = "manual"
    if s.fahp_chave not in IDS:
        s.fahp_chave = IDS[1]
    s.exemplos = [[str(e[0]), str(e[1])] for e in s.exemplos
                  if len(e) == 2 and e[0] in s.pessoas and e[1] in s.pessoas and e[0] != e[1]]
    s.tol_ex = float(s.tol_ex)
    s.tol_w = float(s.tol_w)
    if s.ex_objetivo not in ("decisao", "pesos"):
        s.ex_objetivo = "decisao"
    s.ex_pulados = [[str(e[0]), str(e[1])] for e in s.ex_pulados
                    if len(e) == 2 and e[0] in s.pessoas and e[1] in s.pessoas]
    s.regras = [[str(r[0]), str(r[1]), str(r[2])] for r in s.regras
                if len(r) == 3 and r[0] in s.pessoas and r[1] in s.pessoas
                and r[0] != r[1] and r[2] in ("exige", "juntos")]
    s.aval_peso = {a: float(s.aval_peso.get(a, 1.0)) for a in s.avaliadores}
    s.prec = {a: [float(x) for x in (s.prec.get(a) or [1, 1, 1])][:3] for a in s.avaliadores}
    sincronizar_estrutura()
    s.pesos_ver = s.get("pesos_ver", 0) + 1  # recria widgets de configuração
    s.pes_ver = s.get("pes_ver", 0) + 1      # recria widgets de pessoas/notas


def limpar_estado():
    for k in ("pessoas", "ordem", "historico", "iniciado", "mais_um",
              "vagas", "preencher", "notas"):
        s[k] = copy.deepcopy(DEFAULTS[k])
    sincronizar_estrutura()
    s.pes_ver = s.get("pes_ver", 0) + 1
    if ARQ_SESSAO.exists():
        ARQ_SESSAO.unlink()


# ======================================================================
# CALLBACKS
# ======================================================================
def responder(a, b, r, detalhe=None, notas=None):
    # notas = {"a": [passado, essencial, futuro], "b": [...]} (só decisão difícil)
    h = (a, b, r) if detalhe is None else (a, b, r, detalhe, notas)
    st.session_state.historico.append(h)
    st.session_state.modo_dificil = False
    salvar_sessao()


def abrir_dificil():
    st.session_state.modo_dificil = True


def fechar_dificil():
    st.session_state.modo_dificil = False


def desfazer():
    if st.session_state.historico:
        st.session_state.historico.pop()
        salvar_sessao()


def parse_nome(txt):
    """'Fulano +1' -> ('Fulano', True)."""
    txt = txt.strip()
    mais = bool(_RE_MAIS1.search(txt))
    return _RE_MAIS1.sub("", txt).strip(), mais


def iniciar():
    achados = {}  # nome em minúsculas -> [nome, mais_um]; remove duplicatas
    for linha in s.campo_nomes.splitlines():
        nome, mais = parse_nome(linha)
        if not nome:
            continue
        ch = nome.lower()
        if ch in achados:
            achados[ch][1] = achados[ch][1] or mais
        else:
            achados[ch] = [nome, mais]
    if len(achados) < 2:
        s.erro = "Informe pelo menos 2 pessoas."
        return
    s.erro = ""
    s.pessoas = [v[0] for v in achados.values()]
    s.mais_um = [v[1] for v in achados.values()]
    s.vagas = 0
    s.notas = {}
    ordem = list(range(len(s.pessoas)))
    random.Random(2026).shuffle(ordem)  # aleatória, mas reproduzível
    s.ordem = ordem
    s.historico = []
    s.iniciado = True
    sincronizar_estrutura()
    s.pes_ver += 1
    salvar_sessao()


def _limpar_sliders_dificeis():
    for k in [k for k in s.keys() if str(k).startswith("d_")]:
        del s[k]
    s.modo_dificil = False


def set_mais_um():
    sel = s.get(f"ms_mais_um_{s.pes_ver}", [])
    s.mais_um = [p in sel for p in s.pessoas]
    salvar_sessao()


def adicionar_pessoa():
    nome, mais = parse_nome(s.get(f"novo_nome_{s.pes_ver}", ""))
    if not nome:
        return
    if nome.lower() in [p.lower() for p in s.pessoas]:
        s.msg_pessoas = f"“{nome}” já está na lista."
        return
    s.pessoas.append(nome)
    s.mais_um.append(mais)
    s.ordem.append(len(s.pessoas) - 1)
    sincronizar_estrutura()
    s.pes_ver += 1
    _limpar_sliders_dificeis()
    salvar_sessao()


def remover_pessoa():
    nome = s.get(f"sel_remover_{s.pes_ver}")
    if nome not in s.pessoas or len(s.pessoas) <= 2:
        return
    idx = s.pessoas.index(nome)
    novo = lambda i: i - 1 if i > idx else i
    s.historico = [
        (novo(h[0]), novo(h[1]), *h[2:])
        for h in s.historico
        if idx not in (h[0], h[1])
    ]
    s.ordem = [novo(i) for i in s.ordem if i != idx]
    s.exemplos = [e for e in s.exemplos if nome not in e]
    s.ex_pulados = [e for e in s.ex_pulados if nome not in e]
    s.regras = [r for r in s.regras if nome not in r[:2]]
    del s.pessoas[idx]
    del s.mais_um[idx]
    sincronizar_estrutura()
    s.pes_ver += 1
    _limpar_sliders_dificeis()
    salvar_sessao()


def adicionar_aval():
    nome = s.get(f"novo_aval_{s.pes_ver}", "").strip()
    if not nome:
        return
    if nome.lower() in [a.lower() for a in s.avaliadores]:
        s.msg_pessoas = f"Avaliador “{nome}” já existe."
        return
    s.avaliadores.append(nome)
    sincronizar_estrutura()
    s.pes_ver += 1
    salvar_sessao()


def remover_aval():
    nome = s.get(f"sel_aval_{s.pes_ver}")
    if nome not in s.avaliadores or len(s.avaliadores) <= 1:
        return
    s.avaliadores.remove(nome)
    sincronizar_estrutura()
    s.pes_ver += 1
    salvar_sessao()


def adicionar_regra(tipo):
    x, y = s.get(f"rg_x_{s.pes_ver}"), s.get(f"rg_y_{s.pes_ver}")
    if not x or not y or x == y:
        s.msg_regra = "Escolha duas pessoas diferentes."
        return
    ja = any(
        (r[2] == tipo and r[0] == x and r[1] == y)
        or (tipo == "juntos" and r[2] == "juntos" and r[0] == y and r[1] == x)
        for r in s.regras
    )
    if ja:
        s.msg_regra = "Essa regra já existe."
        return
    s.regras.append([x, y, tipo])
    salvar_sessao()


def remover_regra(i):
    if 0 <= i < len(s.regras):
        del s.regras[i]
        salvar_sessao()


def registrar_exemplo():
    a, b = s.get(f"ex_a_{s.pes_ver}"), s.get(f"ex_b_{s.pes_ver}")
    if not a or not b or a == b:
        s.msg_ex = "Escolha duas pessoas diferentes."
        return
    if [a, b] in s.exemplos:
        s.msg_ex = "Esse exemplo já foi registrado."
        return
    s.exemplos.append([a, b])
    salvar_sessao()


def remover_exemplo(i):
    if 0 <= i < len(s.exemplos):
        del s.exemplos[i]
        salvar_sessao()


def importar_exemplos():
    novos = 0
    for h in s.historico:
        a, b, r = h[:3]
        if r == 0:
            continue
        melhor, pior = (a, b) if r == 1 else (b, a)
        par = [s.pessoas[melhor], s.pessoas[pior]]
        if par not in s.exemplos:
            s.exemplos.append(par)
            novos += 1
    s.msg_ex = f"{novos} julgamento(s) do método direto importado(s) como exemplos."
    salvar_sessao()


def capacidade_atual():
    total = len(s.pessoas) + sum(s.mais_um)
    padrao = s.vagas if s.vagas > 0 else max(1, total // 2)
    return min(max(padrao, 1), total)


def calcular_proxima(Xm, ev):
    idx = {p: i for i, p in enumerate(s.pessoas)}
    excl = set(pares_de_exemplos())
    for a, b in s.ex_pulados:
        if a in idx and b in idx:
            excl.add((idx[a], idx[b]))
    return melhor_pergunta(
        valor_exemplos(Xm), ev["pool"], tuple(sorted(excl)), s.ex_objetivo,
        tuple(bool(x) for x in s.mais_um), int(capacidade_atual()),
        bool(s.preencher), fechos_de())


def sugerir_par():
    agg = agregar_notas()
    if agg is None:
        return
    ev = pesos_por_exemplos(agg[1])
    if ev["n_viavel"] == 0:
        s.msg_ex = "Os exemplos atuais são inconsistentes; remova algum antes de pedir sugestão."
        return
    r = calcular_proxima(agg[1], ev)
    if r["par"] is None:
        s.msg_ex = "Nenhum par informativo restante."
        return
    i, j, f = r["par"]
    s[f"ex_a_{s.pes_ver}"] = s.pessoas[i]
    s[f"ex_b_{s.pes_ver}"] = s.pessoas[j]
    s.msg_ex = (f"Sugestão: {s.pessoas[i]} × {s.pessoas[j]} — {f*100:.0f}% dos pesos "
                f"viáveis preferem {s.pessoas[i]}. Diga quem é melhor e registre.")


def calibrar_limiares():
    """Procura (q, p) mais próximos dos atuais que tornam os exemplos compatíveis."""
    agg = agregar_notas()
    if agg is None:
        return
    pares = pares_de_exemplos()
    res = []
    for q in (0.0, 0.25, 0.5, 1.0):
        for p in (0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
            if p <= q:
                continue
            ev = espaco_viavel(fluxos_unicriterio(agg[1], q, p), pares, float(s.tol_ex))
            if ev["frac"] > 0:
                res.append((ev["frac"], q, p))
    if not res:
        s.msg_ex = ("Nenhum (q, p) testado torna os exemplos compatíveis: aumente a "
                    "tolerância ou remova algum exemplo.")
        return
    melhor = max(r[0] for r in res)
    viaveis = [r for r in res if r[0] >= 0.5 * melhor]
    frac, q, p = min(viaveis, key=lambda r: abs(r[1] - s.q) + abs(r[2] - s.p))
    s.q, s.p = float(q), float(p)
    s.pesos_ver += 1                      # recria os sliders de q e p
    s.msg_ex = (f"Limiares ajustados para q = {q:g} e p = {p:g} "
                f"({frac * 100:.1f}% do espaço de pesos fica viável).")
    salvar_sessao()


def responder_ex(melhor, pior):
    par = [s.pessoas[melhor], s.pessoas[pior]]
    if par not in s.exemplos:
        s.exemplos.append(par)
    salvar_sessao()


def pular_ex(i, j):
    s.ex_pulados.append([s.pessoas[i], s.pessoas[j]])
    salvar_sessao()


def reduzir_exemplos():
    agg = agregar_notas()
    if agg is None or len(s.exemplos) < 2:
        return
    red = exemplos_redundantes(valor_exemplos(agg[1]), pares_de_exemplos(), float(s.tol_ex))
    antes = len(s.exemplos)
    s.exemplos = [e for e, r in zip(s.exemplos, red) if not r]
    s.msg_ex = (f"Conjunto mínimo: {len(s.exemplos)} comparação(ões) definem os mesmos "
                f"pesos ({antes - len(s.exemplos)} redundante(s) removida(s)).")
    salvar_sessao()


def faltantes():
    return sum(v is None for a in s.avaliadores for p in s.pessoas for v in s.notas[a][p])


def preencher_vazios():
    for a in s.avaliadores:
        for p in s.pessoas:
            s.notas[a][p] = [5.0 if v is None else v for v in s.notas[a][p]]
    s.pes_ver += 1
    salvar_sessao()


def fechos_de():
    """Fecho transitivo das regras: fechos[i] = índices que PRECISAM vir
    junto se i for convidado (excluindo o próprio i). 'juntos' vale nos dois sentidos."""
    idx = {p: i for i, p in enumerate(s.pessoas)}
    n = len(s.pessoas)
    adj = [set() for _ in range(n)]
    for x, y, t in s.regras:
        if x in idx and y in idx:
            adj[idx[x]].add(idx[y])
            if t == "juntos":
                adj[idx[y]].add(idx[x])
    fechos = []
    for i in range(n):
        vistos, pilha = set(), [i]
        while pilha:
            u = pilha.pop()
            for v in adj[u]:
                if v not in vistos and v != i:
                    vistos.add(v)
                    pilha.append(v)
        fechos.append(tuple(sorted(vistos)))
    return tuple(fechos)


def custo_grupo(alt, mais_um, fechos):
    return sum(2 if mais_um[g] else 1 for g in (alt, *(fechos[alt] if fechos else ())))


def calcular_corte(ranking, mais_um, capacidade, preencher, fechos=None):
    """Percorre o ranking ocupando lugares (+1 ocupa 2). Convidar X também
    convida (e ocupa lugares de) quem X exige (fecho das regras).
    Retorna (status por posição, lugares usados, puxado).
    status: 'conv' (entrou por mérito) | 'arrasto' (entrou porque alguém o exige)
            | 'nao_cabe' (ele + quem exige não cabem) | 'fora'.
    puxado[y] = índice de quem trouxe y."""
    usados, status, parou = 0, [], False
    convidados, puxado = set(), {}
    for alt in ranking:
        alt = int(alt)
        if alt in convidados:
            status.append("arrasto")
            continue
        if parou:
            status.append("fora")
            continue
        grupo = [alt] + [y for y in (fechos[alt] if fechos else ()) if y not in convidados]
        custo = sum(2 if mais_um[g] else 1 for g in grupo)
        if usados + custo <= capacidade:
            usados += custo
            convidados.update(grupo)
            for g in grupo[1:]:
                puxado[g] = alt
            status.append("conv")
        else:
            status.append("nao_cabe" if (custo > 1 and usados < capacidade) else "fora")
            if not preencher:
                parou = True
    return status, usados, puxado


# ======================================================================
# EXPORTAÇÃO
# ======================================================================
def tabela_julgamentos(pessoas, historico):
    linhas = []
    for k, h in enumerate(historico, start=1):
        a, b, r = h[:3]
        detalhe = h[3] if len(h) > 3 else ""
        linhas.append(
            {
                "Numero": k,
                "Pessoa_A": pessoas[a],
                "Pessoa_B": pessoas[b],
                "Resultado": {1: "A mais importante", 2: "B mais importante", 0: "Empate"}[r],
                "Vencedor": pessoas[a] if r == 1 else pessoas[b] if r == 2 else "Empate",
                "Detalhe": detalhe,
            }
        )
    return pd.DataFrame(
        linhas,
        columns=["Numero", "Pessoa_A", "Pessoa_B", "Resultado", "Vencedor", "Detalhe"],
    )


def para_excel(df, aba):
    """Gera .xlsx com xlsxwriter ou openpyxl; se nenhum estiver instalado,
    cai para CSV para o app não quebrar. Retorna (bytes, extensão, mime)."""
    for engine in ("xlsxwriter", "openpyxl"):
        try:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine=engine) as w:
                df.to_excel(w, index=False, sheet_name=aba)
                if engine == "xlsxwriter":
                    ws = w.sheets[aba]
                    for i, col in enumerate(df.columns):
                        larg = max([len(str(col))] + [len(str(v)) for v in df[col]]) + 2
                        ws.set_column(i, i, min(larg, 50))
            return (
                buf.getvalue(),
                "xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        except ImportError:
            continue
    # utf-8-sig para o Excel abrir acentos corretamente
    return df.to_csv(index=False).encode("utf-8-sig"), "csv", "text/csv"


def tabela_notas():
    linhas = []
    for a in s.avaliadores:
        for p in s.pessoas:
            v = s.notas[a][p]
            linhas.append({"Avaliador": a, "Pessoa": p,
                           **{NOMES[c]: v[k] for k, c in enumerate(IDS)}})
    return pd.DataFrame(linhas)


# ======================================================================
# BOTÃO "DECISÃO DIFÍCIL"
# ======================================================================
def pontuar(notas, pesos):
    """Média ponderada das 3 notas (pesos todos 0 => pesos iguais)."""
    w = [pesos[c] for c, _, _ in CRITERIOS]
    if sum(w) == 0:
        w = [1] * len(w)
    return sum(wi * ni for wi, ni in zip(w, notas)) / sum(w)


def resultado_de(sa, sb):
    if abs(sa - sb) < 1e-9:
        return 0
    return 1 if sa > sb else 2


def texto_detalhe(pessoas, a, b, na, nb, sa, sb):
    fmt = lambda n: "/".join(str(x) for x in n)
    return (
        f"Difícil (passado/essencial/futuro): "
        f"{pessoas[a]} {fmt(na)} = {sa:.2f} | {pessoas[b]} {fmt(nb)} = {sb:.2f}"
    )


def recalcular(historico, pesos, pessoas):
    """Reavalia as decisões difíceis (as que guardam notas brutas) com os
    pesos informados. Retorna (novo_historico, n_com_notas, n_mudaram)."""
    novo, com_notas, mudaram = [], 0, 0
    for h in historico:
        if len(h) > 4 and h[4]:
            a, b, r = h[:3]
            na, nb = h[4]["a"], h[4]["b"]
            sa, sb = pontuar(na, pesos), pontuar(nb, pesos)
            r2 = resultado_de(sa, sb)
            com_notas += 1
            if r2 != r:
                mudaram += 1
            novo.append((a, b, r2, texto_detalhe(pessoas, a, b, na, nb, sa, sb), h[4]))
        else:
            novo.append(h)
    return novo, com_notas, mudaram


def recalcular_dificeis():
    s = st.session_state
    novo, _, mudaram = recalcular(s.historico, s.pesos, s.pessoas)
    s.historico = novo
    s.msg_recalc = (
        f"Decisões difíceis recalculadas: {mudaram} mudaram de resultado."
        if mudaram
        else "Decisões difíceis recalculadas: nenhuma mudou de resultado."
    )
    salvar_sessao()


def ui_recalcular(chave):
    s = st.session_state
    _, com_notas, mudariam = recalcular(s.historico, s.pesos, s.pessoas)
    if com_notas == 0:
        st.caption("Nenhuma decisão difícil com notas registradas ainda.")
        return
    st.button(
        f"🔄 Recalcular decisões difíceis ({mudariam} mudariam)",
        key=chave,
        on_click=recalcular_dificeis,
        disabled=mudariam == 0,
        width="stretch",
    )
    if mudariam == 0:
        st.caption("Os pesos atuais não mudam nenhuma decisão já registrada.")


def painel_dificil(a, b, pessoas):
    st.markdown("#### 🧠 Decisão difícil")
    st.caption("Dê uma nota de 0 a 10 para cada pessoa em cada pergunta.")

    pesos = dict(st.session_state.pesos)
    st.caption(
        "Pesos: "
        + " · ".join(f"{nome} {pesos[c]}" for c, nome, _ in CRITERIOS)
        + " (ajuste na barra lateral; valem para todas as decisões difíceis)"
    )

    notas = {}
    cols = st.columns(2)
    for col, p in zip(cols, (a, b)):
        with col:
            st.markdown(f"**{pessoas[p]}**")
            for c, _, pergunta in CRITERIOS:
                notas[(p, c)] = st.slider(
                    pergunta, 0, 10, 5, key=f"d_{a}_{b}_{p}_{c}"
                )

    na = [notas[(a, c)] for c, _, _ in CRITERIOS]
    nb = [notas[(b, c)] for c, _, _ in CRITERIOS]
    sa, sb = pontuar(na, pesos), pontuar(nb, pesos)
    m1, m2 = st.columns(2)
    m1.metric(pessoas[a], f"{sa:.2f}")
    m2.metric(pessoas[b], f"{sb:.2f}")

    r = resultado_de(sa, sb)
    if r == 0:
        st.info("As notas empataram: confirmar registra um empate.")

    detalhe = texto_detalhe(pessoas, a, b, na, nb, sa, sb)
    c1, c2 = st.columns(2)
    c1.button("✅ Confirmar resultado", on_click=responder,
              args=(a, b, r, detalhe, {"a": na, "b": nb}),
              type="primary", width="stretch", key="dif_ok")
    c2.button("Cancelar", on_click=fechar_dificil, width="stretch",
              key="dif_cancel")


# ======================================================================
# INTERFACE
# ======================================================================
def ui_pessoas():
    msg = s.pop("msg_pessoas", None)
    with st.expander("👥 Pessoas e +1", expanded=bool(msg)):
        if msg:
            st.warning(msg)
        v = s.pes_ver
        st.multiselect(
            "Quem leva acompanhante (+1)? Ocupa 2 lugares.",
            options=s.pessoas,
            default=[p for p, m in zip(s.pessoas, s.mais_um) if m],
            key=f"ms_mais_um_{v}",
            on_change=set_mais_um,
        )
        st.text_input(
            "Adicionar pessoa (termine com +1 se levar acompanhante)",
            key=f"novo_nome_{v}",
            placeholder="Ex.: Beltrano +1",
        )
        st.button("➕ Adicionar pessoa", on_click=adicionar_pessoa, key=f"add_{v}")
        st.selectbox("Remover pessoa", s.pessoas, key=f"sel_remover_{v}")
        st.button(
            "🗑️ Remover pessoa", on_click=remover_pessoa,
            disabled=len(s.pessoas) <= 2, key=f"rem_{v}",
        )
        st.caption(
            "No método direto, adicionar/remover pode gerar novas perguntas "
            "(os julgamentos anteriores são reaproveitados; remover apaga os "
            "que envolviam a pessoa). No SIPREM, a pessoa nova entra com notas vazias."
        )


def dot_rede(ranking, status):
    """Grafo (DOT) das regras, com nós coloridos pelo resultado do corte."""
    esc = lambda t: str(t).replace("\\", "\\\\").replace('"', '\\"')
    cor = {"conv": "#c8e6c9", "arrasto": "#fff3b0", "nao_cabe": "#ffe0b2", "fora": "#eeeeee"}
    por_nome = {s.pessoas[i]: x for i, x in zip(ranking, status)}
    nos = {n for r in s.regras for n in r[:2]}
    linhas = ["digraph G {", "rankdir=LR;",
              'node [shape=box, style="rounded,filled", fontname="Helvetica"];']
    for n in sorted(nos):
        linhas.append(f'"{esc(n)}" [fillcolor="{cor[por_nome.get(n, "fora")]}"];')
    for x, y, t in s.regras:
        extra = " [dir=both]" if t == "juntos" else ""
        linhas.append(f'"{esc(x)}" -> "{esc(y)}"{extra};')
    linhas.append("}")
    return "\n".join(linhas)


def ui_regras():
    ver = s.pes_ver
    msg = s.pop("msg_regra", None)
    with st.expander(f"🔗 Regras entre convidados ({len(s.regras)})", expanded=bool(msg)):
        st.caption(
            "Rede de dependências: “se eu convidar X, tenho que convidar Y”. O ranking "
            "não muda; a regra afeta o corte: quem é exigido entra junto e ocupa lugares "
            "(inclusive o +1 dele). Regras encadeiam: X→Y e Y→Z trazem Z também."
        )
        if msg:
            st.warning(msg)
        c1, c2 = st.columns(2)
        c1.selectbox("Se eu convidar…", s.pessoas, key=f"rg_x_{ver}")
        c2.selectbox("…tenho que convidar", s.pessoas,
                     index=min(1, len(s.pessoas) - 1), key=f"rg_y_{ver}")
        b1, b2 = st.columns(2)
        b1.button("➕ X exige Y", on_click=adicionar_regra, args=("exige",),
                  key=f"rgex_{ver}", width="stretch")
        b2.button("🤝 X e Y juntos", on_click=adicionar_regra, args=("juntos",),
                  key=f"rgju_{ver}", width="stretch")
        for i, (x, y, t) in enumerate(s.regras):
            r1, r2 = st.columns([8, 1])
            r1.write(f"{i + 1}. **{x}** exige **{y}**" if t == "exige"
                     else f"{i + 1}. **{x}** e **{y}** vão juntos")
            r2.button("✕", key=f"rgrm_{i}_{ver}", on_click=remover_regra, args=(i,))


def render_resultado(ranking, ranks, extra, mc_fn, direto):
    """Tela de resultado compartilhada pelos dois métodos."""
    pessoas = s.pessoas
    n = len(pessoas)
    df = pd.DataFrame({"Rank": ranks, "Pessoa": [pessoas[i] for i in ranking]})
    for k, v in extra.items():
        df[k] = v
    total_lugares = n + sum(s.mais_um)

    padrao = s.vagas if s.vagas > 0 else max(1, total_lugares // 2)
    padrao = min(max(padrao, 1), total_lugares)
    capacidade = st.slider(
        "Capacidade da festa (lugares; quem tem +1 ocupa 2)",
        1, total_lugares, value=padrao, key=f"vagas_{total_lugares}",
    )
    if capacidade != s.vagas:
        s.vagas = capacidade
        salvar_sessao()

    if any(s.mais_um) or s.regras:
        novo_pre = st.checkbox(
            "Preencher lugares que sobrarem com o próximo da fila que couber",
            value=s.preencher, key="chk_preencher",
        )
        if novo_pre != s.preencher:
            s.preencher = novo_pre
            salvar_sessao()

    fechos = fechos_de()
    status, usados, puxado = calcular_corte(
        ranking, s.mais_um, capacidade, s.preencher, fechos)
    rotulo = {"conv": "✅ Convidar",
              "nao_cabe": "⚠️ Não cabe (+1 / quem exige não cabem)",
              "fora": "—"}

    def rot(i, x):
        if x == "arrasto":
            return f"🔗 Convidar (exigido por {pessoas[puxado[i]]})" if i in puxado else "🔗 Convidar"
        return rotulo[x]

    df["+1"] = ["✓" if s.mais_um[i] else "" for i in ranking]
    df["Lugares"] = [2 if s.mais_um[i] else 1 for i in ranking]
    df["Exige"] = [", ".join(pessoas[y] for y in fechos[i]) for i in ranking]
    df["Convidar?"] = [rot(i, x) for i, x in zip(ranking, status)]
    if not s.regras:
        df = df.drop(columns=["Exige"])

    cfg = {}
    if mc_fn is not None:
        mc = mc_fn(capacidade, s.preencher)
        df["P(convidar)"] = [int(round(mc["prob"][i] * 100)) for i in ranking]
        df["Posição (5–95%)"] = [f"{mc['p5'][i]}–{mc['p95'][i]}" for i in ranking]
        df["Confiança"] = [confianca(mc["prob"][i]) for i in ranking]
        cfg["P(convidar)"] = st.column_config.ProgressColumn(
            "P(convidar)", min_value=0, max_value=100, format="%d%%")

    convidados = [i for i, x in zip(ranking, status) if x in ("conv", "arrasto")]
    acomp = sum(1 for i in convidados if s.mais_um[i])
    m1, m2, m3 = st.columns(3)
    m1.metric("Lugares usados", f"{usados}/{capacidade}")
    m2.metric("Pessoas convidadas", len(convidados))
    m3.metric("Acompanhantes (+1)", acomp)

    if "nao_cabe" in status and not s.preencher:
        i_nc = ranking[status.index("nao_cabe")]
        st.info(
            f"Sobram {capacidade - usados} lugar(es), mas {pessoas[i_nc]} precisa de "
            f"{custo_grupo(i_nc, s.mais_um, fechos)} (contando +1 e quem ele exige) e "
            f"não cabe. Marque “Preencher lugares…” para chamar o próximo da fila que couber."
        )

    r_dentro = {r for r, x in zip(ranks, status) if x == "conv"}
    nomes_borda = [
        pessoas[i] for i, r, x in zip(ranking, ranks, status)
        if x not in ("conv", "arrasto") and r in r_dentro
    ]
    if nomes_borda:
        st.warning(
            "Há empate na fronteira do corte: " + ", ".join(nomes_borda)
            + " está(ão) empatado(s) com quem entrou. Desempate manualmente"
            + (" ou refaça uma decisão difícil." if direto else " ou ajuste notas/limiares.")
        )

    st.dataframe(df, hide_index=True, width="stretch", column_config=cfg)

    if s.regras:
        with st.expander("🕸️ Rede de dependências"):
            st.graphviz_chart(dot_rede(ranking, status))
            st.caption("🟢 convidado · 🟡 trazido por uma regra · 🟠 não cabe · ⚪ fora. "
                       "Seta X → Y: convidar X exige convidar Y; seta dupla: vão juntos.")

    with st.expander("📋 Lista de convidados (copiar)"):
        st.code(
            "\n".join(pessoas[i] + (" +1" if s.mais_um[i] else "") for i in convidados)
            or "(ninguém)",
            language=None,
        )

    if direto:
        ui_recalcular("rc_main")

    c1, c2 = st.columns(2)
    dados_r, ext_r, mime_r = para_excel(df, "Ranking")
    if direto:
        dados_2, ext_2, mime_2 = para_excel(tabela_julgamentos(pessoas, s.historico), "Julgamentos")
        rot2, nome2 = "Julgamentos", "Julgamentos_convidados"
    else:
        dados_2, ext_2, mime_2 = para_excel(tabela_notas(), "Notas")
        rot2, nome2 = "Notas", "Notas_convidados"
    c1.download_button(f"📥 Ranking ({ext_r})", dados_r,
                       file_name=f"Ranking_convidados.{ext_r}", mime=mime_r, width="stretch")
    c2.download_button(f"📥 {rot2} ({ext_2})", dados_2,
                       file_name=f"{nome2}.{ext_2}", mime=mime_2, width="stretch")


# ---------------------------------------------------------------- DIRETO
def tela_direta():
    pessoas = s.pessoas
    n = len(pessoas)
    status, dado, rel = proximo_passo(n, s.ordem, s.historico)
    maximo = max_comparacoes_merge(n)
    perguntas = len(s.historico)

    if status == "pergunta":
        a, b = dado
        st.subheader("2) Quem é mais importante que esteja na festa?")
        st.progress(min(perguntas / maximo, 1.0) if maximo else 1.0)
        st.caption(
            f"Pergunta {perguntas + 1} • máximo teórico do merge sort: {maximo} "
            f"(perguntas já respondidas: {perguntas}). Respostas anteriores e "
            f"relações transitivas são reaproveitadas automaticamente."
        )
        if s.modo_dificil:
            painel_dificil(a, b, pessoas)
        else:
            ca, cb = st.columns(2)
            ca.button(f"👈 {pessoas[a]}", key="btn_a", on_click=responder, args=(a, b, 1),
                      width="stretch", type="primary")
            cb.button(f"{pessoas[b]} 👉", key="btn_b", on_click=responder, args=(a, b, 2),
                      width="stretch", type="primary")
            st.button("🤝 Empate (igualmente importantes)", key="btn_e",
                      on_click=responder, args=(a, b, 0), width="stretch")
            st.button("🧠 Decisão difícil (3 perguntas)", key="btn_dificil",
                      on_click=abrir_dificil, width="stretch")
            st.button("↩️ Desfazer última resposta", on_click=desfazer,
                      disabled=not s.historico)
    else:
        ranking = dado
        st.subheader("✅ Ranking final (método direto)")
        st.caption(f"Perguntas respondidas: {perguntas} (máximo teórico: {maximo}).")
        render_resultado(ranking, calcular_ranks(ranking, rel), {}, None, True)
        st.button("↩️ Desfazer última resposta", on_click=desfazer,
                  disabled=not s.historico)


# ---------------------------------------------------------------- SIPREM
def editor_notas(aval):
    df = pd.DataFrame(
        {NOMES[c]: [s.notas[aval][p][k] for p in s.pessoas] for k, c in enumerate(IDS)},
        index=s.pessoas, dtype=float,
    )
    cfg = {
        NOMES[c]: st.column_config.NumberColumn(
            NOMES[c], min_value=0.0, max_value=10.0, step=0.5, format="%.1f")
        for c in IDS
    }
    ed = st.data_editor(df, key=f"ed_{aval}_{s.pes_ver}", column_config=cfg, width="stretch")
    mudou = False
    for p in s.pessoas:
        vals = [None if pd.isna(ed.loc[p, NOMES[c]]) else float(ed.loc[p, NOMES[c]]) for c in IDS]
        if vals != s.notas[aval][p]:
            s.notas[aval][p] = vals
            mudou = True
    if mudou:
        salvar_sessao()


def ui_exemplos(Xm):
    ver = s.pes_ver
    msg = s.pop("msg_ex", None)
    if Xm is None:
        st.info("Preencha todas as notas para usar este modo: os pesos são "
                "aprendidos a partir das notas.")
        return
    st.caption(
        "Você diz quem é **melhor** entre duas pessoas; cada resposta restringe os "
        "pesos possíveis dos critérios. O assistente escolhe as perguntas para chegar "
        "ao resultado com o **menor número de comparações**. A comparação usa o fluxo "
        "PROMETHEE de cada critério (com os limiares q e p), então o ranking final "
        "é coerente com as suas respostas. Mudar q ou p muda a região viável."
    )
    if msg:
        st.info(msg)

    opts = ["decisao", "pesos"]
    nomes = {"decisao": "Decisão determinada (quem convidar)",
             "pesos": "Pesos precisos"}
    obj = st.radio("Parar quando…", opts, index=opts.index(s.ex_objetivo),
                   format_func=nomes.get, key=f"exobj_{s.pesos_ver}", horizontal=True)
    _set("ex_objetivo", obj)
    if obj == "pesos":
        tw = st.slider("Largura máxima da faixa de cada peso", 0.02, 0.5,
                       float(s.tol_w), step=0.01, key=f"tolw_{s.pesos_ver}")
        _set("tol_w", float(tw))
    tol = st.slider("Tolerância a inconsistência (0 = estrito)", 0.0, 0.2,
                    float(s.tol_ex), step=0.01, key=f"tolex_{s.pesos_ver}")
    _set("tol_ex", float(tol))

    ev = pesos_por_exemplos(Xm)
    if ev["n_viavel"] == 0:
        st.error("Nenhum vetor de pesos satisfaz todos os exemplos (um modelo de "
                 "soma ponderada não consegue reproduzi-los). Remova o último "
                 "exemplo, aumente a tolerância ou ajuste os limiares q e p.")
        st.button("🔧 Ajustar limiares q e p automaticamente", on_click=calibrar_limiares,
                  key=f"excal_{ver}", width="stretch")
    else:
        r = calcular_proxima(Xm, ev)
        largura = float(np.max(ev["wmax"] - ev["wmin"]))
        definido = (largura <= s.tol_w) if obj == "pesos" else (r["pureza"] >= 0.99)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Comparações", len(s.exemplos))
        m2.metric("Espaço viável", f"{ev['frac'] * 100:.1f}%")
        m3.metric("Largura máx. peso", f"{largura:.2f}")
        m4.metric("Decisão estável", f"{r['pureza'] * 100:.0f}%")
        st.caption(
            "Decisão estável = % dos pesos viáveis que levam ao mesmo conjunto de "
            "convidados (modelo de soma ponderada das notas centrais, com capacidade, "
            "+1 e regras atuais; o ranking final PROMETHEE pode diferir um pouco)."
        )
        if ev["n_viavel"] < 30:
            st.warning("Região viável muito estreita (poucas amostras): valores aproximados.")
        if r["modal"]:
            st.caption("Conjunto mais provável: "
                       + ", ".join(s.pessoas[i] for i in r["modal"]))

        if definido:
            st.success(f"✅ Definido com {len(s.exemplos)} comparação(ões). "
                       "Não é preciso responder mais nada.")
        elif r["par"] is None:
            st.info("Nenhum par informativo restante: as pessoas que faltam separar "
                    "têm notas muito parecidas.")
        else:
            i, j, f = r["par"]
            st.markdown(f"**Próxima pergunta — quem é melhor para a festa?**  "
                        f"_(hoje {f * 100:.0f}% dos pesos viáveis preferem {s.pessoas[i]})_")
            c1, c2 = st.columns(2)
            c1.button(f"👈 {s.pessoas[i]}", key=f"exa_{ver}", on_click=responder_ex,
                      args=(i, j), type="primary", width="stretch")
            c2.button(f"{s.pessoas[j]} 👉", key=f"exb_{ver}", on_click=responder_ex,
                      args=(j, i), type="primary", width="stretch")
            st.button("Não sei / pular este par", key=f"exs_{ver}", on_click=pular_ex,
                      args=(i, j), width="stretch")

    with st.expander("Escolher o par manualmente / importar"):
        c1, c2 = st.columns(2)
        c1.selectbox("Pessoa melhor", s.pessoas, key=f"ex_a_{ver}")
        c2.selectbox("Pessoa pior", s.pessoas, index=min(1, len(s.pessoas) - 1),
                     key=f"ex_b_{ver}")
        b1, b2 = st.columns(2)
        b1.button("✅ Registrar: melhor > pior", on_click=registrar_exemplo,
                  key=f"exreg_{ver}", width="stretch")
        b2.button("💡 Sugerir par", on_click=sugerir_par, key=f"exsug_{ver}", width="stretch")
        tem_dir = any(h[2] != 0 for h in s.historico)
        st.button("📥 Importar julgamentos do método direto", on_click=importar_exemplos,
                  disabled=not tem_dir, key=f"eximp_{ver}", width="stretch")

    if s.exemplos:
        red = (exemplos_redundantes(valor_exemplos(Xm), pares_de_exemplos(), float(s.tol_ex))
               if ev["n_viavel"] > 0 and len(s.exemplos) >= 2 else (False,) * len(s.exemplos))
        for i, (a, b) in enumerate(s.exemplos):
            r1, r2 = st.columns([8, 1])
            marca = "  _(redundante)_" if red[i] else ""
            r1.write(f"{i + 1}. **{a}** > **{b}**{marca}")
            r2.button("✕", key=f"exrm_{i}_{ver}", on_click=remover_exemplo, args=(i,))
        if any(red):
            st.button(f"✂️ Manter só o conjunto mínimo (remover {sum(red)} redundante(s))",
                      on_click=reduzir_exemplos, key=f"exmin_{ver}", width="stretch")


def ui_config_siprem():
    ver = s.pesos_ver

    with st.expander("⚙️ Fuzzificação, limiares (q, p) e Monte Carlo"):
        st.markdown("**Imprecisão das notas (δ)** — cada nota vira o triangular (nota−δ, nota, nota+δ).")
        dfp = pd.DataFrame([s.prec[a] for a in s.avaliadores],
                           index=s.avaliadores, columns=[NOMES[c] for c in IDS], dtype=float)
        cfg = {NOMES[c]: st.column_config.NumberColumn(
            NOMES[c], min_value=0.0, max_value=5.0, step=0.5, format="%.1f") for c in IDS}
        ed = st.data_editor(dfp, key=f"prec_{s.pes_ver}", column_config=cfg, width="stretch")
        novo = {a: [1.0 if pd.isna(ed.loc[a, NOMES[c]]) else float(ed.loc[a, NOMES[c]]) for c in IDS]
                for a in s.avaliadores}
        _set("prec", novo)

        q = st.slider("q — limiar de indiferença (diferenças até q são ignoradas)",
                      0.0, 5.0, value=float(s.q), step=0.1, key=f"q_{ver}")
        _set("q", float(q))
        p_min = round(float(q) + 0.1, 1)
        p = st.slider("p — limiar de preferência (a partir de p a preferência é total)",
                      p_min, 10.0, value=min(max(float(s.p), p_min), 10.0),
                      step=0.1, key=f"p_{p_min}_{ver}")
        _set("p", float(p))

        mc_on = st.checkbox("Monte Carlo (probabilidade de entrar no corte)",
                            value=s.mc_on, key=f"mcon_{ver}")
        _set("mc_on", bool(mc_on))
        if mc_on:
            mc_n = st.slider("Simulações", 200, 2000, int(s.mc_n), step=100, key=f"mcn_{ver}")
            _set("mc_n", int(mc_n))

    with st.expander("⚖️ Pesos dos critérios (fuzzy)"):
        agg = agregar_notas()
        Xm_ui = agg[1] if agg else None
        opts = ["manual", "fahp", "exemplos"]
        nomes = {"manual": "Manual (sliders da barra lateral, com incerteza ±)",
                 "fahp": "FAHP-Express (comparações reduzidas)",
                 "exemplos": "Por exemplos (estilo FITradeoff): diga quem é melhor"}
        modo = st.radio("Origem dos pesos", opts, index=opts.index(s.peso_modo),
                        format_func=nomes.get, key=f"pm_{ver}")
        _set("peso_modo", modo)
        if modo == "manual":
            rho = st.slider("Incerteza dos pesos (±%)", 0, 50, int(round(s.rho * 100)),
                            step=5, key=f"rho_{ver}") / 100
            _set("rho", float(rho))
        elif modo == "fahp":
            chave = st.selectbox("Critério mais importante (chave)", IDS,
                                 index=IDS.index(s.fahp_chave), format_func=NOMES.get,
                                 key=f"fk_{ver}")
            _set("fahp_chave", chave)
            comp = dict(s.fahp_comp)
            for c in IDS:
                if c == chave:
                    continue
                comp[c] = st.select_slider(
                    f"“{NOMES[chave]}” é quantas vezes mais importante que “{NOMES[c]}”?",
                    options=list(range(1, 10)), value=int(comp.get(c, 1)), key=f"fc_{c}_{ver}")
            _set("fahp_comp", comp)
            st.caption("1 = igual · 3 = moderadamente · 5 = fortemente · "
                       "7 = muito fortemente · 9 = extremamente (Saaty fuzzy). "
                       "Só n−1 julgamentos; os demais pares são derivados.")
        else:
            ui_exemplos(Xm_ui)
        Wl, Wm, Wu = pesos_fuzzy(Xm_ui)
        st.dataframe(pd.DataFrame({
            "Critério": [NOMES[c] for c in IDS],
            "Peso fuzzy (l, m, u)": [f"({a:.3f}, {b:.3f}, {c:.3f})" for a, b, c in zip(Wl, Wm, Wu)],
            "Peso defuzzificado": [round(float((a + b + c) / 3), 3) for a, b, c in zip(Wl, Wm, Wu)],
        }), hide_index=True, width="stretch")

    with st.expander("👥 Avaliadores"):
        st.caption("Cada avaliador dá suas notas; o app agrega (média fuzzy ponderada pelos pesos abaixo).")
        pesos_av = {}
        for a in s.avaliadores:
            pesos_av[a] = float(st.number_input(
                f"Peso de {a}", 0.0, 10.0, value=float(s.aval_peso[a]),
                step=0.5, key=f"awp_{a}_{s.pes_ver}"))
        _set("aval_peso", pesos_av)
        st.text_input("Adicionar avaliador", key=f"novo_aval_{s.pes_ver}")
        st.button("➕ Adicionar avaliador", on_click=adicionar_aval, key=f"addav_{s.pes_ver}")
        st.selectbox("Remover avaliador", s.avaliadores, key=f"sel_aval_{s.pes_ver}")
        st.button("🗑️ Remover avaliador", on_click=remover_aval,
                  disabled=len(s.avaliadores) <= 1, key=f"remav_{s.pes_ver}")


def tela_siprem():
    st.subheader("2) Notas dos avaliadores (método SIPREM)")
    st.caption("Dê uma nota de 0 a 10 a cada pessoa em cada critério:")
    for _, nome, perg in CRITERIOS:
        st.caption(f"• **{nome}** — {perg}")

    abas = st.tabs(list(s.avaliadores))
    for aba, a in zip(abas, s.avaliadores):
        with aba:
            editor_notas(a)

    falta = faltantes()
    total = len(s.avaliadores) * len(s.pessoas) * len(IDS)
    st.progress((total - falta) / total if total else 1.0)
    st.caption(f"Notas preenchidas: {total - falta}/{total}")
    if falta:
        st.button("Preencher vazios com 5", on_click=preencher_vazios)

    ui_config_siprem()

    if falta:
        st.info(f"Faltam {falta} nota(s). O ranking aparece quando todas estiverem preenchidas.")
        return

    r = calcular_siprem()
    Xl, Xm, Xu = r["X"]
    Wl, Wm, Wu = r["W"]
    order, phi, score = r["ranking"], r["phi"], r["score"]
    st.subheader("✅ Ranking final (SIPREM)")
    st.caption("Fluxo líquido fuzzy → centroide. “Fluxo mín/máx” mostram a incerteza."
               if s.peso_modo != "exemplos" else
               "Ranking pelo fluxo líquido central (pesos médios da região viável); "
               "“Fluxo mín/máx” mostram a incerteza.")
    if s.peso_modo == "exemplos":
        ev = pesos_por_exemplos(Xm)
        if ev["n_viavel"] == 0:
            st.warning("Os exemplos de pesos são inconsistentes com o modelo (limiares q e p "
                       "atuais): usando pesos iguais. Em “Pesos dos critérios” use "
                       "“🔧 Ajustar limiares”, remova um exemplo ou aumente a tolerância.")
        else:
            st.caption(f"Pesos aprendidos de {len(s.exemplos)} comparação(ões): "
                       + " · ".join(f"{NOMES[c]} {ev['wmean'][k]:.2f} "
                                    f"[{ev['wmin'][k]:.2f}–{ev['wmax'][k]:.2f}]"
                                    for k, c in enumerate(IDS)))
            pos = dict(zip(r["ranking"], r["ranks"]))
            idx = {p_: i for i, p_ in enumerate(s.pessoas)}
            viol = [(a_, b_) for a_, b_ in s.exemplos
                    if a_ in idx and b_ in idx and pos[idx[a_]] > pos[idx[b_]]]
            if viol:
                st.warning(f"O ranking contradiz {len(viol)} de {len(s.exemplos)} comparações "
                           "suas (tolerância > 0): " + "; ".join(f"{x} > {y}" for x, y in viol))
            elif s.exemplos:
                st.caption(f"✅ O ranking respeita as {len(s.exemplos)} comparações registradas.")

    extra = {
        "Fluxo líquido": [round(float(score[i]), 3) for i in order],
        "Fluxo mín": [round(float(phi[i, 0]), 3) for i in order],
        "Fluxo máx": [round(float(phi[i, 2]), 3) for i in order],
    }
    mc_fn = None
    if s.mc_on:
        mais = np.array(s.mais_um, bool)
        pool = r["Wpool"]
        mc_fn = lambda cap, pre: monte_carlo(
            Xl, Xm, Xu, Wl, Wm, Wu, float(s.q), float(s.p), mais, int(cap), bool(pre),
            int(s.mc_n), pool, fechos_de())
    render_resultado(order, r["ranks"], extra, mc_fn, False)


# ---------------------------------------------------------------- COMPLETO
ROT_METODO = {
    "direto": "Direto (par a par)",
    "sip_manual": "SIPREM · pesos manuais",
    "sip_fahp": "SIPREM · FAHP-Express",
    "sip_ex": "SIPREM · pesos por exemplos",
    "soma": "Soma ponderada simples",
}


@st.cache_data(show_spinner=False)
def mc_completo(Xl, Xm, Xu, metodos, q, p, n_iter, dir_ranks):
    """Monte Carlo sobre os ranks de cada método.
    A cada rodada: sorteia as notas (triangulares) e, para cada método, os
    pesos da sua própria incerteza; calcula o ranking de cada método; o
    consenso é a média dos ranks dos métodos. O método direto é fixo.
    metodos: tuple de (chave, Wl, Wm, Wu, pool|None). Retorna as ordens de
    consenso por rodada e as posições (n_iter, n)."""
    rng = np.random.default_rng(2026)
    n = len(Xm)
    ordens = np.zeros((n_iter, n), int)
    pos = np.zeros((n_iter, n))
    rm = {k: np.zeros(n) for k, *_ in metodos}
    if dir_ranks is not None:
        rm["direto"] = np.zeros(n)
    for t in range(n_iter):
        X = amostrar_tri(rng, Xl, Xm, Xu)
        ranks = []
        for chave, Wl, Wm, Wu, pool in metodos:
            if pool is not None:
                w = pool[rng.integers(len(pool))]
            else:
                w = amostrar_tri(rng, Wl, Wm, Wu)
                w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
            if chave == "soma":
                score = (X / 10.0) @ w
            else:
                pi = (pref(X[:, None, :] - X[None, :, :], q, p) * w).sum(-1)
                np.fill_diagonal(pi, 0)
                score = (pi.sum(1) - pi.sum(0)) / max(n - 1, 1)
            o = np.argsort(-score, kind="stable")
            r = np.empty(n)
            r[o] = np.arange(1, n + 1)
            rm[chave] += r
            ranks.append(r)
        if dir_ranks is not None:
            ranks.append(np.asarray(dir_ranks, float))
            rm["direto"] += ranks[-1]
        media = np.mean(ranks, axis=0) + rng.random(n) * 1e-6   # desempate aleatório
        oc = np.argsort(media, kind="stable")
        ordens[t] = oc
        pos[t, oc] = np.arange(1, n + 1)
    return {"ordens": ordens, "pos": pos, "rank_medio": {k: v / n_iter for k, v in rm.items()}}


def metodos_disponiveis(Xm):
    """Retorna (lista de chaves SIPREM disponíveis, motivos de exclusão)."""
    disp, motivos = ["sip_manual", "soma"], {}
    if any(int(v) != 1 for v in s.fahp_comp.values()):
        disp.append("sip_fahp")
    else:
        motivos["sip_fahp"] = "nenhuma comparação FAHP-Express definida (peso igual para todos)"
    if s.exemplos:
        ev = pesos_por_exemplos(Xm)
        if ev["n_viavel"] > 0:
            disp.append("sip_ex")
        else:
            motivos["sip_ex"] = "exemplos inconsistentes com os limiares atuais"
    else:
        motivos["sip_ex"] = "nenhuma comparação por exemplos registrada"
    return disp, motivos


def tela_completa():
    st.subheader("2) Análise completa: todos os métodos + Monte Carlo")
    st.caption(
        "Roda os métodos que tiverem dados e compara os rankings. No final, um Monte "
        "Carlo sorteia notas e pesos (cada método com a sua incerteza), refaz o ranking "
        "de cada método e combina por média dos ranks, mostrando a distribuição da "
        "posição de cada pessoa."
    )
    with st.expander("📝 Notas e parâmetros (δ, q, p, pesos, avaliadores)",
                     expanded=bool(faltantes())):
        st.caption("Aqui você edita as notas e os pesos de cada método. Em "
                   "“Origem dos pesos” escolha qual conjunto quer editar "
                   "(manual, FAHP-Express ou exemplos): todos entram na análise.")
        abas = st.tabs(list(s.avaliadores))
        for aba, a in zip(abas, s.avaliadores):
            with aba:
                editor_notas(a)
        falta = faltantes()
        if falta:
            st.button("Preencher vazios com 5", on_click=preencher_vazios, key="pv_comp")
        ui_config_siprem()

    if faltantes():
        st.info(f"Faltam {faltantes()} nota(s). Preencha todas para rodar a análise.")
        return

    pessoas, n = s.pessoas, len(s.pessoas)
    Xl, Xm, Xu = agregar_notas()
    disp, motivos = metodos_disponiveis(Xm)

    # --- rankings determinísticos por método
    res = {}
    for m in disp:
        if m == "soma":
            w = np.array([s.pesos[c] for c in IDS], float)
            w = np.ones(len(IDS)) / len(IDS) if w.sum() == 0 else w / w.sum()
            score = (np.asarray(Xm) / 10.0) @ w
            order = [int(i) for i in np.argsort(-score, kind="stable")]
            res[m] = {"ranking": order, "ranks": ranks_de_scores(order, score)}
        else:
            r = calcular_siprem(m)
            res[m] = {"ranking": r["ranking"], "ranks": r["ranks"], "r": r}
    dir_ranks = None
    st_dir, dado, rel = proximo_passo(n, s.ordem, s.historico)
    if st_dir == "fim" and s.historico:
        rk = calcular_ranks(dado, rel)
        dir_ranks = np.zeros(n)
        for pos_, alt in enumerate(dado):
            dir_ranks[alt] = rk[pos_]
        res["direto"] = {"ranking": list(dado), "ranks": rk}
    elif s.historico:
        motivos["direto"] = "faltam respostas no método direto (termine as perguntas)"
    else:
        motivos["direto"] = "nenhuma comparação par a par feita"

    ordem_chaves = [k for k in ROT_METODO if k in res]
    sel = st.multiselect(
        "Métodos incluídos no consenso", ordem_chaves, default=ordem_chaves,
        format_func=ROT_METODO.get, key=f"selm_{'-'.join(ordem_chaves)}_{s.pes_ver}")
    for k, v in motivos.items():
        if k not in ordem_chaves:
            st.caption(f"⚪ {ROT_METODO[k]}: não incluído — {v}.")
    if not sel:
        st.warning("Escolha ao menos um método.")
        return

    # --- tabela determinística de ranks por método
    por_pessoa = {k: np.zeros(n) for k in sel}
    for k in sel:
        for alt, rk in zip(res[k]["ranking"], res[k]["ranks"]):
            por_pessoa[k][alt] = rk
    M = np.vstack([por_pessoa[k] for k in sel])            # (métodos, n)
    media = M.mean(axis=0)
    order_c = [int(i) for i in np.argsort(media, kind="stable")]
    ranks_c = ranks_de_scores(order_c, -media)

    st.subheader("✅ Consenso entre os métodos")
    if len(sel) >= 2:
        corr = pd.DataFrame(M.T, columns=[ROT_METODO[k] for k in sel]).corr(method="spearman")
        with st.expander("🔗 Concordância entre métodos (correlação de Spearman)"):
            st.dataframe(corr.round(2), width="stretch")
            st.caption("1 = mesma ordem · 0 = sem relação · negativo = ordens opostas.")
    else:
        st.caption("Só um método selecionado: não há comparação entre métodos.")

    # --- Monte Carlo
    metodos_mc = []
    for k in sel:
        if k == "direto":
            continue
        if k == "soma":
            Wl, Wm, Wu = pesos_fuzzy(Xm, "manual")
            metodos_mc.append((k, Wl, Wm, Wu, None))
        else:
            r = res[k]["r"]
            Wl, Wm, Wu = r["W"]
            metodos_mc.append((k, Wl, Wm, Wu, r["Wpool"]))
    if not metodos_mc:
        st.info("Inclua ao menos um método baseado em notas para o Monte Carlo.")
        return
    dr = dir_ranks if "direto" in sel else None
    mc = mc_completo(Xl, Xm, Xu, tuple(metodos_mc), float(s.q), float(s.p),
                     int(s.mc_n), None if dr is None else tuple(dr))
    pos = mc["pos"]
    p5 = np.percentile(pos, 5, axis=0).round().astype(int)
    p95 = np.percentile(pos, 95, axis=0).round().astype(int)
    fechos = fechos_de()
    mais = [bool(x) for x in s.mais_um]

    def mc_fn(cap, pre):
        conv = np.zeros(n)
        for o in mc["ordens"]:
            status, _, _ = calcular_corte(o, mais, int(cap), bool(pre), fechos)
            for alt, st_ in zip(o, status):
                if st_ in ("conv", "arrasto"):
                    conv[alt] += 1
        return {"prob": conv / len(mc["ordens"]), "p5": p5, "p95": p95}

    extra = {"Rank médio (centr.)": [round(float(media[i]), 2) for i in order_c],
             "Rank médio (MC)": [round(float(pos[:, i].mean()), 2) for i in order_c],
             "Divergência (máx−mín)": [int(M[:, i].max() - M[:, i].min()) for i in order_c]}
    for k in sel:
        extra[ROT_METODO[k]] = [int(por_pessoa[k][i]) for i in order_c]

    st.caption(f"Ranking pelo rank médio dos {len(sel)} método(s) com notas/pesos centrais; "
               f"o Monte Carlo ({int(s.mc_n)} rodadas) dá a incerteza (posição 5–95% e "
               "P(convidar)).")
    render_resultado(order_c, ranks_c, extra, mc_fn, False)

    # --- distribuição de posições
    st.markdown("#### 📊 Distribuição da posição de cada pessoa (Monte Carlo)")
    import altair as alt_
    linhas = []
    for i in order_c:
        cont = np.bincount(pos[:, i].astype(int), minlength=n + 1)[1:] / len(pos)
        for k_ in range(n):
            linhas.append({"Pessoa": pessoas[i], "Posição": k_ + 1, "Prob": float(cont[k_])})
    dfh = pd.DataFrame(linhas)
    chart = alt_.Chart(dfh).mark_rect().encode(
        x=alt_.X("Posição:O", title="Posição no consenso"),
        y=alt_.Y("Pessoa:N", sort=[pessoas[i] for i in order_c], title=None),
        color=alt_.Color("Prob:Q", title="Prob.", scale=alt_.Scale(scheme="blues")),
        tooltip=["Pessoa", "Posição", alt_.Tooltip("Prob:Q", format=".0%")],
    ).properties(height=max(120, 22 * n))
    st.altair_chart(chart, use_container_width=True)

    # --- divergências entre métodos
    if len(sel) >= 2:
        dv = sorted(range(n), key=lambda i: -(M[:, i].max() - M[:, i].min()))[:5]
        st.markdown("#### ⚠️ Onde os métodos mais divergem")
        for i in dv:
            d = int(M[:, i].max() - M[:, i].min())
            if d == 0:
                continue
            melhor = ROT_METODO[sel[int(M[:, i].argmin())]]
            pior = ROT_METODO[sel[int(M[:, i].argmax())]]
            st.write(f"• **{pessoas[i]}**: {int(M[:, i].min())}º em *{melhor}* "
                     f"× {int(M[:, i].max())}º em *{pior}* (diferença de {d} posições).")


# ---------------------------------------------------------------- MAIN
st.set_page_config(page_title="Ranking de Convidados", page_icon="🎉", layout="centered")

if "iniciado" not in s:
    carregar_dict({})
    s.decidiu_retomar = not ARQ_SESSAO.exists()
    s.erro = ""
s.setdefault("modo_dificil", False)

st.title("🎉 Quem convidar para a festa?")

# ---------- Sessão anterior encontrada ----------
if not s.decidiu_retomar:
    st.info("Foi encontrada uma sessão anterior salva.")
    c1, c2 = st.columns(2)
    if c1.button("▶️ Retomar sessão", width="stretch"):
        try:
            carregar_dict(json.loads(ARQ_SESSAO.read_text(encoding="utf-8")))
        except Exception:
            st.error("Arquivo de sessão inválido; iniciando do zero.")
            limpar_estado()
        s.decidiu_retomar = True
        st.rerun()
    if c2.button("🗑️ Descartar e começar de novo", width="stretch"):
        limpar_estado()
        s.decidiu_retomar = True
        st.rerun()
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Sessão")
    if s.iniciado:
        st.download_button(
            "💾 Baixar sessão (JSON)",
            json.dumps(estado_para_dict(), ensure_ascii=False, indent=1),
            file_name="sessao_convidados.json", mime="application/json", width="stretch",
        )
    st.header("⚖️ Pesos dos critérios")
    st.caption("0 = ignora. Valem para a decisão difícil (método direto) e como "
               "pesos manuais no SIPREM.")
    novos = {
        c: st.slider(NOMES[c], 0, 5, value=s.pesos[c], key=f"peso_{c}_{s.pesos_ver}")
        for c in IDS
    }
    if sum(novos.values()) == 0:
        st.warning("Todos os pesos são 0: serão tratados como iguais.")
    if novos != s.pesos:
        s.pesos = novos
        if s.iniciado:
            salvar_sessao()

    if s.iniciado and s.modo == "direto":
        ui_recalcular("rc_side")

    up = st.file_uploader("Carregar sessão (JSON)", type="json")
    if up is not None and st.button("Carregar arquivo", width="stretch"):
        try:
            carregar_dict(json.load(up))
            salvar_sessao()
            st.rerun()
        except Exception:
            st.error("Arquivo inválido.")
    if st.button("🔄 Reiniciar tudo", width="stretch"):
        limpar_estado()
        st.rerun()

# ---------- Método ----------
_opts = ["direto", "siprem", "completo"]
_nomes = {"direto": "🆚 Direto (par a par)", "siprem": "📊 SIPREM (notas + fuzzy)",
          "completo": "📋 Análise completa (todos + Monte Carlo)"}
_m = st.radio("Método", _opts, index=_opts.index(s.modo), format_func=_nomes.get,
              horizontal=True, key=f"modo_{s.pesos_ver}")
_set("modo", _m)

msg = s.pop("msg_recalc", None)
if msg:
    st.info(msg)

# ---------- Etapa 1: cadastro ----------
if not s.iniciado:
    st.subheader("1) Cadastre as pessoas")
    st.text_area("Um nome por linha", key="campo_nomes", height=250,
                 placeholder="Fulano\nCiclano +1\nBeltrano\n...")
    st.caption("Dica: termine a linha com **+1** para quem leva acompanhante "
               "(ocupa 2 lugares). Dá para marcar ou mudar isso depois. "
               "O método pode ser trocado a qualquer momento.")
    if s.erro:
        st.error(s.erro)
    st.button("Começar ▶️", on_click=iniciar, type="primary")
    st.stop()

# ---------- Etapa 2/3 ----------
if s.modo == "direto":
    tela_direta()
elif s.modo == "siprem":
    tela_siprem()
else:
    tela_completa()

ui_pessoas()
ui_regras()

if s.modo == "direto":
    with st.expander("Histórico de julgamentos"):
        st.dataframe(tabela_julgamentos(s.pessoas, s.historico), hide_index=True,
                     width="stretch")
