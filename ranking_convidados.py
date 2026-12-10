"""
ranking_convidados.py
=====================
Streamlit: ranking de convidados por comparação par a par.

Algoritmo (portado de ranking_ZP_interativo_otimizado.m):
  - Merge sort interativo (mínimo de perguntas);
  - Reaproveitamento de julgamentos anteriores (A,B ou B,A);
  - Inferência por transitividade (fechamento de Warshall);
  - Tratamento de empates (classes de empate);
  - Salvamento automático após cada resposta + retomada de sessão;
  - Exportação do ranking e dos julgamentos para Excel.

Como a interface do Streamlit reexecuta o script a cada clique, o merge sort
é "reproduzido" a cada rerun a partir do histórico: ele roda normalmente e,
na primeira comparação sem resposta (direta ou inferida), pára e devolve o
par pendente. Assim o estado todo é só o histórico de respostas.

Executar:
    pip install streamlit pandas numpy xlsxwriter
    streamlit run ranking_convidados.py
"""

import io
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ARQ_SESSAO = Path("sessao_convidados.json")
INVERSO = {1: 2, 2: 1, 0: 0}

CRITERIOS = [
    ("passado", "Passado", "Quão importante essa pessoa foi no seu passado?"),
    ("essencial", "Essencial", "Quão essencial é ela estar na festa?"),
    ("futuro", "Futuro", "Quanto você a vê no seu futuro?"),
]


# ======================================================================
# NÚCLEO DO ALGORITMO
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
# PERSISTÊNCIA
# ======================================================================
def estado_para_dict():
    s = st.session_state
    return {
        "pessoas": s.pessoas,
        "ordem": s.ordem,
        "historico": s.historico,
        "iniciado": s.iniciado,
        "pesos": s.pesos,
    }


def salvar_sessao():
    try:
        ARQ_SESSAO.write_text(
            json.dumps(estado_para_dict(), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
    except OSError:
        pass  # ex.: disco somente leitura na nuvem; use o botão de download


def carregar_dict(d):
    s = st.session_state
    s.pessoas = list(d["pessoas"])
    s.ordem = list(d["ordem"])
    s.historico = [tuple(h) for h in d["historico"]]
    s.iniciado = bool(d["iniciado"])
    pesos = d.get("pesos") or {}
    s.pesos = {c: int(pesos.get(c, 1)) for c, _, _ in CRITERIOS}
    s.pesos_ver = s.get("pesos_ver", 0) + 1  # recria os sliders da sidebar


def limpar_estado():
    s = st.session_state
    s.pessoas, s.ordem, s.historico, s.iniciado = [], [], [], False
    if ARQ_SESSAO.exists():
        ARQ_SESSAO.unlink()


# ======================================================================
# CALLBACKS
# ======================================================================
def responder(a, b, r, detalhe=None):
    h = (a, b, r) if detalhe is None else (a, b, r, detalhe)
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


def iniciar():
    nomes = [
        x.strip()
        for x in st.session_state.campo_nomes.splitlines()
        if x.strip()
    ]
    unicos = list(dict.fromkeys(nomes))  # remove duplicatas, mantém ordem
    if len(unicos) < 2:
        st.session_state.erro = "Informe pelo menos 2 pessoas."
        return
    st.session_state.erro = ""
    st.session_state.pessoas = unicos
    ordem = list(range(len(unicos)))
    random.Random(2026).shuffle(ordem)  # aleatória, mas reproduzível
    st.session_state.ordem = ordem
    st.session_state.historico = []
    st.session_state.iniciado = True
    salvar_sessao()


# ======================================================================
# EXPORTAÇÃO
# ======================================================================
def tabela_ranking(pessoas, ranking, rel):
    return pd.DataFrame(
        {
            "Rank": calcular_ranks(ranking, rel),
            "Pessoa": [pessoas[i] for i in ranking],
        }
    )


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


# ======================================================================
# BOTÃO "DECISÃO DIFÍCIL"
# ======================================================================
def painel_dificil(a, b, pessoas):
    st.markdown("#### 🧠 Decisão difícil")
    st.caption("Dê uma nota de 0 a 10 para cada pessoa em cada pergunta.")

    pesos = dict(st.session_state.pesos)
    total = sum(pesos.values())
    if total == 0:
        pesos = {c: 1 for c in pesos}
        total = len(pesos)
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

    def nota_final(p):
        return sum(pesos[c] * notas[(p, c)] for c, _, _ in CRITERIOS) / total

    sa, sb = nota_final(a), nota_final(b)
    m1, m2 = st.columns(2)
    m1.metric(pessoas[a], f"{sa:.2f}")
    m2.metric(pessoas[b], f"{sb:.2f}")

    if abs(sa - sb) < 1e-9:
        r = 0
        st.info("As notas empataram: confirmar registra um empate.")
    else:
        r = 1 if sa > sb else 2

    def fmt(p):
        return "/".join(str(notas[(p, c)]) for c, _, _ in CRITERIOS)

    detalhe = (
        f"Difícil (passado/essencial/futuro): "
        f"{pessoas[a]} {fmt(a)} = {sa:.2f} | {pessoas[b]} {fmt(b)} = {sb:.2f}"
    )

    c1, c2 = st.columns(2)
    c1.button("✅ Confirmar resultado", on_click=responder, args=(a, b, r, detalhe),
              type="primary", width="stretch", key="dif_ok")
    c2.button("Cancelar", on_click=fechar_dificil, width="stretch",
              key="dif_cancel")


# ======================================================================
# INTERFACE
# ======================================================================
st.set_page_config(page_title="Ranking de Convidados", page_icon="🎉", layout="centered")

if "iniciado" not in st.session_state:
    limpar_estado_vazio = {"pessoas": [], "ordem": [], "historico": [], "iniciado": False}
    carregar_dict(limpar_estado_vazio)
    st.session_state.decidiu_retomar = not ARQ_SESSAO.exists()
    st.session_state.erro = ""

st.session_state.setdefault("modo_dificil", False)
s = st.session_state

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
            file_name="sessao_convidados.json",
            mime="application/json",
            width="stretch",
        )
    st.header("⚖️ Pesos da decisão difícil")
    st.caption("0 = ignora a pergunta. Valem para todas as comparações difíceis.")
    novos = {
        c: st.slider(
            nome, 0, 5, value=s.pesos[c], key=f"peso_{c}_{s.pesos_ver}"
        )
        for c, nome, _ in CRITERIOS
    }
    if sum(novos.values()) == 0:
        st.warning("Todos os pesos são 0: serão tratados como iguais.")
    if novos != s.pesos:
        s.pesos = novos
        if s.iniciado:
            salvar_sessao()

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

# ---------- Etapa 1: cadastro ----------
if not s.iniciado:
    st.subheader("1) Cadastre as pessoas")
    st.text_area(
        "Um nome por linha",
        key="campo_nomes",
        height=250,
        placeholder="Fulano\nCiclano\nBeltrano\n...",
    )
    if s.erro:
        st.error(s.erro)
    st.button("Começar comparações ▶️", on_click=iniciar, type="primary")
    st.stop()

# ---------- Etapa 2/3: comparações e resultado ----------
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
    st.subheader("✅ Ranking final")
    st.caption(
        f"Perguntas respondidas: {perguntas} (máximo teórico: {maximo})."
    )

    df = tabela_ranking(pessoas, ranking, rel)

    vagas = st.slider("Quantas pessoas podem ir à festa?", 1, n, min(n, max(1, n // 2)))
    df["Convidar?"] = ["✅ Sim" if r <= vagas else "—" for r in df["Rank"]]
    # (empatados na fronteira: todos com rank <= vagas entram; confira abaixo)
    dentro = int((df["Rank"] <= vagas).sum())
    if dentro > vagas:
        st.warning(
            f"Há empate na fronteira: {dentro} pessoas dentro do corte de "
            f"{vagas} vagas. Desempate manualmente ou desfaça a última resposta."
        )

    st.dataframe(df, hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    dados_r, ext_r, mime_r = para_excel(df, "Ranking")
    dados_j, ext_j, mime_j = para_excel(
        tabela_julgamentos(pessoas, s.historico), "Julgamentos"
    )
    c1.download_button(
        f"📥 Ranking ({ext_r})",
        dados_r,
        file_name=f"Ranking_convidados.{ext_r}",
        mime=mime_r,
        width="stretch",
    )
    c2.download_button(
        f"📥 Julgamentos ({ext_j})",
        dados_j,
        file_name=f"Julgamentos_convidados.{ext_j}",
        mime=mime_j,
        width="stretch",
    )
    st.button("↩️ Desfazer última resposta", on_click=desfazer,
              disabled=not s.historico)

with st.expander("Histórico de julgamentos"):
    st.dataframe(tabela_julgamentos(pessoas, s.historico), hide_index=True,
                 width="stretch")
