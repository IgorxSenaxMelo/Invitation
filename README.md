# Ranking de Convidados

Streamlit app com dois métodos (alternáveis a qualquer momento):

**Direto (par a par)** — merge sort interativo com transitividade e empates;
botão "Decisão difícil" (3 notas com pesos globais) e recálculo.

**SIPREM (notas + fuzzy)** — cada avaliador dá notas 0–10 (passado, essencial,
futuro) a todas as pessoas; fuzzificação triangular (nota-δ, nota, nota+δ);
pesos manuais (±ρ) ou FAHP-Express (Buckley); Fuzzy PROMETHEE com limiares
q e p; Monte Carlo (probabilidade de entrar no corte) e classificação
Seguro / Zona cinza / Improvável.

Comum: +1 (ocupa 2 lugares), capacidade em lugares, lista copiável,
adicionar/remover pessoas, salvar/retomar sessão, export Excel.

## Rodar local
pip install -r requirements.txt
streamlit run ranking_convidados.py

## Streamlit Cloud
Main file path: ranking_convidados.py
O requirements.txt precisa estar na RAIZ do repositório.
