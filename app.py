import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import io, warnings
warnings.filterwarnings('ignore')

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, ConfusionMatrixDisplay
)

# ── Config ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Árvore de Decisão – PRODEP/UPE",
    page_icon="🌳",
    layout="wide"
)

st.title("🌳 Árvore de Decisão – PRODEP/UPE")
st.markdown("**Previsão do Tipo de Vínculo do Servidor**")
st.markdown("*Equipe: Pedro Arruda | Edson Gonsalves | José Alberto*")
st.divider()

# ── Upload ───────────────────────────────────────────────────────────────────
st.header("① Upload dos Arquivos CSV")
col1, col2 = st.columns(2)
with col1:
    f_serv = st.file_uploader("📄 Servidores Ativos e Inativos", type="csv", key="serv")
with col2:
    f_contr = st.file_uploader("📄 Contratos Temporários", type="csv", key="contr")
col3, col4 = st.columns(2)
with col3:
    f_vac = st.file_uploader("📄 Vacâncias", type="csv", key="vac")
with col4:
    f_nom = st.file_uploader("📄 Candidatos Nomeados", type="csv", key="nom")

def ler(f):
    for enc in ['latin-1', 'utf-8', 'cp1252']:
        try:
            f.seek(0)
            return pd.read_csv(f, encoding=enc, sep=None, engine='python')
        except:
            pass
    return None

if not f_serv:
    st.info("⬆️ Faça upload do arquivo de Servidores para começar.")
    st.stop()

# ── Carregar e processar ──────────────────────────────────────────────────────
@st.cache_data
def processar(serv_bytes):
    df = pd.read_csv(io.BytesIO(serv_bytes), encoding='latin-1', sep=None, engine='python')

    df['DATA_EXERCÍCIO'] = pd.to_datetime(df['DATA_EXERCÍCIO'], dayfirst=True, errors='coerce')
    df['TEMPO_SERVICO'] = (pd.Timestamp('today') - df['DATA_EXERCÍCIO']).dt.days / 365.25
    df['TEMPO_SERVICO'] = df['TEMPO_SERVICO'].clip(0, 50).fillna(df['TEMPO_SERVICO'].median())

    def simplificar(v):
        v = str(v).upper()
        if 'EFETIVO' in v or 'EMPREGADO' in v: return 'EFETIVO'
        elif 'TEMPO' in v or 'CONTR' in v:      return 'TEMPORARIO'
        elif 'EXTRA' in v or 'COMISS' in v:     return 'COMISSIONADO'
        else:                                    return 'OUTRO'

    df['VINCULO_CLASSE'] = df['TIPO_VINCULO'].apply(simplificar)

    mapa_sit = {'ATIVO': 0, 'DESLIGADO': 1, 'FALECIDO': 2}
    df['SITUACAO_NUM'] = df['SITUACAO_VINCULO'].map(mapa_sit).fillna(0).astype(int)

    le_cat = LabelEncoder()
    df['CATEGORIA_NUM'] = le_cat.fit_transform(df['CATEGORIA'].fillna('DESCONHECIDO'))

    le_reg = LabelEncoder()
    df['REGIME_NUM'] = le_reg.fit_transform(df['REGIME_JURIDICO'].fillna('DESCONHECIDO'))

    df['TEM_VACANCIA'] = df['FORMA_VACANCIA'].notna().astype(int)

    return df

df = processar(f_serv.read())

FEATURES = ['TEMPO_SERVICO', 'SITUACAO_NUM', 'CATEGORIA_NUM', 'REGIME_NUM', 'TEM_VACANCIA']
NOMES    = ['Tempo de Serviço (anos)', 'Situação do Vínculo', 'Categoria Profissional', 'Regime Jurídico', 'Tem Vacância']
ALVO     = 'VINCULO_CLASSE'

df_model = df[FEATURES + [ALVO]].dropna()
X = df_model[FEATURES]
y = df_model[ALVO]

# ── Visão geral ───────────────────────────────────────────────────────────────
st.header("② Visão Geral dos Dados")
col_a, col_b, col_c = st.columns(3)
col_a.metric("Total de registros", f"{len(df_model):,}")
col_b.metric("Features utilizadas", len(FEATURES))
col_c.metric("Classes (tipos de vínculo)", y.nunique())

fig0, ax0 = plt.subplots(figsize=(7, 3))
contagem = y.value_counts()
cores = ['#1565C0', '#FF5722', '#4CAF50', '#9C27B0']
bars = ax0.bar(contagem.index, contagem.values, color=cores[:len(contagem)], edgecolor='white')
for bar, val in zip(bars, contagem.values):
    ax0.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
             f'{val:,}', ha='center', va='bottom', fontsize=11, fontweight='bold')
ax0.set_title('Distribuição da Variável Alvo (Tipo de Vínculo)', fontsize=13, fontweight='bold')
ax0.set_ylabel('Quantidade')
ax0.grid(axis='y', alpha=0.3)
plt.tight_layout()
st.pyplot(fig0)

# ── Parâmetros ────────────────────────────────────────────────────────────────
st.header("③ Configurar Parâmetros")
col_p1, col_p2, col_p3 = st.columns(3)
with col_p1:
    max_depth = st.slider("Profundidade máxima (max_depth)", 2, 15, 5)
with col_p2:
    test_size = st.slider("% para teste", 10, 40, 25)
with col_p3:
    criterio = st.selectbox("Critério", ["gini", "entropy"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size/100, random_state=42, stratify=y
)

clf = DecisionTreeClassifier(max_depth=max_depth, criterion=criterio,
                              random_state=42, class_weight='balanced')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# ── Métricas ──────────────────────────────────────────────────────────────────
st.header("④ Métricas do Modelo")
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Acurácia Treino", f"{accuracy_score(y_train, clf.predict(X_train)):.3f}")
col_m2.metric("Acurácia Teste",  f"{accuracy_score(y_test, y_pred):.3f}")
col_m3.metric("F1-Macro Teste",  f"{f1_score(y_test, y_pred, average='macro'):.3f}")

cv_scores = cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='f1_macro')
col_m4.metric("F1 Cross-Val (5k)", f"{cv_scores.mean():.3f} ±{cv_scores.std():.3f}")

with st.expander("📋 Relatório de Classificação completo"):
    st.text(classification_report(y_test, y_pred))

# ── Gráfico Overfitting ───────────────────────────────────────────────────────
st.header("⑤ Acurácia × Profundidade (Overfitting)")
depths = [2, 3, 4, 5, 6, 8, 10, 12, 15]
res = []
for d in depths:
    c = DecisionTreeClassifier(max_depth=d, criterion=criterio, random_state=42, class_weight='balanced')
    c.fit(X_train, y_train)
    res.append({'d': d,
                'train': accuracy_score(y_train, c.predict(X_train)),
                'test':  accuracy_score(y_test,  c.predict(X_test)),
                'f1':    f1_score(y_test, c.predict(X_test), average='macro')})
df_res = pd.DataFrame(res)

fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(df_res['d'], df_res['train'], 'o-', color='#2196F3', lw=2, ms=8, label='Acurácia Treino')
ax1.plot(df_res['d'], df_res['test'],  's-', color='#FF5722', lw=2, ms=8, label='Acurácia Teste')
ax1.plot(df_res['d'], df_res['f1'],    '^--',color='#4CAF50', lw=1.5,ms=7, label='F1-Macro Teste')
ax1.axvline(max_depth, color='gray', linestyle=':', alpha=0.7, label=f'Selecionado: {max_depth}')
ax1.set_xlabel('Profundidade Máxima', fontsize=12)
ax1.set_ylabel('Score', fontsize=12)
ax1.set_title('Detecção de Overfitting – Variação de max_depth', fontsize=13, fontweight='bold')
ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim(0, 1.05)
plt.tight_layout()
st.pyplot(fig1)

# ── Matriz de Confusão ────────────────────────────────────────────────────────
st.header("⑥ Matriz de Confusão")
fig2, ax2 = plt.subplots(figsize=(7, 5))
cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_).plot(
    ax=ax2, cmap='Blues', colorbar=False)
ax2.set_title(f'Matriz de Confusão (max_depth={max_depth})', fontsize=13, fontweight='bold')
plt.xticks(rotation=15); plt.tight_layout()
st.pyplot(fig2)

# ── Importância das Features ──────────────────────────────────────────────────
st.header("⑦ Importância das Features")
imp = pd.Series(clf.feature_importances_, index=NOMES).sort_values(ascending=True)
fig3, ax3 = plt.subplots(figsize=(8, 4))
cores_imp = ['#1565C0' if v == imp.max() else '#90CAF9' for v in imp]
bars = ax3.barh(imp.index, imp.values, color=cores_imp, edgecolor='white', height=0.55)
for bar, val in zip(bars, imp.values):
    ax3.text(val + 0.005, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=11, fontweight='bold')
ax3.set_xlabel('Importância (Gini)'); ax3.set_title('Importância das Features', fontsize=13, fontweight='bold')
ax3.grid(axis='x', alpha=0.3); ax3.set_xlim(0, imp.max() + 0.12)
plt.tight_layout()
st.pyplot(fig3)

# ── Visualização da Árvore ────────────────────────────────────────────────────
st.header("⑧ Visualização da Árvore de Decisão")
prof_vis = st.slider("Profundidade visível na árvore", 1, min(max_depth, 4), min(max_depth, 3))
fig4, ax4 = plt.subplots(figsize=(22, 10))
plot_tree(clf, feature_names=NOMES, class_names=clf.classes_,
          filled=True, rounded=True, fontsize=9, ax=ax4, max_depth=prof_vis)
ax4.set_title(f'Árvore de Decisão – PRODEP/UPE (max_depth={max_depth})\nPedro Arruda | Edson Gonsalves | José Alberto',
              fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
st.pyplot(fig4)

st.success("✅ Análise concluída! Equipe: Pedro Arruda | Edson Gonsalves | José Alberto")
