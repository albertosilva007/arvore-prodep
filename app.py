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

st.set_page_config(page_title="Árvore de Decisão – PRODEP/UPE", page_icon="🌳", layout="wide")
st.title("🌳 Árvore de Decisão – PRODEP/UPE")
st.markdown("**Previsão do Tipo de Vínculo do Servidor**")
st.markdown("*Equipe: Pedro Arruda | Edson Gonsalves | José Alberto*")
st.divider()

st.header("① Upload dos Arquivos CSV")
st.caption("Servidores é obrigatório. Os demais são opcionais e enriquecem a análise.")
col1, col2 = st.columns(2)
with col1:
    f_serv  = st.file_uploader("📄 Servidores Ativos e Inativos *obrigatório*", type="csv", key="serv")
    f_contr = st.file_uploader("📄 Contratos Temporários (opcional)", type="csv", key="contr")
with col2:
    f_vac = st.file_uploader("📄 Vacâncias (opcional)", type="csv", key="vac")
    f_nom = st.file_uploader("📄 Candidatos Nomeados (opcional)", type="csv", key="nom")

if not f_serv:
    st.info("⬆️ Faça upload do arquivo de Servidores para começar.")
    st.stop()

@st.cache_data
def processar(serv_b, contr_b, vac_b, nom_b):
    frames = []

    df_s = pd.read_csv(io.BytesIO(serv_b), encoding='latin-1', sep=None, engine='python')
    df_s['FONTE'] = 'SERVIDOR'
    df_s = df_s.rename(columns={'DATA_EXERCÍCIO':'DATA_EXERCICIO'})
    frames.append(df_s)

    if contr_b:
        df_c = pd.read_csv(io.BytesIO(contr_b), encoding='latin-1', sep=None, engine='python')
        df_c['FONTE'] = 'CONTRATO'
        df_c = df_c.rename(columns={'Tipo_Vínculo':'TIPO_VINCULO','EXERCICIO':'DATA_EXERCICIO','DESCRICAO_CATEGORIA':'CATEGORIA','Vacância':'FORMA_VACANCIA'})
        if 'SITUACAO_VINCULO' not in df_c.columns:
            df_c['SITUACAO_VINCULO'] = df_c.get('FORMAVAC', pd.Series(['ATIVO']*len(df_c))).apply(lambda x: 'DESLIGADO' if pd.notna(x) and str(x).strip()!='' else 'ATIVO')
        frames.append(df_c)

    if vac_b:
        df_v = pd.read_csv(io.BytesIO(vac_b), encoding='latin-1', sep=None, engine='python')
        df_v['FONTE'] = 'VACANCIA'
        df_v = df_v.rename(columns={'Tipo_Vínculo':'TIPO_VINCULO','EXERCICIO':'DATA_EXERCICIO','DESCRICAO_CATEGORIA':'CATEGORIA','Vacância':'FORMA_VACANCIA'})
        if 'SITUACAO_VINCULO' not in df_v.columns:
            df_v['SITUACAO_VINCULO'] = 'DESLIGADO'
        frames.append(df_v)

    if nom_b:
        df_n = pd.read_csv(io.BytesIO(nom_b), encoding='latin-1', sep=None, engine='python')
        df_n['FONTE'] = 'NOMEADO'
        df_n = df_n.rename(columns={'DT_EXERCICIO':'DATA_EXERCICIO','REGIMEJUR':'REGIME_JURIDICO'})
        if 'SITUACAO_VINCULO' not in df_n.columns:
            df_n['SITUACAO_VINCULO'] = 'ATIVO'
        if 'CATEGORIA' not in df_n.columns:
            df_n['CATEGORIA'] = 'DESCONHECIDO'
        if 'REGIME_JURIDICO' not in df_n.columns:
            df_n['REGIME_JURIDICO'] = 'DESCONHECIDO'
        if 'FORMA_VACANCIA' not in df_n.columns:
            df_n['FORMA_VACANCIA'] = np.nan
        frames.append(df_n)

    COLS = ['TIPO_VINCULO','SITUACAO_VINCULO','CATEGORIA','REGIME_JURIDICO','FORMA_VACANCIA','DATA_EXERCICIO','FONTE']
    df_all = pd.concat([f[[c for c in COLS if c in f.columns]] for f in frames], ignore_index=True)

    df_all['DATA_EXERCICIO'] = pd.to_datetime(df_all.get('DATA_EXERCICIO'), dayfirst=True, errors='coerce')
    df_all['TEMPO_SERVICO'] = (pd.Timestamp('today') - df_all['DATA_EXERCICIO']).dt.days / 365.25
    df_all['TEMPO_SERVICO'] = df_all['TEMPO_SERVICO'].clip(0,50).fillna(df_all['TEMPO_SERVICO'].median())

    def simplificar(v):
        v = str(v).upper()
        if 'EFETIVO' in v or 'EMPREGADO' in v: return 'EFETIVO'
        elif 'TEMPO' in v or 'CONTR' in v: return 'TEMPORARIO'
        elif 'EXTRA' in v or 'COMISS' in v: return 'COMISSIONADO'
        else: return 'OUTRO'

    df_all['VINCULO_CLASSE'] = df_all['TIPO_VINCULO'].apply(simplificar)
    df_all['SITUACAO_NUM'] = df_all['SITUACAO_VINCULO'].map({'ATIVO':0,'DESLIGADO':1,'FALECIDO':2}).fillna(0).astype(int)
    le_cat = LabelEncoder(); df_all['CATEGORIA_NUM'] = le_cat.fit_transform(df_all['CATEGORIA'].fillna('DESCONHECIDO'))
    le_reg = LabelEncoder(); df_all['REGIME_NUM'] = le_reg.fit_transform(df_all['REGIME_JURIDICO'].fillna('DESCONHECIDO'))
    df_all['TEM_VACANCIA'] = df_all['FORMA_VACANCIA'].notna().astype(int)
    le_f = LabelEncoder(); df_all['FONTE_NUM'] = le_f.fit_transform(df_all['FONTE'].fillna('DESCONHECIDO'))

    return df_all

df = processar(
    f_serv.read(),
    f_contr.read() if f_contr else None,
    f_vac.read()   if f_vac   else None,
    f_nom.read()   if f_nom   else None
)

FEATURES = ['TEMPO_SERVICO','SITUACAO_NUM','CATEGORIA_NUM','REGIME_NUM','TEM_VACANCIA','FONTE_NUM']
NOMES    = ['Tempo de Serviço','Situação do Vínculo','Categoria Profissional','Regime Jurídico','Tem Vacância','Fonte do Dado']
ALVO     = 'VINCULO_CLASSE'
df_model = df[FEATURES+[ALVO]].dropna()
X = df_model[FEATURES]; y = df_model[ALVO]

fontes = df['FONTE'].value_counts()
st.success(f"✅ {len(df_model):,} registros carregados de {len(fontes)} fonte(s): {', '.join(fontes.index.tolist())}")

st.header("② Visão Geral")
c1,c2,c3,c4 = st.columns(4)
c1.metric("Registros", f"{len(df_model):,}")
c2.metric("Features", len(FEATURES))
c3.metric("Classes", y.nunique())
c4.metric("Fontes", len(fontes))

col_g1, col_g2 = st.columns(2)
with col_g1:
    fig0,ax0 = plt.subplots(figsize=(6,3))
    cnt = y.value_counts()
    bars = ax0.bar(cnt.index, cnt.values, color=['#1565C0','#FF5722','#4CAF50','#9C27B0'][:len(cnt)], edgecolor='white')
    for b,v in zip(bars,cnt.values): ax0.text(b.get_x()+b.get_width()/2, b.get_height()+20, f'{v:,}', ha='center', fontsize=10, fontweight='bold')
    ax0.set_title('Distribuição – Tipo de Vínculo', fontsize=12, fontweight='bold'); ax0.grid(axis='y',alpha=0.3)
    plt.tight_layout(); st.pyplot(fig0)

with col_g2:
    fig_f,ax_f = plt.subplots(figsize=(6,3))
    bars_f = ax_f.bar(fontes.index, fontes.values, color=['#1565C0','#FF5722','#4CAF50','#FF9800'][:len(fontes)], edgecolor='white')
    for b,v in zip(bars_f,fontes.values): ax_f.text(b.get_x()+b.get_width()/2, b.get_height()+10, f'{v:,}', ha='center', fontsize=10, fontweight='bold')
    ax_f.set_title('Registros por Fonte', fontsize=12, fontweight='bold'); ax_f.grid(axis='y',alpha=0.3)
    plt.tight_layout(); st.pyplot(fig_f)

st.header("③ Parâmetros")
p1,p2,p3 = st.columns(3)
with p1: max_depth = st.slider("max_depth", 2, 15, 5)
with p2: test_size = st.slider("% teste", 10, 40, 25)
with p3: criterio  = st.selectbox("Critério", ["gini","entropy"])

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=test_size/100,random_state=42,stratify=y)
clf = DecisionTreeClassifier(max_depth=max_depth,criterion=criterio,random_state=42,class_weight='balanced')
clf.fit(X_train,y_train); y_pred = clf.predict(X_test)

st.header("④ Métricas")
m1,m2,m3,m4 = st.columns(4)
m1.metric("Acurácia Treino", f"{accuracy_score(y_train, clf.predict(X_train)):.3f}")
m2.metric("Acurácia Teste",  f"{accuracy_score(y_test,  y_pred):.3f}")
m3.metric("F1-Macro Teste",  f"{f1_score(y_test,y_pred,average='macro'):.3f}")
cv = cross_val_score(clf,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='f1_macro')
m4.metric("F1 Cross-Val (5k)", f"{cv.mean():.3f} ±{cv.std():.3f}")
with st.expander("📋 Relatório completo"): st.text(classification_report(y_test,y_pred))

st.header("⑤ Acurácia × Profundidade")
res = []
for d in [2,3,4,5,6,8,10,12,15]:
    c = DecisionTreeClassifier(max_depth=d,criterion=criterio,random_state=42,class_weight='balanced')
    c.fit(X_train,y_train)
    res.append({'d':d,'train':accuracy_score(y_train,c.predict(X_train)),'test':accuracy_score(y_test,c.predict(X_test)),'f1':f1_score(y_test,c.predict(X_test),average='macro')})
df_res = pd.DataFrame(res)
fig1,ax1 = plt.subplots(figsize=(10,4))
ax1.plot(df_res['d'],df_res['train'],'o-',color='#2196F3',lw=2,ms=8,label='Treino')
ax1.plot(df_res['d'],df_res['test'],'s-',color='#FF5722',lw=2,ms=8,label='Teste')
ax1.plot(df_res['d'],df_res['f1'],'^--',color='#4CAF50',lw=1.5,ms=7,label='F1-Macro')
ax1.axvline(max_depth,color='gray',linestyle=':',alpha=0.7,label=f'Selecionado: {max_depth}')
ax1.set_xlabel('max_depth'); ax1.set_ylabel('Score'); ax1.set_title('Overfitting × Profundidade',fontsize=13,fontweight='bold')
ax1.legend(); ax1.grid(True,alpha=0.3); ax1.set_ylim(0,1.05)
plt.tight_layout(); st.pyplot(fig1)

st.header("⑥ Matriz de Confusão")
fig2,ax2 = plt.subplots(figsize=(7,5))
ConfusionMatrixDisplay(confusion_matrix(y_test,y_pred,labels=clf.classes_),display_labels=clf.classes_).plot(ax=ax2,cmap='Blues',colorbar=False)
ax2.set_title(f'Matriz de Confusão (max_depth={max_depth})',fontsize=13,fontweight='bold')
plt.xticks(rotation=15); plt.tight_layout(); st.pyplot(fig2)

st.header("⑦ Importância das Features")
imp = pd.Series(clf.feature_importances_,index=NOMES).sort_values(ascending=True)
fig3,ax3 = plt.subplots(figsize=(8,4))
cores_i = ['#1565C0' if v==imp.max() else '#90CAF9' for v in imp]
bars3 = ax3.barh(imp.index,imp.values,color=cores_i,edgecolor='white',height=0.55)
for b,v in zip(bars3,imp.values): ax3.text(v+0.005,b.get_y()+b.get_height()/2,f'{v:.3f}',va='center',fontsize=11,fontweight='bold')
ax3.set_xlabel('Importância (Gini)'); ax3.set_title('Importância das Features',fontsize=13,fontweight='bold')
ax3.grid(axis='x',alpha=0.3); ax3.set_xlim(0,imp.max()+0.12)
plt.tight_layout(); st.pyplot(fig3)

st.header("⑧ Visualização da Árvore")
pv = st.slider("Profundidade visível",1,min(max_depth,4),min(max_depth,3))
fig4,ax4 = plt.subplots(figsize=(22,10))
plot_tree(clf,feature_names=NOMES,class_names=clf.classes_,filled=True,rounded=True,fontsize=9,ax=ax4,max_depth=pv)
ax4.set_title(f'Árvore de Decisão – PRODEP/UPE (max_depth={max_depth})\nPedro Arruda | Edson Gonsalves | José Alberto',fontsize=14,fontweight='bold',pad=15)
plt.tight_layout(); st.pyplot(fig4)

st.success("✅ Análise concluída! Equipe: Pedro Arruda | Edson Gonsalves | José Alberto")
