import sys
from pathlib import Path
import streamlit as st
from sklearn.neighbors import KNeighborsClassifier

sys.path.append(str(Path(__file__).resolve().parents[1]))

from uniinsight.data_prep import generate_loan_data, prepare_splits
from uniinsight.scratch_model import MyKNN
from uniinsight.search import astar_search, bfs_search, get_bank_network, ucs_search
from uniinsight.models import compare_models, run_customer_clustering, train_final_model
from uniinsight.fairness import audit_fairness, find_mitigated_thresholds
from uniinsight.decision import explain_and_recommend, optimize_cost_threshold
from uniinsight.agent import ArchiveRobotAgent
from uniinsight.redteam import run_red_team_tests

st.set_page_config(page_title="UNI-Insight | Vendimmarrje me AI", layout="wide")
st.title("UNI-Insight: Sistemi i Inteligjencës Artificiale për Dhënien e Kredive")

@st.cache_data
def load_pipeline():
    df = generate_loan_data(1000, seed=42)
    splits = prepare_splits(df, seed=42)
    model = train_final_model(splits["X_train"], splits["y_train"])
    y_prob_val = model.predict_proba(splits["X_val"])[:, 1]
    best_t, min_cost, _, _ = optimize_cost_threshold(splits["y_val"], y_prob_val)
    mitigated_t = find_mitigated_thresholds(splits["y_val"], y_prob_val, df.loc[splits["X_val_raw"].index, "rajoni"], best_t)
    return df, splits, model, best_t, min_cost, mitigated_t

df, splits, model, best_t, min_cost, mitigated_t = load_pipeline()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Parashikimi & Vendimi",
    "2. Modelet & Verifikimi",
    "3. Drejtësia (Fairness)",
    "4. Kërkimi & Agjenti (A*)",
    "5. Red Team (Testi i Stresit)"
])

with tab1:
    st.subheader("Vlerësimi i Aplikantit të Ri (R3.1, R3.3, R3.6)")
    c1, c2, c3 = st.columns(3)
    mosha = c1.number_input("Mosha", 18, 80, 32)
    te_ardhurat = c1.number_input("Të ardhurat mujore (€)", -5000, 10000, 1100)
    shuma = c2.number_input("Shuma e kredisë (€)", 500, 50000, 7000)
    muaj = c2.selectbox("Kohëzgjatja (muaj)", [12, 24, 36, 48, 60], index=2)
    historia = c3.selectbox("Historia kreditore", [1, 0], format_func=lambda x: "E rregullt (1)" if x == 1 else "Me vonesa (0)")
    rajoni = c3.selectbox("Rajoni", ["Urban", "Rural"])

    if te_ardhurat <= 0 or mosha < 18:
        st.error("ALARM VALIDIMI: Vlera të pamundura në hyrje! Rasti dërgohet për shqyrtim njerëzor.")
    else:
        app_data = {
            "mosha": mosha,
            "te_ardhurat": te_ardhurat,
            "shuma_kredise": shuma,
            "kohezgjatja_muaj": muaj,
            "historia_kreditore": historia,
            "rajoni_kod": 1 if rajoni == "Urban" else 0,
        }
        pragu_aktiv = mitigated_t[rajoni]
        res = explain_and_recommend(model, splits["scaler"], splits["features"], app_data, threshold=pragu_aktiv)
        st.metric("Probabiliteti i Miratimit", f"{res['probabiliteti']*100:.1f}%", f"Pragu: {pragu_aktiv}")
        if res["vendimi"] == "MIRATOHET KREDIA":
            st.success(f"Vendimi: {res['vendimi']}")
        else:
            st.warning(f"Vendimi: {res['vendimi']}")
        st.write("**Faktorët kryesorë që ndikuan:**", ", ".join(res["faktoret_kryesore"]))

with tab2:
    st.subheader("Krahasimi i Modeleve & Verifikimi i k-NN nga e para")
    st.dataframe(compare_models(splits["X_train"], splits["y_train"]), use_container_width=True)

    ref_knn = KNeighborsClassifier(n_neighbors=5).fit(splits["X_train"], splits["y_train"])
    my_knn = MyKNN(k=5).fit(splits["X_train"], splits["y_train"])
    agree = (ref_knn.predict(splits["X_test"]) == my_knn.predict(splits["X_test"])).mean()
    st.info(f"Përputhja e MyKNN (nga e para) me scikit-learn në setin e testimit: **{agree*100:.2f}%** (kërkohet >= 99%)")

    st.subheader("Segmentimi i Klientëve (K-Means)")
res_cluster = run_customer_clustering(splits["X_train_raw"])
if isinstance(res_cluster, dict):
    profile = res_cluster.get("profile", res_cluster.get("profiles", next(iter(res_cluster.values()))))
elif isinstance(res_cluster, tuple):
    profile = next((item for item in res_cluster if hasattr(item, "columns")), res_cluster[0])
else:
    profile = res_cluster

st.dataframe(profile, use_container_width=True)

with tab3:
    st.subheader("Audit i Paanshmërisë: Urban vs Rural (Varianti 14)")
    y_prob_test = model.predict_proba(splits["X_test"])[:, 1]
    grp_test = df.loc[splits["X_test_raw"].index, "rajoni"]

    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**Para zbutjes (Prag i njëjtë = 0.50)**")
        df_before, gap_before = audit_fairness(splits["y_test"], y_prob_test, grp_test, threshold=0.50)
        st.dataframe(df_before, use_container_width=True)
        st.write(f"Diferenca e miratimit: **{gap_before}%**")

    with col_b:
        st.write(f"**Pas zbutjes (Pragje të rregulluara: {mitigated_t})**")
        df_after, gap_after = audit_fairness(splits["y_test"], y_prob_test, grp_test, thresholds_by_group=mitigated_t)
        st.dataframe(df_after, use_container_width=True)
        st.write(f"Diferenca e miratimit: **{gap_after}%**")

with tab4:
    st.subheader("Kërkimi në Rrjetin e Degëve (BFS, UCS, A*) & Agjenti i Arkivit")
    graph, coords = get_bank_network()
    s_node = st.selectbox("Nisja", list(graph.keys()), index=0)
    g_node = st.selectbox("Destinacioni", list(graph.keys()), index=4)
    search_df = [
        bfs_search(graph, s_node, g_node),
        ucs_search(graph, s_node, g_node),
        astar_search(graph, s_node, g_node, coords),
    ]
    st.dataframe(search_df, use_container_width=True)

    agent = ArchiveRobotAgent()
    sim = agent.simulate()
    st.write("**Simulimi i Agjentit me Pengesë Dinamike dhe A*:**", sim)

with tab5:
    st.subheader("Testi i Stresit: Red Team (5 Ngacmimet)")
    rt_df = run_red_team_tests(splits["X_train"], splits["y_train"], splits["X_test"], splits["y_test"], splits["median_income"])
    st.dataframe(rt_df, use_container_width=True)
