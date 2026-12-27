from __future__ import annotations

from pathlib import Path
from datetime import timedelta
import io

import pandas as pd
import streamlit as st
import networkx as nx
import plotly.graph_objects as go

# ------------------------------------------------------------
# TRACE Lite — CSV transaction risk screening
# ------------------------------------------------------------
# results.csv intentionally contains EXACTLY two columns:
# transaction_id,risk_score (for compatibility with the case rules).
# detailed_results.csv contains the reason text as an additional column.
# The interface always displays ID, score and reason together.
# ------------------------------------------------------------

st.set_page_config(
    page_title="TRACE Lite",
    page_icon="🔎",
    layout="wide",
)

REQUIRED_COLUMNS = [
    "transaction_id",
    "timestamp",
    "sender_account",
    "receiver_account",
    "amount",
    "channel",
    "city",
    "sender_account_age_days",
]

# Risk rules. These weights are initial values and should be validated
# against the organizers' hidden labels before the final demo.
WEIGHT_FREQUENT_RECIPIENTS = 40
WEIGHT_NEW_ACCOUNT = 25
WEIGHT_TRANSIT_ACCOUNT = 45

NEW_ACCOUNT_DAYS = 30
FREQUENT_WINDOW_MINUTES = 60
FREQUENT_MIN_UNIQUE_RECIPIENTS = 5
FREQUENT_MIN_TRANSACTIONS = 5
TRANSIT_WINDOW_MINUTES = 60
TRANSIT_FORWARD_RATIO = 0.80


def load_and_validate_csv(uploaded_file: io.BytesIO) -> tuple[pd.DataFrame, list[str]]:
    """Read CSV, check required columns, normalize types and return warnings."""
    df = pd.read_csv(uploaded_file)

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            "В файле отсутствуют обязательные столбцы: "
            + ", ".join(missing)
        )

    df = df.copy()
    warnings = []

    df["transaction_id"] = df["transaction_id"].astype("string").str.strip()
    df["sender_account"] = df["sender_account"].astype("string").str.strip()
    df["receiver_account"] = df["receiver_account"].astype("string").str.strip()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["sender_account_age_days"] = pd.to_numeric(
        df["sender_account_age_days"], errors="coerce"
    )

    if df["transaction_id"].isna().any() or (df["transaction_id"] == "").any():
        warnings.append("Строки без transaction_id будут исключены.")
    if df["timestamp"].isna().any():
        warnings.append("Строки с некорректной датой/временем будут исключены.")
    if df["amount"].isna().any() or (df["amount"] < 0).any():
        warnings.append("Строки с пустой, нечисловой или отрицательной суммой будут исключены.")
    if df[["sender_account", "receiver_account"]].isna().any().any():
        warnings.append("Строки без счёта отправителя или получателя будут исключены.")
    if df["transaction_id"].duplicated().any():
        warnings.append("В файле есть повторяющиеся transaction_id. Проверьте исходные данные.")

    valid = (
        df["transaction_id"].notna()
        & (df["transaction_id"] != "")
        & df["timestamp"].notna()
        & df["amount"].notna()
        & (df["amount"] >= 0)
        & df["sender_account"].notna()
        & df["receiver_account"].notna()
    )
    df = df.loc[valid].copy()
    df = df.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("После проверки в CSV не осталось корректных транзакций.")

    return df, warnings


def find_frequent_recipient_transactions(df: pd.DataFrame) -> set[int]:
    """
    Custom behavioral rule:
    flag outgoing transactions in a rolling 60-minute window where the same
    sender makes >=5 transfers to >=5 unique recipients.
    Returns row indexes in the sorted dataframe.
    """
    flagged = set()

    for _, group in df.groupby("sender_account", sort=False):
        group = group.sort_values("timestamp")
        rows = list(group.itertuples())
        left = 0

        for right in range(len(rows)):
            while (
                left <= right
                and rows[right].timestamp - rows[left].timestamp
                > timedelta(minutes=FREQUENT_WINDOW_MINUTES)
            ):
                left += 1

            window = rows[left : right + 1]
            unique_recipients = {row.receiver_account for row in window}

            if (
                len(window) >= FREQUENT_MIN_TRANSACTIONS
                and len(unique_recipients) >= FREQUENT_MIN_UNIQUE_RECIPIENTS
            ):
                for row in window:
                    flagged.add(int(row.Index))

    return flagged


def find_transit_transactions(df: pd.DataFrame) -> set[int]:
    """
    Flag incoming transactions whose receiver sends >=80% of that incoming
    amount onward within the next 60 minutes.
    A transaction is flagged as the incoming leg that entered the transit account.
    """
    flagged = set()
    outgoing_by_sender = {
        account: group.sort_values("timestamp")
        for account, group in df.groupby("sender_account", sort=False)
    }

    for row in df.itertuples():
        receiver_outgoing = outgoing_by_sender.get(row.receiver_account)
        if receiver_outgoing is None:
            continue

        later = receiver_outgoing[
            (receiver_outgoing["timestamp"] > row.timestamp)
            & (
                receiver_outgoing["timestamp"]
                <= row.timestamp + timedelta(minutes=TRANSIT_WINDOW_MINUTES)
            )
        ]

        forwarded_total = float(later["amount"].sum())
        if (
            not later.empty
            and forwarded_total >= float(row.amount) * TRANSIT_FORWARD_RATIO
        ):
            flagged.add(int(row.Index))

    return flagged


def calculate_risks(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all three rules, create an explainable 0–100 risk score."""
    result = df.copy().reset_index(drop=True)
    reasons = [[] for _ in range(len(result))]
    scores = [0 for _ in range(len(result))]

    frequent_rows = find_frequent_recipient_transactions(result)
    transit_rows = find_transit_transactions(result)

    for i, row in result.iterrows():
        # Rule 1: frequent change / many different recipients
        if i in frequent_rows:
            scores[i] += WEIGHT_FREQUENT_RECIPIENTS
            reasons[i].append(
                "Частая смена получателей: счёт отправил переводы "
                "минимум 5 разным получателям за 60 минут"
            )

        # Rule 2: recently opened sender account
        age = row["sender_account_age_days"]
        if pd.notna(age) and 0 <= age <= NEW_ACCOUNT_DAYS:
            scores[i] += WEIGHT_NEW_ACCOUNT
            reasons[i].append(
                f"Новый счёт отправителя: возраст {int(age)} дней "
                f"(порог — {NEW_ACCOUNT_DAYS} дней)"
            )

        # Rule 3: transit account
        if i in transit_rows:
            scores[i] += WEIGHT_TRANSIT_ACCOUNT
            reasons[i].append(
                "Транзитный счёт: получатель отправил не менее 80% "
                "поступившей суммы дальше в течение 60 минут"
            )

    result["risk_score"] = [min(100, int(score)) for score in scores]
    result["risk_reason"] = [
        "; ".join(items) if items else "По заданным правилам сильные признаки риска не найдены"
        for items in reasons
    ]
    result["risk_level"] = result["risk_score"].apply(
        lambda score: "Высокий" if score >= 70
        else ("Средний" if score >= 40 else "Низкий")
    )
    result["is_suspicious"] = result["risk_score"] >= 70

    return result


def make_account_summary(result: pd.DataFrame) -> pd.DataFrame:
    accounts = sorted(
        set(result["sender_account"].dropna())
        | set(result["receiver_account"].dropna())
    )
    rows = []

    for account in accounts:
        sent = result[result["sender_account"] == account]
        received = result[result["receiver_account"] == account]
        related = pd.concat([sent, received]).drop_duplicates("transaction_id")
        max_score = int(related["risk_score"].max()) if not related.empty else 0

        rows.append({
            "account": account,
            "risk_score": max_score,
            "risk_level": "Высокий" if max_score >= 70
                else ("Средний" if max_score >= 40 else "Низкий"),
            "transactions": len(related),
            "sent_count": len(sent),
            "received_count": len(received),
            "sent_total": float(sent["amount"].sum()),
            "received_total": float(received["amount"].sum()),
        })

    return pd.DataFrame(rows).sort_values(
        ["risk_score", "transactions"], ascending=[False, False]
    ).reset_index(drop=True)


def build_graph(result: pd.DataFrame, focus_account: str, depth: int = 2) -> nx.DiGraph:
    graph = nx.DiGraph()

    for row in result.itertuples():
        if graph.has_edge(row.sender_account, row.receiver_account):
            graph[row.sender_account][row.receiver_account]["amount"] += float(row.amount)
            graph[row.sender_account][row.receiver_account]["count"] += 1
        else:
            graph.add_edge(
                row.sender_account,
                row.receiver_account,
                amount=float(row.amount),
                count=1,
            )

    if focus_account not in graph:
        return nx.DiGraph()

    selected_nodes = {focus_account}
    frontier = {focus_account}

    for _ in range(depth):
        next_frontier = set()
        for node in frontier:
            next_frontier.update(graph.predecessors(node))
            next_frontier.update(graph.successors(node))
        next_frontier -= selected_nodes
        selected_nodes |= next_frontier
        frontier = next_frontier

    return graph.subgraph(selected_nodes).copy()


def draw_graph(graph: nx.DiGraph, account_summary: pd.DataFrame):
    if graph.number_of_nodes() == 0:
        return None

    positions = nx.spring_layout(graph, seed=42, k=0.9)
    score_by_account = account_summary.set_index("account")["risk_score"].to_dict()

    edge_x, edge_y = [], []
    for source, target in graph.edges():
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1.4, color="#94A3B8"),
        hoverinfo="none",
    )

    node_x, node_y, labels, colors, hover = [], [], [], [], []
    for node in graph.nodes():
        x, y = positions[node]
        score = int(score_by_account.get(node, 0))
        node_x.append(x)
        node_y.append(y)
        labels.append(node)
        colors.append(score)
        hover.append(f"Счёт: {node}<br>Максимальный риск: {score}/100")

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=labels,
        textposition="top center",
        hovertext=hover,
        hoverinfo="text",
        marker=dict(
            size=24,
            color=colors,
            cmin=0,
            cmax=100,
            colorscale=[
                [0.0, "#22C55E"],
                [0.4, "#EAB308"],
                [0.7, "#F97316"],
                [1.0, "#DC2626"],
            ],
            showscale=True,
            colorbar=dict(title="Риск"),
            line=dict(width=1, color="#334155"),
        ),
    )

    fig = go.Figure([edge_trace, node_trace])
    fig.update_layout(
        height=620,
        margin=dict(l=10, r=10, t=25, b=10),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


# ------------------------------ UI ------------------------------

st.title("🔎 TRACE Lite")
st.caption("FOLLOW THE MONEY. REVEAL THE NETWORK. PROTECT THE PEOPLE.")
st.write(
    "TRACE Lite помогает аналитику находить подозрительные операции. "
    "Оценка риска — сигнал для проверки, а не доказательство мошенничества."
)

with st.expander("Правила оценки риска", expanded=False):
    st.markdown(f"""
    1. **Частая смена получателя — +{WEIGHT_FREQUENT_RECIPIENTS} баллов:** не менее
       {FREQUENT_MIN_TRANSACTIONS} переводов минимум {FREQUENT_MIN_UNIQUE_RECIPIENTS}
       разным получателям за {FREQUENT_WINDOW_MINUTES} минут.
    2. **Новый счёт — +{WEIGHT_NEW_ACCOUNT} баллов:** возраст счёта отправителя
       не более {NEW_ACCOUNT_DAYS} дней.
    3. **Транзитный счёт — +{WEIGHT_TRANSIT_ACCOUNT} баллов:** получатель отправил
       не менее {int(TRANSIT_FORWARD_RATIO * 100)}% поступившей суммы дальше
       в течение {TRANSIT_WINDOW_MINUTES} минут.

    Подозрительной для выгрузки считается операция с оценкой **70 и выше**.
    """)

uploaded_file = st.file_uploader(
    "Загрузите файл транзакций CSV",
    type=["csv"],
    help="Ожидаются 8 колонок из демо-датасета организаторов.",
)

if uploaded_file is None:
    st.info("Сначала загрузите CSV-файл. После загрузки TRACE Lite автоматически обработает транзакции.")
    st.stop()

try:
    transactions, validation_warnings = load_and_validate_csv(uploaded_file)
    analyzed = calculate_risks(transactions)
    account_summary = make_account_summary(analyzed)
except Exception as error:
    st.error(f"Не удалось обработать файл: {error}")
    st.stop()

for warning in validation_warnings:
    st.warning(warning)

# The exact same analyzed dataframe is used by the UI and both exports.
# Persist the jury-compatible results.csv in the app's current working directory.
jury_results = analyzed[["transaction_id", "risk_score"]].copy()
jury_results.to_csv("results.csv", index=False, encoding="utf-8")

# A separate detailed export includes the requested human-readable reason.
detailed_results = analyzed[
    ["transaction_id", "risk_score", "risk_reason", "risk_level"]
].copy()
detailed_results.to_csv("detailed_results.csv", index=False, encoding="utf-8-sig")

total_amount = float(analyzed["amount"].sum())
high_risk_count = int((analyzed["risk_score"] >= 70).sum())
medium_risk_count = int(((analyzed["risk_score"] >= 40) & (analyzed["risk_score"] < 70)).sum())
unique_accounts = len(
    set(analyzed["sender_account"]) | set(analyzed["receiver_account"])
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Транзакций", f"{len(analyzed):,}".replace(",", " "))
m2.metric("Счетов", f"{unique_accounts:,}".replace(",", " "))
m3.metric("Подозрительных (≥70)", f"{high_risk_count:,}".replace(",", " "))
m4.metric("Общая сумма", f"{total_amount:,.0f} ₸".replace(",", " "))

tab_data, tab_risks, tab_graph = st.tabs(["📄 Данные", "🚨 Риски", "🕸️ Граф"])

with tab_data:
    st.subheader("Все загруженные транзакции")
    st.caption("Здесь отображаются исходные поля и рассчитанные риск-оценки.")
    st.dataframe(analyzed, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.download_button(
            "Скачать обработанную таблицу",
            data=analyzed.to_csv(index=False).encode("utf-8-sig"),
            file_name="trace_lite_all_transactions.csv",
            mime="text/csv",
        )
    with right:
        st.download_button(
            "Скачать results.csv (для проверки жюри)",
            data=jury_results.to_csv(index=False).encode("utf-8"),
            file_name="results.csv",
            mime="text/csv",
            type="primary",
        )

with tab_risks:
    st.subheader("Подозрительные операции")
    st.write("В этот список попадают операции с риск-скором 70 и выше.")
    suspicious = analyzed[analyzed["risk_score"] >= 70].sort_values(
        ["risk_score", "timestamp"], ascending=[False, True]
    )

    if suspicious.empty:
        st.success("По выбранным правилам операций с риском 70 и выше не найдено.")
    else:
        st.dataframe(
            suspicious[
                [
                    "transaction_id",
                    "risk_score",
                    "risk_reason",
                    "sender_account",
                    "receiver_account",
                    "timestamp",
                    "amount",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.download_button(
        "Скачать подробные результаты с причинами",
        data=detailed_results.to_csv(index=False).encode("utf-8-sig"),
        file_name="detailed_results.csv",
        mime="text/csv",
    )

with tab_graph:
    st.subheader("Граф связей между счетами")
    st.caption("Выберите счёт: граф покажет входящие и исходящие связи на 1–2 шага.")
    accounts = account_summary["account"].tolist()

    if accounts:
        selected_account = st.selectbox("Счёт для просмотра", accounts)
        depth = st.radio("Глубина графа", [1, 2], horizontal=True, index=1)
        graph = build_graph(analyzed, selected_account, depth)
        figure = draw_graph(graph, account_summary)

        if figure is not None:
            st.plotly_chart(figure, use_container_width=True)
            st.caption(
                "Стрелка показывает направление перевода. Цвет узла показывает "
                "максимальный риск операций, связанных со счётом."
            )
        else:
            st.info("Для этого счёта не удалось построить граф.")
    else:
        st.info("В файле не найдены счета для построения графа.")

st.divider()
st.caption(
    "TRACE Lite — инструмент поддержки аналитика. Владельцы счетов не объявляются "
    "мошенниками автоматически. Каждая операция требует человеческой проверки."
)
