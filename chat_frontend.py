"""
Chat Frontend Module - Streamlit Interface for ExcelChatLLM (v2)

Improvements over v1:
 - Fixed col4 duplicate metric bug
 - Shows intent/tier so user understands how each answer was generated
 - Cleaner metrics row
 - Handles both ask() and ask_hybrid() response shapes safely
 - Added intent badge display

Dependencies: streamlit, pandas, chat_llm (local)
"""

import streamlit as st
import pandas as pd
import os
from datetime import datetime
from chat_llm import ExcelChatLLM


# ──────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Excel Chat Assistant",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.chat-message { padding: 1.2rem; border-radius: 0.5rem; margin-bottom: 1rem; }
.chat-message.user { background-color: #E3F2FD; margin-left: 20px; }
.chat-message.assistant { background-color: #F5F5F5; margin-right: 20px; }
.tier-badge {
    display: inline-block; padding: 2px 10px; border-radius: 12px;
    font-size: 0.78rem; font-weight: 600; margin-bottom: 6px;
}
.tier-direct   { background: #E8F5E9; color: #2E7D32; }
.tier-injection { background: #E3F2FD; color: #1565C0; }
.tier-rag      { background: #FFF3E0; color: #E65100; }
.tier-hybrid   { background: #F3E5F5; color: #6A1B9A; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  TIER BADGE HELPER
# ──────────────────────────────────────────────────────────────
TIER_META = {
    "direct_pandas":  ("🟢 Direct Pandas",  "tier-direct",    "Answered directly from the spreadsheet — 100% accurate."),
    "smart_injection":("🔵 Smart Injection", "tier-injection", "Relevant rows injected as context for the LLM."),
    "semantic_rag":   ("🟠 Semantic RAG",    "tier-rag",       "Retrieved via vector similarity search."),
    "hybrid_rag":     ("🟣 Hybrid RAG",      "tier-hybrid",    "Full tool list + semantic retrieval combined."),
}

def tier_badge(method: str) -> str:
    label, css, _ = TIER_META.get(method, (" Unknown", "tier-rag", ""))
    return f'<span class="tier-badge {css}">{label}</span>'

def tier_tooltip(method: str) -> str:
    return TIER_META.get(method, ("", "", "Method unknown."))[2]


# ──────────────────────────────────────────────────────────────
#  SESSION STATE
# ──────────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "messages": [],
        "insights_generated": False,
        "show_sources": True,
        "use_hybrid": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

def add_message(role, content, method=""):
    st.session_state.messages.append({
        "role": role,
        "content": content,
        "method": method,
        "timestamp": datetime.now(),
    })


# ──────────────────────────────────────────────────────────────
#  CACHED INSTANCE
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_chat() -> ExcelChatLLM:
    try:
        return ExcelChatLLM("Master_Sheets (2).xlsx")
    except FileNotFoundError as e:
        st.error(f"❌ File not found: {e}")
        st.stop()
    except ValueError as e:
        st.error(f"❌ Config error: {e}")
        st.stop()


# ──────────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────────
def main():
    init_state()

    try:
        chat = get_chat()
    except Exception as e:
        st.error(f"Failed to start: {e}")
        return

    # ── HEADER ──────────────────────────────────────────────
    st.title(" Engineering Tools Chat Assistant")
    st.caption("Ask questions about your data — powered by a 3-tier query engine (Pandas · Smart Injection · Semantic RAG)")

    # ── SIDEBAR ─────────────────────────────────────────────
    with st.sidebar:
        st.header(" Settings")

        st.subheader(" Data Source")
        df = chat.get_dataframe()
        st.success("Master_Sheets (2).xlsx   Loaded")
        col1, col2 = st.columns(2)
        col1.metric("Tools", len(df))
        col2.metric("Columns", len(df.columns))

        if st.checkbox("Show data statistics", value=True):
            with st.expander("Category breakdown"):
                st.dataframe(
                    df["Tool Type"].value_counts().reset_index().rename(
                        columns={"index": "Category", "Tool Type": "Count"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            with st.expander("Data sample (5 rows)"):
                st.dataframe(df.head(5), use_container_width=True)

        st.subheader(" Query Mode")
        st.session_state.use_hybrid = st.checkbox(
            "Hybrid RAG mode",
            value=st.session_state.use_hybrid,
            help="Injects full tool list + semantic matches. Slightly more tokens but more complete for open questions.",
        )
        st.session_state.show_sources = st.checkbox(
            "Show source references",
            value=st.session_state.show_sources,
        )

        st.subheader(" Tier Guide")
        for method, (label, css, desc) in TIER_META.items():
            st.markdown(
                f'<span class="tier-badge {css}">{label}</span> <small>{desc}</small>',
                unsafe_allow_html=True,
            )
            st.markdown("")

        st.subheader(" Chat Controls")
        c1, c2 = st.columns(2)
        if c1.button(" Clear Chat", use_container_width=True):
            st.session_state.messages = []
            chat.clear_history()
            st.rerun()
        if c2.button(" Refresh Data", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

        st.subheader(" Token Usage")
        tok = chat.get_token_usage()
        t1, t2, t3 = st.columns(3)
        t1.metric("Prompt", tok["prompt"])
        t2.metric("Completion", tok["completion"])
        t3.metric("Total", tok["total"])

        st.subheader(" Example Questions")
        examples = [
            "How many tools are there?",
            "List all tools",
            "Which tools support zero trust?",
            "Compare Siemens NX and Autodesk Fusion 360",
            "Top 5 tools by company size",
            "Which tools are AI-native?",
            "Show all CAD tools",
            "Tools by Altair Engineering",
            "Tell me about ANSYS Discovery",
        ]
        for ex in examples:
            st.caption(f"• {ex}")

    # ── TABS ────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([" Chat", " Search Data", " Insights"])

    # ── TAB 1: CHAT ─────────────────────────────────────────
    with tab1:
        st.subheader("Conversation")

        # Render history
        for msg in st.session_state.messages:
            role = msg["role"]
            content = msg["content"]
            method = msg.get("method", "")
            ts = msg.get("timestamp")

            if role == "user":
                with st.chat_message("user", avatar="👤"):
                    st.write(content)
                    if ts:
                        st.caption(f"_{ts.strftime('%H:%M:%S')}_")
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    if method:
                        st.markdown(tier_badge(method), unsafe_allow_html=True)
                        st.caption(tier_tooltip(method))
                    st.markdown(content)
                    if ts:
                        st.caption(f"_{ts.strftime('%H:%M:%S')}_")

        # Chat input
        user_input = st.chat_input(
            "Ask anything about your data… e.g. 'How many tools?'  'Compare NX vs Fusion 360'"
        )

        if user_input:
            add_message("user", user_input)
            with st.chat_message("user", avatar="👤"):
                st.write(user_input)

            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Thinking…"):
                    try:
                        use_hybrid = st.session_state.use_hybrid
                        result = chat.ask_hybrid(user_input) if use_hybrid else chat.ask(user_input)

                        answer  = result["answer"]
                        sources = result.get("sources", [])
                        tokens  = result.get("tokens_used", {})
                        method  = result.get("retrieval_method", result.get("method", ""))
                        n_src   = result.get("num_sources_retrieved", result.get("items_in_context", 0))

                        # Badge + answer
                        if method:
                            st.markdown(tier_badge(method), unsafe_allow_html=True)
                            st.caption(tier_tooltip(method))
                        st.markdown(answer)

                        # Sources
                        if st.session_state.show_sources and sources:
                            with st.expander(f" Source tools ({len(sources)})"):
                                for s in sources:
                                    st.write(f"• {s}")

                        # Metrics row — 4 columns, no duplicates
                        st.markdown("---")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Tier", method.replace("_", " ").title())
                        m2.metric("Sources", n_src)
                        m3.metric("Prompt Tokens", tokens.get("prompt", 0))
                        m4.metric("Total Tokens", tokens.get("total", 0))

                        add_message("assistant", answer, method=method)

                    except Exception as e:
                        st.error(f"❌ Error: {e}")

    # ── TAB 2: SEARCH ────────────────────────────────────────
    with tab2:
        st.subheader(" Direct Vector Search")
        st.write("Search the vector store without LLM processing — useful for finding specific tools.")

        c1, c2 = st.columns([3, 1])
        with c1:
            query = st.text_input("Search query:", placeholder="e.g. 'zero trust security'")
        with c2:
            k = st.number_input("Results:", min_value=1, max_value=20, value=5)

        if query:
            with st.spinner("Searching…"):
                results = chat.search_data(query, k=k)
                if results:
                    st.success(f"Found {len(results)} results")
                    for i, r in enumerate(results, 1):
                        with st.expander(f"Result {i}"):
                            st.write(r)
                else:
                    st.info("No results found.")

        st.markdown("---")
        if st.checkbox(" Show full dataset"):
            st.dataframe(chat.get_dataframe(), use_container_width=True, height=500)
            csv = chat.get_dataframe().to_csv(index=False)
            st.download_button("📥 Download CSV", csv, "tools_export.csv", "text/csv")

    # ── TAB 3: INSIGHTS ──────────────────────────────────────
    with tab3:
        st.subheader("✨ AI-Generated Dataset Insights")

        if st.button("🚀 Generate Insights", type="primary", use_container_width=True):
            with st.spinner("Analysing dataset…"):
                try:
                    res = chat.get_insights()
                    st.markdown("### 📈 Key Insights")
                    st.markdown(res["insights"])

                    with st.expander("📋 Dataset Summary"):
                        summary = res["data_summary"]
                        c1, c2 = st.columns(2)
                        c1.metric("Total Tools", summary["total_rows"])
                        c2.metric("Total Columns", summary["total_columns"])
                        st.write("**Columns:**")
                        st.write(", ".join(summary["columns"]))

                    st.markdown("---")
                    t1, t2, t3 = st.columns(3)
                    t1.metric("Prompt Tokens", res["tokens_used"].get("prompt", 0))
                    t2.metric("Completion Tokens", res["tokens_used"].get("completion", 0))
                    t3.metric("Total Tokens", res["tokens_used"].get("total", 0))

                    st.session_state.insights_generated = True

                except Exception as e:
                    st.error(f"❌ {e}")

        if st.session_state.insights_generated:
            st.info("✅ Insights generated above.")

    # ── FOOTER ───────────────────────────────────────────────
    st.markdown("---")
    f1, f2, f3 = st.columns(3)
    f1.caption("⚙️ ExcelChatLLM v2 — 3-Tier Engine")
    f2.caption("🤖 OpenAI GPT-4o")
    f3.caption("⚡ Streamlit")


if __name__ == "__main__":
    main()