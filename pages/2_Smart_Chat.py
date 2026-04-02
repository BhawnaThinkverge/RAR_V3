import streamlit as st
from chat_llm import ExcelChatLLM

# --- Page Config ---
st.set_page_config(page_title="Smart Chat", page_icon="💬", layout="wide")

# --- Cached Backend Initialization ---
# @st.cache_resource ensures the LLM and Excel file are only loaded ONCE 
# into memory, preventing slow reloads when switching pages or chatting.
@st.cache_resource
def get_chat_engine():
    # Make sure this string matches the exact filename your backend expects
    return ExcelChatLLM("Master_Sheets (2).xlsx") 

# --- Session State Initialization ---
def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "use_hybrid" not in st.session_state:
        st.session_state.use_hybrid = False

def main():
    init_state()

    try:
        chat = get_chat_engine()
    except Exception as e:
        st.error(f"Failed to start backend: {e}")
        return

    st.title("💬 Smart Data Chat")
    st.markdown("Ask natural language questions about your engineering tools dataset.")

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("⚙️ Chat Settings")
        st.session_state.use_hybrid = st.checkbox(
            "Use Hybrid RAG mode",
            value=st.session_state.use_hybrid,
            help="Injects full tool list + semantic matches for complex comparisons."
        )
        
        st.markdown("---")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            chat.clear_history()
            st.rerun()

    # --- Render Chat History ---
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # Simple, clean text caption instead of heavy CSS badges
            if msg.get("method"):
                clean_method = msg["method"].replace("_", " ").title()
                st.caption(f"*(Routed via: {clean_method})*")

    # --- User Input & Processing ---
    user_input = st.chat_input("e.g. 'How many tools are there?' or 'Compare NX vs Fusion 360'")

    if user_input:
        # 1. Add and display user message
        st.session_state.messages.append({
            "role": "user", 
            "content": user_input,
            "method": ""
        })
        with st.chat_message("user"):
            st.write(user_input)

        # 2. Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Route query based on the sidebar toggle
                    if st.session_state.use_hybrid:
                        result = chat.ask_hybrid(user_input)
                    else:
                        result = chat.ask(user_input)

                    answer = result.get("answer", "No answer found.")
                    method = result.get("retrieval_method", result.get("method", "Unknown"))

                    # Display to UI
                    st.markdown(answer)
                    clean_method = method.replace("_", " ").title()
                    st.caption(f"*(Routed via: {clean_method})*")

                    # Add to session state history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "method": method
                    })

                except Exception as e:
                    st.error(f"❌ Error during generation: {e}")

if __name__ == "__main__":
    main()