"""
============================================================
  DocuMind — Streamlit Frontend
  Run: streamlit run streamlit_app.py
  (flask_server.py must already be running in another terminal)
============================================================
"""

import uuid
import base64
import requests
import streamlit as st

SERVER = "http://localhost:5000"

st.set_page_config(page_title="DocuMind", page_icon="🧠", layout="wide")


# ─────────────────────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
defaults = {
    "session_id":  str(uuid.uuid4()),
    "messages":    [],
    "filenames":   [],
    "has_table":   False,
    "viz_query":   "",
    "trigger_viz": False,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def check_server() -> bool:
    try:
        return requests.get(f"{SERVER}/health", timeout=3).status_code == 200
    except Exception:
        return False


def generate_chart(query: str):
    try:
        resp   = requests.post(
            f"{SERVER}/visualize",
            json={"session_id": st.session_state.session_id, "query": query},
            timeout=90,
        )
        result = resp.json()
        if resp.status_code == 200:
            return result
        st.error(f"❌ {result.get('error', 'Visualization failed')}")
    except Exception as e:
        st.error(f"❌ {str(e)}")
    return None


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧠 DocuMind")
    st.caption("Chat with your documents · Visualize your data")

    if check_server():
        st.success("Flask server connected ✅")
    else:
        st.error(
            "Flask server not running!\n\n"
            "Open a terminal and run:\n```\npython flask_server.py\n```"
        )
        st.stop()

    st.divider()

    st.subheader("📂 Upload Document")
    st.caption("PDF · DOCX · CSV · Excel")

    uploaded = st.file_uploader(
        "file", type=["pdf", "docx", "csv", "xlsx", "xls"],
        label_visibility="collapsed",
    )

    if uploaded and uploaded.name not in st.session_state.filenames:
        with st.spinner(f"Processing {uploaded.name}..."):
            try:
                resp   = requests.post(
                    f"{SERVER}/upload",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    data={"session_id": st.session_state.session_id},
                    timeout=60,
                )
                result = resp.json()
                if resp.status_code == 200:
                    st.session_state.filenames.append(uploaded.name)
                    if result.get("has_dataframe"):
                        st.session_state.has_table = True
                    st.success(f"✅ {result['message']}")
                else:
                    st.error(f"❌ {result.get('error', 'Upload failed')}")
            except Exception as e:
                st.error(f"❌ {str(e)}")

    if st.session_state.filenames:
        st.subheader("📋 Uploaded Files")
        for fname in st.session_state.filenames:
            icon = "📊" if fname.endswith((".csv", ".xlsx", ".xls")) else "📄"
            st.write(f"{icon} {fname}")

    st.divider()

    st.subheader("⚙️ RAG Settings")
    top_k = st.slider(
        "Chunks to retrieve (top-k)", 1, 10, 5,
        help="How many document chunks to retrieve per question.",
    )

    st.divider()

    if st.button("🗑️ Reset Session", use_container_width=True):
        requests.post(f"{SERVER}/reset",
                      json={"session_id": st.session_state.session_id}, timeout=10)
        for key, val in defaults.items():
            st.session_state[key] = val if key != "session_id" else str(uuid.uuid4())
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_chat, tab_viz, tab_memory = st.tabs(["💬 Chat", "📊 Visualize Data", "🧠 Memory Inspector"])


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 1 — CHAT
# ─────────────────────────────────────────────────────────────────────────────
with tab_chat:
    if not st.session_state.filenames:
        st.info("👈 Upload a document from the sidebar to start chatting.")
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander(f"📎 {len(msg['sources'])} retrieved chunks"):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(
                                f"**Chunk {i}** · `{src['filename']}` "
                                f"· chunk #{src['chunk_index']+1} "
                                f"· score: `{src['score']}`"
                            )
                            st.text(src["text"][:400] + ("..." if len(src["text"]) > 400 else ""))
                            if i < len(msg["sources"]):
                                st.divider()

        if question := st.chat_input("Ask anything about your documents..."):
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        resp   = requests.post(
                            f"{SERVER}/chat",
                            json={
                                "session_id": st.session_state.session_id,
                                "question":   question,
                                "top_k":      top_k,
                            },
                            timeout=60,
                        )
                        result = resp.json()
                        if resp.status_code == 200:
                            answer, sources = result["answer"], result["sources"]
                            st.markdown(answer)
                            if sources:
                                with st.expander(f"📎 {len(sources)} retrieved chunks"):
                                    for i, src in enumerate(sources, 1):
                                        st.markdown(
                                            f"**Chunk {i}** · `{src['filename']}` "
                                            f"· chunk #{src['chunk_index']+1} "
                                            f"· score: `{src['score']}`"
                                        )
                                        st.text(src["text"][:400] + ("..." if len(src["text"]) > 400 else ""))
                                        if i < len(sources):
                                            st.divider()
                            st.session_state.messages.append({
                                "role": "assistant", "content": answer, "sources": sources,
                            })
                        else:
                            st.error(f"❌ {result.get('error', 'Something went wrong')}")
                    except Exception as e:
                        st.error(f"❌ {str(e)}")


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 2 — VISUALIZE
# ─────────────────────────────────────────────────────────────────────────────
with tab_viz:
    st.subheader("📊 Visualize Your Data with Natural Language")
    st.caption("Groq writes Python code on the fly and executes it to build your chart.")

    if not st.session_state.has_table:
        st.info(
            "📂 Upload a **CSV or Excel** file from the sidebar to enable visualizations.\n\n"
            "PDF and DOCX files are text-only and cannot be charted."
        )
    else:
        st.success("✅ Dataset loaded — click an example or describe your own chart.")

        # ── Example buttons — clicking generates the chart immediately ────────
        st.markdown("#### Quick examples")
        examples = [
            "Show a bar chart of the top 10 values in the first column",
            "Plot a histogram of all numeric columns",
            "Show a correlation heatmap of numeric columns",
            "Create a line chart showing trends across rows",
            "Show the distribution of the first numeric column",
            "Plot a pie chart of the top 5 categories in the first column",
        ]
        cols = st.columns(3)
        for i, ex in enumerate(examples):
            if cols[i % 3].button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state.viz_query   = ex
                st.session_state.trigger_viz = True
                st.rerun()

        st.divider()

        # ── Manual input ──────────────────────────────────────────────────────
        viz_query = st.text_input(
            "Or describe your own chart:",
            value=st.session_state.viz_query,
            placeholder="e.g. bar chart of sales by region",
        )
        st.session_state.viz_query = viz_query

        if st.button("🎨 Generate Chart", type="primary", use_container_width=True):
            if not viz_query.strip():
                st.warning("Please enter a visualization query first.")
            else:
                st.session_state.trigger_viz = True
                st.rerun()

        # ── Chart rendering (triggered by button or example click) ────────────
        if st.session_state.trigger_viz and st.session_state.viz_query.strip():
            st.session_state.trigger_viz = False

            with st.spinner(f"Generating: '{st.session_state.viz_query}'..."):
                result = generate_chart(st.session_state.viz_query)

            if result:
                if result.get("image_base64"):
                    st.image(
                        base64.b64decode(result["image_base64"]),
                        caption=st.session_state.viz_query,
                        use_column_width=True,
                    )
                if result.get("code"):
                    with st.expander("🐍 View generated Python code"):
                        st.code(result["code"], language="python")
                        st.caption(
                            "💡 Groq wrote this code based on your request "
                            "and it was executed live to produce the chart above."
                        )


# ─────────────────────────────────────────────────────────────────────────────
#  TAB 3 — MEMORY INSPECTOR
# ─────────────────────────────────────────────────────────────────────────────
with tab_memory:
    st.subheader("🧠 Conversation Memory Inspector")
    st.caption("See exactly what gets injected into the LLM prompt on every turn.")

    if not st.session_state.messages:
        st.info("No conversation yet. Ask a question in the Chat tab first.")
    else:
        try:
            resp   = requests.post(
                f"{SERVER}/memory",
                json={"session_id": st.session_state.session_id},
                timeout=10,
            )
            memory = resp.json().get("memory", [])

            if not memory:
                st.info("Memory is empty.")
            else:
                st.markdown(f"**{len(memory)} turns stored** · last 6 sent to LLM on each question")
                st.divider()
                for i, turn in enumerate(memory, 1):
                    label = turn['human'][:70] + ('...' if len(turn['human']) > 70 else '')
                    with st.expander(f"Turn {i}: {label}", expanded=(i == len(memory))):
                        st.markdown("**🧑 Human**")
                        st.info(turn["human"])
                        st.markdown("**🤖 AI**")
                        st.success(turn["ai"])
        except Exception as e:
            st.error(f"Could not fetch memory: {e}")

    st.divider()
    st.markdown("#### How memory works in this RAG system")
    st.markdown("""
| Step | What happens |
|------|-------------|
| 1 | You ask a question |
| 2 | Last **6 turns** are pulled from memory |
| 3 | Retrieved chunks + history injected into system prompt |
| 4 | LLM sees full context and answers |
| 5 | New (question, answer) pair saved to memory |

**Why only 6 turns?** LLMs have a finite context window. Sending the entire
history eventually causes a token overflow. Solutions: summarization memory,
vector memory, or a sliding window — all built on this same core idea.
    """)
