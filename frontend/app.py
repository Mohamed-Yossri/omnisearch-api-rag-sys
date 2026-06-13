"""OmniSearch — Streamlit UI.

Sidebar : document upload (live progress), indexed-document manager, model
          picker with guidance + animated load, retrieval settings.
Main    : chat interface that streams grounded answers with cited sources.
"""

import json
import os
import time

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://backend:8000")
POLL_INTERVAL = 1.2
REQUEST_TIMEOUT = 30

st.set_page_config(page_title="OmniSearch", page_icon="🔎", layout="wide")

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
      #MainMenu, footer, header {visibility: hidden;}
      .block-container {padding-top: 2.2rem; max-width: 1100px;}
      /* Tier badges for the model picker */
      .tier {display:inline-block; padding:2px 10px; border-radius:999px;
             font-size:0.72rem; font-weight:600; letter-spacing:.3px;}
      .tier-fast {background:#10331f; color:#4ade80; border:1px solid #1f6b3f;}
      .tier-balanced {background:#13283f; color:#60a5fa; border:1px solid #2563eb;}
      .tier-quality {background:#2a1f3d; color:#c084fc; border:1px solid #7c3aed;}
      .model-desc {font-size:0.84rem; color:#9aa4b2; margin-top:.4rem;
                   line-height:1.35;}
      .doc-pill {font-size:0.8rem; color:#cbd5e1;}
      .hero h1 {margin-bottom:.1rem;}
      .hero p {color:#8b94a3; margin-top:0;}
      .stChatMessage {border-radius:14px;}
      div[data-testid="stSidebarUserContent"] h2 {font-size:1.05rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# API helpers
# --------------------------------------------------------------------------
def api_get(path: str, **kw):
    return requests.get(f"{API_URL}{path}", timeout=REQUEST_TIMEOUT, **kw)


def api_online() -> bool:
    try:
        return api_get("/health").ok
    except Exception:  # noqa: BLE001
        return False


def fetch_models():
    try:
        data = api_get("/models").json()
        return data.get("models", []), data.get("default")
    except Exception:  # noqa: BLE001
        return [], None


def fetch_documents():
    try:
        return api_get("/documents").json().get("documents", [])
    except Exception:  # noqa: BLE001
        return []


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            meta = f"{s.get('source', '?')} · p.{s.get('page', '?')}"
            if s.get("score") is not None:
                meta += f" · relevance {s['score']:.2f}"
            st.markdown(f"**[{i}]** _{meta}_")
            st.caption(s.get("text", ""))


TIER_LABEL = {"fast": "⚡ Fast", "balanced": "⚖️ Balanced", "quality": "✨ Quality"}

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

online = api_online()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔎 OmniSearch")
    st.caption(("🟢 API online" if online else "🔴 API offline") + f"  ·  {API_URL}")
    st.divider()

    # ---- Documents -------------------------------------------------------
    st.markdown("### 📄 Documents")
    uploaded = st.file_uploader("Add a PDF", type=["pdf"], label_visibility="collapsed")
    if uploaded is not None and st.button("Ingest", type="primary", use_container_width=True):
        files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
        try:
            r = requests.post(f"{API_URL}/upload", files=files, timeout=120)
            r.raise_for_status()
            task_id = r.json()["task_id"]
        except Exception as exc:  # noqa: BLE001
            st.error(f"Upload failed: {exc}")
        else:
            progress = st.progress(0, text="Queued…")
            done = False
            while not done:
                try:
                    s = api_get(f"/status/{task_id}").json()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Status check failed: {exc}")
                    break
                state = s.get("status")
                pct = int(s.get("progress") or 0)
                progress.progress(min(pct, 100), text=f"{s.get('stage') or state} — {pct}%")
                if state == "SUCCESS":
                    st.success(s.get("detail") or "Done ✅")
                    done = True
                    time.sleep(0.6)
                    st.rerun()
                elif state == "FAILURE":
                    st.error(s.get("error") or "Ingestion failed.")
                    break
                else:
                    time.sleep(POLL_INTERVAL)

    docs = fetch_documents()
    if docs:
        st.caption(f"{len(docs)} document(s) indexed")
        for d in docs:
            col_a, col_b = st.columns([0.82, 0.18])
            col_a.markdown(
                f"<span class='doc-pill'>📄 {d['source']}<br>"
                f"<span style='color:#6b7280'>{d['chunks']} chunks</span></span>",
                unsafe_allow_html=True,
            )
            if col_b.button("🗑", key=f"del_{d['source']}", help="Remove document"):
                try:
                    requests.delete(
                        f"{API_URL}/documents",
                        params={"source": d["source"]},
                        timeout=60,
                    ).raise_for_status()
                    st.toast(f"Removed {d['source']}")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Delete failed: {exc}")
    else:
        st.caption("No documents yet — upload a PDF to get started.")

    st.divider()

    # ---- Model picker ----------------------------------------------------
    st.markdown("### 🧠 Model")
    model_list, default_model = fetch_models()
    model = default_model
    if model_list:
        by_name = {m["name"]: m for m in model_list}
        names = list(by_name)
        if "active_model" not in st.session_state:
            st.session_state.active_model = default_model

        sel = st.selectbox(
            "Active model",
            names,
            index=names.index(default_model) if default_model in names else 0,
            format_func=lambda n: by_name[n]["label"],
            label_visibility="collapsed",
        )
        meta = by_name[sel]
        st.markdown(
            f"<span class='tier tier-{meta['tier']}'>{TIER_LABEL.get(meta['tier'], meta['tier'])}</span>"
            f"<div class='model-desc'>{meta['description']}</div>",
            unsafe_allow_html=True,
        )

        # Animated load with time estimate, only on an actual switch.
        if sel != st.session_state.active_model:
            est = meta.get("est_load_seconds", 15)
            with st.status(f"Loading {meta['label']} … (≈ {est}s)", expanded=True) as status:
                st.write("⏳ Swapping model into GPU / VRAM…")
                try:
                    res = requests.post(
                        f"{API_URL}/models/load", json={"model": sel}, timeout=600
                    ).json()
                    took = res.get("load_seconds", "?")
                    status.update(
                        label=f"✅ {meta['label']} ready in {took}s",
                        state="complete",
                        expanded=False,
                    )
                    st.session_state.active_model = sel
                except Exception as exc:  # noqa: BLE001
                    status.update(label=f"⚠️ Load failed: {exc}", state="error")
        model = sel
    else:
        st.caption("⚠️ Could not reach the API to list models.")

    st.divider()

    # ---- Settings --------------------------------------------------------
    st.markdown("### ⚙️ Retrieval")
    top_k = st.slider("Sources per answer", 1, 10, 3)
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------------------------------
# Main — chat
# --------------------------------------------------------------------------
st.markdown(
    "<div class='hero'><h1>🔎 OmniSearch</h1>"
    "<p>Ask questions grounded in your documents — answers cite their sources.</p></div>",
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.info("👋 Upload a PDF in the sidebar, then ask a question here.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources"))

if prompt := st.chat_input("Ask something about your documents…", disabled=not online):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        collected_sources = []

        def token_stream():
            try:
                with requests.post(
                    f"{API_URL}/ask/stream",
                    json={"query": prompt, "top_k": top_k, "model": model},
                    stream=True,
                    timeout=600,
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        evt = json.loads(line)
                        kind = evt.get("type")
                        if kind == "sources":
                            collected_sources.extend(evt.get("data") or [])
                        elif kind == "token":
                            yield evt.get("data", "")
                        elif kind == "error":
                            yield f"\n\n⚠️ {evt.get('data')}"
            except Exception as exc:  # noqa: BLE001
                yield f"\n\n⚠️ Request failed: {exc}"

        answer = st.write_stream(token_stream())
        render_sources(collected_sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": collected_sources}
    )
