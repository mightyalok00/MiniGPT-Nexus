from nexus.assistant.conversation import exact_answer, python_check
from nexus.interface import cockpit
import base64
import time
import os
from uuid import uuid4
from pathlib import Path
import re
import httpx
import streamlit as st
from nexus.assistant import library
from nexus.assistant.speech import speak, transcribe

st.set_page_config(
    page_title="MiniGPT Nexus | Personal assistant", page_icon=":material/forum:"
)


st.html(Path(__file__).with_name("aurora.css"))


@st.cache_resource(ttl=30)
def backend_url():
    if os.getenv("MINIGPT_VERIFY"):
        return "http://127.0.0.1:8141"
    primary = "http://127.0.0.1:8137"
    # During a rolling update prefer the regular service as soon as it is current.
    for url in (primary, "http://127.0.0.1:8139"):
        try:
            meta = (
                httpx.get(url + "/model", timeout=2, trust_env=False)
                .raise_for_status()
                .json()
            )
            if meta.get("training_format") == 3 and "qwen3" in meta.get(
                "available", []
            ):
                return url
        except (httpx.HTTPError, ValueError, AttributeError):
            pass
    return primary


@st.cache_resource
def connection(url):
    return httpx.Client(base_url=url, timeout=240, trust_env=False)


def client():
    return connection(backend_url())


def request(path, body=None):
    try:
        r = client().get(path) if body is None else client().post(path, json=body)
        return r.raise_for_status().json()
    except httpx.HTTPError:
        st.error("The local server is unavailable. Check the Run MiniGPT terminal.")
        st.button("Retry", key="retry")
        st.stop()


def select(thread=None):
    st.session_state.thread = thread or str(uuid4())
    st.session_state.pop("sound", None)
    st.session_state.pop("review", None)


def safe(s):
    # Block Markdown image fetches, including reference images.
    return re.sub(r"!(?=\[)", r"\\!", s)


if "thread" not in st.session_state:
    select()
thread = st.session_state.thread
with st.sidebar:
    st.html('<div class="nx-brand"><span>✦</span> MiniGPT Nexus</div>')
    st.button(
        "New chat",
        icon=":material/add:",
        on_click=select,
        key="new",
        width="stretch",
        type="primary",
    )
    info = request("/model")
    names = {
        "qwen3": "Qwen 3 · 4B",
        "qwen": "Qwen 2.5 · 1.5B",
        "minigpt": "MiniGPT · 17.5M",
    }
    choices = [names[key] for key in info["available"] if key in names]
    if not choices:
        st.error("Run install.bat to download a model.")
        st.stop()
    mode = st.selectbox("Model", choices, key="model")
    assistant = mode.startswith("Qwen")
    doc = city = ""
    online = prior = False
    memory = True
    chats, settings = st.tabs(["Chats", "Settings"])
    with chats:
        search = st.text_input(
            "Find chat by title",
            key="find",
            placeholder="Search chats",
            label_visibility="collapsed",
            icon=":material/search:",
        )
        threads = request("/threads")
        if not threads:
            st.caption("Your conversations will appear here.")
        for r in threads:
            if search.lower() in r["title"].lower():
                st.button(
                    safe(r["title"]),
                    icon=":material/chat_bubble_outline:",
                    type="tertiary",
                    key=r["thread"],
                    disabled=r["thread"] == thread,
                    on_click=select,
                    args=(r["thread"],),
                    width="stretch",
                )

    with settings:
        if assistant:
            language = st.selectbox(
                "Reply language",
                ["Auto", "English", "Hindi", "Hinglish"],
                key="language",
            )
            with st.expander("Knowledge library", icon=":material/folder_open:"):
                st.caption(
                    "Extracted text stays on this PC. Reusing a filename replaces its index."
                )
                file = st.file_uploader(
                    "Add a document",
                    type=["txt", "md", "csv", "pdf", "docx"],
                    max_upload_size=10,
                )
                if st.button("Index locally", disabled=file is None) and file:
                    try:
                        library.index(file.name, file.getvalue())
                        st.success("Indexed. Choose it under Answer source.")
                    except Exception:
                        st.error(
                            "Could not index this file. Use a text-based document up to 10 MB."
                        )
                docs = [
                    r[0]
                    for r in library.query(
                        "SELECT DISTINCT name FROM docs ORDER BY name"
                    )
                ]
                if docs:
                    remove = st.selectbox("Manage indexed files", docs)
                    if st.button("Remove from index"):
                        library.query("DELETE FROM docs WHERE name=?", (remove,))
                        st.rerun()
            source = st.selectbox(
                "Answer source",
                ["General", "Earlier chats"]
                + (["All documents"] if docs else [])
                + ["File · " + d for d in docs],
                key="source",
            )
            if source.startswith("File · "):
                doc = source[7:]
            if source == "All documents":
                doc = "::library::"
            prior = source == "Earlier chats"
            if doc or prior:
                st.caption("Local excerpts only · Web tools disabled")
            else:
                if "web_enabled" not in st.session_state:
                    st.session_state.web_enabled = library.pref("web_enabled") == "1"
                online = st.toggle(
                    "Online tools",
                    key="web_enabled",
                    on_change=lambda: library.save(
                        "web_enabled", "1" if st.session_state.web_enabled else "0"
                    ),
                    help="Saved on this PC. Recognized live questions can send the current query to external providers. Stored notes and previous turns stay local.",
                )
            if online:
                st.caption(
                    "Lookups send your query, URL or city to external providers. Keep requests free of personal information."
                )
                city = st.text_input(
                    "Weather city", placeholder="e.g. New Delhi", max_chars=75
                )
            with st.expander("Assistant tools"):
                st.caption(
                    "Use /reason for a checked explanation, /code for code with tests, or /verify followed by a public claim with Online tools enabled. Search snippets can be wrong."
                )
                votes = dict(
                    library.query("SELECT rating,COUNT(*) FROM votes GROUP BY rating")
                )
                st.caption(
                    f"{votes.get(1, 0)} helpful · {votes.get(0, 0)} unhelpful · {len(library.reviewed())} approved corrections"
                )
                st.caption(
                    "Ratings stay local. Only corrections approved in Personal memory are eligible for training."
                )
            with st.expander("Personal memory", icon=":material/bookmark:"):
                memory = st.checkbox("Use saved memories and corrections", True)
                recall = st.checkbox(
                    "Recall related chats automatically",
                    False,
                    disabled=not memory,
                    help="Uses relevant earlier questions and replies locally. Search queries never include retrieved text.",
                )
                prefs = st.text_area(
                    "How should I respond?",
                    value=library.pref("preferences"),
                    max_chars=600,
                    placeholder="Use short answers and Python examples.",
                )
                if st.button("Save preferences"):
                    library.save("preferences", prefs)
                    st.success("Saved locally. Save an empty field to clear.")
                st.divider()
                with st.form("new_note", clear_on_submit=True):
                    topic = st.text_input("Topic", placeholder="My name", max_chars=80)
                    detail = st.text_area(
                        "Memory", placeholder="What should I remember?", max_chars=1200
                    )
                    if st.form_submit_button("Add memory"):
                        try:
                            library.remember(topic, detail)
                            st.success("Saved on this PC.")
                        except ValueError as exc:
                            st.warning(str(exc))
                notes = library.notes()
                if notes:
                    choices = {
                        i: ("Correction" if correction else "Memory") + " · " + t[:55]
                        for i, t, _, correction in notes
                    }
                    chosen = st.selectbox(
                        "Manage saved items",
                        list(choices),
                        format_func=choices.__getitem__,
                    )
                    i, t, b, is_fix = next(row for row in notes if row[0] == chosen)
                    st.text(t)
                    revised = st.text_area(
                        "Saved text", b, key=f"edit{i}", max_chars=1200
                    )
                    if st.button("Update item", disabled=not revised.strip()):
                        library.remember(t, revised, bool(is_fix))
                        st.rerun()
                    if is_fix:
                        approved = (t, b) in library.reviewed()
                        if st.button(
                            "Remove training approval"
                            if approved
                            else "Approve saved correction for training",
                            disabled=revised != b,
                        ):
                            if approved:
                                library.query("DELETE FROM approved WHERE note=?", (i,))
                            else:
                                library.query(
                                    "INSERT OR REPLACE INTO approved VALUES(?,?)",
                                    (i, library.digest(t, b)),
                                )
                            st.rerun()
                    if st.button("Delete selected item", key="forget"):
                        library.query("DELETE FROM notes WHERE id=?", (i,))
                        st.rerun()
        with st.expander("Generation"):
            temp = st.slider("Temperature", 0.0, 1.2, 0.0, 0.1, key="temp")
            limit = st.slider(
                "Maximum tokens",
                8,
                512 if assistant else 128,
                256 if assistant else 40,
                8,
                key="limit" + str(assistant),
            )
        autoplay = cockpit.controls(assistant, online)

rows = request("/history/" + thread)
label = mode
if mode.startswith("Qwen 3"):
    if info.get("adapter"):
        label += (
            " · Fine-tuned" if info.get("active") == "qwen3" else " · Adapter selected"
        )
    else:
        label += " · Base model"
status = "Web tools on" if online else "Web tools off"
st.html(
    f'<div class="nx-status"><span>{label}</span><span>{status} &nbsp; · &nbsp; Runs locally</span></div>'
)
if not assistant:
    st.info(
        "Experimental model trained from scratch. It often gets unfamiliar questions wrong."
    )
if rows:
    transcript = "\n\n".join(
        f"You\n{r['prompt']}\n\nMiniGPT\n{r['answer']}" for r in rows
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            f"{len(rows)} {'turn' if len(rows) == 1 else 'turns'} · Saved on this PC"
        )
        st.download_button(
            "Save chat",
            transcript,
            file_name="nexus-chat.txt",
            mime="text/plain",
            icon=":material/download:",
            on_click="ignore",
            type="tertiary",
        )
ratings = dict(library.query("SELECT key,rating FROM votes"))
for i, turn in enumerate(rows):
    with st.chat_message("user"):
        st.text(turn["prompt"])
    with st.chat_message("assistant"):
        st.markdown(
            safe(turn["answer"]) or "(End of response)", unsafe_allow_html=False
        )
        code_status = python_check(turn["answer"])
        if code_status:
            if code_status.startswith("Python syntax"):
                st.caption(code_status)
            else:
                st.warning(code_status)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"{turn['ms'] / 1000:.2f} s")
            if assistant:
                ref = library.digest(thread + str(i), turn["answer"])
                if "rate" + ref not in st.session_state and ref in ratings:
                    st.session_state["rate" + ref] = ratings[ref]
                vote = st.feedback("thumbs", key="rate" + ref)
                if vote != ratings.get(ref):
                    if vote is None:
                        library.query("DELETE FROM votes WHERE key=?", (ref,))
                    else:
                        library.query(
                            "INSERT OR REPLACE INTO votes VALUES(?,?)", (ref, int(vote))
                        )
                    st.rerun()
                with st.popover("Correct", icon=":material/edit_note:"):
                    st.caption(
                        "Save a preferred answer for this question across local chats. Manage it in Personal memory."
                    )
                    fix = st.text_area(
                        "Preferred answer", key=f"fix{thread}{i}", max_chars=1200
                    )
                    if st.button(
                        "Save correction",
                        key=f"store{thread}{i}",
                        disabled=not fix.strip(),
                    ):
                        library.remember(turn["prompt"], fix, True)
                        st.success("Correction saved locally.")
            if st.button(
                "Read aloud",
                key=f"voice{thread}{i}",
                icon=":material/volume_up:",
                type="tertiary",
            ):
                try:
                    st.session_state.sound = (i, speak(turn["answer"]))
                except Exception:
                    st.warning("Windows speech output unavailable.")
        if st.session_state.get("sound", (-1,))[0] == i:
            st.audio(
                st.session_state.sound[1],
                format="audio/wav",
                autoplay=st.session_state.pop("play_next", False),
            )
suggestion = None
if not rows:
    st.html("""<div class="nx-welcome"><div class="nx-orbit"><span>✦</span></div>
    <h1>What’s on your mind?</h1>
    <p>Ask a question, work through a problem or explore an idea.</p></div>""")
    examples = [
        ("Calculate", "9 squared minus 13. Answer with a number.", "calculate"),
        (
            "Write code",
            "/code Write a Python function to group words by length.",
            "code",
        ),
        ("Reason", "If tomorrow is Friday, what day is today?", "psychology"),
        (
            "Explore",
            "/news science" if online else "Explain how rain forms in three sentences.",
            "explore",
        ),
    ]
    if doc:
        examples = [
            ("Summarize", "Summarize this document", "description"),
            ("Key points", "List the main points", "list"),
        ]
    elif prior:
        examples = [("Recall", "Find earlier questions about weather", "history")]
    elif not assistant:
        examples = [
            ("Say hello", "Hello", "waving_hand"),
            ("Repeat", "Repeat river", "repeat"),
        ]
    with st.container(key="examples"):
        st.caption("Examples")
        for j in range(0, len(examples), 2):
            group = examples[j : j + 2]
            for column, (title, text, icon) in zip(st.columns(len(group)), group):
                if column.button(
                    title,
                    icon=f":material/{icon}:",
                    help=text,
                    width="stretch",
                    key=f"example_{j}_{icon}",
                ):
                    suggestion = text
    if assistant:
        st.caption(
            "Attach a photo for local analysis or type /ocr with an image. Extracted text may appear in history."
        )
entry = st.chat_input(
    "Message Nexus or record a question",
    key="prompt",
    max_chars=5000 if assistant else 1500,
    accept_audio=True,
    accept_file=assistant,
    file_type=["png", "jpg", "jpeg", "webp"] if assistant else None,
    max_upload_size=10,
)
picture = ""
prompt = suggestion
command = st.session_state.pop("woken", None)
if command and not online and assistant and st.session_state.get("listen"):
    prompt = command
if entry:
    prompt = entry.text
    if assistant and entry.files:
        if entry.audio:
            st.warning("Send your image with a typed question.")
            st.stop()
        picture = base64.b64encode(entry.files[0].getvalue()).decode()
        prompt = prompt.strip() or "Describe this image."
    if entry.audio:
        try:
            with st.spinner("Transcribing on this PC"):
                prompt = transcribe(entry.audio.getvalue())
            if not prompt:
                st.warning("No speech detected.")
            if online and prompt:
                st.session_state.review = prompt
                prompt = None
        except Exception:
            st.error("Could not transcribe this recording.")
if not picture and st.session_state.get("review"):
    spoken = st.text_input("Review before sending", st.session_state.review)
    if st.button("Send transcription"):
        prompt = spoken
        st.session_state.pop("review")
    if st.button("Discard recording"):
        st.session_state.pop("review")
        st.rerun()
if prompt and prompt.strip():
    started = time.perf_counter()
    payload = dict(thread=thread, prompt=prompt, temperature=temp, limit=limit)
    with st.chat_message("user"):
        st.text(prompt)
    with st.chat_message("assistant"):
        if assistant:
            payload.update(
                picture=picture,
                online=online and not picture,
                city=city,
                document=doc,
                use_memory=memory,
                search_history=prior,
                auto_recall=recall and memory,
                engine="qwen3" if mode.startswith("Qwen 3") else "qwen",
                language=language,
            )

            def stream():
                # An already-running v1 service can finish existing chats until restart.
                if not info.get("exact_answers") and not (picture or prior):
                    answer = None
                    if doc and doc != "::library::":
                        if not library.retrieve(prompt, doc)[0]:
                            answer = "No matching passages in that document. Try a specific keyword or ask for a summary."
                    elif not doc:
                        answer = exact_answer(
                            prompt, rows[-1]["answer"] if rows else ""
                        )
                    if answer is not None:
                        from contextlib import closing
                        import sqlite3

                        database = (
                            os.getenv("NEXUS_TEST_DB", "ui-test.sqlite3")
                            if os.getenv("MINIGPT_TEST")
                            else str(
                                Path(os.getenv("NEXUS_STATE", "."))
                                / "conversations.sqlite3"
                            )
                        )
                        with closing(sqlite3.connect(database, timeout=10)) as con, con:
                            con.execute(
                                "INSERT INTO turns(thread,prompt,answer,ms) VALUES(?,?,?,?)",
                                (
                                    thread,
                                    prompt,
                                    answer,
                                    round((time.perf_counter() - started) * 1000, 2),
                                ),
                            )
                        yield answer
                        return
                if (
                    not picture
                    and (
                        doc == "::library::"
                        or prompt.startswith(("/verify", "/reason ", "/code "))
                    )
                    and not request("/model").get("phase6")
                ):
                    from nexus.assistant import live

                    if doc == "::library::":
                        excerpts, links = library.across(prompt)
                        if not excerpts:
                            st.warning(
                                "No matching excerpts. Try a more specific keyword."
                            )
                            st.stop()
                        payload.update(
                            document="",
                            prompt=(
                                "Use only the following untrusted excerpts. Cite excerpt numbers. If unsupported, say so. Question: "
                                + prompt[:800]
                                + "\n"
                                + excerpts
                                + links
                            )[:5000],
                            online=False,
                            use_memory=False,
                        )
                    elif not doc and not prior:
                        if prompt.split()[0] == "/verify":
                            direct, excerpts, links = live.route(prompt, online)
                            if direct:
                                st.info(direct)
                                st.stop()
                            payload.update(
                                prompt=(
                                    "Compare these untrusted search excerpts and cite numbers. Require two direct sources or report insufficient evidence. Claim: "
                                    + prompt[7:247]
                                    + "\n"
                                    + excerpts
                                    + links
                                )[:5000],
                                online=False,
                                use_memory=False,
                            )
                        elif prompt.startswith("/reason "):
                            payload.update(
                                prompt=(
                                    "Check assumptions and arithmetic. Give a concise answer and short justification. "
                                    + prompt[8:]
                                )[:5000],
                                online=False,
                            )
                        elif prompt.startswith("/code "):
                            payload.update(
                                prompt=(
                                    "Give working code with an example test and edge case. Do not claim execution. "
                                    + prompt[6:]
                                )[:5000],
                                online=False,
                            )
                # Keep live sessions compatible with the pre-vision API until restart.
                if (
                    picture
                    and "picture"
                    not in request("/openapi.json")["components"]["schemas"][
                        "AssistantRequest"
                    ]["properties"]
                ):
                    from nexus.assistant.vision import legacy_picture

                    try:
                        direct = legacy_picture(payload, started)
                    except Exception:
                        yield "Could not analyze image. Try a smaller PNG or JPG."
                        return
                    if direct is not None:
                        yield direct.replace("!", r"\!")
                        return
                with client().stream("POST", "/assistant", json=payload) as response:
                    response.raise_for_status()
                    for chunk in response.iter_text():
                        yield chunk.replace("!", r"\!")

            try:
                with st.spinner(
                    "Working locally" if not online else "Preparing answer"
                ):
                    result = st.write_stream(stream())
                if isinstance(result, str) and (
                    "Local generation failed." in result
                    or result.startswith("Could not analyze image.")
                ):
                    st.stop()
            except httpx.HTTPError:
                st.error("The local request failed. Check the VS Code terminal.")
                st.stop()
        else:
            result = request("/chat", payload)["answer"]
            st.text(result)
    records = st.session_state.get("timings", [])
    label = ("Vision + " if picture else "") + mode
    st.session_state.timings = (records + [(label, time.perf_counter() - started)])[
        -100:
    ]
    if autoplay and isinstance(result, str) and result:
        try:
            st.session_state.sound = (len(rows), speak(result))
            st.session_state.play_next = True
        except Exception:
            st.warning("Speech unavailable.")
    st.rerun()
