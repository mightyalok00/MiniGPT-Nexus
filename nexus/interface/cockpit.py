import subprocess
import statistics
import streamlit as st
import psutil
from nexus.assistant import library
from nexus.assistant.speech import listen_once


@st.fragment(run_every=4)
def resources():
    ram = psutil.virtual_memory()
    st.progress(
        ram.percent / 100,
        text=f"RAM  {ram.used / 2**30:.1f} / {ram.total / 2**30:.1f} GiB",
    )
    try:
        line = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        gpu, used, total, temp = map(int, line.splitlines()[0].split(","))
        st.progress(used / total, text=f"VRAM  {used} / {total} MiB")
        st.caption(f"GPU {gpu}%   ·   {temp} °C   ·   refresh every 4 s")
    except Exception:
        st.caption("GPU sensors unavailable")


@st.fragment(run_every=1.5)
def listener():
    st.info(
        "Listening on this PC · Say Hey MiniGPT followed by your question in one breath."
    )
    try:
        command = listen_once()
    except Exception:
        st.warning(
            "Could not listen. Check the default microphone or use the chat recorder."
        )
        return
    if command:
        st.session_state.woken = command[:1500]
        st.rerun()


def controls(assistant, online):
    palettes = {"Aurora": 0, "Sunset": 140, "Lagoon": -65, "Orchid": 50}
    saved = library.pref("sky")
    with st.expander("Appearance & performance", icon=":material/monitoring:"):
        sky = st.selectbox(
            "Animated background",
            list(palettes),
            index=list(palettes).index(saved) if saved in palettes else 0,
            key="sky",
        )
        if sky != saved:
            library.save("sky", sky)
        st.html(
            "<style>.stApp::before,.stApp::after{filter:hue-rotate(%ddeg)}</style>"
            % palettes[sky]
        )
        st.toggle("Pause background", key="pause_sky")
        if st.toggle("Live system monitor", key="monitor"):
            resources()
        st.caption("This session · last 100 requests including tools and model loading")
        records = st.session_state.get("timings", [])
        for name in sorted(set(r[0] for r in records)):
            times = [t for m, t in records if m == name]
            st.text(name)
            st.caption(
                f"{len(times)} replies · latest {times[-1]:.2f} s · median {statistics.median(times):.2f} s"
            )
        if not records:
            st.caption("Send a message to start measuring.")
    with st.expander("Voice assistant", icon=":material/mic:"):
        auto = st.toggle("Read new replies aloud")
        st.caption(
            "Hands-free mode uses this PC's default mic in short local clips while this page is active. Turn it off to stop after the current clip (up to 10 seconds). Online tools must be off."
        )
        wake = (
            st.toggle(
                "Listen for Hey MiniGPT", disabled=online or not assistant, key="listen"
            )
            and assistant
            and not online
        )
        if wake and not st.session_state.get("woken"):
            listener()
    return auto or wake
