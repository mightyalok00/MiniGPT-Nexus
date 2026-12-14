import httpx

c = httpx.Client(
    base_url="http://127.0.0.1:8541/_stcore/agent/", trust_env=False, timeout=240
)
schema = c.get("openapi.json").raise_for_status().json()
assert schema["paths"]
state = {}


def interact(**kw):
    r = c.post("interact", json={**state, **kw})
    if not r.is_success:
        print(r.text[:800])
    data = r.raise_for_status().json()
    assert data["status"] != "error", data
    state["session_id"] = data["session_id"]
    return str(data["tree"])


assert "MiniGPT" in interact()
panel = interact(widget_state={"monitor": True, "sky": "Lagoon"})
assert "VRAM" in panel and "RAM" in panel, panel[-500:]
print("Dashboard sensors and theme selection passed")

result = interact(trigger=dict(key="prompt", value="What is the capital of Finland?"))
assert "Helsinki" in result, result[-1600:]
assert "Examples" in interact(trigger=dict(key="new"))
print("Live UI passed load, chat submission and new chat.")

assert "MiniGPT" in interact(widget_state={"model": "MiniGPT · 17.5M"})
assert "Hello! How can I help?" in interact(trigger={"key": "prompt", "value": "Hello"})
print("Model switch passed")
