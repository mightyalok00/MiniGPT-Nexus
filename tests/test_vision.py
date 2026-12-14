import io
import base64
import uuid
import httpx
from PIL import Image, ImageDraw, ImageFont

im = Image.new("RGB", (720, 380), "white")
d = ImageDraw.Draw(im)
d.ellipse((220, 10, 500, 290), fill="red")
d.text(
    (65, 305),
    "FileNotFoundError 404",
    font=ImageFont.truetype("arial.ttf", 50),
    fill="black",
)
b = io.BytesIO()
im.save(b, "PNG")
for q, expected in [
    ("/ocr", "404"),
    ("What color is the circle?", "red"),
    ("Explain the FileNotFoundError in this screenshot", "file"),
]:
    r = httpx.post(
        "http://127.0.0.1:8141/assistant",
        json=dict(
            thread=str(uuid.uuid4()),
            picture=base64.b64encode(b.getvalue()).decode(),
            prompt=q,
            limit=48,
        ),
        timeout=180,
        trust_env=False,
    )
    print(r.status_code, r.text.encode("ascii", "replace"), flush=True)
    assert expected in r.text.lower()
