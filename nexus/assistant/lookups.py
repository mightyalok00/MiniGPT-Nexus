"""No background web access. All requests are user-directed."""

import ast, operator, math, re, ipaddress, socket, http.client, ssl
from urllib.parse import urlsplit, quote, urljoin
import httpx
from nexus.assistant.reply_checks import weather_request

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}


def calc(text):
    if len(text) > 120 or not re.fullmatch(r"[\d\s.+*/%()^-]+", text):
        raise ValueError

    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            v = n.value
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = (-1 if isinstance(n.op, ast.USub) else 1) * ev(n.operand)
        elif isinstance(n, ast.BinOp) and type(n.op) in OPS:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(r) > 50 or int(r) != r):
                raise ValueError
            v = OPS[type(n.op)](l, r)
        else:
            raise ValueError
        if abs(v) > 1e60 or not math.isfinite(v):
            raise ValueError
        return v

    return str(ev(ast.parse(text.replace("^", "**"), mode="eval").body))


def fetch(url, wiki=False):
    from bs4 import BeautifulSoup

    for _ in range(4):
        u = urlsplit(url)
        if (
            u.scheme != "https"
            or u.username
            or u.password
            or u.port not in (None, 443)
            or not u.hostname
        ):
            raise ValueError
        host = u.hostname.encode("idna").decode()
        ips = [r[4][0] for r in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]
        if not ips or any(
            not ipaddress.ip_address(i).is_global
            or ipaddress.ip_address(i).is_multicast
            for i in ips
        ):
            raise ValueError
        c = http.client.HTTPSConnection(
            host, timeout=10, context=ssl.create_default_context()
        )
        c._create_connection = lambda address, *a, **kw: socket.create_connection(
            (ips[0], 443), timeout=10
        )
        try:
            c.request(
                "GET",
                (u.path or "/") + ("?" + u.query if u.query else ""),
                headers={
                    "User-Agent": "LocalMiniGPT/1.0",
                    "Accept-Encoding": "identity",
                },
            )
            r = c.getresponse()
            if r.status in (301, 302, 303, 307, 308):
                url = urljoin(url, r.getheader("Location"))
                continue
            if r.status != 200 or r.headers.get_content_type() not in (
                "text/plain",
                "text/html",
            ):
                raise ValueError
            soup = BeautifulSoup(r.read(1500000), "html.parser")
            for x in soup(
                ["script", "style", "nav", "footer", "aside", "form", "noscript"]
            ):
                x.decompose()
            if wiki:
                parts = [" ".join(p.stripped_strings) for p in soup.find_all("p")]
                return " ".join(p for p in parts if len(p) > 90)[:1200]
            return " ".join((soup.article or soup.main or soup).stripped_strings)[:9000]
        finally:
            c.close()
    raise ValueError


def weather(city):
    city = city.strip(" .?!")
    if not city or len(city) > 75 or not re.fullmatch(r"[\w\s.'’-]+", city):
        return "Which city? Try /weather New Delhi."
    with httpx.Client(timeout=12, trust_env=False) as c:
        found = (
            c.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params=dict(name=city, count=1),
            )
            .raise_for_status()
            .json()
            .get("results")
        )
        if not found:
            return (
                "I couldn't locate that city. Try /weather followed by the city name."
            )
        place = found[0]
        data = (
            c.get(
                "https://api.open-meteo.com/v1/forecast",
                params=dict(
                    latitude=place["latitude"],
                    longitude=place["longitude"],
                    timezone="auto",
                    current="temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
                    daily="temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    forecast_days=2,
                ),
            )
            .raise_for_status()
            .json()
        )
    n = data["current"]
    d = data["daily"]
    lines = [
        f"**{place['name']}, {place['country']}** · {n['time'].replace('T', ' ')} local time",
        f"{n['temperature_2m']} °C · {n['relative_humidity_2m']}% humidity · Wind {n['wind_speed_10m']} km/h · Precipitation {n['precipitation']} mm",
    ]
    for i, label in enumerate(["Today", "Tomorrow"]):
        lines.append(
            f"{label} · {d['temperature_2m_min'][i]} to {d['temperature_2m_max'][i]} °C · Peak precipitation probability {d['precipitation_probability_max'][i]}%"
        )
    return "\n\n".join(
        lines + ["[Weather data by Open-Meteo](https://open-meteo.com/)"]
    )


def lookup(prompt, online, city):
    """Returns a direct response or (None, local context, attribution)."""
    q = prompt.strip()
    kind, _, arg = q.partition(" ")
    kind = kind.lower()
    pair = re.fullmatch(
        r"which (?:is|number is) (larger|bigger|greater|smaller|less)[, :] *(-?\d+(?:\.\d+)?) *(?:or|and|,) *(-?\d+(?:\.\d+)?)\??",
        q,
        re.I,
    )
    if pair:
        from decimal import Decimal

        a, b = map(Decimal, pair.groups()[1:])
        if a == b:
            return "They are equal.", "", ""
        return (
            str((min if pair[1].lower() in ("smaller", "less") else max)(a, b)),
            "",
            "",
        )
    mathq = re.sub(r"^(what is|calculate|solve|/calc)\s+", "", q, flags=re.I).rstrip(
        " ?="
    )
    if kind == "/calc" or (
        re.fullmatch(r"[\d\s.+*/%()^-]+", mathq)
        and re.search(r"[\d)]\s*[-+*/%^]", mathq)
    ):
        try:
            return calc(mathq), "", ""
        except Exception:
            return "I couldn't calculate that. Try /calc (12 + 3) * 4.", "", ""
    if kind not in ("/weather", "/news", "/search", "/wiki", "/read"):
        if weather_request(q):
            kind = "/weather"
            match = re.search(
                r"\b(?:in|for|at)\s+(.+?)(?:\s+(?:today|tomorrow|now|right now))?[?.!]*$",
                q,
                re.I,
            )
            arg = match[1] if match else city
        elif re.match(r"^(latest news|news about|today'?s news)\b", q, re.I):
            kind = "/news"
            arg = re.sub(
                r"^(latest news|news about|today'?s news)(?: about| on)?\s*",
                "",
                q,
                flags=re.I,
            )
        elif re.match(r"^search (?:the web for |for )?", q, re.I):
            kind = "/search"
            arg = re.sub(r"^search (?:the web for |for )?", "", q, flags=re.I)
        else:
            return None, "", ""
    if not online:
        return (
            "Online tools are off. Enable them in the sidebar to look this up.",
            "",
            "",
        )
    try:
        if kind == "/weather":
            return weather(arg or city), "", ""
        if not arg.strip() and kind != "/news":
            return f"Enter a subject after {kind}.", "", ""
        if kind == "/read":
            url = arg.split()[0]
            context = fetch(url)
            if not context:
                raise ValueError
            return None, context, "\n\nSource · " + url
        if kind == "/wiki":
            title = quote(arg.strip().replace(" ", "_"), safe="")
            url = "https://en.wikipedia.org/wiki/" + title
            result = fetch(url, True)
            if not result:
                raise ValueError
            return result + "\n\n[Wikipedia](" + url + ")", "", ""
        from ddgs import DDGS

        search = DDGS(timeout=10)
        news = kind == "/news"
        hits = (search.news if news else search.text)(
            arg[:240] or "world news",
            backend="duckduckgo" if news else "brave,yahoo,google",
            max_results=5,
        )
        items = []
        for h in hits:
            u = h.get("url") or h.get("href", "")
            if u.startswith("/go/"):
                u = "https://search.brave.com" + u
            if u.startswith("https://"):
                items.append(
                    f"**{h['title']}**  \n{h.get('date', '')[:10]} {h.get('body', '')[:320]}\n\n{u}"
                )
        if not items:
            raise ValueError
        return "\n\n---\n\n".join(items), "", ""
    except Exception:
        return (
            "The live lookup failed. Check the query or connection and try again. No live result was available.",
            "",
            "",
        )
