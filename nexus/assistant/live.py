"""Public lookups. Never receives model context or stored notes."""

import re
import httpx
from datetime import datetime, timezone
from urllib.parse import urlsplit, quote
from concurrent.futures import ThreadPoolExecutor
import unicodedata


def get(url, **params):
    return (
        httpx.get(
            url,
            params=params,
            headers={"User-Agent": "Mozilla/5.0"},
            trust_env=False,
            timeout=10,
        )
        .raise_for_status()
        .json()
    )


def stock(symbol):
    symbol = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.-]{0,18}", symbol):
        return (
            "Enter the exchange ticker, for example /stock RELIANCE.NS or /stock MSFT."
        )
    data = get(
        "https://query1.finance.yahoo.com/v8/finance/chart/" + quote(symbol),
        interval="1d",
        range="5d",
    )["chart"]["result"][0]["meta"]
    stamp = datetime.fromtimestamp(data["regularMarketTime"], timezone.utc).strftime(
        "%d %b %Y %H:%M UTC"
    )
    return f"**{data['symbol']} · {data['regularMarketPrice']:,.2f} {data['currency']}**\n\nLast reported {stamp}. May be delayed.\n\n[Yahoo Finance](https://finance.yahoo.com/quote/{quote(symbol)}/)"


def crypto(name):
    coin = {
        "btc": "bitcoin",
        "eth": "ethereum",
        "sol": "solana",
        "doge": "dogecoin",
    }.get(name.lower(), name.lower())
    if not re.fullmatch("[a-z0-9-]{2,42}", coin):
        return "Use a coin ID, for example /crypto bitcoin."
    data = get(
        "https://api.coingecko.com/api/v3/simple/price",
        ids=coin,
        vs_currencies="usd,inr",
        include_last_updated_at="true",
    )[coin]
    stamp = datetime.fromtimestamp(data["last_updated_at"], timezone.utc).strftime(
        "%d %b %Y %H:%M UTC"
    )
    return f"**{coin.title()} · USD {data['usd']:,} · INR {data['inr']:,}**\n\nLast reported {stamp}. May be delayed.\n\n[CoinGecko](https://www.coingecko.com/en/coins/{coin})"


leagues = {
    "ipl": "cricket/8048",
    "nba": "basketball/nba",
    "nfl": "football/nfl",
    "epl": "soccer/eng.1",
    "premier league": "soccer/eng.1",
    "mlb": "baseball/mlb",
    "nhl": "hockey/nhl",
}


def scores(league):
    if league not in leagues:
        return "Choose a league with /scores IPL, EPL, NBA, NFL, MLB or NHL."
    path = leagues[league]
    data = get("https://site.api.espn.com/apis/site/v2/sports/" + path + "/scoreboard")
    lines = []
    for event in data.get("events", [])[:8]:
        if not event.get("competitions"):
            continue
        comp = event["competitions"][0]
        status = comp["status"]["type"]
        teams = []
        for side in comp["competitors"]:
            points = side.get("score", "") if status.get("state") != "pre" else ""
            teams.append((side["team"]["displayName"] + " " + str(points)).strip())
        lines.append(
            " vs ".join(teams)
            + " · "
            + status.get("shortDetail", status["description"])
            + " · "
            + event["date"][:10]
        )
    return "\n\n".join(
        [f"**{league.upper()} · ESPN scoreboard**"]
        + (lines or ["No events returned for this scoreboard."])
        + [f"[ESPN](https://www.espn.com/{path.split('/')[0]}/scoreboard)"]
    )


def web(query, news):
    from ddgs import DDGS

    def run(backend):
        try:
            dd = DDGS(timeout=8)
            return (dd.news if news else dd.text)(query, backend=backend, max_results=6)
        except Exception:
            return []

    with ThreadPoolExecutor(3) as pool:
        groups = list(
            pool.map(
                run,
                ["duckduckgo", "bing", "yahoo"]
                if news
                else ["google", "yahoo", "brave"],
            )
        )
    sources = []
    context = []
    domains = set()
    for h in sorted(
        [r for group in groups for r in group], key=lambda r: not bool(r.get("date"))
    ):
        u = h.get("url") or h.get("href", "")
        if u.startswith("/go/"):
            u = "https://search.brave.com" + u
        domain = (urlsplit(u).hostname or "").removeprefix("www.")
        if (
            not u.startswith("https://")
            or not domain
            or domain in domains
            or re.search(r"[\s<>]", u)
        ):
            continue
        title = re.sub(r"[\[\]*\n]", " ", h.get("title", ""))[:130]
        body = " ".join((h.get("body") or "").split())[:380]
        if not title or not body:
            continue
        domains.add(domain)
        n = len(domains)
        date = (h.get("date") or "")[:10]
        context.append(f"[{n}] {domain} {date} {title} — {body}")
        sources.append(f"{n}. [{title}](<{u}>) · {domain} {date}")
        if n == 4:
            break
    if not sources:
        raise ValueError("No usable results")
    return (
        None,
        "Search excerpts\n" + "\n".join(context),
        "\n\n**Sources**\n\n" + "\n".join(sources),
    )


def route(q, online):
    text = " ".join(q.strip().split())
    cmd, _, arg = text.partition(" ")
    cmd = cmd.lower()
    if cmd not in ("/verify", "/search", "/news", "/scores", "/stock", "/crypto"):
        if text.startswith("/") or re.search(
            r"\b(weather|mausam|forecast|rain|temperature)\b", text, re.I
        ):
            return None
        match = re.search(r"\b(ipl|epl|nba|nfl|mlb|nhl|premier league)\b", text, re.I)
        if match and re.search(
            r"\b(scores?|scoreboard|matches|results|games)\b", text, re.I
        ):
            cmd, arg = "/scores", match[1].lower()
        elif re.search(
            r"\b(bitcoin|btc|ethereum|eth|solana|dogecoin)\b", text, re.I
        ) and re.search(r"\b(price|rate|worth|quote)\b", text, re.I):
            cmd, arg = (
                "/crypto",
                re.search(
                    r"\b(bitcoin|btc|ethereum|eth|solana|dogecoin)\b", text, re.I
                )[1],
            )
        elif m := re.fullmatch(
            r"(?:what is |show |get )?(?:the |current )?(?:stock price (?:of |for )?|share price (?:of |for )?)([A-Za-z0-9.-]+)\??",
            text,
            re.I,
        ):
            cmd, arg = "/stock", m[1]
        elif m := re.fullmatch(
            r"([A-Z][A-Z0-9.-]*) (?:stock|share) price(?: today)?\??", text
        ):
            cmd, arg = "/stock", m[1]
        elif m := re.match(r"^search (?:the web for |for )?(.+)", text, re.I):
            cmd, arg = "/search", m[1]
        elif re.search(
            r"\b(news|headlines|breaking stories|ताज़ा खबर)\b", text, re.I
        ) and not re.search(r"\b(write|explain|define|fake|meaning)\b", text, re.I):
            cmd, arg = "/news", text
        elif re.search(
            r"\b(latest|current events|live score|who won today|trending|current price|current president|current prime minister|recent updates|आज की खबर)\b",
            text,
            re.I,
        ):
            cmd, arg = "/search", text
        else:
            return None
        if cmd in ("/news", "/search") and (
            len(text) > 180
            or re.search(
                r"@|https?://|\d{7,}|\b(my|our|private|password|secret|document|email|address|account|chat|file|api key)\b",
                text,
                re.I,
            )
        ):
            return (
                "Please enter a public search query with /search and leave out personal details.",
                "",
                "",
            )
    if not online:
        return (
            "Online tools are off. Enable them in the sidebar to look this up.",
            "",
            "",
        )
    try:
        if cmd == "/scores":
            return scores(arg.lower()), "", ""
        if cmd == "/stock":
            return stock(arg), "", ""
        if cmd == "/crypto":
            return crypto(arg), "", ""
        if not arg and cmd == "/search":
            return "What should I search for? Try /search solar cells.", "", ""
        if cmd == "/verify":
            if not arg:
                return "Enter a public claim after /verify.", "", ""
            _, context, links = web(arg[:240], False)
            if len(context.splitlines()) < 3:
                return (
                    "Insufficient evidence. Fewer than two sources returned." + links,
                    "",
                    "",
                )
            return (
                None,
                context,
                links
                + "\n\n*Snippet comparison only. Different sites can repeat the same source.*",
            )
        return web(arg[:240] or "world news", cmd == "/news")
    except Exception:
        return (
            "I couldn't verify a live result. Check the name or ticker and try again.",
            "",
            "",
        )
