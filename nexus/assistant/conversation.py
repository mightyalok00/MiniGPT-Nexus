"""Thread-scoped intent resolution. Private document and history queries bypass this module."""

from datetime import datetime
from decimal import Decimal, localcontext
from functools import lru_cache
import re
import unicodedata
from nexus.assistant.lookups import lookup, weather_request

ASK = "Which city should I check? You can reply with just the city name, like Jaipur."
NUM = r"[+-]?(?:\d{1,24}(?:\.\d{1,16})?|\.\d{1,16})"
YES = {
    "yes",
    "y",
    "yep",
    "yeah",
    "ok",
    "okay",
    "sure",
    "please",
    "go ahead",
    "yes please",
    "do it",
    "try again",
    "retry",
    "enabled",
    "now",
    "here",
    "my location",
    "my city",
    "today",
    "tomorrow",
    "haan",
    "ha",
}
NO = {"no", "nope", "cancel", "stop", "never mind", "nevermind", "forget it"}


def norm(s):
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", s.casefold())
        if not unicodedata.combining(c)
    )


@lru_cache(maxsize=1)
def cities():
    from geonamescache import GeonamesCache

    result = set()
    for row in GeonamesCache().get_cities().values():
        result.add(norm(row["name"]))
        result.update(norm(a) for a in row["alternatenames"] if len(a) > 3)
    return result


def city_name(s):
    s = re.sub(
        r"^(?:what about|how about|and|my city is|i am in|i'm in|i live in|in|for|at|city is)\s+",
        "",
        s.strip(" .?!/"),
        flags=re.I,
    )
    s = re.sub(
        r"\s+(?:today|tomorrow|right now|now|please|tonight)$", "", s, flags=re.I
    )
    if (
        len(s) < 2
        or len(s) > 60
        or s.casefold() in YES | NO
        or not re.fullmatch(r"[^\W\d_][\w .’'-]*", s)
    ):
        return ""
    return s if norm(s) in cities() else ""


def number(v):
    return format(v.normalize(), "f") if v else "0"


def arithmetic(q, last):
    q = (
        re.sub(r"^(?:what is|what's|calculate|solve|how much is|find)\s+", "", q)
        .replace("×", "*")
        .replace("÷", "/")
    )
    q = re.sub(r"(?<=\d)\s*(?:times|multiplied by|x)\s*(?=[\d(])", "*", q)
    for word, symbol in [("plus", "+"), ("minus", "-"), ("divided by", "/")]:
        q = q.replace(" " + word + " ", symbol)
    with localcontext() as ctx:
        ctx.prec = 60
        p = re.fullmatch(rf"({NUM})\s*(?:%|percent)\s+of\s+({NUM})", q)
        if p:
            return number(Decimal(p[1]) * Decimal(p[2]) / 100)
        p = re.fullmatch(
            rf"(increase|decrease)\s+({NUM})\s+by\s+({NUM})\s*(?:%|percent)", q
        )
        if p:
            return number(
                Decimal(p[2])
                * (1 + Decimal(p[3]) * (1 if p[1] == "increase" else -1) / 100)
            )
        if re.fullmatch(NUM, last):
            p = re.fullmatch(
                rf"(?:now |then )?(add|subtract|multiply|divide|plus|minus|times|divided by)\s+(?:(?:that|it|the result)\s+)?(?:by\s+)?({NUM})(?:\s+(?:to|from) (?:that|it))?",
                q,
            )
            if p:
                op = {
                    "add": "+",
                    "subtract": "-",
                    "multiply": "*",
                    "divide": "/",
                    "plus": "+",
                    "minus": "-",
                    "times": "*",
                    "divided by": "/",
                }[p[1]]
                q = last + op + p[2]
            elif q in {"double it", "double that", "half of that", "halve it"}:
                q = last + ("*2" if q.startswith("double") else "/2")
        if re.fullmatch(r"[\d\s.+*/%()^-]+", q) and re.search(r"[\d)]\s*[-+*/%^]", q):
            return lookup("/calc " + q, False, "")[0]
    return None


def resolve(prompt, online, default_city, rows, city):
    """Return response, context, attribution, and a newly confirmed weather city."""
    q = " ".join(prompt.lower().replace("’", "'").strip(" .?!").split())
    prev, last = rows[0] if rows else ("", "")

    def direct(text):
        return text, "", "", ""

    if q in {
        "what time is it",
        "current time",
        "time now",
        "today's date",
        "todays date",
        "what is today's date",
        "what day is it",
        "date and time",
        "what is the date today",
    }:
        return direct(
            datetime.now()
            .astimezone()
            .strftime("%A, %d %B %Y · %I:%M %p %Z (computer time)")
        )
    if len(q) < 160:
        answer = arithmetic(q, last)
        if answer is not None:
            return direct(answer)

    pending = last.startswith(
        ("Which city?", "Which city should I check", "I couldn't locate that city")
    ) or (
        last.startswith("Online tools are off")
        and (weather_request(prev) or prev.lower().startswith("/weather"))
    )
    recent = last.endswith("[Weather data by Open-Meteo](https://open-meteo.com/)")
    if (pending or recent) and q in NO:
        return direct("Okay, I'll skip the weather lookup.")
    if q.startswith("/weather"):
        target = prompt.strip()[8:].strip(" /")
    elif q.startswith("/"):
        return (*lookup(prompt, online, default_city), "")
    elif weather_request(q) or re.fullmatch(
        r"(?:temperature|forecast|rain|humidity)(?: in .+)?", q
    ):
        match = re.search(
            r"\b(?:in|for|at|of)\s+(.+?)(?:\s+(?:today|tomorrow|now|right now|please|tonight))?$",
            q,
        )
        target = match[1] if match else ""
        if target and not city_name(target) and target not in YES:
            return direct(
                ASK + " For smaller places try /weather followed by the city name."
            )
        if not target:
            short = re.sub(
                r"\b(?:today'?s?|tomorrow|weather|temperature|forecast|now|mausam|ka|please)\b",
                " ",
                q,
            )
            target = city_name(" ".join(short.split()))
            if (
                not target
                and re.match(r"^(?:weather|temperature|forecast) ", q)
                and short.strip()
                and short.strip() not in YES
            ):
                return direct(ASK)
    elif pending or recent:
        if pending and q in YES:
            target = ""
        elif recent and re.fullmatch(
            r"(?:(?:and|what about|how about) )?(?:today|tomorrow|tonight|now|rain|wind|humidity|temperature)",
            q,
        ):
            target = city
        else:
            target = city_name(q)
            if not target:
                if (
                    pending
                    and len(q.split()) <= 2
                    and not re.search(r"\d|hello|hi\b|thanks", q)
                ):
                    return direct(ASK)
                return (*lookup(prompt, online, default_city), "")
    else:
        return (*lookup(prompt, online, default_city), "")
    if not online:
        return direct(
            "Online tools are off. Enable them in the sidebar to look this up."
        )
    if target.casefold() in YES:
        target = ""
    target = target or default_city.strip() or city
    if not target:
        return direct(ASK)
    answer, context, source = lookup("/weather " + target, True, "")
    success = answer.endswith("[Weather data by Open-Meteo](https://open-meteo.com/)")
    return answer, context, source, target if success else ""
