"""Local application safeguards. No network access."""

import re

OFFLINE = "I'm offline and can't check live weather or forecasts. Please check a local weather app for current conditions."
UNCERTAIN = (
    "I couldn't produce a reliable answer. Try a shorter question or start a new chat."
)


def weather_request(text):
    q = " ".join(text.casefold().replace("’", "'").split()).strip(" ?!.")
    if re.search(
        r"\b(explain|define|definition|meaning|difference|how does|how do|why does|what causes|write|translate|poem|story)\b",
        q,
    ):
        return False
    if q in {
        "what is weather",
        "what is the weather cycle",
        "what is a weather forecast",
        "what is a forecast",
    }:
        return False
    time = re.search(
        r"\b(today'?s?|now|tomorrow|outside|tonight|currently|current|will it|is it|local|right now|this week)\b",
        q,
    )
    return bool(
        re.search(r"\b(weather|weather forecast|mausam|mosam)\b", q)
        or re.search(
            r"\b(forecast|rain(?:ing)?|snow(?:ing)?|temperature|hot|cold|sunny|windy|humidity)\b",
            q,
        )
        and time
    )


def unreliable(answer):
    words = answer.casefold().split()
    if not words or re.search(r"(.)\1{6,}", answer):
        return True
    for n in range(1, min(16, len(words) // 3) + 1):
        for i in range(len(words) - 3 * n + 1):
            if words[i : i + n] * 3 == words[i : i + 3 * n]:
                return True
    return False


def number_only(prompt):
    import re

    return bool(
        re.search(
            r"\b(?:answer with (?:a |one )?number|(?:one )?number only|only (?:the |a )?number|give just the number)\b",
            prompt,
            re.I,
        )
    )


def final_number(answer):
    """Use a standalone final value, never a digit embedded in an explanation."""
    import re

    lines = answer.strip().splitlines()
    if not lines:
        return answer
    match = re.fullmatch(
        r"(?:final answer\s*:\s*|answer\s*:\s*)?(?:\*\*)?([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\*\*)?[.!]?",
        lines[-1].strip(),
        re.I,
    )
    if match:
        return match[1]
    expr, sep, value = lines[-1].partition("=")
    if sep and re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value.strip()):
        from decimal import Decimal
        from nexus.assistant.lookups import calc

        try:
            if Decimal(
                calc(expr.strip().replace("×", "*").replace("÷", "/"))
            ) == Decimal(value.strip()):
                return value.strip()
        except (SyntaxError, ValueError, ArithmeticError, TypeError):
            pass
    return answer
