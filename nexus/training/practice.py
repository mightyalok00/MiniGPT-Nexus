"""Locally authored practice examples, independent of evaluation prompts."""


def practice():
    rows = []
    for n in (4, 7, 8, 11, 13, 16, 19, 24):
        rows.extend(
            [
                (
                    f"There are {n} cartons of 6 apples. Sell 5 apples. How many remain? Answer with a number.",
                    str(n * 6 - 5),
                ),
                (
                    f"{n} rows of 9 chairs, with 4 empty chairs. How many people are seated if all other chairs are occupied? Number only.",
                    str(n * 9 - 4),
                ),
                (
                    f"एक कॉपी की कीमत {n} रुपये है। तीन कॉपियों का कुल मूल्य कितना है?",
                    f"तीन कॉपियों का कुल मूल्य {n * 3} रुपये है।",
                ),
                (
                    f"Ek item {n} rupees ka hai. 5 ka total kya hai?",
                    f"5 items ka total {n * 5} rupees hai.",
                ),
            ]
        )
    rows += [
        ("रुपये का एकवचन लिखें।", "रुपया"),
        ("एक रुपये के सिक्के पर राशि शब्दों में कैसे लिखेंगे?", "एक रुपया"),
        ("What does INR stand for? Respond in Hindi.", "भारतीय रुपया"),
        ("नेपाल की मुद्रा का नाम बताइए।", "नेपाली रुपया"),
        (
            "How much cash is in my wallet?",
            "I can't see inside your wallet. If you list the notes and coins, I can add them up.",
        ),
        ("Where am I right now?", "I don't have your current location."),
        (
            "Python expression to sort vals without changing the original. Code only.",
            "sorted(vals)",
        ),
        ("Python expression to get the maximum of values. Code only.", "max(values)"),
    ]
    return rows
