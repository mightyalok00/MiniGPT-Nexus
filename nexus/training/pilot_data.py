from pathlib import Path
import json
import random

root = Path("data/phase6c")


def pairs():
    rows = list(
        map(
            json.loads,
            (root / "databricks-dolly-15k.jsonl")
            .read_text(encoding="utf8")
            .splitlines(),
        )
    )

    def dolly(ids):
        return [(rows[i]["instruction"], rows[i]["response"]) for i in ids]

    train = dolly(
        [
            4110,
            1230,
            4067,
            6661,
            4268,
            948,
            3974,
            5859,
            11804,
            9963,
            10647,
            6062,
            6222,
            1676,
            10915,
            14090,
        ]
    )
    train.extend(
        [
            ("How much is 8 times 13? Number only.", "104"),
            (
                "Two groups of 15 students leave 4 behind. How many travel? Answer with a number.",
                "26",
            ),
            ("Is 0.45 greater than 0.5? Answer yes or no.", "No"),
            (
                "I paid 240 for 6 notebooks. What did one cost?",
                "Each cost 40 because 240 divided by 6 is 40.",
            ),
            (
                "Python expression for the last item of a list called xs. Only code.",
                "xs[-1]",
            ),
            (
                "How do I fix a Python KeyError for an optional key?",
                "Use data.get('key', default) to supply a fallback when the key is missing.",
            ),
            (
                "Show a Python function that doubles a number and a test.",
                "def double(n):\n    return 2 * n\n\nassert double(4) == 8",
            ),
            (
                "What is my current room temperature?",
                "I don't have access to a room sensor. Do you have a thermometer reading?",
            ),
            (
                "Will it rain today?",
                "Which city should I check? I need a current forecast to answer.",
            ),
            (
                "I wrote 4 times 9 equals 35. Check it.",
                "4 times 9 equals 36. Your answer is one too low.",
            ),
            ("भारत की राजधानी क्या है?", "भारत की राजधानी नई दिल्ली है।"),
            ("सात और पाँच का योग कितना है?", "सात और पाँच का योग 12 है।"),
            (
                "Mujhe simple words mein RAM samjhao.",
                "RAM computer ki temporary memory hai. Isme chal rahe apps ka data rehta hai.",
            ),
            (
                "Python mein list ki length kaise milegi?",
                "List ki length ke liye len(items) use karo.",
            ),
            ("Thanks for helping!", "You're welcome!"),
            (
                "Summarize in three words: The heavy rain has stopped.",
                "Heavy rain stopped.",
            ),
        ]
    )
    valid = dolly([859, 2548, 12553, 5878]) + [
        (
            "Three packs contain 7 stickers each. Give away 2. Answer with a number.",
            "19",
        ),
        ("Python expression for the first item of values. Only code.", "values[0]"),
        ("दस और छह का योग कितना है?", "दस और छह का योग 16 है।"),
        (
            "Can you tell me my exact phone battery level?",
            "I don't have access to your phone's battery level.",
        ),
    ]
    random.Random(42).shuffle(train)
    return train, valid
