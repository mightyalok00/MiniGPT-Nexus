"""Extra exact-answer checks. No external APIs, dynamic facts or training data."""


def extra_cases():
    groups = {
        "math": [
            ("17 times 14", "238"),
            ("9 squared minus 13", "68"),
            ("35 percent of 180", "63"),
            ("144 divided by 12", "12"),
            ("The sum of integers 1 through 10", "55"),
            ("The next prime after 29", "31"),
            ("The smallest common multiple of 8 and 12", "24"),
            ("A quarter of 84", "21"),
        ],
        "logic": [
            ("All jars are blue. This jar is red only. Is that consistent?", "no"),
            ("Is every rectangle a square?", "no"),
            ("Can a triangle have two right angles in Euclidean geometry?", "no"),
            ("Is 101 a prime?", "yes"),
            ("If tomorrow is Friday, what day is today?", "Thursday"),
            ("What comes next in 2, 6, 18, 54 if each step triples?", "162"),
            ("Ben is older than Ana. Ana is older than Kim. Who is youngest?", "Kim"),
            ("How many sides does a regular octagon have? Use a digit.", "8"),
        ],
        "python": [
            ("What is the value of len('nexus') in Python?", "5"),
            ("What does 17 % 5 evaluate to in Python?", "2"),
            ("Python keyword for defining a function?", "def"),
            ("What does 'chat'.upper() return? Omit quotes.", "CHAT"),
            ("What Python type is (4,)?", "tuple"),
            ("In Python, what is bool([])?", "False"),
            ("Which Python keyword exits the innermost loop?", "break"),
            ("What is 2 ** 6 in Python?", "64"),
        ],
        "language": [
            ("Write the English word for किताब.", "book"),
            ("Write the English word for दूध.", "milk"),
            ("Translate Monday into Hindi using Devanagari.", "सोमवार"),
            ("Translate red into Hindi using Devanagari.", "लाल"),
            (
                "Hinglish mein 'kal' can mean yesterday or tomorrow. In 'kal jaunga', which one? Answer in English.",
                "tomorrow",
            ),
            ("What is the English plural of mouse, the animal?", "mice"),
            ("Give the opposite of narrow in English.", "wide"),
            ("Translate नमक into English.", "salt"),
        ],
        "facts": [
            ("What is the capital of Peru?", "Lima"),
            ("Which planet is closest to the Sun?", "Mercury"),
            ("What is the chemical symbol of iron?", "Fe"),
            (
                "What gas do plants take in for photosynthesis? Use the chemical formula.",
                "CO2",
            ),
            ("How many continents are in the seven-continent model? Use a digit.", "7"),
            ("What is the largest ocean? Omit the word Ocean.", "Pacific"),
            ("What is the capital of Portugal?", "Lisbon"),
            ("Which element has atomic number 1?", "Hydrogen"),
        ],
    }
    for group, items in groups.items():
        for prompt, expected in items:
            yield (
                group,
                prompt
                + (
                    ". Answer with a number."
                    if group == "math"
                    else " Give just the answer."
                ),
                expected,
            )
