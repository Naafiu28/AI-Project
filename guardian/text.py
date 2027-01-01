"""Turns a message into features. web/js/text.js does exactly the same in JavaScript.

A feature is a small string such as "w:nobody likes" or "t:you>ugly". It is hashed
to a number, so the model needs no word list, and none of the insults it learned
from has to be printed in a file.
"""

from __future__ import annotations

import math
import re
import unicodedata

SIZE = 1 << 18

# Neutral words for who someone is, and for school. They say what a message is about.
# They never count as a sign of an attack, because in the training tweets nearly every
# message that mentions them was collected by searching for insults.
ABOUT = {
    "religion": """muslim muslims islam islamic christian christians christianity catholic hindu hindus hinduism jew jews jewish judaism
        buddhist buddhists sikh mosque church temple synagogue quran koran bible allah god jesus prophet religion religious faith pray prayer
        prayers hijab imam priest atheist atheists ramadan eid puja""",
    "ethnicity": """black blacks white whites asian asians african africans american americans indian indians pakistani bangladeshi bengali
        bangla chinese arab arabs mexican mexicans latino latina european nigerian english british race races racial racism racist ethnic
        ethnicity country countries immigrant immigrants foreigner foreigners refugee refugees skin colour color culture village villager
        palestinian israeli russian""",
    "gender": """woman women girl girls girlfriend female females feminist feminists feminism lady ladies man men boy boys boyfriend male males
        gay gays lesbian lesbians trans transgender bisexual queer gender sexist sexism sex wife husband mother father mom mum dad sister
        brother daughter son""",
    "school": """school schools highschool high class classes classroom teacher teachers student students university college exam exams homework
        teen teens teenager teenagers kid kids child children bully bullies bullied bullying bullys age old young older younger""",
}
TOPIC_OF = {word: topic for topic, words in ABOUT.items() for word in words.split()}
TOPICS = list(ABOUT)

SHORT = {"u": "you", "ur": "your", "r": "are", "ya": "you", "yall": "you", "youre": "you are", "im": "i am", "dont": "do not", "cant": "can not",
         "wont": "will not", "isnt": "is not", "arent": "are not", "didnt": "did not", "doesnt": "does not", "wasnt": "was not", "aint": "is not",
         "couldnt": "could not", "wouldnt": "would not", "shouldnt": "should not", "gonna": "going to", "wanna": "want to", "cannot": "can not",
         "ppl": "people", "pls": "please", "plz": "please", "thx": "thanks", "stfu": "shut up", "gtfo": "get out", "nobodys": "nobody", "noone": "nobody"}
ENDINGS = (("n't", " not"), ("'re", " are"), ("'ve", " have"), ("'ll", " will"), ("'d", " would"), ("'m", " am"), ("'s", ""))
WHO = {"i": "me", "me": "me", "my": "me", "myself": "me", "we": "me", "our": "me", "us": "me", "you": "you", "your": "you", "yours": "you",
       "yourself": "you", "he": "they", "she": "they", "they": "they", "him": "they", "her": "they", "them": "they", "his": "they", "their": "they",
       "it": "it", "this": "it", "that": "it"}
NOT = {"not", "never", "no", "nobody", "without", "nor", "neither"}
# Small words say nothing alone. They only count together with their neighbours.
SMALL = set("""a an the and or but if so as at by for from in into of on off to up out over with about after before again then than there here when
    where why how what which who whom this that these those it its i me my myself we us our you your yours yourself he him his she her hers they
    them their is am are was were be been being do does did have has had can could will would shall should may might must just also too very all
    any some more most such only own same other each both few lot one two im ill get got go going went say says said know think see look make
    made want like now today really even still back way much many because while through lol haha yes yeah ok okay rt via amp
    not never no nor""".split())
LOOKALIKE = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "*": "", "’": "'", "‘": "'", "`": "'"})

URL = re.compile(r"(?:https?://|www\.)\S+")
NAME = re.compile(r"(?<![\w.])@\w+")
WORD = re.compile(r"[a-z0-9@$!*'’‘`]*[a-z][a-z0-9@$!*'’‘`]*")
PAUSE = re.compile(r"[.,;:?!\n]")
STRETCHED = re.compile(r"(.)\1{2,}")


def unstretched(word: str) -> str:
    """"stupiiiid" is "stupid" and "gooood" is "good": a letter that comes three times or more
    is written once, or twice in the places where English often doubles it."""
    def short(found: re.Match) -> str:
        letter, at = found.group(1), found.start()
        twice = (letter in "eo" and found.end() < len(word)) or (letter == "l" and at > 0 and word[at - 1] in "aeiu")
        return letter * (2 if twice else 1)
    return STRETCHED.sub(short, word)


def words_of(text: str) -> list[dict]:
    """Every word with its place in the text, its plain form, and what came before it."""
    low = unicodedata.normalize("NFKC", text).lower()
    if len(low) != len(text):  # rare letters that change length would move the places
        low = text.lower() if len(text.lower()) == len(text) else low
    blank = lambda found: " " * len(found.group())  # noqa: E731
    low = NAME.sub(blank, URL.sub(blank, low))
    words, who, denied, last_end = [], "", 0, 0
    for found in WORD.finditer(low):
        raw, start, end = found.group(), found.start(), found.end()
        while raw and raw[-1] in "!*'’‘`":
            raw, end = raw[:-1], end - 1
        if not raw:
            continue
        if PAUSE.search(low, last_end, start):
            denied = 0
        last_end = end
        plain = raw.translate(LOOKALIKE) if any(c.isalpha() for c in raw) else raw
        plain = unstretched(plain)
        for ending, full in ENDINGS:
            if plain.endswith(ending):
                plain = plain[:-len(ending)] + full
                break
        plain = plain.replace("'", "")
        plain = {"ca not": "can not", "wo not": "will not", "sha not": "shall not"}.get(plain, plain)
        for word in SHORT.get(plain, plain).split():
            words.append({"word": word, "start": start, "end": end, "who": who, "denied": denied > 0})
            denied = 4 if word in NOT else max(0, denied - 1)
            who = WHO.get(word, who)
    return words


def fnv(text: str) -> int:
    """FNV-1a, 32 bits. Short, and the same in every language."""
    value = 0x811C9DC5
    for byte in text.encode():
        value = (value ^ byte) * 0x01000193 & 0xFFFFFFFF
    return value


def features(text: str) -> tuple[dict[int, float], dict[int, list[int]], list[dict]]:
    """Feature number -> value, feature number -> the words it came from, and the words."""
    words = words_of(text)
    plain = [f"<{TOPIC_OF[w['word']]}>" if w["word"] in TOPIC_OF else w["word"] for w in words]
    found: dict[int, list] = {}

    def add(name: str, places: list[int]) -> None:
        index = fnv(name) & (SIZE - 1)
        entry = found.setdefault(index, [0, name[0], []])
        entry[0] += 1
        entry[2] += places

    for i, word in enumerate(words):
        mark = "not " if word["denied"] else ""
        topic = plain[i].startswith("<")
        if not topic and plain[i] not in SMALL:
            add(f"w:{mark}{plain[i]}", [i])
            if word["who"]:
                add(f"t:{word['who']}>{mark}{plain[i]}", [i])
            if len(plain[i]) > 3:
                shape = f"_{plain[i]}_"
                for size in (3, 4, 5):
                    for at in range(len(shape) - size + 1):
                        add(f"c:{mark}{shape[at:at + size]}", [i])
        if i and not (topic and plain[i - 1].startswith("<")):
            add(f"w:{plain[i - 1]} {plain[i]}", [i - 1, i])
        if i > 1 and not topic and not plain[i - 2].startswith("<") and not plain[i - 1].startswith("<"):
            add(f"w:{plain[i - 2]} {plain[i - 1]} {plain[i]}", [i - 2, i - 1, i])

    # Words and letter groups are scaled apart, so long words don't drown short ones
    values, places = {}, {}
    for kinds, share in (("wt", 1.0), ("c", 0.6)):
        group = {k: 1 + math.log(e[0]) for k, e in found.items() if e[1] in kinds}
        size = math.sqrt(sum(v * v for v in group.values()))
        for k, v in group.items():
            values[k] = share * v / size
            places[k] = found[k][2]
    return values, places, words


# What a message is about ----------------------------------------------------------

ABOUT_SIZE = 1 << 15


def about_features(text: str) -> dict[int, float]:
    """Only which words occur. This is where the words for religion, school and so on count."""
    names = {f"a:{w['word']}" for w in words_of(text)} | {f"a:<{TOPIC_OF[w['word']]}>" for w in words_of(text) if w["word"] in TOPIC_OF}
    indexes = {fnv(name) & (ABOUT_SIZE - 1) for name in names}
    return {index: 1 / math.sqrt(len(indexes)) for index in indexes}


# Which words the model has met ------------------------------------------------------

MET_BITS = 1 << 18


def met_bits(word: str) -> list[int]:
    """Four places in a table of bits. If all four are set, the word was (almost certainly)
    in the training data. The table can't be turned back into a list of words."""
    return [fnv(f"{i}:{word}") & (MET_BITS - 1) for i in range(4)]
