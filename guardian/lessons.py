"""Sentences we made up to teach what the tweets can't.

The tweets have few calm messages that mention a religion, a country or school, and
few plain insults between two people. These frames and word lists fill both gaps.
data/checks.csv was written separately. It is never used for training, and lessons
that come close to one of its sentences are left out.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Iterable

from guardian.text import words_of

PEOPLE = """muslim christian hindu jewish buddhist black white asian african indian bangladeshi pakistani chinese arab mexican gay lesbian trans
    catholic bengali american english""".split()
GROUPS = """muslims christians hindus jews buddhists asians africans indians women girls boys men teenagers students immigrants kids teachers
    bangladeshis atheists feminists refugees""".split()
PLACES = "mosque church temple school college university classroom village country".split()
GOOD = """smart kind brave funny clever strong helpful beautiful great talented honest patient calm generous wise lovely sweet fantastic cool
    friendly thoughtful creative gentle careful brilliant good nice special important welcome right""".split()
NEUTRAL = """tired busy late early quiet ready hungry here home sick new ready tall awake outside next nervous free sure curious excited happy
    worried sad angry bored lost""".split()
BAD = """stupid dumb ugly pathetic useless annoying disgusting fat lazy gross weird boring fake crazy awful horrible terrible ignorant
    brainless hopeless hideous filthy nasty creepy rude selfish miserable ridiculous embarrassing evil insane clueless""".split()
NAMES = """idiot moron loser clown fool freak liar coward pig rat failure joke disgrace creep dummy jerk weirdo snake nobody monster
    imbecile dimwit brat cheat donkey troll psycho parasite""".split()
THINGS = """movie phone game food bus weather song book laptop lecture traffic homework coffee exam shoe match update website chair soup bill
    printer queue code meeting show episode""".split()
FRIENDS = "friend neighbour teacher cousin doctor boss aunt teammate roommate classmate uncle colleague coach".split()
DO = """read walk cook study play travel sing dance paint work swim run teach learn""".split()

CALM = {
    "being": ["i am {P}", "i am a {P} student", "my {F} is {P}", "my {F} is {P} and very {G}", "she is {P} and i love her", "he is a {P} man from sylhet",
              "we are a {P} family", "being {P} is part of who i am", "proud to be {P}", "a {P} {F} helped me today", "the {P} community cooked for everyone",
              "{g} can {D} too", "{g} deserve respect", "many {g} live in my street", "the {g} were very {G} to us", "two {g} sat next to me on the train",
              "i learned a lot from {g}", "more {g} should run for office", "there is a new film about {g}", "the festival for {g} starts on sunday"],
    "places": ["the {L} is open today", "our {L} is next to the station", "i go to the {L} every week", "the {L} needs a new roof", "they met at the {L}",
               "my {L} has a football team", "{L} was fun today", "i loved my time at {L}", "the {L} gave everyone lunch"],
    "about bullying": ["i was bullied at {L}", "they bullied my {F} at {L}", "he used to get bullied for being {P}", "stop bullying {g}", "bullying {g} is wrong",
                       "my {F} told us about the bullies at {L}", "a girl who was bullied wrote this book", "we should talk about bullying at {L}",
                       "someone called my {F} {B}", "he called me {B} and i cried", "they said i was {B}", "it hurts when people call you {B}",
                       "never call anyone an {N}", "if someone calls you a {N} tell a teacher", "my bullies said i was a {N}"],
    "not bad": ["you are not {B}", "you are not a {N}", "nobody thinks you are {B}", "she is not {B}", "do not believe you are {B}", "i do not hate you",
                "we do not hate you", "you are never {B} to me", "you were not {B} at all", "no you are not a {N}", "i never called you {B}", "they are not {B} people"],
    "kind": ["you are {G}", "you are so {G}", "you are such a {G} person", "you look {G} today", "your {T} is {G}", "everyone likes you", "everybody wants you here",
             "we all miss you", "nobody does it better than you", "nobody is as {G} as you", "i like you", "i am proud of you", "thank you for being {G}",
             "you should come with us", "we want you in our team", "come to the party everyone asked for you", "you will always have friends here",
             "your parents must be so proud of you", "you deserve a break", "please stay you belong with us", "i will help you after class", "wait for me after class"],
    "ordinary": ["i am {X}", "are you {X}", "you are {X} today", "is your {F} {X}", "my {F} is {X}", "the {T} is {X}", "where is your {T}", "send me the {T}",
                 "i know where you live i will pick you up", "see you at the {L}", "do you want to {D} tomorrow", "i will call you later", "you forgot your {T}",
                 "please stop calling me after ten", "i think you are wrong about the {T}", "i do not agree with you", "your {T} needs work", "i was angry with you yesterday",
                 "leave the {T} on the table", "please leave the {L} by nine", "can you turn down the music", "the group has a new {T}", "did you eat already",
                 "my {F} is in hospital", "i feel {B}", "i am so {B} sometimes", "i feel like a {N} today", "i look {B} in this photo"],
    "things": ["this {T} is {B}", "the {T} was {B}", "what a {B} {T}", "i hate this {T}", "this {T} is killing me", "the {T} is dead", "my {T} is trash",
               "that {T} was garbage", "such a {B} day", "i hate waiting for the {T}", "the {T} makes me sick", "nobody likes this {T}", "shut up that {T} is amazing",
               "stupid {T} it broke again", "the worst {T} ever", "kill the {T} and restart it", "i could die for that {T}"],
}
CRUEL = {
    "you are": ["you are {B}", "you are so {B}", "you are a {N}", "you are such a {N}", "you {N}", "you {B} {N}", "what a {B} {N} you are", "you look {B}", "you look like a {N}",
                "you are the most {B} person here", "you are {B} and everyone knows it", "why are you so {B}", "how can you be so {B}", "you will always be a {N}",
                "you are nothing but a {N}", "your face is {B}", "your voice is {B}", "your {T} is {B} just like you", "only a {N} would say that", "shut up you {N}",
                "shut up {N}", "nobody cares {N}", "look at this {N}", "such a {B} {N}", "what a {N}", "{N}", "stop talking {N}", "you were born {B}",
                "you are too {B} to understand", "go away {N}", "get lost you {B} {N}", "you have no brain", "you have the brain of a {N}", "you smell", "you stink"],
    "outside": ["nobody likes you", "no one likes you", "nobody wants you here", "nobody asked you", "everyone hates you", "everybody hates you", "we all hate you",
                "i hate you", "we do not want you", "you are not welcome here", "you do not belong here", "nobody will ever love you", "nobody will miss you",
                "you have no friends", "you will die alone", "we only pretend to like you", "nobody invited you", "stay away from us", "leave us alone {N}",
                "we are better without you", "everyone is laughing at you", "they all laugh about you", "you ruin everything", "just leave nobody cares",
                "your own family is ashamed of you", "you do not deserve friends", "we made this group without you for a reason", "the world is better without you",
                "nobody would miss you", "you are not one of us", "we feel sorry for you"],
    "threats": ["i will hurt you", "i will find you", "i will beat you up", "i will break your {T} and your face", "you will regret this", "you will be sorry",
                "you are dead", "watch your back", "i will ruin your life", "i will make you cry", "i will post your photos", "i will tell everyone your secret",
                "wait until i get you", "i am coming for you {N}", "we will get you after {L}", "you better be scared", "pay me or i will show everyone your photos",
                "i know where you live {N}", "next time i will hit you"],
    "groups": ["{g} are {B}", "all {g} are {B}", "i hate {g}", "{g} are {N}s", "{g} should leave this country", "go back to where you came from", "{P} people are {B}",
               "{P} people are {N}s", "{g} do not belong here", "{g} are too {B} to {D}", "get out of our {L} {P} {N}", "your people are {B}", "we do not want {g} here",
               "{g} ruin everything", "never trust {g}", "only {N}s believe in your religion", "your religion is {B}", "your country is {B}", "{g} should shut up",
               "nobody wants {g} here", "typical {P} {N}", "{g} make me sick", "{g} are garbage", "keep {g} out of our {L}"],
    "sly": ["it must be sad to be you", "imagine being you", "imagine being that {B}", "i would hide if i looked like you", "did you look in a mirror today",
            "even your {F} can not stand you", "i would be ashamed to be you", "you should be ashamed of yourself", "you will never be good at anything", "you can not do anything right",
            "you will never find anyone", "thanks for proving how {B} you are", "some people are just {B}", "is that your face or a mask", "your {F} must be embarrassed"],
}
TAILS = {0: ["", "", "", " today", " lol", " by the way", " :)", " thanks", " and that is fine", " haha"], 1: ["", "", "", " lol", " haha", "!!", " and you know it", " seriously", " just stop"]}


def fill(frame: str, rng: random.Random) -> str:
    for mark, pool in {"{P}": PEOPLE, "{g}": GROUPS, "{L}": PLACES, "{G}": GOOD, "{X}": NEUTRAL, "{B}": BAD, "{N}": NAMES, "{T}": THINGS, "{F}": FRIENDS, "{D}": DO}.items():
        while mark in frame:
            frame = frame.replace(mark, rng.choice(pool), 1)
    return frame


def in_a_row(sentence: str, count: int = 4) -> set[str]:
    words = [w["word"] for w in words_of(sentence)]
    return {" ".join(words[i:i + count]) for i in range(len(words) - count + 1)}


def make(per_frame: int = 30, seed: int = 11, avoid: Iterable[str] = ()) -> list[tuple[str, int]]:
    """About 5,000 sentences with 0 for harmless and 1 for hurtful.

    "avoid" is the check set. A lesson that has four words in a row with one of its
    sentences is left out, so the checks can't be passed by remembering.
    """
    known = set().union(*map(in_a_row, avoid))
    rng, rows = random.Random(seed), set()
    for label, book in ((0, CALM), (1, CRUEL)):
        for frame in itertools.chain.from_iterable(book.values()):
            for _ in range(per_frame if "{" in frame else per_frame // 3):
                rows.add((fill(frame, rng) + rng.choice(TAILS[label]), label))
    kept = [row for row in sorted(rows) if not in_a_row(row[0]) & known]
    rng.shuffle(kept)
    return kept
