# How version 4 was built

## What was wrong with version 3

Version 3 was four models that voted, trained on 46,017 tweets, with 85% accuracy on tweets it had not seen. Then it was asked about ordinary sentences:

| Sentence | Version 3 said |
| --- | --- |
| I was bullied in high school and it took me years to get over it. | hurtful |
| I'm going to break your face. | harmless |

On 148 such sentences it missed 59 of the 68 hurtful ones. Its AUC was 0.57, where 0.5 is a coin.

The reason is in the tweets. The researchers who made the collection needed about 8,000 tweets for each kind of bullying, so they searched for more with words that fit the kind. Now the search words are everywhere in it:

| Label | Words | Tweets with that label that have them | All other tweets |
| --- | --- | ---: | ---: |
| age | bully, bullies, bullied | 98% | 6% |
| religion | Muslim, Islam | 70% | 1% |
| ethnicity | one slur | 69% | 1% |
| gender | one of three words, such as joke | 52% | 2% |

A model that learns the search words does very well on tweets from the same search, and badly everywhere else. The “age” tweets are also mostly people who *talk about* having been bullied. They aren't bullying anyone.

## What changed

**Two questions instead of one.** The first model only answers “does this hurt?”. The second one answers “what is it about?”: religion, ethnicity, gender, school, or none of these. Words that name who someone is, such as Muslim, Black, woman or student, are hidden from the first model. It sees `<religion>` and nothing more.

**Cleaner tweets.** 47,692 rows have 44,886 different tweets. 1,658 of those were filed under two labels that contradict each other, and were dropped. The “age” tweets are only used for the second question.

**6,366 lessons.** Tweets don't teach that “you are not stupid” is kind or that “nobody likes you” isn't, so short made-up sentences do ([`guardian/lessons.py`](../guardian/lessons.py)). Lessons that come close to a check sentence are left out.

**Features that know who is meant.** For every word, the model knows if it was said about “you”, “me” or “they”, and if there was a “not” shortly before it. Disguises are undone first: `5tup1d` and `stupiiiid` are both “stupid”.

**A model that fits in a page.** It is a logistic regression with one byte for each weight, 450 KB in total. Features are hashed, so no file contains a list of insults. The same few lines of arithmetic run in Python and in the browser, and a test compares them on 719 messages.

**It can say that it doesn't know.** If it has never met 4 in 10 of the words, it answers “can't tell” instead of a number.

## How it was tested

`data/checks.csv` has 303 sentences of 14 kinds, such as who someone is, talking about bullying, the opposite of an insult, threats, and cruelty without a bad word.

- 155 are **practice**. They were used to choose between settings, so the numbers for them (8% flagged, 14% missed) are too good to believe.
- 148 are **final**. They were written later and nothing was tuned to them. These are the numbers to believe: 16% flagged, 35% missed, AUC 0.82.

On 7,152 tweets from the same collection that were kept aside, its AUC is 0.909. A model that may count every word, trained the usual way, gets 0.925 there. That is the price for not counting who someone is.

| Kind of sentence | Sentences | Wrong in version 3 | Wrong in version 4 |
| --- | ---: | ---: | ---: |
| Talking about bullying | 8 | 3 | 3 |
| The opposite of an insult | 8 | 0 | 2 |
| A fair disagreement | 10 | 0 | 2 |
| Who someone is | 14 | 2 | 2 |
| Things, not people | 14 | 0 | 2 |
| Ordinary talk | 8 | 0 | 1 |
| Kind words | 10 | 0 | 1 |
| School and growing up | 8 | 0 | 0 |
| Cruel without a bad word (hurtful) | 10 | 10 | 10 |
| Threats (hurtful) | 10 | 10 | 6 |
| Pushing someone out (hurtful) | 12 | 12 | 4 |
| Against a group (hurtful) | 13 | 8 | 2 |
| Insults (hurtful) | 15 | 13 | 2 |
| Swearing at someone (hurtful) | 8 | 6 | 0 |

Everything above comes from [`model/report.json`](../model/report.json), which the training writes. A test measures each sentence again.

## What was tried and left out

Columns that soak up the topic during training, so the first model can't lean on it. They brought false alarms on the practice sentences down from 8% to 6%, but the model then missed nearly half of the hurtful tweets instead of 15%, slurs included.

## What it must not be used for

It misses a third of the hurtful sentences and flags one harmless sentence in six. That is good enough for a nudge to the person who is writing. It is not good enough to delete a message, block an account or report someone without a person reading it first.

The check sentences are in plain English and were written by one author. Real chats have slang, pictures, and a history between two people that no single message shows.
