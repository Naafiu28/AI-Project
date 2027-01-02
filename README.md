# Cyberbullying Guardian

Type a message and see how it lands on the person who reads it. The Guardian says if your words would hurt, which ones weigh most, and when it can't tell.

**[Open the live page](https://naafiu28.github.io/AI_Cyberbullying_Guardian/)**. Everything runs on your own device, and nothing you type is sent anywhere.

![The same page twice: a kind message in a round speech bubble with a smiling reader, and a cruel one in a spiky bubble with a hurt reader](docs/page.webp)

It is meant for whoever is writing, before they press send. Please don't use it to punish people.

## How often is it right?

[`data/checks.csv`](data/checks.csv) holds 303 sentences written by hand for this test, split in two before any of them was looked at:

- **155 practice sentences**, which were read while version 4 was being built.
- **148 final sentences**, which were not. These are the headline numbers.

[The page](https://naafiu28.github.io/AI_Cyberbullying_Guardian/#test) shows what it said about each of the 148.

| On the 148 it had never seen | Version 3 | Version 4 |
| --- | ---: | ---: |
| Hurtful sentences it missed, of 68 | 59 | 24 |
| Harmless sentences it flagged, of 80 | 5 | 13 |
| Picks the hurtful one out of a pair (AUC, 0.5 is a coin) | 0.57 | 0.82 |

The gap between the two sets is worth printing rather than hiding. On the 155 practice sentences, which were read during development, version 4 reaches an AUC of **0.92**; on the 148 it had never seen, **0.82**. That drop is what being tuned to a test set costs, and it is the reason the second set exists. Both are in [`model/report.json`](model/report.json), under `on_practice_checks` and `on_final_checks`.

Version 3 scored 85% on tweets from its own collection, and still let “I'm going to break your face” pass. [docs/METHOD.md](docs/METHOD.md) explains what happened and how version 4 was built.

What it still can't do:

- **Hear cruelty without a cruel word.** It missed all ten sentences of that kind.
- **Read anything but English.** For other languages it answers that it can't tell.
- **Know who is talking to whom.** Two friends teasing each other look the same to it as two strangers.

## Run it

You need Python 3.11 or newer. There is nothing to install.

```bash
git clone https://github.com/Naafiu28/AI_Cyberbullying_Guardian
cd AI_Cyberbullying_Guardian
python -m guardian.desktop
```

That opens the desktop app. On Ubuntu and Debian it also needs `sudo apt install python3-tk`.

![The desktop app](docs/desktop.webp)

There is a command line too:

```bash
python -m guardian "Nobody wants you here."
python -m guardian --json "You are not stupid, the question is hard."
python -m guardian --csv messages.csv --column text --out read.csv
```

And you can use it in your own program:

```python
from guardian import Guardian

reading = Guardian().read("My friend is Muslim and we play football every Friday.")
reading.verdict   # "fine", "careful", "hurtful" or "unsure"
reading.hurtful   # 0 to 1
reading.about     # "religion", "ethnicity", "gender", "school" or None
reading.words     # every word, and how much it pushed
```

If a message sounds like the writer is in danger, `reading.distress` is true. The page and the apps then show who to call, and no score.

## What is where

| | |
| --- | --- |
| [`guardian/`](guardian) | The reader, the command line, the desktop app and the training |
| [`web/`](web) | The page. `js/text.js` and `js/model.js` do the same as the Python files of that name |
| [`model/`](model) | The trained model, 450 KB, and the report with every number shown here |
| [`data/`](data) | The tweets, the 303 check sentences (155 practice, 148 held back), and what version 3 said about them |
| [`tests/`](tests) | Tests for the reader, the page and the desktop app |
| [`docs/`](docs) | How it was built, and the slides about the first version |

To train it again: `pip install -r requirements-train.txt`, then `python -m guardian.train`. It takes about two minutes.

To run the tests: `pip install pytest`, then `pytest`. The [workflow](.github/workflows/ci.yml) also trains the model again, compares Python with the page on 719 messages, and clicks through the page and the desktop app.

## Team

- Md. Abu Sufian Tonmoy (011221191)
- Shariful Islam Likhon (0112230271)
- Nafees Shahriar (0112230432)

## Credits

The tweets are from J. Wang, K. Fu and C.-T. Lu, [SOSNet: A Graph Convolutional Network Approach to Fine-Grained Cyberbullying Detection](https://doi.org/10.1109/BigData50022.2020.9378065), IEEE Big Data 2020 ([the dataset](https://doi.org/10.21227/kn1c-zx22)). They contain slurs and threats. The typefaces are [Baloo Da 2](https://github.com/EkType/Baloo2) and [Atkinson Hyperlegible Next](https://github.com/googlefonts/atkinson-hyperlegible-next), both under the SIL Open Font License. The code has the [MIT licence](LICENSE).

If someone is doing this to you: in Bangladesh, children can call 1098 at any hour, and [Kaan Pete Roi](https://kaanpeteroi.org) listens at 09612 119911 from 3 pm to 3 am. In other countries, [findahelpline.com](https://findahelpline.com) knows who to call.
