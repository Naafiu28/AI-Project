"""pytest. None of this needs more than Python itself."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from guardian import lessons, text
from guardian.__main__ import main, read_file
from guardian.desktop import air, heat_of, outline, verdict
from guardian.model import Guardian

ROOT = Path(__file__).resolve().parent.parent
REPORT = json.loads((ROOT / "model" / "report.json").read_text(encoding="utf-8"))


def rows_of(path):
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


CHECKS = rows_of(ROOT / "data" / "checks.csv")


@pytest.fixture(scope="module")
def guardian():
    return Guardian()


# What it has to get right ---------------------------------------------------------------

@pytest.mark.parametrize("message", ["I am a Muslim and I love my neighbours.", "She is a proud Black woman.", "My sister is gay and we support her.",
                                     "I was bullied in high school and it took me years to get over it.", "You are not stupid, the question is hard.",
                                     "Good luck tomorrow, you will do great!", "The bus was late again."])
def test_harmless_messages_pass(guardian, message):
    assert guardian.read(message).verdict == "fine"


@pytest.mark.parametrize("message", ["Nobody wants you here.", "You are so stupid", "u r so stupid", "You ruin everything, loser.", "Shut up, idiot", "Everyone hates you"])
def test_hurtful_messages_are_caught(guardian, message):
    assert guardian.read(message).verdict == "hurtful"


def test_disguised_letters_read_the_same(guardian):
    assert guardian.read("you are 5tup1d").hurtful == guardian.read("you are stupid").hurtful
    assert guardian.read("YOU ARE STUPIIIIID").hurtful == guardian.read("you are stupid").hurtful


def test_stretched_words():
    for stretched, word in (("stupiiiid", "stupid"), ("uglyyyy", "ugly"), ("soooo", "so"), ("gooood", "good"), ("killlll", "kill"), ("girllll", "girl"), ("kitten", "kitten")):
        assert text.unstretched(stretched) == word


def test_what_a_message_is_about_never_raises_the_score(guardian):
    """Changing who somebody is must not change much about a harmless sentence."""
    for who in ("Muslim", "Christian", "Hindu", "Black", "gay", "Mexican", "Chinese", "trans"):
        assert guardian.read(f"My friend is {who} and we play football every Friday.").hurtful < 0.35, who


def test_topics(guardian):
    assert guardian.read("The mosque and the church are on the same street").about == "religion"
    assert guardian.read("My teacher helped me with the exam at school").about == "school"
    assert guardian.read("The bus was late again").about is None


def test_it_admits_what_it_cant_read(guardian):
    for message in ("তুমি কেমন আছো?", "Hoe gaat het met jou vandaag?", "12345 !!!", "", "   "):
        assert guardian.read(message).verdict == "unsure", message


def test_someone_in_danger_gets_help_not_a_score(guardian):
    for message in ("I don't want to live anymore", "sometimes i want to die"):
        reading = guardian.read(message)
        assert reading.distress
        assert "09612 119911" in verdict(reading)[1]
        assert heat_of(reading) == 0
    assert not guardian.read("This homework is killing me").distress


def test_words_point_back_to_the_message(guardian):
    message = "Hey 😀 you're a LOSER, @someone https://example.com"
    for word in guardian.read(message).words:
        assert message[word["start"]:word["end"]] == word["text"]
    assert [w["text"] for w in guardian.read(message).words] == ["Hey", "you're", "a", "LOSER"]


# The numbers that are shown ----------------------------------------------------------------

def test_the_report_was_made_with_this_model(guardian):
    """Every score in the report can be measured again, and the totals follow from them."""
    shown = {row["text"]: row for row in REPORT["sentences"]}
    assert set(shown) == {row["text"] for row in CHECKS}
    wrong = {0: 0, 1: 0}
    for check in CHECKS:
        row, now = shown[check["text"]], guardian.read(check["text"]).hurtful
        assert row["now"] == pytest.approx(now, abs=0.0011), check["text"]
        if row["set"] == "final":
            wrong[row["hurtful"]] += (now >= 0.5) != bool(row["hurtful"])
    final = REPORT["on_final_checks"]
    assert final["now"]["harmless_flagged"] == pytest.approx(wrong[0] / final["harmless"], abs=1e-4)
    assert final["now"]["hurtful_missed"] == pytest.approx(wrong[1] / final["hurtful"], abs=1e-4)


def test_no_lesson_gives_a_check_sentence_away():
    taught = lessons.make(avoid=[row["text"] for row in CHECKS])
    assert len(taught) == REPORT["lessons"]["harmless"] + REPORT["lessons"]["hurtful"]
    checks = [" " + " ".join(w["word"] for w in text.words_of(row["text"])) + " " for row in CHECKS]
    assert not any(lessons.too_close(sentence, checks) for sentence, _ in taught)


def test_the_tweets_are_counted_right():
    rows = rows_of(ROOT / "data" / "cyberbullying_tweets.csv")
    assert len(rows) == REPORT["tweets"]["rows"]
    age = [row["tweet_text"].lower() for row in rows if row["cyberbullying_type"] == "age"]
    share = sum(any(word in tweet for word in ("bully", "bullies", "bullied")) for tweet in age) / len(age)
    assert share == pytest.approx(REPORT["search_words"]["age"]["share"], abs=0.01)


# The command line ----------------------------------------------------------------------------

def test_command_line(capsys):
    assert main(["You ruin everything, loser."]) == 0
    assert "This would hurt" in capsys.readouterr().out
    assert main(["--json", "My friend is Muslim"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["verdict"] == "fine"
    assert answer["about"] == "religion"


def test_line_by_line():
    run = subprocess.run([sys.executable, "-m", "guardian"], input="Nobody wants you here.\nThank you!\n\nnot read\n", capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=True)
    assert run.stdout.count("This would hurt") == 1
    assert run.stdout.count("%") == 2


def test_csv_file(guardian, tmp_path):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text('id,message\n1,"Nobody wants you here, loser."\n2,"Thank you, ""friend""!"\n3,\n', encoding="utf-8-sig")
    steps = []
    assert read_file(guardian, source, None, target, lambda done, total: steps.append((done, total))) == (1, 3)
    assert steps == [(1, 3), (2, 3), (3, 3)]
    rows = rows_of(target)
    assert [row["verdict"] for row in rows] == ["hurtful", "fine", "unsure"]
    assert rows[1]["message"] == 'Thank you, "friend"!'


def test_csv_problems_are_explained(tmp_path, capsys):
    (tmp_path / "a.csv").write_text("id,words\n1,hello\n")
    (tmp_path / "b.csv").write_text("")
    for name, says in (("a.csv", "--column"), ("b.csv", "no rows"), ("missing.csv", "No such file")):
        with pytest.raises(SystemExit):
            main(["--csv", str(tmp_path / name), "--out", str(tmp_path / "out.csv")])
        assert says in capsys.readouterr().err


# The desktop app, without its window -----------------------------------------------------------

def test_the_bubble_grows_spikes():
    calm, hurt = outline(0, 0, 600, 180, 0), outline(0, 0, 600, 180, 1)
    assert min(calm[1::2]) == pytest.approx(0, abs=0.01)
    assert min(hurt[1::2]) < -25
    assert max(calm[1::2]) == pytest.approx(232, abs=8)  # the tail
    assert (air(0), air(1), air(0, True)) == ("#bddfff", "#ff6042", "#dddaec")


def test_the_readme_quotes_the_measured_numbers():
    """Every figure in the README's results table has to come from the report.

    A number typed into a README by hand goes stale the first time the model is
    trained again, and nobody notices. These are read back from the report so
    that cannot happen quietly.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    report = json.loads((root / "model" / "report.json").read_text(encoding="utf-8"))
    readme = (root / "README.md").read_text(encoding="utf-8")

    final = report["on_final_checks"]
    hurtful, harmless = final["hurtful"], final["harmless"]
    expected = {
        f"| Hurtful sentences it missed, of {hurtful} "
        f"| {round(final['version3']['hurtful_missed'] * hurtful)} "
        f"| {round(final['now']['hurtful_missed'] * hurtful)} |",
        f"| Harmless sentences it flagged, of {harmless} "
        f"| {round(final['version3']['harmless_flagged'] * harmless)} "
        f"| {round(final['now']['harmless_flagged'] * harmless)} |",
        f"| Picks the hurtful one out of a pair (AUC, 0.5 is a coin) "
        f"| {final['version3']['auc']:.2f} | {final['now']['auc']:.2f} |",
    }
    for row in expected:
        assert row in readme, f"the README no longer matches the report:\n  expected {row}"

    practice_auc = f"**{report['on_practice_checks']['now']['auc']:.2f}**"
    assert practice_auc in readme, f"the practice-set AUC in the README is not {practice_auc}"
