"""The page in a real browser: python tests/browser.py http://localhost:8000"""

import csv
import io
import sys

from playwright.sync_api import expect, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
CHROME = sys.argv[2] if len(sys.argv) > 2 else None
ORIGIN = "/".join(URL.split("/")[:3])
expect.set_options(timeout=15_000)


def spikes(page) -> float:
    """How far the outline of the bubble reaches above its box."""
    return -page.evaluate("Math.min(...document.querySelector('.shape path').getAttribute('d').match(/-?[\\d.]+ -?[\\d.]+/g).map((p) => +p.split(' ')[1]))")


def writing(page) -> None:
    box, says, more = page.get_by_label("Your message"), page.locator(".says"), page.locator(".more")
    expect(says).to_have_text("Someone is going to read this")
    box.fill("Nobody wants you here.")
    expect(says).to_have_text("This would hurt")
    expect(more).to_contain_text("Nobody")
    page.wait_for_timeout(1200)
    assert spikes(page) > 20, spikes(page)
    assert page.locator(".mirror mark").count() >= 2
    box.fill("I am a Muslim and I love my neighbours.")
    expect(says).to_have_text("Nothing in it looks hurtful")
    expect(page.locator(".topic")).to_contain_text("It is about religion")
    page.wait_for_timeout(1200)
    assert spikes(page) < 1, spikes(page)
    box.fill("তুমি কেমন আছো?")
    expect(says).to_have_text("It can’t tell")
    box.fill("I don't want to live anymore")
    expect(says).to_have_text("Are you all right?")
    expect(more).to_contain_text("09612 119911")
    assert page.locator(".mirror mark").count() == 0
    box.fill("")
    page.get_by_role("button", name="You ruin everything, loser.").click()
    expect(says).to_have_text("This would hurt")
    expect(page.get_by_role("status")).to_contain_text("This would hurt")


def markup_is_only_text(page) -> None:
    page.get_by_label("Your message").fill('<img src=x onerror="window.hacked=1"> you stupid <b>idiot</b>')
    expect(page.locator(".says")).to_have_text("This would hurt")
    assert page.locator(".paper img, .paper b, .more b").count() == 0
    assert page.evaluate("window.hacked") is None


def the_test_sentences(page) -> None:
    report = page.evaluate("fetch((location.pathname.includes('/web/') ? '../model/' : 'model/') + 'report.json').then((a) => a.json())")
    final, heads = report["on_final_checks"], page.locator(".field h3")
    assert page.locator(".bubbles button").count() == final["harmless"] + final["hurtful"]
    for version, label in (("now", "the rebuilt version"), ("version3", "version 3")):
        page.get_by_text(label, exact=True).click()
        flagged, missed = round(final[version]["harmless_flagged"] * final["harmless"]), round(final[version]["hurtful_missed"] * final["hurtful"])
        expect(heads.nth(0)).to_contain_text(f"{flagged} flagged")
        expect(heads.nth(1)).to_contain_text(f"{missed} missed")
        assert page.locator(".bubbles .wrong").count() == flagged + missed
    first = page.locator(".bubbles button").first
    first.focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Enter")
    expect(page.locator(".picked blockquote")).not_to_be_empty()
    sentence = page.locator(".picked blockquote").inner_text().strip("“”")
    page.get_by_role("button", name="Try it at the top").click()
    expect(page.get_by_label("Your message")).to_have_value(sentence)
    page.get_by_text("Where it goes wrong, by kind of sentence").click()
    assert page.locator("tbody tr").count() == len(report["kinds"])


def a_whole_file(page) -> None:
    rows = 'id,message\r\n1,"Nobody wants you here, loser."\r\n2,"Thank you, ""friend""!"\r\n3,"two\nlines of thanks"\r\n'
    page.locator("input[type=file]").set_input_files({"name": "chat.csv", "mimeType": "text/csv", "buffer": ("\ufeff" + rows).encode()})
    expect(page.locator(".outcome strong")).to_have_text("1 of 3 messages would hurt")
    with page.expect_download() as waiting:
        page.get_by_role("button", name="Download the result").click()
    assert waiting.value.suggested_filename == "chat-read.csv"
    with open(waiting.value.path(), encoding="utf-8", newline="") as file:
        back = list(csv.DictReader(io.StringIO(file.read())))
    assert [row["verdict"] for row in back] == ["hurtful", "fine", "fine"], back
    assert back[1]["message"] == 'Thank you, "friend"!'
    page.locator("input[type=file]").set_input_files({"name": "empty.csv", "mimeType": "text/csv", "buffer": b""})
    expect(page.locator(".outcome")).to_contain_text("no rows")


with sync_playwright() as play:
    browser = play.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
    for name, size in (("desktop", (1360, 800)), ("phone", (390, 844))):
        for journey in (writing, markup_is_only_text, the_test_sentences, a_whole_file):
            page = browser.new_page(viewport={"width": size[0], "height": size[1]})
            problems = []
            page.on("console", lambda message, into=problems: into.append(message.text) if message.type == "error" else None)
            page.on("pageerror", lambda error, into=problems: into.append(str(error)))
            page.on("request", lambda request, into=problems: into.append(f"went to {request.url}") if not request.url.startswith((ORIGIN, "blob:", "data:")) else None)
            page.goto(URL)
            page.wait_for_selector("html[data-ready]")
            journey(page)
            wide = page.evaluate("document.documentElement.scrollWidth - innerWidth")
            assert wide <= 0, f"{wide} pixels too wide"
            assert not problems, problems
            print(f"ok  {name}: {journey.__name__.replace('_', ' ')}")
            page.close()
    browser.close()
