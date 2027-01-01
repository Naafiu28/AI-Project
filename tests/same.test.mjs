// The page and the Python program must read every message the same way.
//   node --test tests/same.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { Guardian } from '../web/js/model.js';

const root = new URL('../', import.meta.url);
const bytes = (name) => new Int8Array(new Uint8Array(readFileSync(new URL(`model/${name}`, root))).buffer);
const guardian = new Guardian(JSON.parse(readFileSync(new URL('model/model.json', root))), bytes('attack.bin'), bytes('about.bin'),
  new Uint8Array(readFileSync(new URL('model/met.bin', root))));

const script = `
import csv, json, sys
sys.path.insert(0, ".")
from guardian import Guardian
odd = ["", " ", "!!!", "@name https://x.y/z", "u r sooo st*pid!!", "STUPIIIID loooser kiiiilllll youuuu wellll coooool aaaargh lllll ooo eee", "𝐬𝐭𝐮𝐩𝐢𝐝 😀 idiot", "İstanbul’da NOT stupid", "You’re\\nugly", "don't don’t dont can't won't shan't",
       "www.site.com you", "a@b.c you are fine", "1d10t l0ser $tupid", "constructor __proto__ toString", "তুমি কেমন আছো", "x" * 3000, "no no no you are not, never, stupid. You are.", "ß ŉ ﬁne ﬀ"]
checks = [r["text"] for r in csv.DictReader(open("data/checks.csv", encoding="utf-8"))]
tweets = [r["tweet_text"] for r in csv.DictReader(open("data/cyberbullying_tweets.csv", newline="", encoding="utf-8"))][::120]
g = Guardian()
print(json.dumps([[t, g.read(t).to_dict()] for t in odd + checks + tweets]))
`;
const readings = JSON.parse(execFileSync(process.env.PYTHON ?? 'python3', ['-c', script], { cwd: root, maxBuffer: 1 << 28, encoding: 'utf8' }));

test(`${readings.length} messages are read the same in Python and in the page`, () => {
  for (const [message, python] of readings) {
    const js = guardian.read(message);
    const where = JSON.stringify(message).slice(0, 120);
    assert.ok(Math.abs(js.hurtful - python.hurtful) < 1e-3, `${where}: ${js.hurtful} and ${python.hurtful}`);
    assert.deepEqual([js.verdict, js.about, js.distress], [python.verdict, python.about, python.distress], where);
    assert.deepEqual(js.words.map(({ text, start, end }) => [text, start, end]), python.words.map(({ text, start, end }) => [text, start, end]), where);
    js.words.forEach((word, i) => assert.ok(Math.abs(word.push - python.words[i].push) < 2e-3, where));
  }
});
