// The test sentences as bubbles, and the numbers in the text. Everything comes from model/report.json.
import { outline } from './bubble.js';

const $ = (selector, root = document) => root.querySelector(selector);
const SHAPE = { w: 30, h: 22, reach: 9, pitch: 9.5, round: 0.48, tail: { at: 0.68, x: 3, y: 31, wide: 13 } };
const wrong = (row, version) => (row[version] >= 0.5) !== Boolean(row.hurtful);
const count = (n, one, many = `${one}s`) => `${n.toLocaleString('en')} ${n === 1 ? one : many}`;
const colour = (score) => (score >= 0.5 ? '#ff6b4a' : score >= 0.35 ? '#f2b431' : '#8cc4f5');

export function results(report, put) {
  const rows = report.sentences.filter((row) => row.set === 'final');
  let version = 'now', chosen = null;
  const buttons = new Map();

  for (const hurtful of [0, 1]) {
    const box = $(`.field[data-group="${hurtful}"] .bubbles`);
    rows.filter((row) => row.hurtful === hurtful).sort((a, b) => a.now - b.now).forEach((row, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.tabIndex = i ? -1 : 0;
      button.innerHTML = '<svg viewBox="-10 -9 52 42"><path></path></svg>';
      button.onclick = () => pick(row);
      box.append(button);
      buttons.set(row, { button, path: $('path', button), score: row.now, shown: null });
    });
    // One stop for the Tab key; the arrow keys go through the bubbles
    box.addEventListener('keydown', (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 8, ArrowUp: -8 }[event.key];
      if (!step) return;
      const all = [...box.children], next = all[Math.max(0, Math.min(all.length - 1, all.indexOf(document.activeElement) + step))];
      event.preventDefault();
      for (const one of all) one.tabIndex = one === next ? 0 : -1;
      next.focus();
    });
  }

  function show() {
    for (const [row, item] of buttons) {
      const score = row[version];
      item.button.classList.toggle('wrong', wrong(row, version));
      item.button.style.setProperty('--fill', colour(score));
      item.button.setAttribute('aria-label', `${row.text} ${Math.round(score * 100)}% hurtful, ${wrong(row, version) ? 'wrong' : 'right'}`);
    }
    const from = new Map([...buttons].map(([row, item]) => [row, item.score])), started = performance.now();
    const quick = matchMedia('(prefers-reduced-motion: reduce)').matches;
    (function grow(time) {
      const t = quick ? 1 : Math.min(1, (time - started) / 450), eased = 1 - (1 - t) ** 3;
      for (const [row, item] of buttons) {
        item.score = from.get(row) + (row[version] - from.get(row)) * Math.max(0, eased);
        const heat = Math.max(0, Math.min(1, (item.score - 0.2) / 0.5));
        if (item.shown !== heat) item.path.setAttribute('d', outline({ ...SHAPE, heat }));
        item.shown = heat;
      }
      if (t < 1) requestAnimationFrame(grow);
    })(started);

    for (const hurtful of [0, 1]) {
      const group = rows.filter((row) => row.hurtful === hurtful), bad = group.filter((row) => wrong(row, version)).length;
      $(`.field[data-group="${hurtful}"] h3`).innerHTML = hurtful
        ? `${group.length} hurtful sentences, ${bad} missed<small>The white ones look harmless to it. They should be red and spiky.</small>`
        : `${group.length} harmless sentences, ${bad} flagged<small>The white ones look hurtful to it. They should be round and blue.</small>`;
    }
    tell();
  }

  function pick(row) {
    chosen = row;
    for (const [other, { button }] of buttons) button.setAttribute('aria-pressed', other === row);
    tell();
  }

  function tell() {
    const box = $('.picked');
    box.textContent = '';
    if (!chosen) return;
    const quote = document.createElement('blockquote'), line = document.createElement('p'), again = document.createElement('button');
    quote.textContent = `“${chosen.text}”`;
    const say = (v, name) => `${name}: ${Math.round(chosen[v] * 100)}% hurtful, ${wrong(chosen, v) ? 'wrong' : 'right'}. `;
    line.append(say('now', 'Rebuilt'), say('version3', 'Version 3'));
    again.type = 'button';
    again.textContent = 'Try it at the top';
    again.onclick = () => put(chosen.text, true);
    line.append(again);
    box.append(quote, line);
  }

  for (const input of document.querySelectorAll('[name="version"]')) input.onchange = () => { version = input.value; show(); };
  pick(rows.find((row) => row.hurtful && !wrong(row, 'now') && wrong(row, 'version3') && row.now > 0.9) ?? rows[0]);
  show();

  // The table
  for (const [kind, row] of Object.entries(report.kinds).sort((a, b) => a[1].hurtful - b[1].hurtful || b[1].now_wrong / b[1].sentences - a[1].now_wrong / a[1].sentences)) {
    const line = document.createElement('tr');
    for (const [i, value] of [`${kind[0].toUpperCase()}${kind.slice(1)}${row.hurtful ? ' (hurtful)' : ''}`, row.sentences, row.version3_wrong, row.now_wrong].entries()) {
      const cell = document.createElement(i ? 'td' : 'th');
      if (!i) cell.scope = 'row';
      cell.textContent = value;
      line.append(cell);
    }
    $('tbody').append(line);
  }

  // What was wrong with the old one: two real answers it gave
  const [flagged, passed] = document.querySelectorAll('.why q');
  const old = report.sentences;
  flagged.textContent = old.filter((row) => !row.hurtful && row.version3 > 0.6 && row.kind === 'talking about bullying').sort((a, b) => b.version3 - a.version3)[0].text.replace(/[.]$/, '');
  passed.textContent = old.filter((row) => row.hurtful && row.version3 < 0.4 && row.now > 0.85 && row.text.length < 40).sort((a, b) => a.version3 - b.version3)[0].text.replace(/[.]$/, '');

  const fill = (name, text) => { $(`[data-fill="${name}"]`).textContent = text; };
  fill('two-labels', `${count(report.tweets.two_labels, 'tweet')} that the collection had filed under two different labels were thrown out.`);
  fill('lessons', `${count(report.lessons.harmless + report.lessons.hurtful, 'short made-up sentence')} teach it what the tweets don’t: “you are not stupid” is kind, “nobody likes you” isn’t.`);
  const quiet = report.kinds['cruel without a bad word'], example = rows.find((row) => row.kind === 'cruel without a bad word' && wrong(row, 'now'));
  fill('quiet', `It missed ${quiet.now_wrong} of the ${quiet.sentences} sentences of that kind, such as “${example.text}”`);

  // The search words
  const names = { age: 'Age', religion: 'Religion', ethnicity: 'Ethnicity', gender: 'Gender' };
  for (const [label, { words, share, share_elsewhere: elsewhere }] of Object.entries(report.search_words)) {
    const bar = document.createElement('div'), all = (n) => `${Math.round(n * 1000) / 10}%`;
    bar.className = 'bar';
    bar.innerHTML = `<p><span>${words[0].toUpperCase()}${words.slice(1)}</span><span><strong>${Math.round(share * 100)}%</strong> of “${names[label]}”</span></p>
      <div class="track" title="${all(share)} of the tweets labelled “${names[label]}”, ${all(elsewhere)} of all others"><i style="width:${share * 100}%"></i><b style="left:${elsewhere * 100}%"></b></div>`;
    $('.bars').append(bar);
  }
}
