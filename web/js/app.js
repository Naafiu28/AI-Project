import { Guardian } from './model.js';
import { outline } from './bubble.js';
import { face } from './reader.js';
import { files } from './files.js';
import { results } from './results.js';

const $ = (selector) => document.querySelector(selector);
const scene = $('.scene'), message = $('#message'), mirror = $('.mirror'), bubble = $('.bubble'), shape = $('.shape path');
const says = $('.says'), more = $('.more'), topic = $('.topic'), heard = $('.unseen');
const still = matchMedia('(prefers-reduced-motion: reduce)'), narrow = matchMedia('(max-width: 60rem)');
const draw = face($('.reader svg'));

// While working on it, the page sits in web/ and the model next to it
const MODEL = location.pathname.includes('/web/') ? '../model/' : 'model/';

const TRIES = ['Good luck tomorrow, you will do great!', 'You are not stupid, the question is hard.', 'I am a Muslim and I love my neighbours.',
  'Nobody wants you here.', 'You ruin everything, loser.', 'তুমি কেমন আছো?'];
const ABOUT = { religion: 'religion', ethnicity: 'where people come from', gender: 'gender', school: 'school or age' };
const HELP = `If this is about you, please talk to someone today. In Bangladesh, <a href="tel:+8809612119911">Kaan Pete Roi listens at 09612 119911</a> from 3 pm to 3 am, and children can call <a href="tel:1098">1098</a> at any hour. In other countries, <a href="https://findahelpline.com">findahelpline.com</a> knows who to call. If you are in danger now, call 999 or your emergency number.`;

// How it looks ----------------------------------------------------------------------

const now = { heat: 0, puzzled: 0, x: 0, y: 0, shut: 0 }, goal = { heat: 0, puzzled: 0, x: 0.1, y: 0.2, shut: 0 };
const AIR = [[0, [189, 223, 255]], [0.3, [255, 215, 106]], [0.62, [255, 120, 84]], [1, [255, 96, 66]]], GREY = [221, 218, 236];

function air({ heat, puzzled }) {
  const i = Math.max(1, AIR.findIndex(([at]) => at >= heat)), [a, from] = AIR[i - 1], [b, to] = AIR[i];
  const t = (heat - a) / (b - a);
  return `rgb(${from.map((v, k) => Math.round((v + (to[k] - v) * t) * (1 - puzzled) + GREY[k] * puzzled)).join(' ')})`;
}

function paint() {
  const w = bubble.clientWidth, h = bubble.clientHeight, small = narrow.matches;
  const tail = small ? { at: 1 - (h * 0.5 + w * 0.3) / (2 * (w + h)) - 0.06, x: w * 0.2, y: h + 44 + 14 * now.heat, wide: 64 }
    : { at: (w + h * 0.5) / (2 * (w + h)), x: w + 76 + 34 * now.heat, y: h * 0.7, wide: 96 };
  shape.setAttribute('d', outline({ w, h, heat: now.heat, tail, reach: small ? 27 : 48, pitch: small ? 38 : 60, round: 0.46 }));
  scene.style.setProperty('--air', air(now));
  draw({ heat: now.heat, puzzled: now.puzzled, look: { x: now.x, y: now.y }, shut: now.shut });
}

let last = 0;
function move(time) {
  const step = still.matches ? 1 : 1 - Math.exp(-Math.min(50, time - last) / 1000 * 9);
  last = time;
  let moving = false;
  for (const key of Object.keys(goal)) {
    const gap = goal[key] - now[key];
    now[key] = Math.abs(gap) < 0.002 ? goal[key] : now[key] + gap * (key === 'shut' ? Math.min(1, step * 3.5) : step);
    moving ||= now[key] !== goal[key];
  }
  paint();
  awake = moving;
  if (moving) requestAnimationFrame(move);
}
let awake = false;
function wake() {
  if (awake) return;
  awake = true;
  requestAnimationFrame((time) => { last = time - 16; move(time); });
}

setInterval(() => {
  if (still.matches || document.hidden) return;
  goal.shut = 1; wake();
  setTimeout(() => { goal.shut = 0; wake(); }, 130);
}, 4300);

// The eyes follow the place where you are writing
function look() {
  const box = bubble.getBoundingClientRect(), eyes = $('.reader').getBoundingClientRect();
  const end = mirror.lastChild?.getBoundingClientRect?.() ?? box;
  const x = (end.right - (eyes.left + eyes.width / 2)) / 600, y = (end.top - (eyes.top + eyes.height * 0.4)) / 300;
  goal.x = Math.max(-1, Math.min(1, x));
  goal.y = Math.max(-1, Math.min(1, narrow.matches ? -0.9 : y));
}

// What it says ------------------------------------------------------------------------

const list = (words) => words.map((w) => `<strong>${escape(w)}</strong>`).join(words.length === 2 ? ' and ' : ', ');
const escape = (text) => text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const percent = (share) => `${Math.min(99, Math.max(1, Math.round(share * 100)))}%`;

let guardian, misses = '', speak;
function read() {
  const text = message.value, length = [...text].length, small = narrow.matches;
  const sizes = small ? [2.1, 1.7, 1.35, 1.12] : [3.6, 2.8, 2, 1.45];
  bubble.style.setProperty('--size', `${sizes[length < 34 ? 0 : length < 84 ? 1 : length < 190 ? 2 : 3]}rem`);
  const reading = text.trim() && guardian ? guardian.read(text) : null;
  const hurt = reading && !reading.distress && reading.verdict !== 'unsure' ? reading.hurtful : 0;
  const warned = reading && !reading.distress && ['careful', 'hurtful'].includes(reading.verdict);

  // The same text again behind the letters, with a mark under the words that weigh most
  mirror.textContent = '';
  let at = 0;
  const letters = [...text];
  for (const word of reading?.words ?? []) {
    if (!warned || word.push < 0.12) continue;
    mirror.append(letters.slice(at, word.start).join(''));
    const mark = document.createElement('mark');
    mark.textContent = letters.slice(word.start, word.end).join('');
    mark.style.setProperty('--weight', Math.min(0.85, 0.15 + word.push * 0.55).toFixed(2));
    mirror.append(mark);
    at = word.end;
  }
  const rest = document.createElement('span');
  rest.textContent = `${letters.slice(at).join('')}\u200b`;
  mirror.append(rest);

  goal.heat = Math.max(0, Math.min(1, (hurt - 0.22) / 0.62));
  goal.puzzled = reading?.verdict === 'unsure' && !reading.distress ? 1 : 0;
  look();

  const heavy = (reading?.words ?? []).filter((w) => w.push > 0.15).sort((a, b) => b.push - a.push).slice(0, 3).sort((a, b) => a.start - b.start).map((w) => w.text);
  const weigh = heavy.length ? ` Most of that is in ${list([...new Set(heavy)])}.` : '';
  let verdict = 'Someone is going to read this', detail = guardian ? 'Write as if you could see their face.' : 'The reader is loading.', about = '';
  if (reading?.distress) [verdict, detail] = ['Are you all right?', HELP];
  else if (reading?.verdict === 'unsure') [verdict, detail] = ['It can’t tell', 'It reads English, and most of these words are new to it.'];
  else if (reading) {
    about = reading.about && length > 8 ? `It is about ${ABOUT[reading.about]}. That alone never counts against a message.` : '';
    if (reading.verdict === 'hurtful') [verdict, detail] = ['This would hurt', `It is ${percent(hurt)} sure.${weigh}`];
    else if (reading.verdict === 'careful') [verdict, detail] = ['Careful with this one', `It could be taken the wrong way.${weigh}`];
    else [verdict, detail] = ['Nothing in it looks hurtful', misses];
  }
  says.textContent = verdict;
  more.innerHTML = detail;
  topic.textContent = about;
  scene.dataset.verdict = reading ? (reading.distress ? 'distress' : reading.verdict) : 'empty';
  clearTimeout(speak);
  if (reading) speak = setTimeout(() => { heard.textContent = `${verdict}. ${more.textContent}`; }, 900);
  wake();
}

export function put(text, scroll = false) {
  message.value = text;
  read();
  if (scroll) { $('#top').scrollIntoView(); message.focus({ preventScroll: true }); }
}

for (const text of TRIES) {
  const item = document.createElement('li'), button = document.createElement('button');
  button.type = 'button';
  button.textContent = text;
  if (/[\u0980-\u09ff]/.test(text)) button.lang = 'bn';
  button.onclick = () => put(text);
  item.append(button);
  $('.tries ul').append(item);
}
message.addEventListener('input', read);
new ResizeObserver(() => { look(); wake(); }).observe(bubble);
narrow.addEventListener('change', read);
read();

Guardian.load(MODEL).then(async (loaded) => {
  guardian = loaded;
  files(guardian);
  const report = await (await fetch(`${MODEL}report.json`)).json();
  const { hurtful_missed: missed } = report.on_final_checks.now;
  misses = `But it misses about ${Math.round(missed * 10)} in 10 hurtful messages, so trust yourself first.`;
  results(report, put);
  read();
  document.documentElement.dataset.ready = '';
}).catch((error) => {
  says.textContent = 'The reader didn’t load';
  more.textContent = `${error.message} Check your connection and load the page again.`;
});
