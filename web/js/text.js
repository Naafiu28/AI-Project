// guardian/text.py in JavaScript. tests/same.test.mjs checks that both give the same
// features and the same scores.

export const SIZE = 1 << 18, ABOUT_SIZE = 1 << 15;

const ABOUT = {
  religion: `muslim muslims islam islamic christian christians christianity catholic hindu hindus hinduism jew jews jewish judaism
    buddhist buddhists sikh mosque church temple synagogue quran koran bible allah god jesus prophet religion religious faith pray prayer
    prayers hijab imam priest atheist atheists ramadan eid puja`,
  ethnicity: `black blacks white whites asian asians african africans american americans indian indians pakistani bangladeshi bengali
    bangla chinese arab arabs mexican mexicans latino latina european nigerian english british race races racial racism racist ethnic
    ethnicity country countries immigrant immigrants foreigner foreigners refugee refugees skin colour color culture village villager
    palestinian israeli russian`,
  gender: `woman women girl girls girlfriend female females feminist feminists feminism lady ladies man men boy boys boyfriend male males
    gay gays lesbian lesbians trans transgender bisexual queer gender sexist sexism sex wife husband mother father mom mum dad sister
    brother daughter son`,
  school: `school schools highschool high class classes classroom teacher teachers student students university college exam exams homework
    teen teens teenager teenagers kid kids child children bully bullies bullied bullying bullys age old young older younger`,
};
export const TOPIC_OF = new Map(Object.entries(ABOUT).flatMap(([topic, words]) => words.trim().split(/\s+/).map((word) => [word, topic])));

const SHORT = {
  u: 'you', ur: 'your', r: 'are', ya: 'you', yall: 'you', youre: 'you are', im: 'i am', dont: 'do not', cant: 'can not',
  wont: 'will not', isnt: 'is not', arent: 'are not', didnt: 'did not', doesnt: 'does not', wasnt: 'was not', aint: 'is not',
  couldnt: 'could not', wouldnt: 'would not', shouldnt: 'should not', gonna: 'going to', wanna: 'want to', cannot: 'can not',
  ppl: 'people', pls: 'please', plz: 'please', thx: 'thanks', stfu: 'shut up', gtfo: 'get out', nobodys: 'nobody', noone: 'nobody',
};
const ENDINGS = [["n't", ' not'], ["'re", ' are'], ["'ve", ' have'], ["'ll", ' will'], ["'d", ' would'], ["'m", ' am'], ["'s", '']];
const WHO = {
  i: 'me', me: 'me', my: 'me', myself: 'me', we: 'me', our: 'me', us: 'me', you: 'you', your: 'you', yours: 'you', yourself: 'you',
  he: 'they', she: 'they', they: 'they', him: 'they', her: 'they', them: 'they', his: 'they', their: 'they', it: 'it', this: 'it', that: 'it',
};
const NOT = new Set(['not', 'never', 'no', 'nobody', 'without', 'nor', 'neither']);
const SMALL = new Set(`a an the and or but if so as at by for from in into of on off to up out over with about after before again then than there here when
  where why how what which who whom this that these those it its i me my myself we us our you your yours yourself he him his she her hers they
  them their is am are was were be been being do does did have has had can could will would shall should may might must just also too very all
  any some more most such only own same other each both few lot one two im ill get got go going went say says said know think see look make
  made want like now today really even still back way much many because while through lol haha yes yeah ok okay rt via amp
  not never no nor`.split(/\s+/));
const LOOKALIKE = { 0: 'o', 1: 'i', 3: 'e', 4: 'a', 5: 's', 7: 't', '@': 'a', $: 's', '!': 'i', '*': '', '’': "'", '‘': "'", '`': "'" };
const WHOLE = { 'ca not': 'can not', 'wo not': 'will not', 'sha not': 'shall not' };
const has = (object, key) => Object.hasOwn(object, key);
const count = (string) => [...string].length;

// "stupiiiid" is "stupid" and "gooood" is "good"
const unstretched = (word) => word.replace(/(.)\1{2,}/g, (run, letter, at) => {
  const twice = ('eo'.includes(letter) && at + run.length < word.length) || (letter === 'l' && at > 0 && 'aeiu'.includes(word[at - 1]));
  return twice ? letter + letter : letter;
});

export function wordsOf(text) {
  let low = text.normalize('NFKC').toLowerCase();
  if (count(low) !== count(text)) low = count(text.toLowerCase()) === count(text) ? text.toLowerCase() : low;
  const blank = (found) => ' '.repeat(count(found));
  low = low.replace(/(?:https?:\/\/|www\.)\S+/gu, blank).replace(/(?<![\p{L}\p{N}_.])@[\p{L}\p{N}_]+/gu, blank);
  const words = [];
  let who = '', denied = 0, lastEnd = 0;
  for (const found of low.matchAll(/[a-z0-9@$!*'’‘`]*[a-z][a-z0-9@$!*'’‘`]*/g)) {
    let raw = found[0];
    const start = found.index;
    raw = raw.replace(/[!*'’‘`]+$/, '');
    if (!raw) continue;
    if (/[.,;:?!\n]/.test(low.slice(lastEnd, start))) denied = 0;
    const end = lastEnd = start + raw.length;
    let plain = [...raw].map((ch) => (has(LOOKALIKE, ch) ? LOOKALIKE[ch] : ch)).join('');
    plain = unstretched(plain);
    for (const [ending, full] of ENDINGS) {
      if (plain.endsWith(ending)) { plain = plain.slice(0, -ending.length) + full; break; }
    }
    plain = plain.replaceAll("'", '');
    if (has(WHOLE, plain)) plain = WHOLE[plain];
    for (const word of (has(SHORT, plain) ? SHORT[plain] : plain).split(/\s+/).filter(Boolean)) {
      words.push({ word, start, end, who, denied: denied > 0 });
      denied = NOT.has(word) ? 4 : Math.max(0, denied - 1);
      if (has(WHO, word)) who = WHO[word];
    }
  }
  // Places are counted in letters, like in Python, so an emoji is one and not two
  const units = [];
  let letter = 0;
  for (const ch of low) { for (let i = 0; i < ch.length; i++) units.push(letter); letter++; }
  units.push(letter);
  return words.map((w) => ({ ...w, start: units[w.start], end: units[w.end] }));
}

const utf8 = new TextEncoder();
export function fnv(text) {
  let value = 0x811c9dc5;
  for (const byte of utf8.encode(text)) value = Math.imul(value ^ byte, 0x01000193) >>> 0;
  return value;
}

export function features(text) {
  const words = wordsOf(text);
  const plain = words.map(({ word }) => (TOPIC_OF.has(word) ? `<${TOPIC_OF.get(word)}>` : word));
  const found = new Map();
  const add = (name, places) => {
    const index = fnv(name) & (SIZE - 1);
    let entry = found.get(index);
    if (!entry) found.set(index, entry = { times: 0, kind: name[0], places: [] });
    entry.times++;
    entry.places.push(...places);
  };
  const isTopic = (i) => plain[i].startsWith('<');
  words.forEach((word, i) => {
    const mark = word.denied ? 'not ' : '';
    if (!isTopic(i) && !SMALL.has(plain[i])) {
      add(`w:${mark}${plain[i]}`, [i]);
      if (word.who) add(`t:${word.who}>${mark}${plain[i]}`, [i]);
      if (plain[i].length > 3) {
        const shape = `_${plain[i]}_`;
        for (const size of [3, 4, 5]) for (let at = 0; at + size <= shape.length; at++) add(`c:${mark}${shape.slice(at, at + size)}`, [i]);
      }
    }
    if (i && !(isTopic(i) && isTopic(i - 1))) add(`w:${plain[i - 1]} ${plain[i]}`, [i - 1, i]);
    if (i > 1 && !isTopic(i) && !isTopic(i - 1) && !isTopic(i - 2)) add(`w:${plain[i - 2]} ${plain[i - 1]} ${plain[i]}`, [i - 2, i - 1, i]);
  });
  const values = new Map(), places = new Map();
  for (const [kinds, share] of [['wt', 1], ['c', 0.6]]) {
    const group = [...found].filter(([, entry]) => kinds.includes(entry.kind)).map(([index, entry]) => [index, 1 + Math.log(entry.times), entry.places]);
    const size = Math.sqrt(group.reduce((sum, [, v]) => sum + v * v, 0));
    for (const [index, v, where] of group) {
      values.set(index, share * v / size);
      places.set(index, where);
    }
  }
  return { values, places, words };
}

export function aboutFeatures(text) {
  const words = wordsOf(text).map(({ word }) => word);
  const names = new Set([...words.map((w) => `a:${w}`), ...words.filter((w) => TOPIC_OF.has(w)).map((w) => `a:<${TOPIC_OF.get(w)}>`)]);
  const indexes = new Set([...names].map((name) => fnv(name) & (ABOUT_SIZE - 1)));
  return new Map([...indexes].map((index) => [index, 1 / Math.sqrt(indexes.size)]));
}

const MET_BITS = 1 << 18;
export const metBits = (word) => [0, 1, 2, 3].map((i) => fnv(`${i}:${word}`) & (MET_BITS - 1));
