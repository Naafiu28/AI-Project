// guardian/model.py in JavaScript. Everything happens on this device; no message is sent anywhere.
import { TOPIC_OF, aboutFeatures, features, metBits, wordsOf } from './text.js';

export const HURTS = 0.5, CAREFUL = 0.35;
const DISTRESS = /\b(?:i|me|my)\b[^.!?\n]{0,40}\b(?:want to die|wanna die|kill myself|end my life|hurt myself|harm myself|cut myself|suicide|suicidal|better off dead)\b|\b(?:do not|don't|dont) want to (?:live|be alive|exist)\b/i;

export class Guardian {
  constructor(card, attack, about, met) {
    Object.assign(this, { card, attack, about, met });
  }

  static async load(folder = 'model/') {
    const file = async (name) => {
      const answer = await fetch(folder + name);
      if (!answer.ok) throw new Error(`The model didn't load (${name}).`);
      return answer;
    };
    const [card, attack, about, met] = await Promise.all([file('model.json').then((a) => a.json()),
      ...['attack.bin', 'about.bin', 'met.bin'].map((name) => file(name).then((a) => a.arrayBuffer()))]);
    return new Guardian(card, new Int8Array(attack), new Int8Array(about), new Uint8Array(met));
  }

  read(message) {
    const { values, places, words } = features(message);
    const { bias, scale, slope } = this.card.attack;
    const push = words.map(() => 0);
    let total = bias;
    for (const [index, value] of values) {
      const weight = this.attack[index];
      if (!weight) continue;
      const part = weight * scale * value;
      total += part;
      for (const place of places.get(index)) push[place] += part / places.get(index).length;
    }
    const hurtful = 1 / (1 + Math.exp(-total * slope));
    const met = words.filter(({ word }) => metBits(word).every((bit) => (this.met[bit >> 3] >> (bit & 7)) & 1)).length;
    const known = words.length ? met / words.length : 0;
    const verdict = known < 0.6 ? 'unsure' : hurtful >= HURTS ? 'hurtful' : hurtful >= CAREFUL ? 'careful' : 'fine';
    const letters = [...message], merged = [];
    words.forEach(({ start, end }, i) => {
      const last = merged.at(-1);
      if (last?.start === start) last.push += push[i];
      else merged.push({ text: letters.slice(start, end).join(''), start, end, push: push[i] });
    });
    return { hurtful, verdict, about: this.topic(message), words: merged, known, distress: DISTRESS.test(message) };
  }

  topic(message) {
    const { bias, scale, classes } = this.card.about;
    const scores = [...bias];
    for (const [index, value] of aboutFeatures(message)) {
      for (let k = 0; k < classes.length; k++) scores[k] += this.about[index * classes.length + k] * scale * value;
    }
    const best = classes[scores.indexOf(Math.max(...scores))];
    if (best !== 'none') return best;
    // The tweets about school are nearly all about bullies, so a quiet school day needs a second look
    const named = wordsOf(message).map(({ word }) => TOPIC_OF.get(word));
    return ['religion', 'school'].find((one) => named.filter((other) => other === one).length > 1) ?? null;
  }
}
