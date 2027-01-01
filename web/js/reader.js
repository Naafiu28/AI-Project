// The person on the other side. The face follows what the message does to them.
const mix = (a, b, t) => a + (b - a) * t;

export function face(root) {
  const $ = (name) => root.querySelector(`[data-part="${name}"]`);
  const parts = Object.fromEntries(['head', 'body', 'browL', 'browR', 'mouth', 'smile', 'eyeL', 'eyeR', 'lidL', 'lidR', 'cheeks'].map((name) => [name, $(name)]));

  /** heat: how much it hurts. puzzled: it can't be understood. look: where the eyes go, -1 to 1 each way. shut: a blink. */
  return ({ heat, puzzled, look, shut }) => {
    const sad = Math.min(1, heat * 1.15), happy = Math.max(0, 1 - heat * 2.6) * (1 - puzzled);
    parts.head.setAttribute('transform', `translate(${mix(-6, 16, sad)} ${mix(0, 20, sad)}) rotate(${mix(mix(-3, 7, sad), 9, puzzled)} 220 350)`);
    parts.body.setAttribute('transform', `translate(${mix(0, 8, sad)} ${mix(0, 12, sad)})`);

    // Brows: outer end, top of the arch, inner end
    const lift = puzzled * 14;
    parts.browL.setAttribute('d', `M146 ${mix(190, 197, sad)}Q166 ${mix(172, 180, sad)} 196 ${mix(187, 173, sad)}`);
    parts.browR.setAttribute('d', `M294 ${mix(190, 197, sad) - lift}Q274 ${mix(172, 180, sad) - lift * 1.4} 244 ${mix(187, 173, sad) - lift}`);

    // When it hurts, the eyes leave the message and look down
    const x = mix(look.x * 9, 7, sad), y = mix(look.y * 7, 9, sad);
    parts.eyeL.setAttribute('transform', `translate(${x} ${y})`);
    parts.eyeR.setAttribute('transform', `translate(${x} ${y})`);
    const lid = Math.max(mix(0.06, 0.42, sad), shut);
    for (const [name, slope] of [['lidL', -1], ['lidR', 1]]) {
      const low = 200 + 52 * lid, tilt = 7 * sad * slope;
      const middle = name === 'lidL' ? 172 : 268;
      parts[name].setAttribute('d', `M${middle - 30} 190H${middle + 30}V${low - tilt}Q${middle} ${low - 5 + 9 * shut} ${middle - 30} ${low + tilt}Z`);
    }

    const wide = mix(mix(34, 19, sad), 17, puzzled), corner = mix(mix(289, 308, sad), 303, puzzled), dip = mix(mix(326, 294, sad), 300, puzzled);
    parts.mouth.setAttribute('d', `M${220 - wide} ${corner + puzzled * 5}Q220 ${dip} ${220 + wide} ${corner - puzzled * 5}`);
    parts.mouth.setAttribute('opacity', happy > 0.6 ? 0 : 1);
    parts.smile.setAttribute('opacity', happy > 0.6 ? 1 : 0);
    parts.smile.setAttribute('d', `M${220 - wide} ${corner}Q220 ${corner + 4} ${220 + wide} ${corner}Q${220 + wide * 0.75} ${dip + 2} 220 ${dip + 2}Q${220 - wide * 0.75} ${dip + 2} ${220 - wide} ${corner}Z`);
    parts.cheeks.setAttribute('opacity', mix(0.55, 0, Math.min(1, heat * 2)));
  };
}
