// Reads every row of a CSV file, here in the browser.
const $ = (selector) => document.querySelector(selector);
const LIKELY = ['text', 'message', 'tweet_text', 'comment', 'content'];

export function parse(text) {
  const rows = [];
  let row = [], cell = '', quoted = false;
  text = text.replace(/^\ufeff/, '');
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; } else if (c === '"') quoted = false; else cell += c;
    } else if (c === '"' && cell === '') quoted = true;
    else if (c === ',') { row.push(cell); cell = ''; } else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(cell); rows.push(row); row = []; cell = '';
    } else cell += c;
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row); }
  return rows.filter((r) => r.length > 1 || r[0] !== '');
}

const quote = (value) => (/[",\n\r]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value);

export function files(guardian) {
  const outcome = $('.outcome'), choice = $('.column'), select = $('.column select');
  let rows = [], name = '';

  async function read() {
    const [names, ...body] = rows, column = Number(select.value), out = [[...names, 'verdict', 'hurtful', 'about']];
    const counts = { hurtful: 0, careful: 0, unsure: 0, fine: 0 };
    for (const [i, row] of body.entries()) {
      const reading = guardian.read(row[column] ?? '');
      counts[reading.verdict]++;
      out.push([...names.map((_, k) => row[k] ?? ''), reading.verdict, reading.hurtful.toFixed(3), reading.about ?? '']);
      if (i % 500 === 499) {
        outcome.textContent = `Reading… ${i + 1} of ${body.length}`;
        await new Promise((done) => { setTimeout(done); });
      }
    }
    outcome.innerHTML = `<strong></strong><p></p><button type="button">Download the result</button>`;
    outcome.querySelector('strong').textContent = `${counts.hurtful} of ${body.length} ${body.length === 1 ? 'message' : 'messages'} would hurt`;
    outcome.querySelector('p').textContent = `${counts.careful} more could be taken the wrong way. It can’t tell about ${counts.unsure}.`;
    outcome.querySelector('button').onclick = () => {
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob([out.map((r) => r.map(quote).join(',')).join('\r\n')], { type: 'text/csv' }));
      link.download = `${name.replace(/\.csv$/i, '')}-read.csv`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    };
  }

  $('.pick input').onchange = async (event) => {
    const [file] = event.target.files;
    if (!file) return;
    name = file.name;
    rows = parse(await file.text());
    choice.hidden = true;
    if (rows.length < 2) {
      outcome.textContent = 'This file has no rows to read. The first line should hold the column names.';
      return;
    }
    select.textContent = '';
    rows[0].forEach((title, i) => select.add(new Option(title || `Column ${i + 1}`, i)));
    const guess = rows[0].findIndex((title) => LIKELY.includes(title.trim().toLowerCase()));
    select.value = Math.max(0, guess);
    choice.hidden = rows[0].length < 2;
    await read();
    event.target.value = '';
  };
  select.onchange = read;
}
