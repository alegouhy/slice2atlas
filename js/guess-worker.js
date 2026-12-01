import { evaluate } from './guess.js';

let level;
onmessage = ({ data: m }) => {
  if (m.level) { level = m.level; return; }
  try { postMessage({ id: m.id, r: evaluate(level, m.plane, m.B0, m.flip) }); } catch (e) { postMessage({ error: e.message }); }
};
