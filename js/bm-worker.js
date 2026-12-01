import { run } from './bm.js';

onmessage = ({ data }) => {
  try { run(data, m => postMessage(m)); } catch (e) { postMessage({ error: e.message }); }
};
