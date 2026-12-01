const CODE = 'alegouhy';  // GoatCounter site code (xxx in xxx.goatcounter.com); empty = off

if (CODE && location.hostname === 'alegouhy.github.io') {
  const s = document.createElement('script');
  s.dataset.goatcounter = `https://${CODE}.goatcounter.com/count`;
  s.integrity = 'sha384-atnOLvQb9t+jTSipvd75X2yginT4PjVbqDdlJAmxMm+wYElFmeR6EmLP5bYeoRVQ';
  s.crossOrigin = 'anonymous';
  s.src = 'https://gc.zgo.at/count.v5.js';
  document.head.append(s);
}

// fixed names only, never file names or data; count() throws when site storage is blocked
export function hit(path) {
  try { window.goatcounter?.count?.({ path, event: true }); } catch {}
}
