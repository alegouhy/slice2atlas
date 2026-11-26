const IMG = /\.(jpe?g|png|webp|gif|bmp|avif)$/i;

// histo/index.json lists the images (needed on static hosts); otherwise parse the server's directory listing
export async function listImages(dir) {
  try {
    const j = await fetch(`${dir}index.json`);
    if (j.ok) return (await j.json()).filter(n => IMG.test(n));
  } catch {}
  try {
    const r = await fetch(dir);
    if (!r.ok) return [];
    const html = await r.text();
    return [...new Set([...html.matchAll(/href="([^"?#]+)"/g)].map(m => decodeURIComponent(m[1])).filter(h => IMG.test(h)))].sort();
  } catch { return []; }
}

export const isImage = f => f.type.startsWith('image/') || IMG.test(f.name);

export async function decode(blob, maxSize) {
  const full = await createImageBitmap(blob);
  const w = full.width, h = full.height, k = Math.min(1, maxSize / Math.max(w, h));
  const bmp = k < 1 ? await createImageBitmap(blob, { resizeWidth: Math.round(w * k), resizeHeight: Math.round(h * k), resizeQuality: 'high' }) : full;
  if (bmp !== full) full.close();
  const small = await createImageBitmap(blob, { resizeWidth: 64, resizeHeight: 64 });
  const g = new OffscreenCanvas(64, 64).getContext('2d');
  g.drawImage(small, 0, 0);
  small.close();
  const d = g.getImageData(0, 0, 64, 64).data, ch = [[], [], []];
  for (let i = 0; i < 64; i++) for (const [x, y] of [[i, 0], [i, 63], [0, i], [63, i]]) for (let c = 0; c < 3; c++) ch[c].push(d[(y * 64 + x) * 4 + c]);
  const bg = ch.map(a => a.sort((p, q) => p - q)[a.length >> 1] / 255);
  return { bmp, w, h, bg };
}
