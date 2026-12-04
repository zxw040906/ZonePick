// 每个步数区间保留首尾和极值，输出按原观测顺序排列。
export function envelope(rows, x, y, xmin, xmax, width) {
  const bins = Math.max(1, Math.floor(width / 4));
  if (rows.length <= width || xmax <= xmin) return rows;
  const output = [];
  let bucket = [], current = -1;
  function flush() {
    if (!bucket.length) return;
    let min = 0, max = 0;
    for (let i = 1; i < bucket.length; i++) {
      if (Number(bucket[i][y]) < Number(bucket[min][y])) min = i;
      if (Number(bucket[i][y]) > Number(bucket[max][y])) max = i;
    }
    for (const i of [...new Set([0, min, max, bucket.length - 1])].sort((a,b)=>a-b)) output.push(bucket[i]);
    bucket = [];
  }
  for (const row of rows) {
    const bin = Math.min(bins - 1, Math.floor((row[x] - xmin) / (xmax - xmin) * bins));
    if (bin !== current) flush();
    current = bin;
    bucket.push(row);
  }
  flush();
  return output;
}
