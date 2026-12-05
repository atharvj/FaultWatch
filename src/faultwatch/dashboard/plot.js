const tickNumber = new Intl.NumberFormat('en', { maximumSignificantDigits: 5 });

export function plot(canvas, rows, series, domain, cursor) {
  const { width, height } = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext('2d');
  context.scale(ratio, ratio);
  const left = 56, right = width - 13, top = 13, bottom = height - 36;
  const { first, last, low, high } = domain;
  const x = cycle => left + (cycle - first) / (last - first || 1) * (right - left);
  const y = value => bottom - (value - low) / (high - low) * (bottom - top);

  context.font = '11px system-ui';
  context.textAlign = 'right';
  context.textBaseline = 'middle';
  context.fillStyle = '#506269';
  context.strokeStyle = '#dde5e3';
  for (let tick = 0; tick <= 4; tick++) {
    const value = low + (high - low) * tick / 4;
    const line = y(value);
    context.beginPath();
    context.moveTo(left, line);
    context.lineTo(right, line);
    context.stroke();
    context.fillText(tickNumber.format(value), left - 6, line, left - 8);
  }
  context.textAlign = 'center';
  const ticks = Math.min(Math.floor(width / 100), last - first);
  for (let tick = 0; tick <= ticks; tick++) {
    const cycle = ticks ? Math.round(first + (last - first) * tick / ticks) : first;
    context.fillText(cycle, x(cycle), bottom + 11);
  }
  context.fillText('Operating cycle', (left + right) / 2, height - 9);

  if (!rows.length) return () => null;
  const cursorX = x(rows[cursor].cycle);
  context.strokeStyle = '#779191';
  context.beginPath();
  context.moveTo(cursorX, top);
  context.lineTo(cursorX, bottom);
  context.stroke();

  for (const { value, color, dash = [] } of series) {
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.setLineDash(dash);
    context.beginPath();
    let previous = null;
    for (const row of rows) {
      const reading = value(row);
      if (reading == null) {
        previous = null;
        continue;
      }
      if (previous === row.cycle - 1) context.lineTo(x(row.cycle), y(reading));
      else context.moveTo(x(row.cycle), y(reading));
      previous = row.cycle;
    }
    context.stroke();
    context.setLineDash([]);

    const selected = value(rows[cursor]);
    if (selected != null) {
      context.fillStyle = color;
      context.beginPath();
      context.arc(cursorX, y(selected), 3.8, 0, Math.PI * 2);
      context.fill();
    }
  }

  return offset => {
    const cycle = first + (offset - left) / (right - left) * (last - first);
    const closest = rows.findIndex(row => row.cycle >= cycle);
    if (closest < 0) return rows.length - 1;
    if (closest === 0 || cycle - rows[closest - 1].cycle >= rows[closest].cycle - cycle) {
      return closest;
    }
    return closest - 1;
  };
}
