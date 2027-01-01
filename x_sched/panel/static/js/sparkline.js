/* Small charts without axes. Their points are [x, y] in the units of the drawing. */

/** Cut points [time, …] where more than `gap` seconds are missing. */
export function pieces(points, gap) {
  const all = [];
  for (const point of points) {
    const piece = all.at(-1);
    if (piece && point[0] - piece.at(-1)[0] <= gap) piece.push(point);
    else all.push([point]);
  }
  return all;
}

const text = ([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`;

export const straight = (points) => "M" + points.map(text).join("L");

/** A smooth line that never goes beyond its points (a monotone cubic after Fritsch and Carlson). */
export function curve(points) {
  const last = points.length - 1;
  const slopes = points.slice(1).map(([x, y], i) => (y - points[i][1]) / (x - points[i][0] || 1));
  const tangents = points.map((_, i) => {
    if (i === 0 || i === last) return slopes[Math.min(i, last - 1)] || 0;
    return slopes[i - 1] * slopes[i] <= 0 ? 0 : (slopes[i - 1] + slopes[i]) / 2;
  });
  slopes.forEach((slope, i) => {
    if (!slope) {
      tangents[i] = tangents[i + 1] = 0;
      return;
    }
    const length = Math.hypot(tangents[i] / slope, tangents[i + 1] / slope);
    if (length > 3) {
      tangents[i] *= 3 / length;
      tangents[i + 1] *= 3 / length;
    }
  });
  let path = "M" + text(points[0]);
  for (let i = 0; i < last; i += 1) {
    const [x0, y0] = points[i];
    const [x1, y1] = points[i + 1];
    const third = (x1 - x0) / 3;
    path += `C${text([x0 + third, y0 + tangents[i] * third])} ${text([x1 - third, y1 - tangents[i + 1] * third])} ${text([x1, y1])}`;
  }
  return path;
}

/** The area between a line and the bottom of the drawing. */
export const areaUnder = (path, points, bottom) =>
  `M${text([points[0][0], bottom])}L${path.slice(1)}L${text([points.at(-1)[0], bottom])}Z`;
