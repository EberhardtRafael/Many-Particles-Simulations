"use client";

// Hubble's "tuning fork" (1936): galaxy shapes from round ellipticals, through
// lenticulars, to spirals with smaller bulges and looser arms (upper prong)
// or with a bar (lower prong); irregulars aside. Drawn as small sketches;
// the types this run uses are ringed, and clicking one picks it (when the
// tab offers it).

const ARM = "rgba(150,185,255,0.95)";
const OLD = "rgba(255,214,160,0.95)";

// Two logarithmic spiral arms from radius r0, opening by `pitch` (radians
// per turn: bigger = looser), rotated by `start`.
function arms(cx, cy, r0, rMax, pitch, start = 0) {
  return [0, Math.PI].map((phase) => {
    const pts = [];
    for (let t = 0; t <= 2.6 * Math.PI; t += 0.15) {
      const r = r0 * Math.exp(pitch * t);
      if (r > rMax) break;
      const a = t + phase + start;
      pts.push(`${(cx + r * Math.cos(a)).toFixed(1)},${(cy + 0.55 * r * Math.sin(a)).toFixed(1)}`);
    }
    return `M${pts.join(" L")}`;
  });
}

function Shape({ code, cx, cy }) {
  if (code.startsWith("E")) {
    const n = +code.slice(1);
    return <ellipse cx={cx} cy={cy} rx={12} ry={12 * (1 - n / 10)} fill="url(#hf-old)" />;
  }
  if (code === "S0") {
    return (
      <>
        <ellipse cx={cx} cy={cy} rx={15} ry={5} fill="url(#hf-old)" opacity="0.7" />
        <circle cx={cx} cy={cy} r={4.5} fill={OLD} />
      </>
    );
  }
  if (code === "Irr") {
    return [
      [-7, -3, 4],
      [4, -5, 3],
      [6, 4, 4.5],
      [-3, 6, 3],
      [0, 0, 2.5],
    ].map(([dx, dy, r], k) => (
      <circle key={k} cx={cx + dx} cy={cy + dy} r={r} fill={ARM} opacity="0.75" />
    ));
  }
  const barred = code.startsWith("SB");
  const sub = code.slice(-1); // a, b or c
  const bulge = { a: 5, b: 3.5, c: 2.2 }[sub];
  const pitch = { a: 0.12, b: 0.2, c: 0.3 }[sub];
  if (barred) {
    const L = 7;
    return (
      <>
        <rect x={cx - L} y={cy - 1.4} width={2 * L} height={2.8} rx={1.4} fill={OLD} />
        {[1, -1].map((side) => (
          <path
            key={side}
            d={`M${cx + side * L},${cy} Q${cx + side * (L + 6)},${cy + side * 1} ${cx + side * (L + 5)},${cy + side * 7} T${cx - side * 2},${cy + side * 9}`}
            stroke={ARM}
            strokeWidth="1.6"
            fill="none"
            strokeLinecap="round"
          />
        ))}
        <circle cx={cx} cy={cy} r={bulge * 0.8} fill={OLD} />
      </>
    );
  }
  return (
    <>
      {arms(cx, cy, bulge, 16, pitch).map((d, k) => (
        <path key={k} d={d} stroke={ARM} strokeWidth="1.6" fill="none" strokeLinecap="round" />
      ))}
      <circle cx={cx} cy={cy} r={bulge} fill={OLD} />
    </>
  );
}

const LAYOUT = [
  ["E0", 22, 75],
  ["E3", 58, 75],
  ["E6", 94, 75],
  ["S0", 140, 75],
  ["Sa", 192, 30],
  ["Sb", 240, 30],
  ["Sc", 288, 30],
  ["SBa", 192, 122],
  ["SBb", 240, 122],
  ["SBc", 288, 122],
  ["Irr", 288, 76],
];

// marks: { code: "first" | "second" | "both" | true }, onPick(code) or null.
export default function HubbleFork({ marks = {}, onPick = null, caption, title }) {
  return (
    <figure className="hubble-fork" title={title}>
      <svg viewBox="0 0 320 150" role="img" aria-label="Hubble's tuning fork of galaxy types">
        <defs>
          <radialGradient id="hf-old">
            <stop offset="0" stopColor="rgb(255,236,200)" />
            <stop offset="1" stopColor="rgba(255,170,110,0.15)" />
          </radialGradient>
        </defs>
        <path d="M108,75 L124,75 M156,75 L168,75 L178,30 M168,75 L178,122" className="hf-line" />
        {LAYOUT.map(([code, cx, cy]) => {
          const mark = marks[code];
          const pickable = !!onPick && onPick(code, true);
          return (
            <g
              key={code}
              className={`hf-item${pickable ? " pickable" : ""}`}
              onClick={pickable ? () => onPick(code) : undefined}
              role={pickable ? "button" : undefined}
              tabIndex={pickable ? 0 : undefined}
              aria-label={pickable ? `Pick ${code}` : code}
              onKeyDown={
                pickable
                  ? (e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        onPick(code);
                      }
                    }
                  : undefined
              }
            >
              <rect x={cx - 21} y={cy - 19} width={42} height={42} rx={8} className="hf-hit" />
              {mark && (
                <rect
                  x={cx - 20}
                  y={cy - 18}
                  width={40}
                  height={40}
                  rx={8}
                  className={`hf-mark ${mark === true ? "first" : mark}`}
                />
              )}
              <Shape code={code} cx={cx} cy={cy - 2} />
              <text x={cx} y={cy + 21} textAnchor="middle" className="hf-label">
                {code}
              </text>
            </g>
          );
        })}
      </svg>
      {caption && <figcaption className="hint">{caption}</figcaption>}
    </figure>
  );
}
