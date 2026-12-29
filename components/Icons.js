// Small monochrome line icons (they take the text colour): one per tab, plus
// the setup and charts toggles. 24×24 grid, 1.5 px strokes.

const PATHS = {
  // Star cluster: stars of different sizes crowding together.
  gravity: (
    <>
      <circle cx="12" cy="12" r="1.6" />
      <circle cx="7.5" cy="9" r="1" />
      <circle cx="15.5" cy="8" r="1.1" />
      <circle cx="9" cy="16" r="1.1" />
      <circle cx="16" cy="15.5" r="0.9" />
      <circle cx="4.5" cy="14" r="0.6" />
      <circle cx="19.5" cy="11" r="0.6" />
      <circle cx="12" cy="4.5" r="0.6" />
      <circle cx="13" cy="19.5" r="0.6" />
    </>
  ),
  // Galaxy: a two-armed spiral.
  galaxy: (
    <>
      <path d="M12 12c0-2.2 2-3.6 4-3 2.6.8 3.4 4.2 1.6 6.6-2.2 3-7 3.4-9.8.8" />
      <path d="M12 12c0 2.2-2 3.6-4 3-2.6-.8-3.4-4.2-1.6-6.6 2.2-3 7-3.4 9.8-.8" />
      <circle cx="12" cy="12" r="1" />
    </>
  ),
  // Tidal tails: two galaxies with tails curving away from each other.
  tidal: (
    <>
      <ellipse cx="8" cy="9" rx="3" ry="1.8" transform="rotate(-25 8 9)" />
      <ellipse cx="16" cy="15" rx="3" ry="1.8" transform="rotate(-25 16 15)" />
      <path d="M5.4 10.6C3 14 4 19 8.5 20.5" />
      <path d="M18.6 13.4C21 10 20 5 15.5 3.5" />
    </>
  ),
  // Rings: a planet with a tilted ring.
  rings: (
    <>
      <circle cx="12" cy="12" r="4.6" />
      <path d="M7.8 10.2C4.2 11.4 2.4 13 3 14.2c.9 1.8 6.4 1 12.2-1.8S22 6.6 21 4.8c-.5-1-2.6-1-5.4-.1" />
    </>
  ),
  // Classical particles: crossing orbits around a nucleus.
  classical: (
    <>
      <ellipse cx="12" cy="12" rx="9" ry="3.6" />
      <ellipse cx="12" cy="12" rx="9" ry="3.6" transform="rotate(60 12 12)" />
      <ellipse cx="12" cy="12" rx="9" ry="3.6" transform="rotate(120 12 12)" />
      <circle cx="12" cy="12" r="1.2" />
    </>
  ),
  // Bohr atom: allowed circular orbits (energy levels) and an electron.
  atomic: (
    <>
      <circle cx="12" cy="12" r="1.3" />
      <circle cx="12" cy="12" r="4.5" />
      <circle cx="12" cy="12" r="8.5" strokeDasharray="2 2.2" />
      <circle cx="16.5" cy="12" r="1" fill="currentColor" />
    </>
  ),
  // Setup: sliders.
  setup: (
    <>
      <path d="M4 7h10M18 7h2M4 17h2M10 17h10" />
      <circle cx="16" cy="7" r="2" />
      <circle cx="8" cy="17" r="2" />
    </>
  ),
  // Charts: a line chart on axes.
  charts: (
    <>
      <path d="M4 4v16h16" />
      <path d="M7 15l4-5 3 3 5-6" />
    </>
  ),
};

export default function Icon({ name, size = 20 }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {PATHS[name]}
    </svg>
  );
}
