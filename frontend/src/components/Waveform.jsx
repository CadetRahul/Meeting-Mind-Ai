const BAR_COUNT = 28;

// Deterministic pseudo-random heights so the idle waveform looks like a
// real recording rather than a uniform equalizer.
const HEIGHTS = Array.from({ length: BAR_COUNT }, (_, i) => {
  const seed = Math.sin(i * 12.9898) * 43758.5453;
  return 0.25 + (seed - Math.floor(seed)) * 0.75;
});

export default function Waveform({ active = false }) {
  return (
    <div className={`waveform ${active ? "waveform-active" : ""}`} aria-hidden="true">
      {HEIGHTS.map((h, i) => (
        <span
          key={i}
          className="waveform-bar"
          style={{
            "--h": h,
            "--delay": `${(i % 7) * 0.09}s`,
          }}
        />
      ))}
    </div>
  );
}
