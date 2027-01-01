"use client";

import { motion, useReducedMotion } from "framer-motion";

// A caterpillar takes four bites out of a leaf's edge, then the leaf grows back (loop, ~7 s).
// Bite points lie on the leaf's lower edge (cubic Bezier at t = 0.25, 0.4, 0.55, 0.7); static if reduced motion.
const BITES = [
  [93, 45],
  [83, 60],
  [70.5, 72.5],
  [55.5, 81],
] as const;
const CYCLE = 7;
const STEP = 1.1; // seconds per bite
const times = (i: number) => {
  const t0 = (0.6 + i * STEP) / CYCLE;
  return [0, t0, t0 + 0.35 / CYCLE, 0.92, 1];
};

export function LeafMuncher({ className = "h-16 w-20" }: { className?: string }) {
  const still = useReducedMotion();
  const loop = { duration: CYCLE, repeat: Infinity, ease: "easeInOut" as const };
  // the caterpillar's head follows the bites, slightly outside the leaf
  const hx = BITES.map(([x]) => x + 7);
  const hy = BITES.map(([, y]) => y + 6);
  const headTimes = [0, ...BITES.map((_, i) => (0.6 + i * STEP) / CYCLE), 0.92, 1];
  return (
    <svg viewBox="0 0 124 104" className={className} role="img" aria-label="A caterpillar eating a leaf">
      <defs>
        <linearGradient id="lm-leaf" x1="0" y1="1" x2="1" y2="0">
          <stop offset="0" stopColor="#557D44" />
          <stop offset="1" stopColor="#7FB069" />
        </linearGradient>
        <mask id="lm-bites">
          <rect width="124" height="104" fill="white" />
          {BITES.map(([x, y], i) => (
            <motion.circle
              key={i}
              cx={x + 2}
              cy={y + 2}
              fill="black"
              initial={{ r: still ? (i < 2 ? 7 : 0) : 0 }}
              animate={still ? undefined : { r: [0, 0, 7.5, 7.5, 0] }}
              transition={still ? undefined : { ...loop, times: times(i) }}
            />
          ))}
        </mask>
      </defs>
      <g mask="url(#lm-bites)">
        <path d="M20 85 C 15 45, 55 12, 100 14 C 98 58, 62 92, 20 85 Z" fill="url(#lm-leaf)" />
        <path d="M20 85 Q 58 52 100 14" stroke="#E7F2E1" strokeWidth="1.6" fill="none" strokeLinecap="round" opacity="0.8" />
        {[0.3, 0.5, 0.7].map((t, i) => {
          const x = 20 + t * 80;
          const y = 85 - t * 71 + 6 * Math.sin(Math.PI * t);
          return <path key={i} d={`M${x} ${y} q 6 -12 2 -20`} stroke="#E7F2E1" strokeWidth="1" fill="none" opacity="0.55" />;
        })}
      </g>
      <path d="M20 85 q -6 6 -12 9" stroke="#557D44" strokeWidth="2.4" fill="none" strokeLinecap="round" />
      {/* caterpillar */}
      <motion.g
        initial={{ x: hx[1], y: hy[1] }}
        animate={still ? undefined : { x: [hx[0], ...hx, hx[3], hx[0]], y: [hy[0], ...hy, hy[3], hy[0]] }}
        transition={still ? undefined : { ...loop, times: headTimes }}
      >
        {[4, 3, 2, 1].map((k) => (
          <motion.circle
            key={k}
            cx={k * 5.2}
            cy={k * 3.6}
            r={4.2}
            fill={k % 2 ? "#E0A23B" : "#C8553D"}
            stroke="#9A3C29"
            strokeWidth="0.8"
            animate={still ? undefined : { y: [0, -1.8, 0] }}
            transition={still ? undefined : { duration: 0.55, repeat: Infinity, delay: k * 0.1, ease: "easeInOut" }}
          />
        ))}
        <circle cx="0" cy="0" r="4.8" fill="#9A3C29" />
        <circle cx="-1.6" cy="-1" r="1" fill="#FBFAF6" />
        <path d="M-2 -4 l -3 -4 M1 -4.5 l 1 -4.5" stroke="#9A3C29" strokeWidth="1" strokeLinecap="round" />
      </motion.g>
    </svg>
  );
}
