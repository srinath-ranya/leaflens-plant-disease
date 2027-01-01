import type { Config } from "tailwindcss";
import typography from "@tailwindcss/typography";

// Botanical palette (CAPSTONE.md §3.4). Contrast of ink/forest on cream checked >= 4.5:1.
const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        cream: { DEFAULT: "#F7F5EF", 50: "#FBFAF6", 100: "#F7F5EF", 200: "#EDE9DD", 300: "#DDD7C5" },
        forest: { DEFAULT: "#1F4D3A", 50: "#E8F0EC", 100: "#CFE0D7", 300: "#7FA592", 500: "#2E6B52", 700: "#1F4D3A", 900: "#12302A" },
        leaf: { DEFAULT: "#7FB069", 100: "#E7F2E1", 300: "#AFCF9F", 500: "#7FB069", 700: "#557D44" },
        terracotta: { DEFAULT: "#C8553D", 100: "#F7E1DB", 300: "#E39A88", 500: "#C8553D", 700: "#9A3C29" },
        amber: { DEFAULT: "#E0A23B", 100: "#FAEBD0", 500: "#E0A23B", 700: "#9C6A16" },
        ink: { DEFAULT: "#1B2420", 500: "#4A5751", 400: "#6B7872", 300: "#9AA59F" },
      },
      fontFamily: {
        display: ["var(--font-fraunces)", "Georgia", "serif"],
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
      },
      boxShadow: {
        card: "0 1px 2px rgba(27,36,32,0.04), 0 8px 24px -12px rgba(27,36,32,0.12)",
        lift: "0 2px 4px rgba(27,36,32,0.06), 0 18px 40px -18px rgba(31,77,58,0.35)",
      },
      keyframes: {
        shimmer: { "0%": { backgroundPosition: "-400px 0" }, "100%": { backgroundPosition: "400px 0" } },
        scan: { "0%": { transform: "translateY(-100%)" }, "100%": { transform: "translateY(100%)" } },
      },
      animation: { shimmer: "shimmer 1.4s linear infinite", scan: "scan 1.6s ease-in-out infinite" },
    },
  },
  plugins: [typography],
};
export default config;
