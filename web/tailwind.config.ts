import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: { DEFAULT: "#1B2A41", soft: "#44536B", faint: "#8A94A6" },
        paper: "#FFFFFF",
        panel: "#EEF1F5",
        rule: "#D3D9E2",
        marker: { DEFAULT: "#FFE45C", deep: "#F5CF1F" },
        danger: "#A3312B",
      },
      fontFamily: {
        sans: ["var(--font-plex)", "system-ui", "sans-serif"],
        serif: ["var(--font-serif)", "Georgia", "serif"],
      },
      keyframes: {
        "slide-in": { from: { transform: "translateX(24px)", opacity: "0" }, to: { transform: "none", opacity: "1" } },
      },
      animation: { "slide-in": "slide-in 180ms ease-out" },
    },
  },
  plugins: [],
};
export default config;
