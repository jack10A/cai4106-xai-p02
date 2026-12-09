import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        surface: "#faf8ff",
        "surface-lowest": "#ffffff",
        "surface-low": "#f2f3ff",
        "surface-container": "#eaedff",
        "surface-high": "#e2e7ff",
        "surface-highest": "#dae2fd",
        "on-surface": "#131b2e",
        "on-surface-variant": "#464555",
        outline: "#777587",
        "outline-variant": "#c7c4d8",
        primary: "#3525cd",
        "primary-container": "#4f46e5",
        "primary-fixed": "#e2dfff",
        "on-primary": "#ffffff",
        "on-primary-fixed": "#0f0069",
        secondary: "#855300",
        "secondary-container": "#fea619",
        "secondary-fixed": "#ffddb8",
        "on-secondary-fixed": "#2a1700",
        tertiary: "#681da5",
        "tertiary-container": "#823cbf",
        "tertiary-fixed": "#f1dbff",
        "tertiary-fixed-dim": "#dfb7ff",
        "on-tertiary-fixed": "#2d0050",
        error: "#ba1a1a",
        "error-container": "#ffdad6",
        "on-error-container": "#93000a",
      },
      boxShadow: {
        card: "0 1px 2px rgba(15,23,42,0.04), 0 8px 24px rgba(15,23,42,0.04)",
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
