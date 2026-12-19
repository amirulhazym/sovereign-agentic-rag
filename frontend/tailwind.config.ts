import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        canvas: "#fff",
        surface: "#fff",
        elevated: "#f6f4f0",
        borderSubtle: "#e7e4df",
        textPrimary: "#202126",
        textSecondary: "#676767",
        sovereign: "#b5450c",
        cloud: "#315584",
        warning: "#925000",
        danger: "#bd2d44",
        citationBg: "#fff4ea",
      },
      fontFamily: {
        sans: ["var(--font-sans)", "Inter", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "JetBrains Mono", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
