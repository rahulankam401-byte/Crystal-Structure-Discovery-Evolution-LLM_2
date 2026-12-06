/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#050914",
          900: "#0a1022",
          800: "#111b36",
          700: "#1b284d",
        },
      },
      boxShadow: {
        glow: "0 0 24px -6px rgba(56, 189, 248, 0.35)",
        "glow-violet": "0 0 24px -6px rgba(139, 92, 246, 0.35)",
      },
    },
  },
  plugins: [],
};
