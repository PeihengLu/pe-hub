/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // MOSAICS Studio–inspired: oxblood header, beige cards, gold accent
        header: {
          DEFAULT: '#271416',
          raised: '#3a1f24',
          ink: '#f3ebe0',
          muted: '#c4b4a4',
          faint: '#8f8175',
          line: '#4d3338',
        },
        canvas: '#e8dfd0',
        surface: {
          DEFAULT: '#f5efe4',
          raised: '#fffaf2',
        },
        ink: {
          DEFAULT: '#2a1a1c',
          muted: '#5c4a45',
          faint: '#8a756c',
        },
        line: {
          DEFAULT: '#d4c4b0',
          strong: '#b8a48e',
        },
        primary: {
          50: '#faf3d9',
          100: '#f0e4b0',
          200: '#e2cb6a',
          300: '#d4b84a',
          500: '#d4af37',
          600: '#c9a227',
          700: '#a8841f',
        },
      },
    },
  },
  plugins: [],
}
