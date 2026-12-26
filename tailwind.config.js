/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './client/index.html',
    './client/src/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    extend: {
      fontFamily: {
        display: ['"Cinzel"', '"Noto Serif SC"', 'Georgia', 'serif'],
        sans: ['"Plus Jakarta Sans"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'ui-monospace', 'monospace'],
      },
      colors: {
        jade: {
          950: '#041a14',
          900: '#072a20',
          800: '#0c3d2e',
          700: '#125440',
          600: '#1a6e54',
          500: '#24916e',
        },
        lacquer: {
          900: '#2a0808',
          800: '#4a0d0d',
          700: '#781414',
          600: '#a31c1c',
        },
        gold: {
          300: '#f5dc93',
          400: '#e8c15a',
          500: '#d4a334',
          600: '#b0801e',
        },
      },
    },
  },
  plugins: [],
};
