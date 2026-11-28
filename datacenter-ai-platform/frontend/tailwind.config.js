/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        obsidian: '#060913',
        panel: '#0d1426',
        panelBorder: '#1b2642',
      },
    },
  },
  plugins: [],
}
