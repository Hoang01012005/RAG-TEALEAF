const token = (name) => `rgb(var(--${name}) / <alpha-value>)`;

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        display: ['Newsreader', 'Georgia', 'serif'],
        sans: ['"Be Vietnam Pro"', 'system-ui', '-apple-system', 'sans-serif'],
      },
      keyframes: {
        rise: { from: { transform: 'translateY(14px)', opacity: '0' } },
        fill: { from: { transform: 'scaleX(0)' } },
        sprout: { from: { strokeDashoffset: '1' }, '55%, to': { strokeDashoffset: '0' } },
      },
      animation: {
        rise: 'rise 0.5s cubic-bezier(0.16, 1, 0.3, 1) backwards',
        fill: 'fill 0.9s cubic-bezier(0.16, 1, 0.3, 1) backwards',
        sprout: 'sprout 1.8s cubic-bezier(0.65, 0, 0.35, 1) infinite alternate',
      },
      colors: {
        primary: {
          DEFAULT: token('color-primary'),
          hover: token('color-primary-hover'),
          soft: token('color-primary-soft'),
        },
        'on-primary': token('color-on-primary'),
        bud: token('color-bud'),
        ink: token('color-ink'),
        cream: token('color-cream'),
        background: token('color-background'),
        card: token('color-card'),
        hover: token('color-hover'),
        border: token('color-border'),
        text: token('color-text'),
        muted: token('color-muted'),
        side: {
          DEFAULT: token('color-side'),
          hover: token('color-side-hover'),
          active: token('color-side-active'),
          border: token('color-side-border'),
          text: token('color-side-text'),
          muted: token('color-side-muted'),
        },
        warning: {
          DEFAULT: token('color-warning'),
          soft: token('color-warning-soft'),
          border: token('color-warning-border'),
        },
        danger: {
          DEFAULT: token('color-danger'),
          soft: token('color-danger-soft'),
          border: token('color-danger-border'),
        },
        hill: {
          sky: token('hill-sky'),
          far: token('hill-far'),
          mid: token('hill-mid'),
          near: token('hill-near'),
          bush: token('hill-bush'),
        },
      },
    },
  },
  plugins: [],
};
