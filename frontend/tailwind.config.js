/** @type {import('tailwindcss').Config} */
/* 慧察视觉体系：黑板绿 + 粉笔白 + 朱砂红。primary/success/warning/error 全部映射到这套语义色。 */
export default {
  content: ['./index.html', './src/**/*.{vue,js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        paper: '#F5F6F2',
        panel: '#FFFFFF',
        ink: {
          DEFAULT: '#15211C',
          2: '#5A6B63',
          3: '#8A978F'
        },
        line: {
          DEFAULT: '#DDE3DC',
          soft: '#EDF1EC'
        },
        board: {
          50: '#EEF4F0', 100: '#DCE9E1', 200: '#B9D2C4', 300: '#8FB5A0',
          400: '#5E9579', 500: '#3B7A5F', 600: '#2A6350', 700: '#1F4A3C',
          800: '#183A2F', 900: '#102821'
        },
        cinnabar: {
          50: '#FBEEEA', 100: '#F6D9D1', 200: '#EDB7AA',
          500: '#C8452C', 600: '#AD3A24', 700: '#8E2F1D'
        },
        ochre: {
          50: '#FAF3E3', 100: '#F3E4C0', 200: '#E7CE94',
          500: '#B8862B', 600: '#996F20', 700: '#7A5818'
        },
        inkblue: {
          50: '#EDF2F7', 100: '#D8E3EE',
          500: '#2F5D8A', 600: '#254B70'
        },
        primary: {
          50: '#EEF4F0', 100: '#DCE9E1', 200: '#B9D2C4', 300: '#8FB5A0',
          400: '#5E9579', 500: '#3B7A5F', 600: '#2A6350', 700: '#1F4A3C',
          800: '#183A2F', 900: '#102821'
        },
        success: {
          50: '#EEF4F0', 100: '#DCE9E1', 200: '#B9D2C4', 300: '#8FB5A0',
          400: '#5E9579', 500: '#3B7A5F', 600: '#2A6350', 700: '#1F4A3C',
          800: '#183A2F', 900: '#102821'
        },
        warning: {
          50: '#FAF3E3', 100: '#F3E4C0', 200: '#E7CE94', 300: '#D8B45F',
          400: '#C69A3D', 500: '#B8862B', 600: '#996F20', 700: '#7A5818',
          800: '#5E4312', 900: '#45310D'
        },
        error: {
          50: '#FBEEEA', 100: '#F6D9D1', 200: '#EDB7AA', 300: '#E08E7C',
          400: '#D4664E', 500: '#C8452C', 600: '#AD3A24', 700: '#8E2F1D',
          800: '#6E2416', 900: '#521B10'
        },
        /* 专注度四档：绿 → 橄榄 → 赭 → 朱砂 */
        lv0: '#2A7A5C', lv1: '#7FA650', lv2: '#C08A2E', lv3: '#C8452C'
      },
      fontFamily: {
        sans: ['"Microsoft YaHei UI"', '"Microsoft YaHei"', '"PingFang SC"',
               '"Hiragino Sans GB"', 'system-ui', 'sans-serif'],
        kai: ['"KaiTi"', '"Kaiti SC"', '"STKaiti"', '楷体', '"Microsoft YaHei"', 'serif'],
        num: ['Bahnschrift', '"DIN Alternate"', '"Segoe UI"', '"Microsoft YaHei"', 'sans-serif']
      },
      borderRadius: {
        panel: '6px',
        ctl: '4px'
      }
    }
  },
  plugins: []
}
