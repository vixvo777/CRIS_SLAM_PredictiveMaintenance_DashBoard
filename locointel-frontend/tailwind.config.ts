/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        primary:   "#1d4ed8",
        danger:    "#dc2626",
        warning:   "#d97706",
        success:   "#16a34a",
        muted:     "#6b7280",
        border:    "#e5e7eb",
        surface:   "#f9fafb",
        "surface-2": "#f3f4f6",
      },
      fontFamily: { sans: ["Inter", "system-ui", "sans-serif"] },
    },
  },
  plugins: [],
};