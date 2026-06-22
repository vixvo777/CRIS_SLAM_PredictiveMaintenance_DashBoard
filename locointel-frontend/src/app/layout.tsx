import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "LocoIntel — Locomotive Fleet Intelligence",
  description: "Real-time locomotive health monitoring and fault diagnostics",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="h-screen overflow-hidden bg-gray-50">{children}</body>
    </html>
  );
}