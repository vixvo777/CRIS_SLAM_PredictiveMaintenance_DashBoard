import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "LocoIntel — Railway Fleet Intelligence",
  description: "AI-powered locomotive health monitoring and fault diagnostics",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="h-screen overflow-hidden bg-[#020817]">{children}</body>
    </html>
  );
}
