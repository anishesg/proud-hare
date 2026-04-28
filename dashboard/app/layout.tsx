import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "proud-hare",
  description: "autonomous OSS contribution agent — operations console",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans antialiased">{children}</body>
    </html>
  );
}
