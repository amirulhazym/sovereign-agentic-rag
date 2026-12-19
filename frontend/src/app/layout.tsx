import type { Metadata } from "next";
import "@fontsource-variable/inter";
import "@fontsource-variable/lora";
import "./globals.css";

export const metadata: Metadata = {
  title: "Agentic RAG",
  description: "Ask questions in English or Bahasa Melayu and check the sources in your documents.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="font-sans antialiased">{children}</body>
    </html>
  );
}
