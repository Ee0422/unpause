import type { Metadata } from "next";
import { Inter, Instrument_Serif } from "next/font/google";
import "./globals.css";
import { SiteHeader, SiteFooter } from "@/components/chrome";
import { ButtonEffects, SweepEffects, RevealInit } from "@/lib/reveal";
import RoomChrome from "@/components/room-chrome";

const inter = Inter({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-inter",
});

const instrument = Instrument_Serif({
  subsets: ["latin"],
  weight: "400",
  style: ["italic", "normal"],
  variable: "--font-serif",
});

export const metadata: Metadata = {
  title: "Unpause — Turn every pause into progress",
  description:
    "Unpause is a real-time training coach for high-pressure Q&A. A mirror, not a judge. Built for the YTL AI Lab Hackathon.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${inter.variable} ${instrument.variable}`}>
      <body>
        <ButtonEffects />
        <SweepEffects />
        <RevealInit />
        <SiteHeader />
        <main>{children}</main>
        <SiteFooter />
        <RoomChrome />
      </body>
    </html>
  );
}
