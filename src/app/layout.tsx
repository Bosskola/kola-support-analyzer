import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { ThemeProvider } from "@/components/theme-provider";
import { Toaster } from "@/components/ui/toaster";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Kola Support Analyzer",
  description: "AI-powered customer support analysis with sentiment detection and risk flagging",
  keywords: ["Kola", "Customer Support", "AI", "Ticket Analysis", "Sentiment Analysis"],
  authors: [{ name: "Kola" }],
  icons: {
    icon: "/kola-logo.svg", // Uses your new SVG
    apple: "/kola-logo.svg", // For iOS devices
  },
  openGraph: {
    title: "Kola Support Analyzer",
    description: "AI-powered customer support analysis that reduces churn by 15-20%",
    url: "https://kola-support.com",
    siteName: "Kola Support Analyzer",
    type: "website",
    images: [
      {
        url: "/kola-logo.svg",
        width: 48,
        height: 48,
        alt: "Kola Support Analyzer logo",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "Kola Support Analyzer",
    description: "AI-powered customer support analysis that reduces churn by 15-20%",
    images: ["/kola-logo.svg"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased`}
      >
        <ThemeProvider
          attribute="class"
          defaultTheme="system"
          enableSystem
          disableTransitionOnChange
        >
          {children}
          <Toaster />
        </ThemeProvider>
      </body>
    </html>
  );
}