import { Analytics } from "@vercel/analytics/next";
import "./globals.css";

export const metadata = {
  title: "Many Particles Simulation",
  description:
    "Interactive many-particle simulations: star clusters, galaxies with dark matter, colliding galaxies, planetary rings, and classical and Bohr atoms",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>
        {children}
        {/* Vercel Web Analytics: page views and visitors, no cookies. */}
        <Analytics />
      </body>
    </html>
  );
}
