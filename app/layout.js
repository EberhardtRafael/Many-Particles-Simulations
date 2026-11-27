import "./globals.css";

export const metadata = {
  title: "Many Particles Simulation",
  description:
    "Interactive 2D many-particle simulations: classical charges, Bohr atoms and star clusters",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
