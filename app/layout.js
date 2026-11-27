import "./globals.css";

export const metadata = {
  title: "Molecule Collisions",
  description: "A 2D simulation of colliding, charged particles",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
