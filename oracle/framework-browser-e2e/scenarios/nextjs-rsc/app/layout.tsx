import type { ReactNode } from "react";

export const metadata = {
  title: "Mires Next.js 16 RSC E2E",
  description: "Single virtual:mires import mixing Server Component call and Client Component",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
