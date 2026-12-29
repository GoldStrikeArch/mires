import { Counter, formatServerGreeting } from "virtual:mires";

export const dynamic = "force-dynamic";

export default function Page() {
  const greeting = formatServerGreeting("Next.js 16 Turbopack");
  return (
    <main>
      <h1 data-testid="server-greeting">{greeting}</h1>
      <Counter initial={5} />
    </main>
  );
}
