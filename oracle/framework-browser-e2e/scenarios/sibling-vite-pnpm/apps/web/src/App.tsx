import { useState } from "react";
import { PingButton, SiblingDashboard } from "virtual:mires";

export function App() {
  const [pings, setPings] = useState(0);
  return (
    <main>
      <SiblingDashboard heading="Sibling Strict pnpm Workspace" />
      <PingButton onPing={() => setPings((n) => n + 1)} />
      <span data-testid="bare-callback-count">{pings}</span>
    </main>
  );
}
