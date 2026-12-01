import { mountApp } from "virtual:mires";

const container = document.getElementById("root");
if (!container) {
  throw new Error('Missing "#root" mount element in index.html');
}

mountApp(container);
