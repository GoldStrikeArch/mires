import { createMemoryRouter, RouterProvider, useLoaderData } from "react-router";
import { RoutePanel, loader } from "./route";
import { registerRouteLoader, runActiveLoader, subscribeRouteLoader } from "./route-bus";

registerRouteLoader(loader);

function RouteView() {
  const loaderData = useLoaderData() as string;
  return <RoutePanel loaderData={loaderData} />;
}

const router = createMemoryRouter([
  {
    path: "/",
    loader: () => runActiveLoader(),
    Component: RouteView,
  },
]);

subscribeRouteLoader(() => {
  void router.revalidate();
});

export function App() {
  return <RouterProvider router={router} />;
}
