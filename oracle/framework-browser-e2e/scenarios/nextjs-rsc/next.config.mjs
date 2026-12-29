const miresNextConfig = { reactStrictMode: true };

export default async function nextConfig(phase) {
  const { PHASE_DEVELOPMENT_SERVER, PHASE_PRODUCTION_BUILD } = await import("next/constants.js");
  // Next.js also validates the dev config during Turbopack production startup.
  const dev = phase === PHASE_DEVELOPMENT_SERVER && process.env.NODE_ENV !== "production";
  if (!dev && phase !== PHASE_PRODUCTION_BUILD) {
    return miresNextConfig;
  }

  const { withMires } = await import("unplugin-mires/next");
  return withMires(miresNextConfig, {
    crateDir: ".",
    ...(process.env.CARGO_MIRES_BIN ? { cargoMiresBin: process.env.CARGO_MIRES_BIN } : {}),
    ...(process.env.MIRES_ROOT ? { miresRoot: process.env.MIRES_ROOT } : {}),
    ...(process.env.MIRES_E2E_TARGET_DIR ? { targetDir: process.env.MIRES_E2E_TARGET_DIR } : {}),
  });
}
