import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendRoot = path.resolve(__dirname, "..");
const nextBin = path.join(frontendRoot, "node_modules", "next", "dist", "bin", "next");
const shimPath = path.join(__dirname, "exfat-readlink-shim.cjs");

const env = { ...process.env };
if (process.platform === "win32") {
  const requireFlag = "--require=./scripts/exfat-readlink-shim.cjs";
  env.NODE_OPTIONS = env.NODE_OPTIONS
    ? `${env.NODE_OPTIONS} ${requireFlag}`
    : requireFlag;
}

const result = spawnSync(process.execPath, [nextBin, "build", ...process.argv.slice(2)], {
  cwd: frontendRoot,
  env,
  stdio: "inherit",
});

process.exit(result.status ?? 1);
