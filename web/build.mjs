import { build } from "esbuild";
import { copyFile, mkdir, rm } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const out = here("../spanglisher/web/dist/");

await rm(out, { recursive: true, force: true });
await mkdir(out, { recursive: true });
await build({
  entryPoints: [here("src/main.ts")],
  bundle: true,
  format: "esm",
  target: ["es2022", "safari16"],
  minify: true,
  outfile: `${out}app.js`,
});
for (const file of ["index.html", "style.css"]) await copyFile(here(file), out + file);
console.log(`built ${out}`);
