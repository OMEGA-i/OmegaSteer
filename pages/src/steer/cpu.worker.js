import { createGenerator } from "./runtime";

let generate;

self.onmessage = async ({ data: { id, url, jointNames, backend, args, close } }) => {
  try {
    if (close) {
      await generate?.close?.();
      generate = null;
      self.postMessage({ id });
      return;
    }
    if (url) {
      const report = (...p) => self.postMessage({ progress: p });
      let chosen = backend || "webgpu";
      if (chosen === "webgpu" || chosen === "webgpu-only") {
        try {
          report("gpu");
          generate = await createGenerator(url, jointNames, report, "webgpu");
          self.postMessage({ id, backend: "WebGPU" });
          return;
        } catch (gpuErr) {
          console.warn("[OmegaSteer Worker] WebGPU init failed, reporting back:", gpuErr);
          if (chosen === "webgpu-only") throw gpuErr;
          chosen = "wasm";
        }
      }
      report("cpu");
      generate = await createGenerator(url, jointNames, report, "wasm");
      self.postMessage({ id, backend: "CPU" });
      return;
    }
    const value = await generate(...args);
    self.postMessage({ id, value }, Object.values(value).filter(Boolean).map((a) => a.buffer));
  } catch (e) {
    self.postMessage({ id, error: String(e?.message || e) });
  }
};
