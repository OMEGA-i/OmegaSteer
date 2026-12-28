import { createGenerator as runOnMain, probeWebGpu, category } from "./runtime";
export { category, probeWebGpu };

function spawnInferenceWorker(progress) {
  const worker = new Worker(new URL("./cpu.worker.js", import.meta.url), { type: "module" });
  let serial = 0;
  const pending = new Map();
  function request(data) {
    return new Promise((resolve, reject) => {
      const id = ++serial;
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, ...data });
    });
  }
  worker.onmessage = ({ data }) => {
    if (data.progress) {
      progress(...data.progress);
      return;
    }
    const call = pending.get(data.id);
    if (!call) return;
    pending.delete(data.id);
    if (data.error) call.reject(Error(data.error));
    else call.resolve(data.value ?? data);
  };
  worker.onerror = (e) => {
    for (const call of pending.values()) call.reject(Error(e.message || "INFERENCE_WORKER"));
    pending.clear();
    worker.terminate();
  };
  return { worker, request };
}

export async function createGenerator(manifestUrl, jointNames, progress, backend = "webgpu") {
  const resolvedUrl = new URL(manifestUrl, location.href).href;

  if (backend === "webgpu") {
    const mainHasGpu = Boolean(await probeWebGpu());
    // 1. Prefer running WebGPU inside a Dedicated Worker so compilation & inference never block 60 FPS UI!
    const w = spawnInferenceWorker(progress);
    try {
      const init = await w.request({
        url: resolvedUrl,
        jointNames,
        backend: mainHasGpu ? "webgpu-only" : "webgpu",
      });
      return Object.assign((...args) => w.request({ args }), {
        backend: init.backend || "WebGPU",
        close: () => {
          w.worker.terminate();
        },
      });
    } catch (workerGpuErr) {
      w.worker.terminate();
      // 2. If main thread has WebGPU (e.g. browser doesn't expose navigator.gpu in Worker), run WebGPU on main thread!
      if (mainHasGpu) {
        try {
          progress("gpu");
          const gen = await runOnMain(resolvedUrl, jointNames, progress, "webgpu");
          return Object.assign(gen, { backend: "WebGPU" });
        } catch (mainGpuErr) {
          console.warn("[OmegaSteer] Main-thread WebGPU session failed, falling back to CPU WASM:", mainGpuErr);
        }
      } else {
        console.warn("[OmegaSteer] No hardware WebGPU adapter available, falling back to CPU WASM:", workerGpuErr);
      }
    }
  }

  // 3. Clean CPU WASM fallback in Dedicated Worker
  progress("cpu");
  const cpu = spawnInferenceWorker(progress);
  try {
    await cpu.request({ url: resolvedUrl, jointNames, backend: "wasm" });
  } catch (e) {
    cpu.worker.terminate();
    throw e;
  }
  return Object.assign((...args) => cpu.request({ args }), {
    backend: "CPU",
    close: () => cpu.worker.terminate(),
  });
}
