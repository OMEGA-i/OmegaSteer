// This module is loaded only when a browser is asked to run a verified model.
import asyncifyWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";

export function category(vx, vy) {
  if (Math.max(Math.abs(vx), Math.abs(vy)) < 0.025) return "idle";
  if (Math.abs(vy) > Math.abs(vx))
    return vy > 0 ? "walk_left_medium" : "walk_right_medium";
  if (vx < 0) return vx > -0.5 ? "walk_backward_slow" : "walk_backward_medium";
  if (vx > 1.4) return "jog_forward_medium";
  if (Math.abs(vy) > 0.2)
    return vy > 0 ? "walk_forward_left_medium" : "walk_forward_right_medium";
  return vx < 0.5 ? "walk_forward_slow" : "walk_forward_medium";
}

function formatAdapterLabel(adapter, compat = false) {
  const info = adapter?.info;
  const tag = [info?.vendor, info?.architecture].filter(Boolean).join(" ").trim();
  const base = compat ? "WebGPU (Compat)" : "WebGPU";
  return tag ? `${base}` : base;
}

export async function acquireWebGpuDevice() {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return null;
  const attempts = [
    { opts: { powerPreference: "high-performance" }, compat: false },
    { opts: undefined, compat: false },
    { opts: { featureLevel: "compatibility", powerPreference: "high-performance" }, compat: true },
    { opts: { featureLevel: "compatibility" }, compat: true },
  ];
  for (const { opts, compat } of attempts) {
    const adapter = await gpu.requestAdapter(opts).catch(() => null);
    if (!adapter || adapter.isFallbackAdapter || adapter.info?.isFallbackAdapter) continue;
    const requiredFeatures = [];
    if (adapter.features?.has("shader-f16")) requiredFeatures.push("shader-f16");
    const L = adapter.limits || {};
    const requiredLimits = {};
    for (const k of [
      "maxBufferSize",
      "maxStorageBufferBindingSize",
      "maxStorageBuffersPerShaderStage",
      "maxComputeWorkgroupStorageSize",
      "maxComputeInvocationsPerWorkgroup",
      "maxComputeWorkgroupSizeX",
      "maxComputeWorkgroupSizeY",
      "maxComputeWorkgroupSizeZ",
    ]) {
      if (typeof L[k] === "number" && L[k] > 0) requiredLimits[k] = L[k];
    }
    let device = await adapter
      .requestDevice({ requiredFeatures, requiredLimits })
      .catch(() => null);
    if (!device) {
      device = await adapter.requestDevice({ requiredLimits }).catch(() => null);
    }
    if (!device) {
      device = await adapter.requestDevice().catch(() => null);
    }
    if (device) {
      return {
        adapter,
        device,
        compat,
        label: formatAdapterLabel(adapter, compat),
        vendor: adapter.info?.vendor || "",
        architecture: adapter.info?.architecture || "",
      };
    }
  }
  return null;
}

export async function probeWebGpu() {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) return null;
  const attempts = [
    { powerPreference: "high-performance" },
    undefined,
    { featureLevel: "compatibility", powerPreference: "high-performance" },
    { featureLevel: "compatibility" },
  ];
  for (const opts of attempts) {
    const adapter = await gpu.requestAdapter(opts).catch(() => null);
    if (adapter && !adapter.isFallbackAdapter && !adapter.info?.isFallbackAdapter) {
      return {
        available: true,
        compat: Boolean(opts?.featureLevel === "compatibility"),
        vendor: adapter.info?.vendor || "",
        architecture: adapter.info?.architecture || "",
      };
    }
  }
  return null;
}

async function loadOrtRuntime() {
  // Always use onnxruntime-web/webgpu (asyncify): Chrome's experimental JSPI Finch trial deadlocks session.run() inside Dedicated Module Workers.
  const ort = await import("onnxruntime-web/webgpu");
  return { ort, wasmAsset: asyncifyWasmUrl, mode: "asyncify" };
}

export async function createGenerator(manifestUrl, jointNames, progress, backend = "webgpu") {
  let gpuHandle = null;
  if (backend === "webgpu") {
    gpuHandle = await acquireWebGpuDevice();
    if (!gpuHandle) throw new Error("WEBGPU_DEVICE_UNAVAILABLE");
  }

  const absolute = new URL(manifestUrl, location.href);
  const response = await fetch(absolute);
  if (!response.ok) throw new Error("MANIFEST");
  const spec = await response.json();
  if (
    spec.fps !== 25 ||
    spec.frames !== 60 ||
    JSON.stringify(spec.jointNames) !== JSON.stringify(jointNames)
  ) {
    gpuHandle?.device?.destroy?.();
    throw new Error("SIGNATURE");
  }

  const clock = (globalThis.__steerTimings = { manifestReady: performance.now() });
  const { ort, wasmAsset, mode } = await loadOrtRuntime(backend === "webgpu");
  clock.ortRuntime = mode;
  const wasmUrl = new URL(wasmAsset, location.href).href;
  const runtime = fetch(wasmUrl)
    .then(async (res) => {
      if (!res.ok) throw Error("WASM");
      const binary = await res.arrayBuffer();
      clock.runtimeReady = performance.now();
      return binary;
    })
    .catch((error) => ({ error }));

  let data;
  try {
    if (spec.parts) {
      const useMirror =
        spec.mirror &&
        typeof location !== "undefined" &&
        new URLSearchParams(location.search).get("delivery") !== "pages";
      async function load(source, base, concurrency) {
        let part = 0,
          requested = 0,
          received = 0;
        const pending = [],
          controller = new AbortController();
        clock.networkStart = performance.now();
        async function fetchPart(i) {
          const partController = new AbortController();
          let timer;
          function arm() {
            clearTimeout(timer);
            timer = setTimeout(() => partController.abort(Error("Model download stalled")), 120000);
          }
          const chunks = [];
          let size = 0;
          arm();
          try {
            const res = await fetch(new URL(source.parts[i], base), {
              signal: AbortSignal.any([controller.signal, partController.signal]),
            });
            if (!res.ok || !res.body) throw Error("Model part " + i + " HTTP " + res.status);
            const reader = res.body.getReader();
            for (;;) {
              const { done, value } = await reader.read();
              if (done) break;
              arm();
              chunks.push(value);
              size += value.length;
              received += value.length;
              if (received > spec.transferBytes) throw Error("MODEL_LENGTH");
              const now = performance.now();
              if (!clock.lastProgress || now - clock.lastProgress > 150 || received === spec.transferBytes) {
                progress("download", received, spec.transferBytes);
                clock.lastProgress = now;
              }
            }
          } finally {
            clearTimeout(timer);
          }
          const bytes = new Uint8Array(size);
          let cursor = 0;
          for (const chunk of chunks) {
            bytes.set(chunk, cursor);
            cursor += chunk.length;
          }
          clock.lastNetworkByte = performance.now();
          if (source.hashes) {
            const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
            const hex = Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("");
            if (hex !== source.hashes[i]) throw Error("MODEL_DIGEST");
          }
          return bytes;
        }
        const compressed = new ReadableStream({
          async pull(stream) {
            if (part === source.parts.length) {
              stream.close();
              return;
            }
            while (pending.length < concurrency && requested < source.parts.length)
              pending.push(fetchPart(requested++).catch((error) => ({ error })));
            const chunk = await pending.shift();
            if (chunk.error) throw chunk.error;
            part++;
            stream.enqueue(chunk);
          },
        });
        try {
          const reader = compressed.pipeThrough(new DecompressionStream("gzip")).getReader();
          const expanded = new Uint8Array(spec.modelBytes);
          let offset = 0;
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            expanded.set(value, offset);
            offset += value.length;
          }
          if (offset !== expanded.length || received !== spec.transferBytes) throw Error("MODEL_LENGTH");
          return expanded;
        } finally {
          controller.abort();
        }
      }
      clock.delivery = useMirror ? "mirror" : "pages";
      if (useMirror) {
        try {
          data = await load(spec.mirror, spec.mirror.base, 12);
        } catch {
          clock.delivery = "pages-fallback";
          data = await load(spec, absolute, 6);
        }
      } else data = await load(spec, absolute, 6);
    } else {
      const res = await fetch(new URL(spec.model || "steer.onnx", absolute));
      if (!res.ok) throw Error("MODEL");
      data = new Uint8Array(await res.arrayBuffer());
    }

    clock.inflated = performance.now();
    progress("compile", data.byteLength, data.byteLength);
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = { wasm: wasmUrl };
    const wasm = await runtime;
    if (wasm.error) throw wasm.error;
    ort.env.wasm.wasmBinary = wasm;
    if (gpuHandle) {
      ort.env.webgpu.powerPreference = "high-performance";
    }
    clock.sessionStart = performance.now();

    let session;
    if (backend === "webgpu" && gpuHandle) {
      try {
        session = await ort.InferenceSession.create(data, {
          executionProviders: [{ name: "webgpu", device: gpuHandle.device }],
          graphOptimizationLevel: "all",
          extra: { ep: { webgpuexecutionprovider: { enableInt64: "1" } } },
        });
      } catch (explicitDevErr) {
        console.warn("[OmegaSteer] Explicit GPUDevice session init failed, retrying default webgpu EP:", explicitDevErr);
        session = await ort.InferenceSession.create(data, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
          extra: { ep: { webgpuexecutionprovider: { enableInt64: "1" } } },
        });
      }
    } else {
      session = await ort.InferenceSession.create(data, {
        executionProviders: [backend],
        graphOptimizationLevel: "all",
      });
    }
    // Drop the 253 MiB JS buffer immediately so GC can reclaim memory after session load
    data = null;
    clock.sessionReady = performance.now();

    const inferFn = async (vx, vy, context) => {
      const idx = spec.categories.indexOf(category(vx, vy));
      if (idx < 0) throw new Error("CATEGORY");
      const inputs = {
        velocity: new ort.Tensor("float32", Float32Array.of(vx, vy), [2]),
        category: new ort.Tensor("int64", BigInt64Array.of(BigInt(idx)), [1]),
      };
      if (spec.forecast) {
        for (const [key, width] of [
          ["history", 366],
          ["local_history", 365],
        ])
          inputs[key] = new ort.Tensor(
            "float32",
            Float32Array.from(context?.[key] ?? spec[key]),
            [1, 4, width]
          );
      } else if (context) throw Error("STREAM_GRAPH");
      let result;
      try {
        result = await session.run(inputs);
        const output = result.positions;
        if (String(output.dims) !== String([60, jointNames.length, 3])) throw new Error("SHAPE");
        const positions = Float32Array.from(await output.getData());
        if (!positions.every(Number.isFinite)) throw new Error("NAN");
        const rotations = result.world_rotations;
        if (!rotations || String(rotations.dims) !== String([60, jointNames.length, 3, 3]))
          throw new Error("ROTATION_SHAPE");
        const matrices = Float32Array.from(await rotations.getData());
        if (!matrices.every(Number.isFinite)) throw new Error("ROTATION_NAN");
        const forecast = spec.forecast
          ? Float32Array.from(await result[spec.forecast].getData())
          : null;
        if (forecast && (forecast.length !== 60 * 366 || !forecast.every(Number.isFinite)))
          throw Error("STATE");
        return { positions, matrices, forecast };
      } finally {
        Object.values(inputs).forEach((x) => x.dispose());
        Object.values(result || {}).forEach((x) => x.dispose());
      }
    };

    return Object.assign(inferFn, {
      backend: backend === "webgpu" ? "WebGPU" : "CPU",
      close: async () => {
        await session.release().catch(() => {});
        gpuHandle?.device?.destroy?.();
      },
    });
  } catch (err) {
    data = null;
    gpuHandle?.device?.destroy?.();
    throw err;
  }
}
