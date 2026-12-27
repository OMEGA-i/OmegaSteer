import {createGenerator as run} from "./runtime";
export {category} from "./runtime";
export async function createGenerator(manifestUrl, jointNames, progress,backend="webgpu") {
  if(backend==="webgpu" && !(await navigator.gpu?.requestAdapter().catch(()=>null))){
    progress("cpu");
    const worker=new Worker(new URL("./cpu.worker.js",import.meta.url),{type:"module"});
    let serial=0;
    const pending=new Map();
    function request(data){
      return new Promise((resolve,reject)=>{
        const id=++serial;
        pending.set(id,{resolve,reject});
        worker.postMessage({id,...data});
      });
    }
    worker.onmessage=({data})=>{
      if(data.progress){progress(...data.progress);return}
      const call=pending.get(data.id);
      pending.delete(data.id);
      if(data.error)call.reject(Error(data.error));else call.resolve(data.value);
    };
    worker.onerror=e=>{
      for(const call of pending.values())call.reject(Error(e.message||"CPU_WORKER"));
      pending.clear();worker.terminate();
    };
    try{await request({url:new URL(manifestUrl,location.href).href,jointNames})}
    catch(e){worker.terminate();throw e}
    return Object.assign((...args)=>request({args}),{backend:"CPU",close:()=>worker.terminate()});
  }
  progress("gpu");
  const generate=await run(manifestUrl,jointNames,progress,backend);
  return Object.assign(generate,{backend:backend==="webgpu"?"WebGPU":"CPU"});
}
