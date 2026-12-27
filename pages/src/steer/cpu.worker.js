import {createGenerator} from "./runtime";
let generate;
self.onmessage=async({data:{id,url,jointNames,args}})=>{
  try{
    if(url){
      generate=await createGenerator(url,jointNames,(...progress)=>self.postMessage({progress}),"wasm");
      self.postMessage({id});
      return;
    }
    const value=await generate(...args);
    self.postMessage({id,value},Object.values(value).filter(Boolean).map(a=>a.buffer));
  }catch(e){self.postMessage({id,error:String(e.message||e)})}
};
