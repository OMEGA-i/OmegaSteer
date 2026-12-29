import {chromium} from '@playwright/test';
import {mkdirSync, mkdtempSync, writeFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawn} from 'node:child_process';
import {once} from 'node:events';

const dir=fileURLToPath(new URL('.',import.meta.url));
const pages=resolve(dir,'../../..');
const out=resolve(process.env.FILM_OUTPUT || join(pages,'outputs/studio'));
mkdirSync(out,{recursive:true});
const dest=mkdtempSync(join(out,'render-'));
console.log(dest);
const assets=new Map([
  ['/',join(dir,'index.html')],['/film.js',join(dir,'film.js')],
  ['/clips.json',join(dir,'clips.json')],['/g1.glb',join(pages,'public/steer/g1.glb')]
]);
if(process.env.INTER_FONT) assets.set('/inter.woff2',resolve(process.env.INTER_FONT));
const browser=await chromium.launch({channel:process.env.BROWSER_CHANNEL || (process.platform==='win32'?'msedge':undefined)});
let encoder;
try {
  const page=await browser.newPage();
  page.on('pageerror',e=>console.error(e));
  await page.route('**/*',async route=>{
    const {origin,pathname}=new URL(route.request().url());
    if(origin!=='http://localhost')return route.abort();
    const file=assets.get(pathname) || (/^\/three\/[\w./-]+\.js$/.test(pathname) && join(pages,'node_modules',pathname));
    if(!file)return route.abort();
    await route.fulfill({path:file});
  });
  await page.goto('http://localhost/'+(process.env.INTER_FONT?'?inter':''));
  await page.waitForFunction(()=>typeof window.shot==='function');
  const frame=async i=>Buffer.from(await page.evaluate(i=>window.shot(i),i),'base64');
  if(!process.argv.includes('--movie')){
    for(const i of [34,112,186,249,341]) writeFileSync(join(dest,i+'.jpg'),await frame(i));
  }else{
    encoder=spawn(process.env.FFMPEG||'ffmpeg',['-loglevel','error','-f','image2pipe','-framerate','30','-vcodec','mjpeg','-i','-','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','5','-crf','16','-preset','fast','-movflags','+faststart',join(dest,'OmegaSteer.mp4')],{stdio:['pipe','inherit','inherit'],windowsHide:true});
    await once(encoder,'spawn');
    const done=once(encoder,'close');
    let error;
    encoder.stdin.on('error',e=>{error=e});
    for(let i=0;i<360;i++){
      const data=await frame(i);
      if(error||encoder.stdin.destroyed)throw error||Error('FFmpeg stopped');
      await new Promise((ok,fail)=>encoder.stdin.write(data,e=>e?fail(e):ok()));
    }
    encoder.stdin.end();
    if((await done)[0]!==0)throw Error('FFmpeg failed');
  }
}finally{
  if(encoder?.exitCode===null)encoder.kill();
  await browser.close();
}
