import {mkdir,copyFile} from 'node:fs/promises';
await mkdir('dist/vendor',{recursive:true});
for(const f of ['index.html','style.css','app.js','appearance.js','skin.js','joystick.js','obstacles.js','display_frame.js']) await copyFile(f,`dist/${f}`);
for(const f of ['three.module.js','three.core.js']) await copyFile(`node_modules/three/build/${f}`,`dist/vendor/${f}`);
await copyFile('node_modules/three/examples/jsm/controls/OrbitControls.js','dist/vendor/OrbitControls.js');
await copyFile('node_modules/three/LICENSE','dist/vendor/THREE-LICENSE.txt');
