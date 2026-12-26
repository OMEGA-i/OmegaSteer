import {defineConfig} from "astro/config";
export default defineConfig({
  site:"https://omega-i.github.io", base:"/Joystick/", trailingSlash:"always",
  devToolbar:{enabled:false}, vite:{worker:{format:"es"}}
});
