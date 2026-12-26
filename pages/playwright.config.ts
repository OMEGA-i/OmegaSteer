import {defineConfig} from "@playwright/test";
export default defineConfig({use:{baseURL:process.env.DEMO_BASE || "http://127.0.0.1:4321",channel:process.env.PLAYWRIGHT_CHANNEL}});
