import {expect,test} from "@playwright/test";
test("recorded Joystick commands preserve their identity when inputs change", async ({
  page,
}) => {
  await page.goto("/OmegaSteer/");
  await page.locator(".recordings summary").click();
  const preset = page.locator("[data-preset]");
  await expect(page.locator("[data-status]")).toContainText("0.8 / 0.25");
  await preset.selectOption("backward");
  await expect(page.locator("[data-status]")).toContainText("-0.3 / 0");
  await expect(page.locator("[data-joystick] [data-mode]")).toHaveText(
    "Pre-generated motion",
  );
  await page.locator("[data-body]").getByRole("radio",{name:"A3"}).check();
  await expect(page.locator("[data-view][data-avatar=a3] canvas")).toBeVisible();
  await expect(page.locator("[data-follow]")).toBeVisible();
  await page.locator("[data-frame]").fill("50");
  await expect(page.locator("[data-joystick] [data-time]")).toHaveText(
    "2.00 s",
  );
});

