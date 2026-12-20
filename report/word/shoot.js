// Screenshot each editor page made by code_shots.py: node shoot.js '[{"html":..,"png":..}]'
const { chromium } = require("playwright");

(async () => {
  const jobs = JSON.parse(process.argv[2]);
  const browser = await chromium.launch();
  const page = await browser.newPage({ deviceScaleFactor: 3, viewport: { width: 900, height: 600 } });
  for (const j of jobs) {
    await page.goto("file://" + j.html);
    await page.evaluate(() => document.fonts.ready);
    await page.locator("#shot").screenshot({ path: j.png });
  }
  await browser.close();
})();
