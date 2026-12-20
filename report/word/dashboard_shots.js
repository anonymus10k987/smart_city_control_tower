// Screenshots of the running Streamlit dashboard, one per tab, for the report.
// Start the app first:  streamlit run dashboard/app.py --server.headless true --server.port 8501
// Then:                 node report/word/dashboard_shots.js [url]
const path = require("path");
const { chromium } = require("playwright");

const URL = process.argv[2] || "http://localhost:8501";
const OUT = path.join(__dirname, "..", "..", "results", "figures");

async function settle(page, ms = 1500) {
  // wait until Streamlit stops showing its "running" indicator
  for (let i = 0; i < 240; i++) {
    const running = await page.locator('[data-testid="stStatusWidget"]').count();
    if (!running) break;
    await page.waitForTimeout(500);
  }
  await page.waitForTimeout(ms);
}

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 }, deviceScaleFactor: 2 });
  await page.goto(URL);
  await page.waitForSelector('[data-testid="stTab"]', { timeout: 120000 });
  await settle(page, 4000);
  const tabs = (process.argv[3] || "Day,Schedule,Risk,Rival game,Dispatcher").split(",");
  for (const name of tabs) {
    await page.locator('[data-testid="stTab"]', { hasText: name }).first().click();
    await settle(page, 2500);
    if (name === "Dispatcher") {
      const sel = page.locator('[data-testid="stSelectbox"]', { hasText: "LLM provider" }).first();
      await sel.locator("input, [role='combobox']").first().click({ force: true });
      await page.waitForTimeout(800);
      await page.getByRole("option", { name: "gemini" }).click();
      const box = page.locator('[data-testid="stTextInput"] input');
      await box.fill("Plan the safest route to stops 1 and 2, avoiding risky zones.");
      await box.press("Enter");
      await settle(page, 500);
      await page.locator("button", { hasText: "Send" }).click();
      await page.waitForTimeout(3000);
      await settle(page, 3000);
    }
    const file = path.join(OUT, `ui_${name.toLowerCase().replace(/ /g, "_")}.png`);
    await page.screenshot({ path: file });
    console.log(file);
  }
  await browser.close();
})();
