// Run with Playwright installed and the frontend running on localhost.
const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_BIN,
  });
  try {
    const page = await browser.newPage();
    const doc = {
      doc_id: "hr",
      filename: "hr_employment_and_overtime_policy_my.md",
      collection_id: "malaysian_enterprise_policy",
      page_count: 2,
      doc_type: "md",
    };
    await page.route("**/api/v1/**", (route) => {
      const path = new URL(route.request().url()).pathname;
      const json = path.endsWith("/verify-pin")
        ? { pin_required: true, authorized: false }
        : path.endsWith("/preview")
          ? { ...doc, pages: [] }
          : path.endsWith("/documents")
            ? [doc]
            : path.endsWith("/traces")
              ? []
              : {};
      return route.fulfill({
        json,
        headers: {
          "access-control-allow-origin": "http://127.0.0.1:3145",
          "access-control-allow-credentials": "true",
        },
      });
    });
    await page.goto("http://127.0.0.1:3145/studio");
    await page
      .getByText(doc.filename, { exact: true })
      .waitFor({ timeout: 10000 });
    for (const [width, height, scale] of [
      [390, 844, 2],
      [320, 568, 2],
      [320, 568, 1],
      [390, 844, 1],
      [768, 1024, 1],
      [844, 390, 1],
      [1440, 900, 1],
      [1440, 900, 2],
    ]) {
      await page.setViewportSize({ width, height });
      await page.evaluate(
        (s) => (document.documentElement.style.fontSize = 16 * s + "px"),
        scale,
      );
      await page.evaluate(() => document.fonts.ready);
      await page.locator("#studio-admin-pin").waitFor();
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - innerWidth,
      );
      console.log(width, height, scale, overflow);
      if (overflow > 0) process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
})();
