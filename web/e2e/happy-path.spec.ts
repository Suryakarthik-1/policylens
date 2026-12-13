// Upload -> ask -> click citation, against a mocked API (no backend or LLM needed).
import { expect, test } from "@playwright/test";
import { readFileSync } from "node:fs";
import path from "node:path";

const API = "http://api.test";
const PDF = readFileSync(path.join(__dirname, "fixtures/sample.pdf"));
const doc = {
  id: "d1",
  filename: "sample.pdf",
  status: "ready",
  progress: 100,
  num_pages: 1,
  ocr_pages: null,
  error: null,
  created_at: "2026-12-02T00:00:00Z",
};
const citation = {
  n: 1,
  document_id: "d1",
  filename: "sample.pdf",
  page: 1,
  quote: "Room rent is covered up to 2% of the sum insured per day.",
};
const source = {
  chunk_id: "c1",
  document_id: "d1",
  filename: "sample.pdf",
  page_start: 1,
  page_end: 1,
  section: "SECTION 1 COVER",
  score: 0.91,
  vector_score: 0.82,
  text_score: 0.4,
  rrf_score: 0.03,
  rerank_score: 0.91,
  text: citation.quote,
};
const final = {
  answer: "Room rent is covered up to 2% of the sum insured per day [1].",
  answerable: true,
  confidence: 0.95,
  standalone_question: "What is the room rent limit?",
  refusal_reason: null,
  citations: [citation],
  sources: [source],
};
const sse = (event: string, data: unknown) =>
  `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

test("upload a policy, ask a question, open the cited page", async ({
  page,
}) => {
  let docs: (typeof doc)[] = [];
  await page.route(`${API}/**`, async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    if (req.method() === "OPTIONS")
      return route.fulfill({ status: 204, headers: cors });
    if (url.pathname === "/documents" && req.method() === "GET")
      return route.fulfill({ json: docs, headers: cors });
    if (url.pathname === "/documents" && req.method() === "POST") {
      docs = [doc];
      return route.fulfill({
        status: 202,
        json: [{ document: doc, duplicate: false }],
        headers: cors,
      });
    }
    if (url.pathname === "/documents/d1/file") {
      return route.fulfill({
        body: PDF,
        headers: { ...cors, "content-type": "application/pdf" },
      });
    }
    if (url.pathname === "/ask/stream") {
      const body =
        sse("meta", { standalone_question: final.standalone_question }) +
        sse("sources", [source]) +
        sse("token", { text: "Room rent is covered up to 2% " }) +
        sse("token", { text: "of the sum insured per day [1]." }) +
        sse("final", final);
      return route.fulfill({
        body,
        headers: { ...cors, "content-type": "text/event-stream" },
      });
    }
    return route.fulfill({ status: 404, headers: cors });
  });

  const screenshotDir = process.env.POLICYLENS_SCREENSHOT_DIR;
  if (screenshotDir) await page.setViewportSize({ width: 1440, height: 480 });
  const capture = async (name: string) => {
    if (screenshotDir) {
      await page.screenshot({
        path: path.join(screenshotDir, `${name}.png`),
        animations: "disabled",
      });
    }
  };

  await page.goto("/");
  await expect(page.getByText("No documents yet")).toBeVisible();
  await capture("empty-shelf");

  await page
    .getByTestId("file-input")
    .setInputFiles(path.join(__dirname, "fixtures/sample.pdf"));
  await expect(page.getByText("sample.pdf")).toBeVisible();
  await capture("policy-uploaded");

  await page.getByLabel("Your question").fill("What is the room rent limit?");
  await capture("question-entered");
  await page.getByRole("button", { name: "Ask" }).click();
  await expect(
    page.getByText("Room rent is covered up to 2%").first(),
  ).toBeVisible();
  await page.getByText("Show the 1 passages searched").click();
  await expect(page.getByText("re-rank 0.910")).toBeVisible();
  await capture("cited-answer");

  await page.getByRole("button", { name: "Open sample.pdf at page 1" }).click();
  const viewer = page.getByRole("region", { name: "Cited page" });
  await expect(viewer.getByText("Page 1")).toBeVisible();
  await expect(viewer.locator("mark.quote").first()).toBeVisible({
    timeout: 15_000,
  });
  await capture("pdf-quote");
});

const cors = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "*",
  "access-control-allow-methods": "*",
};
