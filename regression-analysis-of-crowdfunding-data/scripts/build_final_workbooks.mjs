import fs from "node:fs/promises";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = new URL("..", import.meta.url).pathname;
const outputDir = `${root}deliverables`;
const previewDir = `${outputDir}/previews`;
const data = JSON.parse(await fs.readFile(`${outputDir}/workbook_tables.json`, "utf8"));

await fs.mkdir(previewDir, { recursive: true });

function cleanValue(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === "number" && !Number.isFinite(value)) return null;
  if (typeof value === "string" && value.startsWith("=")) return `'${value}`;
  return value;
}

function recordsToMatrix(records) {
  if (!records.length) return [["No records"]];
  const headers = Object.keys(records[0]);
  const rows = records.map((record) => headers.map((header) => cleanValue(record[header])));
  return [headers, ...rows];
}

function colName(index) {
  let n = index + 1;
  let out = "";
  while (n > 0) {
    const rem = (n - 1) % 26;
    out = String.fromCharCode(65 + rem) + out;
    n = Math.floor((n - 1) / 26);
  }
  return out;
}

function writeMatrix(sheet, matrix, options = {}) {
  const rows = matrix.length;
  const cols = matrix[0].length;
  const range = sheet.getRangeByIndexes(0, 0, rows, cols);
  range.values = matrix;
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
  sheet.getRangeByIndexes(0, 0, 1, cols).format = {
    fill: "#1F4E78",
    font: { bold: true, color: "#FFFFFF" },
    wrapText: true,
  };
  range.format.borders = { preset: "outside", style: "thin", color: "#D9E2F3" };
  range.format.wrapText = true;

  for (let c = 0; c < cols; c += 1) {
    const values = matrix.map((row) => String(row[c] ?? ""));
    const maxLen = Math.max(...values.map((v) => v.length), 8);
    const width = Math.min(Math.max(maxLen + 2, 10), options.maxWidth ?? 34);
    sheet.getRangeByIndexes(0, c, rows, 1).format.columnWidth = width;
  }
  if (options.numericStartCol !== undefined) {
    const start = options.numericStartCol;
    if (cols > start && rows > 1) {
      sheet.getRangeByIndexes(1, start, rows - 1, cols - start).format.numberFormat = options.numberFormat ?? "0.000000";
    }
  }
  return range;
}

function writeRecordsSheet(workbook, name, records, options = {}) {
  const sheet = workbook.worksheets.add(name);
  writeMatrix(sheet, recordsToMatrix(records), options);
  return sheet;
}

function createRegressionWorkbook() {
  const workbook = Workbook.create();
  const summary = workbook.worksheets.add("Summary");
  summary.showGridLines = false;

  const summaryRows = [
    ["Team Assignment 2 - Final Linear Regression"],
    ["Target", data.summary.target],
    ["Predictor count", data.summary.predictor_count],
    ["R Square", data.summary.r_square],
    ["Adjusted R Square", data.summary.adjusted_r_square],
    ["Standard Error", data.summary.standard_error],
    ["In-sample RMSE", data.summary.rmse_insample],
    ["Max VIF", data.summary.max_vif],
    ["Category baseline", data.summary.baselines.Category],
    ["Emotion baseline", data.summary.baselines.Emotion],
    ["Excluded variables", data.summary.excluded.join(", ")],
    ["Equation", data.summary.equation],
  ];
  summary.getRangeByIndexes(0, 0, summaryRows.length, 2).values = summaryRows;
  summary.getRange("A1:B1").merge();
  summary.getRange("A1").format = {
    fill: "#1F4E78",
    font: { bold: true, color: "#FFFFFF", size: 14 },
  };
  summary.getRange("A2:A12").format = { font: { bold: true }, fill: "#EAF2F8" };
  summary.getRange("B4:B8").format.numberFormat = "0.000000";
  summary.getRange("B12").format.wrapText = true;
  summary.getRange("A1:B12").format.borders = { preset: "outside", style: "thin", color: "#D9E2F3" };
  summary.getRange("A:A").format.columnWidth = 24;
  summary.getRange("B:B").format.columnWidth = 115;

  const termsStart = 14;
  const termRows = [["Selected Predictors"], ...data.summary.terms.map((term) => [term])];
  summary.getRangeByIndexes(termsStart - 1, 0, termRows.length, 1).values = termRows;
  summary.getRange(`A${termsStart}`).format = {
    fill: "#1F4E78",
    font: { bold: true, color: "#FFFFFF" },
  };
  summary.getRangeByIndexes(termsStart, 0, termRows.length - 1, 1).format.borders = {
    preset: "outside",
    style: "thin",
    color: "#D9E2F3",
  };

  writeRecordsSheet(workbook, "Regression Statistics", data.regression_statistics, {
    numericStartCol: 1,
    numberFormat: "0.000000",
  });
  writeRecordsSheet(workbook, "ANOVA", data.anova, {
    numericStartCol: 1,
    numberFormat: "0.000000",
  });
  writeRecordsSheet(workbook, "Coefficients", data.coefficients, {
    numericStartCol: 1,
    numberFormat: "0.000000",
    maxWidth: 44,
  });
  writeRecordsSheet(workbook, "VIF", data.vif, {
    numericStartCol: 1,
    numberFormat: "0.000000",
  });
  writeRecordsSheet(workbook, "Model Comparison", data.model_comparison, {
    numericStartCol: 1,
    numberFormat: "0.000000",
    maxWidth: 42,
  });
  writeRecordsSheet(workbook, "Variable Construction", data.variable_construction, {
    maxWidth: 48,
  });
  return workbook;
}

function createPredictionWorkbook() {
  const workbook = Workbook.create();
  const sheet = workbook.worksheets.add("Predictions");
  writeMatrix(sheet, recordsToMatrix(data.predictions), {
    maxWidth: 24,
  });
  const rows = data.predictions.length + 1;
  const headers = Object.keys(data.predictions[0]);
  const integerColumns = ["No.", "Duration", "PriorCampaigns", "PictureCount", "WordCount", "Featured", "Story", "CampaignGoal"];
  for (const header of integerColumns) {
    const idx = headers.indexOf(header);
    if (idx >= 0) sheet.getRangeByIndexes(1, idx, rows - 1, 1).format.numberFormat = "0";
  }
  const adSpendCol = headers.indexOf("AdSpend");
  if (adSpendCol >= 0) sheet.getRangeByIndexes(1, adSpendCol, rows - 1, 1).format.numberFormat = "0.00";
  const perfCol = Object.keys(data.predictions[0]).indexOf("CampaignPerformance");
  if (perfCol >= 0) {
    sheet.getRangeByIndexes(1, perfCol, rows - 1, 1).format.numberFormat = "0.000000";
    sheet.getRangeByIndexes(0, perfCol, rows, 1).format.columnWidth = 24;
  }
  return workbook;
}

async function saveWorkbook(workbook, fileName, previewPlan) {
  const errors = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 50 },
    summary: "formula error scan",
  });
  console.log(`${fileName} error scan`);
  console.log(errors.ndjson);

  for (const item of previewPlan) {
    const blob = await workbook.render({
      sheetName: item.sheetName,
      range: item.range,
      autoCrop: "all",
      scale: 1,
      format: "png",
    });
    const bytes = new Uint8Array(await blob.arrayBuffer());
    await fs.writeFile(`${previewDir}/${fileName.replace(".xlsx", "")}_${item.safeName}.png`, bytes);
  }

  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(`${outputDir}/${fileName}`);
}

const regressionWorkbook = createRegressionWorkbook();
await saveWorkbook(regressionWorkbook, "final_regression_output.xlsx", [
  { sheetName: "Summary", range: "A1:B32", safeName: "summary" },
  { sheetName: "Coefficients", range: "A1:I18", safeName: "coefficients" },
  { sheetName: "Model Comparison", range: "A1:L6", safeName: "model_comparison" },
  { sheetName: "Variable Construction", range: "A1:C13", safeName: "variable_construction" },
  { sheetName: "Regression Statistics", range: "A1:B6", safeName: "regression_statistics" },
  { sheetName: "ANOVA", range: "A1:F4", safeName: "anova" },
  { sheetName: "VIF", range: "A1:C17", safeName: "vif" },
]);

const predictionWorkbook = createPredictionWorkbook();
await saveWorkbook(predictionWorkbook, "CrowdfundingTest_predictions.xlsx", [
  { sheetName: "Predictions", range: "A1:M28", safeName: "predictions" },
]);

console.log(`Saved workbooks to ${outputDir}`);
