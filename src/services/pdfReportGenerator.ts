import { jsPDF } from 'jspdf';
import type { MasterReportBundle, TabReportData, TabReportOption } from './tabReportService';

function cleanPdfText(input: string): string {
  return String(input ?? '')
    .replace(/α/g, 'alpha')
    .replace(/β/g, 'beta')
    .replace(/γ/g, 'gamma')
    .replace(/σ/g, 'sigma')
    .replace(/μ/g, 'mu')
    .replace(/★/g, '*')
    .replace(/●/g, '*')
    .replace(/▲/g, '^')
    .replace(/○/g, 'o')
    .replace(/→/g, '->')
    .replace(/≥/g, '>=')
    .replace(/≤/g, '<=')
    .replace(/≈/g, '~')
    .replace(/•/g, '-')
    .replace(/·/g, '-')
    .replace(/—/g, '-')
    .replace(/[^\x20-\x7E\xA0-\xFF]/g, '');
}

function formatDateTimeEs(iso: string): string {
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString('es-ES', {
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return iso;
  }
}

function slugify(val: string): string {
  return val
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

function drawBall(
  doc: jsPDF,
  x: number,
  y: number,
  num: number | string,
  radius: number,
  variant: 'primary' | 'bonus' | 'comp' | 'reintegro'
) {
  if (variant === 'primary') {
    doc.setFillColor(79, 70, 229); // indigo-600
    doc.setDrawColor(55, 48, 163);
  } else if (variant === 'bonus') {
    doc.setFillColor(217, 119, 6); // amber-600
    doc.setDrawColor(180, 83, 9);
  } else if (variant === 'comp') {
    doc.setFillColor(13, 148, 136); // teal-600
    doc.setDrawColor(15, 118, 110);
  } else {
    doc.setFillColor(71, 85, 105); // slate-600
    doc.setDrawColor(51, 65, 85);
  }

  doc.setLineWidth(0.3);
  doc.circle(x, y, radius, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(radius >= 4.2 ? 9 : 7.5);
  doc.setTextColor(255, 255, 255);
  const label = typeof num === 'number' ? String(num).padStart(2, '0') : cleanPdfText(num);
  doc.text(label, x, y + (radius >= 4.2 ? 1.1 : 0.9), { align: 'center' });
}

function drawComboBalls(
  doc: jsPDF,
  startX: number,
  centerY: number,
  opt: TabReportOption,
  ballRadius: number
) {
  let cx = startX + ballRadius;
  const gap = ballRadius * 2 + 1.8;

  for (const n of opt.primaryNumbers) {
    drawBall(doc, cx, centerY, n, ballRadius, 'primary');
    cx += gap;
  }

  if (opt.bonusNumbers && opt.bonusNumbers.length > 0) {
    cx += 1.5;
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8);
    doc.setTextColor(180, 83, 9);
    doc.text('+', cx - 1.3, centerY + 1, { align: 'center' });
    cx += 2.2;
    for (const b of opt.bonusNumbers) {
      drawBall(doc, cx, centerY, b, ballRadius, 'bonus');
      cx += gap;
    }
  }

  if (opt.complementaryNumber !== undefined) {
    cx += 1.5;
    drawBall(doc, cx, centerY, `C${opt.complementaryNumber}`, ballRadius, 'comp');
    cx += gap;
  }

  if (opt.reintegro !== undefined) {
    cx += 1.0;
    drawBall(doc, cx, centerY, `R${opt.reintegro}`, ballRadius, 'reintegro');
  }
}

function drawPageHeader(
  doc: jsPDF,
  title: string,
  subtitle: string,
  lotteryName: string,
  rulesetLabel: string,
  drawsCount: number,
  generatedAt: string
): number {
  const pageWidth = doc.internal.pageSize.getWidth();

  // Top dark navy header band
  doc.setFillColor(15, 23, 42);
  doc.rect(0, 0, pageWidth, 30, 'F');

  // Accent stripe
  doc.setFillColor(79, 70, 229);
  doc.rect(0, 30, pageWidth, 1.2, 'F');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8.5);
  doc.setTextColor(165, 180, 252);
  doc.text('LOTTO-COMBO-ANALYZER  |  REPORTE ANALITICO POR PESTANA', 14, 8.5);

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(14);
  doc.setTextColor(255, 255, 255);
  doc.text(cleanPdfText(title), 14, 16.5);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(203, 213, 225);
  doc.text(cleanPdfText(subtitle), 14, 22.5, { maxWidth: 132 });

  // Right metadata block
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(9.5);
  doc.setTextColor(251, 191, 36);
  doc.text(cleanPdfText(lotteryName.toUpperCase()), pageWidth - 14, 10, { align: 'right' });

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8);
  doc.setTextColor(226, 232, 240);
  doc.text(cleanPdfText(`Reglas: ${rulesetLabel}`), pageWidth - 14, 16, { align: 'right' });
  doc.text(cleanPdfText(`Sorteos: ${drawsCount.toLocaleString('es-ES')}`), pageWidth - 14, 21, { align: 'right' });
  doc.text(cleanPdfText(`Generado: ${formatDateTimeEs(generatedAt)}`), pageWidth - 14, 26, { align: 'right' });

  return 37;
}

function drawPageFooter(doc: jsPDF, pageNum: number, totalPages: number) {
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();

  doc.setDrawColor(226, 232, 240);
  doc.setLineWidth(0.3);
  doc.line(14, pageHeight - 14, pageWidth - 14, pageHeight - 14);

  doc.setFont('helvetica', 'italic');
  doc.setFontSize(7.5);
  doc.setTextColor(100, 116, 139);
  doc.text(
    'Nota cientifica: En sorteos justos e independientes todas las combinaciones tienen igual probabilidad teorica (K/D). Uso estadistico/investigacion.',
    14,
    pageHeight - 9,
    { maxWidth: pageWidth - 45 }
  );

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8);
  doc.setTextColor(51, 65, 85);
  doc.text(`Pagina ${pageNum} de ${totalPages}`, pageWidth - 14, pageHeight - 9, { align: 'right' });
}

function renderTabReportPage(doc: jsPDF, report: TabReportData) {
  const pageWidth = doc.internal.pageSize.getWidth();
  let y = drawPageHeader(
    doc,
    report.tabTitle,
    report.tabSubtitle,
    report.lotteryName,
    report.rulesetLabel,
    report.drawsCount,
    report.generatedAt
  );

  // 1. Metrics Strip (2 rows x 3 columns)
  const metrics = report.metrics.slice(0, 6);
  const colW = (pageWidth - 28 - 8) / 3;
  const boxH = 14.5;

  metrics.forEach((m, idx) => {
    const col = idx % 3;
    const row = Math.floor(idx / 3);
    const bx = 14 + col * (colW + 4);
    const by = y + row * (boxH + 3);

    doc.setFillColor(248, 250, 252);
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.3);
    doc.roundedRect(bx, by, colW, boxH, 2, 2, 'FD');

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(7);
    doc.setTextColor(100, 116, 139);
    doc.text(cleanPdfText(m.label.toUpperCase()), bx + 3, by + 4.8);

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.setTextColor(15, 23, 42);
    doc.text(cleanPdfText(m.value), bx + 3, by + 10.3);

    if (m.hint) {
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(6.8);
      doc.setTextColor(100, 116, 139);
      doc.text(cleanPdfText(m.hint), bx + colW - 3, by + 10.3, { align: 'right' });
    }
  });

  y += Math.ceil(metrics.length / 3) * (boxH + 3) + 4;

  // 2. Highlighted BEST RESULT / PREDICTION #1 Box
  doc.setFillColor(238, 242, 255); // indigo-50
  doc.setDrawColor(99, 102, 241); // indigo-500
  doc.setLineWidth(0.5);
  doc.roundedRect(14, y, pageWidth - 28, 36, 2.5, 2.5, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8);
  doc.setTextColor(67, 56, 202);
  doc.text('MEJOR RESULTADO / PREDICCION DESTACADA (#1 DE LA PESTANA)', 18, y + 6);

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10.5);
  doc.setTextColor(15, 23, 42);
  doc.text(cleanPdfText(report.bestHeadline), 18, y + 12.2, { maxWidth: pageWidth - 36 });

  if (report.bestOption) {
    drawComboBalls(doc, 18, y + 21.5, report.bestOption, 4.4);

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.5);
    doc.setTextColor(30, 41, 59);
    const metaRight = `${report.bestOption.scoreLabel}: ${report.bestOption.scoreValue}   |   ${report.bestOption.probabilityLabel}: ${report.bestOption.probabilityValue}`;
    doc.text(cleanPdfText(metaRight), pageWidth - 18, y + 22.2, { align: 'right' });
  }

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8);
  doc.setTextColor(51, 65, 85);
  doc.text(cleanPdfText(report.bestSummary), 18, y + 30.8, { maxWidth: pageWidth - 36 });

  y += 42;

  // 3. Top 5 Options Section
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10.5);
  doc.setTextColor(15, 23, 42);
  doc.text('LAS 5 MEJORES OPCIONES DE LA PESTANA', 14, y);
  y += 4;

  // Table header
  doc.setFillColor(30, 41, 59);
  doc.rect(14, y, pageWidth - 28, 7.5, 'F');
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(7.5);
  doc.setTextColor(248, 250, 252);
  doc.text('#', 17, y + 5);
  doc.text('COMBINACION (BOLAS + BONUS)', 26, y + 5);
  doc.text('SUMA / PARIDAD', 112, y + 5);
  doc.text('METRICA CLAVE', 142, y + 5);
  doc.text('PROBABILIDAD / CONF.', pageWidth - 17, y + 5, { align: 'right' });
  y += 7.5;

  const rowH = 21.5;
  report.options.slice(0, 5).forEach((opt, idx) => {
    const isTop = idx === 0;
    if (isTop) {
      doc.setFillColor(245, 243, 255);
    } else if (idx % 2 === 1) {
      doc.setFillColor(248, 250, 252);
    } else {
      doc.setFillColor(255, 255, 255);
    }
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.25);
    doc.rect(14, y, pageWidth - 28, rowH, 'FD');

    // Rank badge
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.setTextColor(isTop ? 79 : 51, isTop ? 70 : 65, isTop ? 229 : 85);
    doc.text(`#${opt.rank}`, 17, y + 8.5);

    // Strategy label
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.2);
    doc.setTextColor(15, 23, 42);
    doc.text(cleanPdfText(opt.label), 26, y + 5.8, { maxWidth: 83 });

    // Balls
    drawComboBalls(doc, 26, y + 12.2, opt, 3.6);

    // Detail note below balls
    if (opt.detailNote) {
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7);
      doc.setTextColor(100, 116, 139);
      doc.text(cleanPdfText(opt.detailNote), 26, y + 19.2, { maxWidth: pageWidth - 46 });
    }

    // Sum / Parity
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.5);
    doc.setTextColor(30, 41, 59);
    doc.text(cleanPdfText(`S=${opt.sum}`), 112, y + 9.2);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(100, 116, 139);
    doc.text(cleanPdfText(opt.parity), 112, y + 14);

    // Score
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7);
    doc.setTextColor(100, 116, 139);
    doc.text(cleanPdfText(opt.scoreLabel), 142, y + 8);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.8);
    doc.setTextColor(15, 23, 42);
    doc.text(cleanPdfText(opt.scoreValue), 142, y + 13.5);

    // Probability / Confidence
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7);
    doc.setTextColor(100, 116, 139);
    doc.text(cleanPdfText(opt.probabilityLabel), pageWidth - 17, y + 8, { align: 'right' });
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.4);
    doc.setTextColor(isTop ? 67 : 15, isTop ? 56 : 23, isTop ? 202 : 42);
    doc.text(cleanPdfText(opt.probabilityValue), pageWidth - 17, y + 13.5, { align: 'right' });

    y += rowH;
  });

  y += 6;

  // 4. Methodology Box
  doc.setFillColor(248, 250, 252);
  doc.setDrawColor(226, 232, 240);
  doc.roundedRect(14, y, pageWidth - 28, 19, 2, 2, 'FD');
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(7.8);
  doc.setTextColor(51, 65, 85);
  doc.text('METODOLOGIA DE ESTA PESTANA:', 18, y + 5.5);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(7.6);
  doc.setTextColor(71, 85, 105);
  doc.text(cleanPdfText(report.methodologyNote), 18, y + 10.5, { maxWidth: pageWidth - 36 });
}

function renderExecutiveSummaryPage(doc: jsPDF, bundle: MasterReportBundle) {
  const pageWidth = doc.internal.pageSize.getWidth();
  let y = drawPageHeader(
    doc,
    'Reporte Maestro Consolidado — Mejor Prediccion por Pestana',
    'Comparativa ejecutiva de la opcion #1 de cada pestana + consenso inter-pestanas (Top 5 en paginas siguientes)',
    bundle.lotteryName,
    bundle.rulesetLabel,
    bundle.drawsCount,
    bundle.generatedAt
  );

  // Compute cross-tab consensus numbers (how many times each ball appears in Top 1 / Top 5 across all tabs)
  const top1Counts = new Map<number, number>();
  const top5Counts = new Map<number, number>();

  for (const tab of bundle.tabs) {
    if (tab.bestOption) {
      for (const n of tab.bestOption.primaryNumbers) {
        top1Counts.set(n, (top1Counts.get(n) || 0) + 1);
      }
    }
    for (const opt of tab.options.slice(0, 5)) {
      for (const n of opt.primaryNumbers) {
        top5Counts.set(n, (top5Counts.get(n) || 0) + 1);
      }
    }
  }

  const primaryLen = bundle.tabs[0]?.bestOption?.primaryNumbers.length || 5;
  const consensusBalls = Array.from(top5Counts.entries())
    .map(([num, c5]) => ({
      num,
      c5,
      c1: top1Counts.get(num) || 0,
      weight: (top1Counts.get(num) || 0) * 3 + c5,
    }))
    .sort((a, b) => b.weight - a.weight || b.c1 - a.c1 || a.num - b.num);

  // Consensus highlight box
  doc.setFillColor(238, 242, 255);
  doc.setDrawColor(99, 102, 241);
  doc.setLineWidth(0.5);
  doc.roundedRect(14, y, pageWidth - 28, 32, 2.5, 2.5, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8.2);
  doc.setTextColor(67, 56, 202);
  doc.text('CONSENSO GLOBAL INTER-PESTANAS (BOLAS MAS REPETIDAS EN LOS TOP DE TODAS LAS PESTANAS)', 18, y + 6.5);

  const consensusMain = consensusBalls.slice(0, primaryLen).map((x) => x.num).sort((a, b) => a - b);
  let cx = 18 + 4.4;
  for (const n of consensusMain) {
    drawBall(doc, cx, y + 16.5, n, 4.4, 'primary');
    cx += 10.6;
  }

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8);
  doc.setTextColor(30, 41, 59);
  const repeatSummary = consensusBalls
    .slice(0, 8)
    .map((b) => `#${String(b.num).padStart(2, '0')} (${b.c5}x en Top5)`)
    .join('  -  ');
  doc.text(cleanPdfText(`Frecuencia cruzada: ${repeatSummary}`), 18, y + 27, { maxWidth: pageWidth - 36 });

  y += 39;

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10.5);
  doc.setTextColor(15, 23, 42);
  doc.text('RESUMEN #1 — MEJOR RESULTADO / PREDICCION POR CADA PESTANA', 14, y);
  y += 4;

  // Table header
  doc.setFillColor(30, 41, 59);
  doc.rect(14, y, pageWidth - 28, 7.5, 'F');
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(7.5);
  doc.setTextColor(248, 250, 252);
  doc.text('PESTANA', 17, y + 5);
  doc.text('MEJOR COMBINACION (#1)', 70, y + 5);
  doc.text('SUMA / METRICA', 148, y + 5);
  doc.text('DETALLE', pageWidth - 17, y + 5, { align: 'right' });
  y += 7.5;

  const rowH = 24;
  bundle.tabs.forEach((tab, idx) => {
    doc.setFillColor(idx % 2 === 0 ? 255 : 248, idx % 2 === 0 ? 255 : 250, idx % 2 === 0 ? 255 : 252);
    doc.setDrawColor(226, 232, 240);
    doc.setLineWidth(0.25);
    doc.rect(14, y, pageWidth - 28, rowH, 'FD');

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8.5);
    doc.setTextColor(15, 23, 42);
    doc.text(cleanPdfText(`${idx + 1}. ${tab.tabTitle.split('—')[0].trim()}`), 17, y + 7, { maxWidth: 50 });

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7);
    doc.setTextColor(100, 116, 139);
    doc.text(cleanPdfText(`Pag. ${idx + 2} (ver 5 opciones)`), 17, y + 13);

    if (tab.bestOption) {
      drawComboBalls(doc, 70, y + 10.5, tab.bestOption, 3.5);

      doc.setFont('helvetica', 'bold');
      doc.setFontSize(8);
      doc.setTextColor(30, 41, 59);
      doc.text(cleanPdfText(`S=${tab.bestOption.sum} (${tab.bestOption.parity})`), 148, y + 8);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.4);
      doc.setTextColor(67, 56, 202);
      doc.text(
        cleanPdfText(`${tab.bestOption.scoreLabel}: ${tab.bestOption.scoreValue}`),
        148,
        y + 13.5
      );

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.3);
      doc.setTextColor(71, 85, 105);
      doc.text(cleanPdfText(tab.bestOption.probabilityValue), pageWidth - 17, y + 10.5, {
        align: 'right',
      });
    }

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7);
    doc.setTextColor(100, 116, 139);
    doc.text(cleanPdfText(tab.bestSummary), 17, y + 20.5, { maxWidth: pageWidth - 34 });

    y += rowH;
  });

  y += 6;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8);
  doc.setTextColor(71, 85, 105);
  doc.text(
    cleanPdfText(
      `Las paginas 2 a ${bundle.tabs.length + 1} desglosan de forma individual las 5 mejores opciones de cada pestana con sus metricas especificas.`
    ),
    14,
    y
  );
}

export function downloadSingleTabPdf(report: TabReportData): void {
  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  renderTabReportPage(doc, report);
  drawPageFooter(doc, 1, 1);

  const dateTag = new Date().toISOString().slice(0, 10);
  const filename = `reporte_${slugify(report.lotteryId)}_${slugify(report.tabId)}_${dateTag}.pdf`;
  doc.save(filename);
}

export function downloadMasterPdf(bundle: MasterReportBundle): void {
  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const totalPages = bundle.tabs.length + 1;

  renderExecutiveSummaryPage(doc, bundle);
  drawPageFooter(doc, 1, totalPages);

  bundle.tabs.forEach((tabReport, idx) => {
    doc.addPage('a4', 'portrait');
    renderTabReportPage(doc, tabReport);
    drawPageFooter(doc, idx + 2, totalPages);
  });

  const dateTag = new Date().toISOString().slice(0, 10);
  const filename = `reporte_completo_pestanas_${slugify(bundle.lotteryId)}_${dateTag}.pdf`;
  doc.save(filename);
}
