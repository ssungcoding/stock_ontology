let overview;
let graph;
let selectedNodeId;
let graphRequest = 0;
let edgeFilter = "ALL";
let view = { x: 0, y: 0, scale: 1 };
let screenerData = null;
let feedFilter = "ALL";
let simCatalog = [];
let simDetail = null;
let simPnlArm = "ontology";
let dossierReqId = 0;

const byId = id => document.getElementById(id);
const EDGE_STYLES = {
  EQUITY: ["지분", "#63789f", ""],
  EXEC: ["임원 겸직", "#7952c5", "5 4"],
  DEBT_GUARANTEE: ["채무보증", "#b93750", "6 4"],
  MONEY_LOAN: ["금전대여", "#b45e24", "4 4"],
  SUPPLY: ["공급망", "#087b82", "3 3"],
  COLLATERAL: ["담보제공", "#258142", "6 2"],
};
const MATCH_NAMES = {
  EXACT: "정확 일치", NORMALIZED: "표기 일치", CROSS_ALIAS: "별칭 일치",
  MANUAL_REVIEW: "검수 후보", UNLISTED_FALLBACK: "미매칭", DISCLOSED_NAME: "원문 실명",
};
const EVENT_NAMES = {
  REHAB_FILING: "회생·워크아웃", AUDIT_NON_CLEAN: "감사의견·상폐 사유", MAX_SHAREHOLDER_CHANGE: "최대주주 변경",
  DILUTIVE_CB_BW: "CB·BW 발행", PAID_IN_CAPITAL: "유상증자", MERGER_SPLIT: "합병·분할",
  MAJOR_CONTRACT: "공급계약", TREASURY_BURN: "자사주 소각", INSIDER_BUY: "장내 지분 매입",
};
const STATUS_NAMES = {
  PENDING: "검토 대기", APPROVE: "승인", OBSERVE: "관찰", IGNORE: "무시",
  PENDING_ENTRY: "체결 대기", OPEN: "추적 중", CLOSED: "종료",
};
const STAGES = {
  Bronze: ["원본 보관", "API 응답과 공시 원문을 저장합니다."],
  Silver: ["정제·식별", "공시 정제와 법인 식별을 수행합니다."],
  Gold: ["분석용 기록", "관계의 유효기간과 가격을 정리합니다."],
  Semantic: ["지표 계산", "수익률과 규칙 집계를 계산합니다."],
  Ontology: ["관계 연결", "기업과 사건을 그래프로 연결합니다."],
};
const TEXT_ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const safe = value => String(value ?? "").replace(/[&<>"']/g, char => TEXT_ESCAPES[char]);
const number = value => Number(value ?? 0).toLocaleString("ko-KR");
const signed = (value, unit = "%") => value == null ? "—" : `${value > 0 ? "+" : ""}${Number(value).toFixed(2)}${unit}`;
const direction = value => value === "SELL_AVOID" ? "매도·회피" : "매수 후보";

function sourceLink(receipt) {
  if (!receipt) return "—";
  const display = safe(receipt);
  return /^\d{14}$/.test(receipt) && overview.data_mode === "LIVE_OPENDART"
    ? `<a class="source-link" href="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=${display}" target="_blank" rel="noopener noreferrer" title="DART 공시 원문">${display} ↗</a>`
    : `<code>${display}</code>`;
}

function matchBadge(stage) {
  const label = MATCH_NAMES[stage] || stage || "—";
  const tone = stage === "MANUAL_REVIEW" || stage === "UNLISTED_FALLBACK" ? " b-sim" : "";
  return `<span class="badge${tone}" title="${safe(stage)}">${safe(label)}</span>`;
}

function metrics(rows) {
  return rows.map(([label, value, note, accent]) => `
    <div class="card metric">
      <div class="metric-label">${safe(label)}</div>
      <strong class="metric-value num${accent ? " accent" : ""}">${safe(value)}</strong>
      ${note ? `<div class="metric-note">${safe(note)}</div>` : ""}
    </div>
  `).join("");
}

function emptyRow(columns, message) {
  return `<tr><td class="empty" colspan="${columns}">${safe(message)}</td></tr>`;
}

function selectTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach(btn => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });
  document.querySelectorAll("main > .panel").forEach(panel => { panel.hidden = panel.id !== tabId; });
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    selectTab(btn.dataset.tab);
    window.scrollTo(0, 0);
  });
});

async function loadOverview({ initial = false } = {}) {
  const response = await fetch("/api/overview");
  if (!response.ok) throw new Error("overview");
  overview = await response.json();

  const live = overview.data_mode === "LIVE_OPENDART";
  byId("modeBanner").innerHTML = `
    <span class="status-label${live ? "" : " simulation"}">${live ? "실데이터" : "모의 데이터"}</span>
    <span>데이터 기준일 <time class="num" datetime="${safe(overview.default_as_of_date)}">${safe(overview.default_as_of_date)}</time></span>
  `;
  renderAlerts();
  renderCredit();
  renderDataQuality();
  renderBacktest();

  if (initial) {
    byId("asOfInput").value = overview.default_as_of_date;
    byId("presetChips").innerHTML = (overview.watch_presets || []).length ? `
      <span class="muted">대표 기업</span>
      ${overview.watch_presets.map(company => `<button class="preset-chip" data-company="${safe(company.entity_id)}" type="button">${safe(company.entity_name)}</button>`).join("")}
    ` : "";
    renderCompanyOptions();
    if (overview.watch_presets?.length) byId("entitySelect").value = overview.watch_presets[0].entity_id;
    byId("advisorDate").value = overview.default_as_of_date;
    await Promise.allSettled([loadGraph(), loadAdvisorTab({ autoRec: true }), loadSimulations()]);
  }
}

function renderCompanyOptions() {
  if (!overview) return;
  const select = byId("entitySelect");
  const previous = select.value;
  const query = byId("companySearch").value.trim().toLowerCase();
  const companies = (overview.companies || []).filter(c =>
    c.entity_name.toLowerCase().includes(query) || (c.stock_code || "").toLowerCase().includes(query)
  );
  select.replaceChildren(...companies.map(company => new Option(
    company.stock_code ? `${company.entity_name} · ${company.stock_code}` : company.entity_name, company.entity_id
  )));
  if (companies.some(c => c.entity_id === previous)) select.value = previous;
  if (!companies.length) select.append(new Option("검색 결과 없음", ""));
  byId("btnQueryGraph").disabled = !companies.length;
}

function focusCompany(id) {
  const select = byId("entitySelect");
  if (![...select.options].some(option => option.value === id)) {
    byId("companySearch").value = "";
    renderCompanyOptions();
  }
  if (![...select.options].some(option => option.value === id)) {
    const node = graph?.nodes.find(item => item.id === id);
    if (!node) return;
    select.append(new Option(node.label, id));
  }
  select.value = id;
  loadGraph();
}

document.querySelectorAll("#presetChips, #industryPeerBar, #nodeDetailBox").forEach(container => {
  container.addEventListener("click", event => {
    const button = event.target.closest("[data-company]");
    if (button) focusCompany(button.dataset.company);
  });
});

async function loadGraph() {
  const entityId = byId("entitySelect").value;
  const date = byId("asOfInput").value;
  if (!entityId || !date) return;

  const request = ++graphRequest;
  const note = byId("graphCountNote");
  const query = new URLSearchParams({ entity_id: entityId, as_of_date: date, view_mode: byId("viewModeSelect").value });
  note.textContent = "조회 중";
  note.classList.remove("feedback");
  try {
    const response = await fetch(`/api/graph?${query}`);
    if (!response.ok) throw new Error("graph");
    const result = await response.json();
    if (request !== graphRequest) return;
    graph = result;
  } catch {
    if (request !== graphRequest) return;
    note.textContent = "조회 실패 · 이전 결과 표시 중";
    if (!graph) note.textContent = "조회 실패 · 다시 시도하세요";
    note.classList.add("feedback");
    return;
  }

  byId("presetChips").querySelectorAll("button").forEach(btn => {
    const active = btn.dataset.company === entityId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active);
  });
  view = { x: 0, y: 0, scale: 1 };
  selectedNodeId = graph.focus_entity_id;
  updateEdgeLegend();
  drawGraph();
  showNodeDetail(graph.nodes.find(n => n.is_focus));

  renderGraphFoot();
  byId("graphMetrics").innerHTML = metrics([
    ["직접 지분", `${number(graph.total_raw_connections)}건`],
    ["표시 보증·대여", `${number(graph.active_credit_contracts)}건`, "", true],
    ["표시 노출 경로", `${number(graph.exposures.length)}개`],
  ]);

  const peers = graph.same_industry_peers || [];
  byId("industryPeerBar").innerHTML = peers.length ? `
    <strong class="muted">동일 업종</strong>
    <div class="preset-row">${peers.map(peer => `<button class="preset-chip" data-company="${safe(peer.entity_id)}" type="button">${safe(peer.entity_name)}</button>`).join("")}</div>
  ` : "";
  byId("exposureCount").textContent = `${graph.exposures.length}개 경로`;
  byId("exposureList").innerHTML = graph.exposures.map(e => `
    <tr>
      <td class="stack"><strong>${safe(e.target_name)}</strong><div class="muted">${e.hops}단계${e.via_unlisted ? " · 비상장 경유" : ""}</div></td>
      <td><div class="path-text">${safe(e.path_str.replaceAll(" -[", " · ").replaceAll("]-> ", " → "))}</div></td>
      <td>${matchBadge(e.match_stage)}</td>
      <td><div class="inline-list">${e.evidence_rcept_nos.map(sourceLink).join("") || "—"}</div></td>
    </tr>
  `).join("") || emptyRow(4, "표시할 노출 경로가 없습니다.");
}

function updateEdgeLegend() {
  const counts = {};
  graph.edges.forEach(edge => { counts[edge.kind] = (counts[edge.kind] || 0) + 1; });
  byId("edgeLegend").querySelectorAll("button").forEach(btn => {
    const active = btn.dataset.edgeFilter === edgeFilter;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-pressed", active);
    const count = btn.querySelector(".cnt");
    if (count) count.textContent = counts[btn.dataset.edgeFilter] || 0;
  });
}

byId("edgeLegend").addEventListener("click", event => {
  const button = event.target.closest("[data-edge-filter]");
  if (!button || !graph) return;
  edgeFilter = button.dataset.edgeFilter === edgeFilter ? "ALL" : button.dataset.edgeFilter;
  view = { x: 0, y: 0, scale: 1 };
  selectedNodeId = graph.focus_entity_id;
  updateEdgeLegend();
  drawGraph();
  showNodeDetail(graph.nodes.find(n => n.is_focus));
  renderGraphFoot();
});

function renderGraphFoot() {
  const totals = { SUPPLY: graph.active_supply_contracts, COLLATERAL: graph.active_collateral_contracts };
  const count = Object.hasOwn(totals, edgeFilter)
    ? `${EDGE_STYLES[edgeFilter][0]} ${visibleEdges().length}/${totals[edgeFilter] ?? 0}건`
    : `${number(graph.displayed_nodes)}개 노드`;
  byId("graphCountNote").textContent = `${count} · ${graph.as_of_date}`;
}

function visibleEdges() {
  return edgeFilter === "ALL" ? graph.edges : graph.edges.filter(edge => edge.kind === edgeFilter);
}

function drawGraph() {
  const svg = byId("graphSvg");
  const edges = visibleEdges();
  const ids = new Set([graph.focus_entity_id, ...edges.flatMap(edge => [edge.source, edge.target])]);
  const cols = [[], [], [], []];
  graph.nodes.filter(n => edgeFilter === "ALL" || ids.has(n.id)).forEach(n => (cols[n.column] || cols[2]).push(n));

  const usedCols = cols.map((col, index) => col.length ? index : -1).filter(index => index >= 0);
  const width = Math.max(500, usedCols.length * 260);
  const band = width / Math.max(usedCols.length, 1);
  const x = new Map(usedCols.map((index, i) => [index, band * (i + .5)]));
  const titles = ["주주·모회사", "기준 기업", "직접 관계", "간접 관계"];
  const gap = 56;
  const height = Math.max(405, Math.max(...cols.map(col => col.length)) * gap + 65);
  svg.style.minWidth = `${Math.round(width * .55)}px`;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const position = new Map();
  cols.forEach((col, colIndex) => {
    const start = (height + 35 - (col.length - 1) * gap) / 2;
    col.forEach((n, row) => position.set(n.id, { x: x.get(colIndex), y: start + row * gap }));
  });
  const markers = Object.entries(EDGE_STYLES).map(([kind, [, color]]) => `
    <marker id="arrow-${kind}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0 1 10 5 0 9z" fill="${color}"/>
    </marker>
  `).join("");
  const headers = titles.map((title, i) => cols[i].length ? `
    <text x="${x.get(i)}" y="24" text-anchor="middle" fill="#536581" font-size="15" font-weight="700">${title}</text>
  ` : "").join("");
  const documentCounts = new Map();
  const documentIndex = new Map();
  const isDocumentEdge = edge => edge.kind === "SUPPLY" || edge.kind === "COLLATERAL";
  edges.filter(isDocumentEdge).forEach(edge => {
    const pair = `${edge.source}:${edge.target}`;
    documentCounts.set(pair, (documentCounts.get(pair) || 0) + 1);
  });

  const lines = edges.map(edge => {
    const a = position.get(edge.source), b = position.get(edge.target);
    if (!a || !b) return "";
    const [, color, dash] = EDGE_STYLES[edge.kind] || EDGE_STYLES.EQUITY;
    const pair = `${edge.source}:${edge.target}`;
    const parallel = isDocumentEdge(edge) ? documentCounts.get(pair) : 1;
    let offset = edge.kind === "DEBT_GUARANTEE" ? -9 : edge.kind === "MONEY_LOAN" ? 9 : 0;
    if (isDocumentEdge(edge)) {
      const index = documentIndex.get(pair) || 0;
      documentIndex.set(pair, index + 1);
      offset = (edgeFilter === "ALL" ? -5 : 0) + (index - (parallel - 1) / 2) * Math.min(7, 26 / parallel);
    }
    const dir = b.x >= a.x ? 1 : -1;
    const x1 = a.x + 98 * dir, x2 = b.x - 100 * dir;
    const y1 = a.y + offset, y2 = b.y + offset;
    const center = (x1 + x2) / 2;
    const path = a.x === b.x
      ? `M ${x1} ${y1} C ${a.x + 134} ${y1}, ${a.x + 134} ${y2}, ${b.x + 100} ${y2}`
      : `M ${x1} ${y1} C ${center} ${y1}, ${center} ${y2}, ${x2} ${y2}`;
    const label = String(edge.label).replace("[검수필요] ", "").replace(/^(채무보증|금전대여|공급계약|담보제공) /, "");
    const labelX = a.x === b.x ? a.x + 130 : center;
    const labelY = (y1 + y2) / 2;
    return `
      <path d="${path}" fill="none" stroke="${color}" stroke-width="1.65" stroke-dasharray="${edge.parse_status === "NEEDS_REVIEW" ? "2 4" : dash}"
            opacity="${edge.parse_status === "NEEDS_REVIEW" ? .65 : .86}" marker-end="url(#arrow-${edge.kind})">
        <title>${safe(edge.label)}</title>
      </path>
      ${edgeFilter !== "ALL" && parallel === 1 ? `<text x="${labelX}" y="${labelY - 5}" fill="${color}" stroke="#f9fbff" stroke-width="4" paint-order="stroke" text-anchor="middle" font-size="13" font-weight="750">${safe(label)}</text>` : ""}
    `;
  }).join("");

  const cards = cols.flat().map(node => {
    const p = position.get(node.id);
    const isFocus = node.is_focus;
    const color = isFocus ? "#263f92" : node.is_listed ? "#7488c9" : "#ad803e";
    const fill = isFocus ? "#263f92" : node.is_listed ? "#fff" : "#fffbf2";
    const name = node.label.length > 15 ? node.label.slice(0, 14) + "…" : node.label;
    return `
      <g class="g-node${node.id === selectedNodeId ? " selected" : ""}" role="button" tabindex="0" aria-label="${safe(node.label)} 공시 근거" data-id="${safe(node.id)}">
        <title>${safe(node.label)}</title>
        <rect x="${p.x - 98}" y="${p.y - 22}" width="196" height="44" rx="8" fill="${fill}" stroke="${color}" stroke-width="1.5"/>
        <text x="${p.x}" y="${p.y - 1}" text-anchor="middle" fill="${isFocus ? "#fff" : "#172340"}" font-size="15" font-weight="750">${safe(name)}</text>
        <text x="${p.x}" y="${p.y + 15}" text-anchor="middle" fill="${isFocus ? "#d5deff" : "#586681"}" font-size="12">${safe(node.stock_code || "비상장")}</text>
      </g>
    `;
  }).join("");

  const empty = !edges.length ? `<text x="${width / 2}" y="${height / 2 + 70}" text-anchor="middle" fill="#586681" font-size="15">표시할 ${safe(EDGE_STYLES[edgeFilter]?.[0] || "관계")} 없음</text>` : "";
  svg.innerHTML = `<defs>${markers}</defs><g id="viewport">${headers}${lines}${empty}${cards}</g>`;
  updateTransform();
}

function showNodeDetail(node) {
  if (!node) return;
  selectedNodeId = node.id;
  const nodes = new Map(graph.nodes.map(item => [item.id, item]));
  byId("graphSvg").querySelectorAll(".g-node").forEach(el => el.classList.toggle("selected", el.dataset.id === node.id));
  const edges = visibleEdges().filter(edge => edge.source === node.id || edge.target === node.id);
  byId("evidenceCount").textContent = `${edges.length}개 관계`;

  byId("nodeDetailBox").innerHTML = `
    <h3 class="node-name">${safe(node.label)}</h3>
    <div class="node-meta muted">
      ${node.stock_code ? `<code>${safe(node.stock_code)}</code>` : "종목코드 없음"}
      ${node.industry_name ? `<span>· ${safe(node.industry_name)}</span>` : ""}
    </div>
    <div id="nodeDossierSlot"></div>
    <div class="evidence-list">
      ${edges.map(edge => {
        const other = nodes.get(edge.source === node.id ? edge.target : edge.source);
        const [kind] = EDGE_STYLES[edge.kind] || [edge.kind];
        const value = edge.kind === "EQUITY" ? `지분 ${edge.label}` : edge.label.replace("[검수필요] ", "");
        return `
          <details class="evidence-row">
            <summary><span><strong>${safe(other?.label)}</strong><br><span class="muted">${safe(value || kind)}</span>
              ${edge.parse_status === "NEEDS_REVIEW" ? '<span class="badge b-sim">검수 필요</span>' : ""}
            </span></summary>
            ${edge.kind === "COLLATERAL" ? `
              <p class="muted">${edge.source === node.id ? "채무자" : "담보 제공자"} ${safe(other?.label)}</p>
              <p class="muted">${safe(edge.amount_label)} ${edge.amount_krw == null ? "미기재" : `${number(edge.amount_krw)}원`}</p>
              ${edge.collateral_limit_krw != null ? `<p class="muted">담보한도 ${number(edge.collateral_limit_krw)}원</p>` : ""}
              <p class="muted">기간 ${safe(edge.period_text || `${edge.valid_from || "시작일 미기재"} ~ ${edge.valid_to || "종료일 미기재"}`)}</p>
              ${edge.asset ? `<p class="muted">담보물 · ${safe(edge.asset)}</p>` : ""}
              ${edge.creditor_name ? `<p class="muted">채권자 · ${safe(edge.creditor_name)}</p>` : ""}
            ` : edge.kind === "SUPPLY" ? `
              <p class="muted">${edge.source === node.id ? "구매사" : "공급사"} · ${safe(edge.item || "계약명 미기재")}</p>
              <p class="muted">계약 ${safe(edge.valid_from)} ~ ${safe(edge.valid_to || "종료일 미기재")}</p>
              <p class="muted">공개 ${safe(edge.disclosed_from)}</p>
            ` : `<p class="muted">${safe(edge.desc)}</p>`}
            <p>${sourceLink(edge.rcept_no)} ${matchBadge(edge.match_stage)}</p>
          </details>
        `;
      }).join("") || '<p class="empty">표시할 근거가 없습니다.</p>'}
    </div>
    ${!node.is_focus ? `<button class="ghost" type="button" data-company="${safe(node.id)}">이 기업 조회 →</button>` : ""}
  `;
  loadNodeDossier(node.id, graph.as_of_date);
}

async function loadNodeDossier(entityId, asOfDate) {
  const reqId = ++dossierReqId;
  const slot = byId("nodeDossierSlot");
  if (!slot) return;
  try {
    const resp = await fetch(`/api/company/${encodeURIComponent(entityId)}/dossier?as_of_date=${encodeURIComponent(asOfDate || "")}`);
    if (!resp.ok) return;
    const d = await resp.json();
    if (reqId !== dossierReqId || !d.available) return;
    const flags = (d.onto_flags || []).map(f =>
      `<span class="badge ${f.tone === "risk" ? "b-miss" : f.tone === "positive" ? "b-ok" : ""}">${safe(f.label)}</span>`
    ).join(" ");
    slot.innerHTML = `
      <div class="dossier-box">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong>PIT 온톨로지 진단 (${safe(d.as_of)})</strong>
          <span class="badge b-blue num">총점 ${Number(d.total_score).toFixed(1)}</span>
        </div>
        <div class="dossier-grid">
          <div><span class="muted">종가</span><strong class="num">${d.last_close_krw ? `${number(d.last_close_krw)}원` : "—"}</strong></div>
          <div><span class="muted">1M / 3M</span><strong class="num">${signed(d.return_1m_pct)} / ${signed(d.return_3m_pct)}</strong></div>
          <div><span class="muted">PER / PBR</span><strong class="num">${d.per ?? "—"} / ${d.pbr ?? "—"}</strong></div>
          <div><span class="muted">ROE / OPM</span><strong class="num">${d.roe_pct != null ? `${d.roe_pct}%` : "—"} / ${d.op_margin_pct != null ? `${d.op_margin_pct}%` : "—"}</strong></div>
          <div><span class="muted">업종대비</span><strong class="num">${signed(d.rel_vs_sector_1m_pct, "%p")}</strong></div>
          <div><span class="muted">외부보증</span><strong class="num">${d.external_credit_eq_pct ? `${d.external_credit_eq_pct.toFixed(1)}%` : "0%"}</strong></div>
        </div>
        ${flags ? `<div class="inline-list" style="margin-top:6px">${flags}</div>` : ""}
      </div>
    `;
  } catch { /* 비유니버스 기업은 무시 */ }
}

function updateTransform() {
  const viewport = byId("viewport");
  if (viewport) viewport.setAttribute("transform", `translate(${view.x},${view.y}) scale(${view.scale})`);
}

function zoom(factor) {
  const svg = byId("graphSvg");
  const centerX = svg.viewBox.baseVal.width / 2, centerY = svg.viewBox.baseVal.height / 2;
  const next = Math.max(.55, Math.min(2.6, view.scale * factor));
  const ratio = next / view.scale;
  view.x = centerX - (centerX - view.x) * ratio;
  view.y = centerY - (centerY - view.y) * ratio;
  view.scale = next;
  updateTransform();
}

const svg = byId("graphSvg");
let drag;
svg.addEventListener("pointerdown", event => {
  if (event.pointerType !== "mouse" || event.button !== 0 || event.target.closest(".g-node")) return;
  const screenScale = svg.getScreenCTM()?.a || 1;
  drag = { x: event.clientX, y: event.clientY, screenScale, viewX: view.x, viewY: view.y };
  svg.setPointerCapture(event.pointerId);
});
svg.addEventListener("pointermove", event => {
  if (!drag) return;
  view.x = drag.viewX + (event.clientX - drag.x) / drag.screenScale;
  view.y = drag.viewY + (event.clientY - drag.y) / drag.screenScale;
  updateTransform();
});
svg.addEventListener("lostpointercapture", () => { drag = null; });
svg.addEventListener("wheel", event => {
  if (!event.ctrlKey && !event.metaKey) return;
  event.preventDefault();
  zoom(event.deltaY < 0 ? 1.12 : .89);
}, { passive: false });

function inspectGraphNode(event) {
  const node = event.target.closest(".g-node");
  if (node) showNodeDetail(graph.nodes.find(item => item.id === node.dataset.id));
}
svg.addEventListener("click", inspectGraphNode);
svg.addEventListener("keydown", event => {
  if (event.key !== "Enter" && event.key !== " ") return;
  event.preventDefault();
  inspectGraphNode(event);
});
byId("zoomIn").onclick = () => zoom(1.2);
byId("zoomOut").onclick = () => zoom(.83);
byId("zoomReset").onclick = () => { view = { x: 0, y: 0, scale: 1 }; updateTransform(); };

function renderCredit() {
  const poc = overview.credit_contract_poc;
  const box = byId("creditPocBox");
  if (!poc) {
    box.innerHTML = '<div class="card empty">저장된 계약 데이터가 없습니다.</div>';
    return;
  }

  const ps = poc.parse_stats || {};
  const sm = poc.summary || {};
  const rows = [
    ...(poc.newly_discovered_top || []).map(row => ({ ...row, newPath: true })),
    ...(poc.quantified_existing_top || []),
  ];
  byId("creditDate").textContent = `계약 기준일 ${poc.as_of_date}`;

  box.innerHTML = `
    <div class="metrics">
      ${metrics([
        ["확정 유효 계약", `${number(sm.active_unique_contracts)}건`, `보증 ${number(sm.active_guarantees)} · 대여 ${number(sm.active_loans)}`],
        ["신규 1홉 연결", `+${number(sm.newly_discovered_by_credit_count)}쌍`, `지분·임원 ${number(sm.equity_only_1hop_pairs)} → 전체 ${number(sm.with_credit_1hop_pairs)}`, true],
        ["검수 필요", `${number(sm.active_needs_review_count)}건`, "확정 집계 제외"],
        ["XML 정상 추출률", ps.parse_ok_rate_pct == null ? "—" : `${ps.parse_ok_rate_pct}%`, `${number(ps.parsed_ok)} / ${number(ps.attempted_docs ?? ps.candidates_total)}건`],
        ["업종 분류 상장사", `${number(ps.companies_with_industry)}개`],
      ])}
    </div>
    <div class="card">
      <div class="card-head"><h2>주요 계약</h2><span class="muted">1홉 · 확정 계약</span></div>
      <div class="table-scroll"><table>
        <thead><tr><th scope="col">유형</th><th scope="col">채무자·차입자</th><th scope="col">보증인·대여자</th><th scope="col">금액 (억 원)</th><th scope="col">자기자본 비율</th><th scope="col">계약 기간</th><th scope="col">공시</th></tr></thead>
        <tbody>${rows.slice(0, 10).map(creditRow).join("") || emptyRow(7, "확정 계약이 없습니다.")}</tbody>
      </table></div>
      ${rows.length > 10 ? `<details class="disclosure"><summary>계약 더 보기 (${rows.length - 10}건)</summary><div class="table-scroll"><table aria-label="나머지 주요 계약"><tbody>${rows.slice(10).map(creditRow).join("")}</tbody></table></div></details>` : ""}
    </div>
    <div class="card">
      <div class="card-head"><h2>동일 업종 수익률 비교</h2><span class="muted">다음 체결 가능일 진입 · 20거래일</span></div>
      <div class="table-scroll"><table>
        <thead><tr><th scope="col">공시일</th><th scope="col">공시 기업</th><th scope="col">노출 기업</th><th scope="col">노출 수익률</th><th scope="col">동일 업종 평균</th></tr></thead>
        <tbody>${(poc.event_industry_comparisons || []).map(row => `
          <tr><td class="num">${safe(row.disclosed_date)}</td>
          <td class="stack"><strong>${safe(row.source_name)}</strong><div class="muted">${safe(EVENT_NAMES[row.event_code] || row.event_code)} · ${sourceLink(row.rcept_no)}</div></td>
          <td class="stack"><strong>${safe(row.target_name)}</strong><div class="muted">${safe(row.target_industry)}</div></td>
          <td class="num">${signed(row.target_20d_ret_pct)}</td>
          <td class="num">${signed(row.industry_peer_20d_ret_pct)} <span class="muted">${number(row.industry_peer_count)}사</span></td></tr>
        `).join("") || emptyRow(5, "비교할 수 있는 공시 사례가 없습니다.")}</tbody>
      </table></div>
    </div>
    ${(poc.needs_review_samples || []).length ? `<details class="card disclosure"><summary>검수 필요 공시</summary>
      <div class="table-scroll"><table><thead><tr><th scope="col">유형</th><th scope="col">채무자·차입자</th><th scope="col">보증인·대여자</th><th scope="col">공시</th></tr></thead><tbody>${poc.needs_review_samples.map(row => `
        <tr><td>${safe(row.contract_type_kr)}</td><td>${safe(row.counterparty_raw_name)}</td><td>${safe(row.provider_raw_name)}</td><td>${sourceLink(row.rcept_no)}</td></tr>
      `).join("")}</tbody></table></div></details>` : ""}
  `;
}

function creditRow(row) {
  return `<tr>
    <td><span class="badge ${row.contract_type === "DEBT_GUARANTEE" ? "b-miss" : "b-sim"}">${safe(row.contract_type_kr)}</span></td>
    <td><strong>${safe(row.counterparty_name)}</strong></td>
    <td class="stack">${safe(row.provider_name)}${row.newPath ? '<div><span class="badge b-blue">신규 연결</span></div>' : ""}</td>
    <td class="num">${row.amount_eok == null ? "—" : number(row.amount_eok)}</td>
    <td class="num">${row.equity_ratio_pct == null ? "—" : `${Number(row.equity_ratio_pct).toFixed(2)}%`}</td>
    <td class="num">${safe(row.valid_from)} ~ ${safe(row.valid_to || "미기재")}</td>
    <td>${sourceLink(row.rcept_no)}</td>
  </tr>`;
}

function drawTrendChart(snaps) {
  const svg = document.getElementById("chartSvg");
  if (!snaps || snaps.length < 2) {
    svg.innerHTML = `<text x="450" y="110" text-anchor="middle" fill="#64748b">일별 데이터 부족</text>`;
    return;
  }
  const vals = snaps.map(s => s.basket_avoided_loss_pctp);
  const minV = Math.min(0, ...vals) - 1, maxV = Math.max(3, ...vals) + 1;
  const padX = 54, padY = 26, W = 900, H = 220;
  const pts = snaps.map((s, i) => {
    const x = padX + (i / (snaps.length - 1)) * (W - padX * 2);
    const y = H - padY - ((s.basket_avoided_loss_pctp - minV) / (maxV - minV)) * (H - padY * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  const zeroY = H - padY - ((0 - minV) / (maxV - minV)) * (H - padY * 2);
  svg.innerHTML = `
    <line x1="${padX}" y1="${zeroY}" x2="${W - padX}" y2="${zeroY}" stroke="#cbd5e1" stroke-dasharray="4 3"/>
    <polyline fill="none" stroke="#059669" stroke-width="3" points="${pts}"/>
    <text x="${padX}" y="18" fill="#64748b" font-size="11">기준선 0%p · 최고 ${Math.max(...vals).toFixed(2)}%p</text>
    <text x="${padX}" y="${H - 6}" fill="#64748b" font-size="11">${snaps[0].trade_date}</text>
    <text x="${W - padX}" y="${H - 6}" text-anchor="end" fill="#64748b" font-size="11">${snaps[snaps.length - 1].trade_date}</text>
  `;
}

function renderAlerts() {
  const snaps = overview.snapshots || [];
  const sn = overview.latest_snapshot || {};
  const alerts = overview.alerts || [];
  const names = new Map((overview.companies || []).map(c => [c.entity_id, c.entity_name]));
  const pending = alerts.filter(a => a.hitl_status === "PENDING").length;
  byId("pendingCount").textContent = `검토 대기 ${number(pending)}건`;
  byId("kpiCards").innerHTML = metrics([
    ["매도 방어율", signed(sn.basket_avoided_loss_pctp, "%p"), "", true],
    ["포지션 평균 순손익", signed(sn.cum_return_pct)],
    ["KOSPI 대비 차이", signed(sn.alpha_pctp, "%p")],
    ["고점 대비 낙폭", signed(sn.mdd_pct)],
    ["추적 포지션", `${number(sn.open_positions)}건`],
  ]);

  const ordered = [...alerts].sort((a, b) => Number(b.hitl_status === "PENDING") - Number(a.hitl_status === "PENDING"));
  byId("alertTable").innerHTML = ordered.map(a => `
    <tr>
      <td class="stack"><strong>${safe(names.get(a.target_entity_id) || a.target_entity_id)}</strong><div class="muted">${direction(a.direction)}</div></td>
      <td class="num">${safe(a.signal_date)}</td>
      <td class="stack"><div class="inline-list">${sourceLink(a.source_rcept_no)} ${matchBadge(a.match_stage)}</div>
        <details class="small-disclosure"><summary>경로·요약</summary>
          <p class="path-text">${safe(a.relation_path)}</p><p class="path-text muted">${safe(a.draft_summary)}</p>
          <span class="muted">사건 표본 ${number(a.sample_count)}건</span>
        </details>
      </td>
      <td class="num">${Number(a.priority_score).toFixed(1)}</td>
      <td>${a.hitl_status === "PENDING" ? `<div class="inline-list" data-signal="${safe(a.signal_id)}">
        <button class="mini btn-approve" data-decision="APPROVE" type="button">승인</button>
        <button class="mini" data-decision="OBSERVE" type="button">관찰</button>
        <button class="mini btn-ignore" data-decision="IGNORE" type="button">무시</button>
      </div>` : `<span class="badge ${a.hitl_status === "APPROVE" ? "b-ok" : ""}">${safe(STATUS_NAMES[a.hitl_status] || a.hitl_status)}</span>`}</td>
    </tr>
  `).join("") || emptyRow(5, "표시할 경보가 없습니다.");

  byId("posTable").innerHTML = (overview.positions || []).map(p => `
    <tr>
      <td><code>${safe(p.position_id)}</code></td>
      <td><strong>${safe(names.get(p.entity_id) || p.entity_id)}</strong></td><td>${direction(p.direction)}</td>
      <td class="num">${safe(p.approved_date)}</td><td class="num">${safe(p.entry_date || "—")}${p.deferral_days ? `<div class="muted">유예 ${number(p.deferral_days)}일</div>` : ""}</td>
      <td><span class="badge">${safe(STATUS_NAMES[p.status] || p.status)}</span></td>
      <td class="num">${p.direction === "SELL_AVOID" ? signed(p.avoided_loss_pctp, "%p") : signed(p.net_pnl_pct)}</td>
    </tr>
  `).join("") || emptyRow(7, "추적 중인 포지션이 없습니다.");
  drawTrendChart(snaps);
}

async function saveDecision(event) {
  const button = event.target.closest("[data-decision]");
  if (!button) return;
  const actions = button.closest("[data-signal]");
  const buttons = actions.querySelectorAll("button");
  if (button.disabled) return;
  buttons.forEach(item => { item.disabled = true; });
  const feedback = byId("alertFeedback");
  feedback.textContent = "";
  try {
    const response = await fetch("/api/approve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ signal_id: actions.dataset.signal, decision: button.dataset.decision, reason: "web_dashboard_click" }),
    });
    if (!response.ok) throw new Error("decision");
  } catch {
    buttons.forEach(item => { item.disabled = false; });
    feedback.textContent = "결정을 저장하지 못했습니다.";
    return;
  }
  try {
    await loadOverview();
  } catch {
    feedback.textContent = "결정 저장 완료 · 목록을 새로고침하세요.";
  }
}

function renderDataQuality() {
  const pipeline = overview.pipeline_summary;
  byId("pipelineLayers").innerHTML = pipeline.layers.map(layer => {
    const name = Object.keys(STAGES).find(stage => layer.step.includes(stage)) || layer.step;
    const [label, summary] = STAGES[name] || [name, ""];
    return `
      <div class="card metric">
        <div class="metric-label">${safe(name)}</div>
        <h3>${safe(label)}</h3>
        <div class="metric-note">${safe(layer.metrics)}</div>
        <details class="small-disclosure"><summary>처리 내역</summary><p class="muted">${safe(summary)}</p>
          <div class="muted">${(layer.files || []).slice(0, 3).map(file => `<div class="path-text">${safe(file)}</div>`).join("")}</div>
        </details>
      </div>
    `;
  }).join("");

  const counts = pipeline.match_grade_stats.counts_by_grade || {};
  const samples = pipeline.match_grade_stats.samples_by_grade || {};
  const total = pipeline.match_grade_stats.total_matched_rows || 1;
  byId("matchGradeTable").innerHTML = pipeline.match_grade_guide.map(grade => {
    const count = counts[grade.grade] || 0;
    const example = samples[grade.grade]?.[0];
    return `
      <tr><td>${matchBadge(grade.grade)}</td><td>${safe(grade.confidence)}</td>
        <td class="num">${number(count)}건 <span class="muted">· ${(count * 100 / total).toFixed(1)}%</span></td>
        <td>${example ? `${safe(example.raw_name)} → ${safe(example.matched_name)}` : "—"}</td>
      </tr>
    `;
  }).join("");
  const c = overview.counts;
  byId("dataInventory").innerHTML = [
    ["법인", c.companies], ["비상장 연결점", c.unlisted_entities], ["공시", c.events], ["계약 이력", c.contracts],
  ].map(([label, value]) => `<div><dt>${label}</dt><dd class="num">${number(value)}</dd></div>`).join("");
}

function renderBacktest() {
  byId("btTable").innerHTML = (overview.backtest_rules || []).map(r => {
    const sell = r.direction === "SELL_AVOID";
    const unit = sell ? "%p" : "%";
    const score = sell ? r.mean_avoided_loss_20d_pctp : r.mean_net_ret_pct;
    const validation = sell ? r.oos_mean_avoided_loss_pctp : r.oos_mean_net_ret_pct;
    return `
      <tr><td><strong>${safe(EVENT_NAMES[r.event_code] || r.event_code)}</strong></td><td>${direction(r.direction)}</td>
        <td class="num">${number(r.sample_count)}건</td><td class="num">${signed(r.mean_car_20d_pct)}</td>
        <td class="num">${signed(score, unit)}</td><td class="num">${number(r.oos_event_count)}건</td>
        <td class="num">${signed(validation, unit)}</td><td><span class="badge ${r.go_live ? "b-ok" : ""}">${r.go_live ? "GO" : "NO-GO"}</span></td>
      </tr>
    `;
  }).join("") || emptyRow(8, "저장된 백테스트가 없습니다.");

  const labels = {
    "1_table_schema_only": "테이블", "2_natural_language": "자연어 설명",
    "3_ontology_plus_graph": "온톨로지·그래프", "4_ontology_with_repair": "온톨로지·질의 수리",
  };
  document.getElementById("ablationBars").innerHTML = Object.entries(overview.evals.ontology.accuracy_pct).map(([key, value]) => `
    <div class="bar-row">
      <div class="bar-label"><span>${safe(labels[key] || key)}</span><strong class="num">${value.toFixed(1)}%</strong></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${Number(value)}%"></div></div>
    </div>
  `).join("");

  const er = overview.evals.er, fc = overview.evals.factcheck;
  byId("evalSummaryBox").innerHTML = `
    <div><dt>법인 매칭 F1 <span class="muted">· 합성 300쌍</span></dt><dd class="num">${er.f1.toFixed(4)}</dd></div>
    <div><dt>위반 통과율 <span class="muted">· 합성 200건</span></dt><dd class="num">${fc.off_leak_rate_pct.toFixed(1)}% → ${fc.on_leak_rate_pct.toFixed(1)}%</dd></div>
    <div><dt>정상 경보 보존율</dt><dd class="num">${fc.clean_preservation_pct.toFixed(1)}%</dd></div>
  `;
}

function openCompanyGraph(entityId, asOfDate) {
  if (asOfDate) byId("asOfInput").value = asOfDate;
  selectTab("tab-graph");
  focusCompany(entityId);
  window.scrollTo(0, 0);
}

const clsSign = val => val == null ? "" : (Number(val) > 0 ? "pos-txt" : Number(val) < 0 ? "neg-txt" : "");

async function loadAdvisorTab({ autoRec = false } = {}) {
  const dt = byId("advisorDate").value;
  const q = dt ? `?as_of_date=${encodeURIComponent(dt)}` : "";
  try {
    const resp = await fetch(`/api/screener${q}`);
    if (!resp.ok) throw new Error("screener");
    screenerData = await resp.json();
  } catch {
    byId("screenerBody").innerHTML = emptyRow(8, "스크리너 데이터를 불러오지 못했습니다.");
    return;
  }
  byId("advisorDate").value = screenerData.as_of;
  if (screenerData.date_min) byId("advisorDate").min = screenerData.date_min;
  if (screenerData.date_max) byId("advisorDate").max = screenerData.date_max;

  const bc = screenerData.benchmark_context || {};
  byId("marketRegimePills").innerHTML = [
    `<span class="pill neu">KOSPI ${bc.kospi_close ? number(bc.kospi_close) : "—"}</span>`,
    `<span class="pill ${(bc.kospi_return_1m_pct || 0) >= 0 ? "pos" : "neg"}">1M ${signed(bc.kospi_return_1m_pct)}</span>`,
    `<span class="pill ${(bc.kospi_return_3m_pct || 0) >= 0 ? "pos" : "neg"}">3M ${signed(bc.kospi_return_3m_pct)}</span>`,
    `<span class="pill">20D 변동성 ${bc.kospi_vol_20d_annualized_pct != null ? `${bc.kospi_vol_20d_annualized_pct}%` : "—"}</span>`,
  ].join("");

  const inds = [...new Set((screenerData.stocks || []).map(s => s.industry_name).filter(Boolean))].sort();
  const prevInd = byId("screenerIndustry").value;
  byId("screenerIndustry").replaceChildren(
    new Option(`전체 업종 (${inds.length})`, ""),
    ...inds.map(ind => new Option(ind, ind)),
  );
  if (inds.includes(prevInd)) byId("screenerIndustry").value = prevInd;

  renderLinkedFeed();
  renderScreenerTable();
  if (autoRec) await runAdvisorRecommend(false);
}

function renderLinkedFeed() {
  const box = byId("linkedEventsFeed");
  const all = screenerData?.linked_events || [];
  const items = feedFilter === "ALL" ? all : all.filter(x => x.signal === feedFilter);
  if (!items.length) {
    box.innerHTML = '<p class="empty">표시할 연결 계열사 이벤트가 없습니다.</p>';
    return;
  }
  box.innerHTML = items.map(ev => {
    const tone = ev.signal === "RISK" ? "b-miss" : ev.signal === "POSITIVE" ? "b-ok" : "";
    return `
      <div class="feed-item">
        <div class="stack">
          <div class="inline-list">
            <span class="badge ${tone}">${safe(ev.signal)}</span>
            <strong>${safe(ev.target_name)}</strong>
            <span class="muted">← ${safe(ev.source_name)} (${safe(ev.relation)})</span>
          </div>
          <div>${safe(ev.title)}</div>
          <div class="muted">${safe(ev.date)} · ${sourceLink(ev.receipt)}</div>
        </div>
        <button type="button" class="mini" data-jump-graph="${safe(ev.target_entity_id)}">관계 그래프 →</button>
      </div>
    `;
  }).join("");
}

function renderScreenerTable() {
  if (!screenerData) return;
  const q = byId("screenerSearch").value.trim().toLowerCase();
  const ind = byId("screenerIndustry").value;
  const sortBy = byId("screenerSort").value;
  const asc = sortBy === "pbr";

  const rows = (screenerData.stocks || []).filter(r => {
    if (ind && r.industry_name !== ind) return false;
    if (q && !r.name.toLowerCase().includes(q) && !(r.stock_code || "").toLowerCase().includes(q)) return false;
    return true;
  });
  rows.sort((a, b) => {
    const av = a[sortBy], bv = b[sortBy];
    if (av == null && bv == null) return 0;
    if (av == null) return 1;
    if (bv == null) return -1;
    return asc ? av - bv : bv - av;
  });

  byId("screenerMeta").textContent = `${rows.length}/${screenerData.universe_count}종목 · 기준일 ${screenerData.as_of} · 행 클릭 시 관계 그래프 이동`;
  byId("screenerBody").innerHTML = rows.map(r => {
    const ordTxt = r.orders_to_annual_rev_pct != null
      ? `<strong>${number(r.orders_3m_eok)}억</strong><div class="muted">매출 ${r.orders_to_annual_rev_pct}% · 30D ${number(r.orders_fresh_30d_eok)}억</div>`
      : '<span class="muted">—</span>';
    const credTxt = (r.external_credit_eq_pct > 0 || r.subsidiary_credit_eq_pct > 0)
      ? `<span class="${r.external_credit_eq_pct >= 15 ? "neg-txt" : ""}">외부 ${r.external_credit_eq_pct.toFixed(1)}%</span><div class="muted">종속 ${r.subsidiary_credit_eq_pct.toFixed(1)}%</div>`
      : '<span class="muted">무결</span>';
    const flags = (r.onto_flags || []).map(f =>
      `<span class="badge ${f.tone === "risk" ? "b-miss" : f.tone === "positive" ? "b-ok" : ""}">${safe(f.label)}</span>`
    ).join(" ") || '<span class="muted">—</span>';
    return `
      <tr class="clickable-row" data-jump-graph="${safe(r.entity_id)}">
        <td class="stack"><strong>${safe(r.name)}</strong><div class="muted">${safe(r.stock_code)} · ${safe(r.industry_name || "—")}</div></td>
        <td class="num stack"><strong>${r.last_close_krw ? `${number(r.last_close_krw)}원` : "—"}</strong><div><span class="${clsSign(r.return_1m_pct)}">${signed(r.return_1m_pct)}</span> / <span class="${clsSign(r.return_3m_pct)}">${signed(r.return_3m_pct)}</span></div></td>
        <td class="num stack"><div>업종 <span class="${clsSign(r.rel_vs_sector_1m_pct)}">${signed(r.rel_vs_sector_1m_pct, "%p")}</span></div><div class="muted">계열 ${r.affiliate_peer_1m_ret_pct != null ? signed(r.affiliate_peer_1m_ret_pct) : "—"}</div></td>
        <td class="num stack"><div>PER ${r.per ?? "—"} · PBR ${r.pbr ?? "—"}</div><div class="muted">ROE ${r.roe_pct != null ? `${r.roe_pct}%` : "—"} · OPM ${r.op_margin_pct != null ? `${r.op_margin_pct}%` : "—"}</div></td>
        <td class="num stack">${ordTxt}</td>
        <td class="num stack">${credTxt}</td>
        <td><div class="inline-list">${flags}</div></td>
        <td class="num stack"><strong>${Number(r.total_score).toFixed(1)}</strong><div class="muted">${Number(r.base_score).toFixed(1)} (${r.onto_delta >= 0 ? "+" : ""}${Number(r.onto_delta).toFixed(0)})</div></td>
      </tr>
    `;
  }).join("") || emptyRow(8, "조건에 맞는 종목이 없습니다.");
}

async function runAdvisorRecommend(live) {
  const btnFast = byId("btnRecFast"), btnLive = byId("btnRecLive"), st = byId("advisorStatus");
  btnFast.disabled = true; btnLive.disabled = true;
  st.classList.remove("feedback");
  st.textContent = live
    ? "실시간 AI 2단계 리랭킹 실행 중 (1단계 62KB Base Top-10 → 2단계 12KB 온톨로지 그래프 감사, 약 15~30초)..."
    : "온톨로지 규칙 기반 2단계 진단 계산 중...";
  try {
    const body = {
      as_of_date: byId("advisorDate").value || null,
      capital_krw: Number(byId("advisorCapital").value) || 50000000,
      target_cash_pct: Number(byId("advisorCash").value) || 20,
      pick_count: Number(byId("advisorTopK").value) || 5,
      live: Boolean(live),
    };
    const resp = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || "추천 실행 실패");
    }
    const rec = await resp.json();
    renderRecommendation(rec);
    st.textContent = `${rec.as_of} 기준 ${rec.mode === "live_gpt_2stage" ? `실시간 AI(${rec.model})` : "즉시 규칙"} 2단계 진단 완료`;
  } catch (err) {
    st.classList.add("feedback");
    st.textContent = `오류: ${err.message}`;
  } finally {
    btnFast.disabled = false; btnLive.disabled = false;
  }
}

function renderRecommendation(rec) {
  const a = rec.allocation;
  const swapCnt = (rec.swaps?.promoted?.length || 0) + (rec.swaps?.demoted?.length || 0);
  byId("recMetrics").innerHTML = metrics([
    ["주식 배정 금액", `${number(a.invested_krw)}원`, `총 자본 ${number(a.capital_krw)}원`, true],
    ["잔여 현금", `${number(a.cash_remaining_krw)}원`, `실측 현금비중 ${a.cash_ratio_pct.toFixed(1)}%`],
    ["편입 종목 수", `${rec.final_picks.length}종목`, `예상 편도 수수료 ${number(a.estimated_fee_krw)}원`],
    ["온톨로지 감사 교체", `${rec.swaps.promoted.length}건`, swapCnt ? `승격 ${rec.swaps.promoted.length} · 강등 ${rec.swaps.demoted.length}` : "원안 Top-K 그대로 유지"],
  ]);
  byId("recModeBadge").textContent = rec.mode === "live_gpt_2stage" ? `실시간 AI · ${rec.model}` : "즉시 규칙 · 2단계 리랭커";
  byId("recCardMeta").textContent = `기준일 ${rec.as_of} · 클릭 시 기업관계 그래프로 이동`;

  byId("recTableBody").innerHTML = (rec.final_picks || []).map(p => {
    const isProm = p.status === "PROMOTED";
    const evLinks = (p.cited_evidence || []).filter(r => /^\d{14}$/.test(r)).slice(0, 3).map(sourceLink).join(" ");
    return `
      <tr>
        <td class="num"><strong>#${p.final_rank}</strong></td>
        <td class="stack"><strong>${safe(p.name)}</strong><div class="muted">${safe(p.stock_code)} · ${safe(p.industry_name || "")}</div></td>
        <td><span class="badge ${isProm ? "b-ok" : "b-blue"}">${isProm ? `승격 #${p.base_rank}→#${p.final_rank}` : `유지 #${p.base_rank}`}</span></td>
        <td class="num">${number(p.last_close_krw)}원</td>
        <td class="num stack"><strong>${number(p.shares)}주 · ${number(p.allocated_krw)}원</strong><div class="muted">비중 ${p.weight_pct.toFixed(1)}%</div></td>
        <td class="num stack"><div>1M <span class="${clsSign(p.return_1m_pct)}">${signed(p.return_1m_pct)}</span> · 3M <span class="${clsSign(p.return_3m_pct)}">${signed(p.return_3m_pct)}</span></div><div class="muted">PER ${p.per ?? "—"} · PBR ${p.pbr ?? "—"}</div></td>
        <td class="stack">
          <div class="path-text">${safe(p.rationale)}</div>
          <div class="inline-list" style="margin-top:4px">${evLinks} <button type="button" class="mini" data-jump-graph="${safe(p.entity_id)}">관계 그래프</button></div>
        </td>
      </tr>
    `;
  }).join("") || emptyRow(7, "추천 종목이 없습니다.");

  const swapsBox = byId("recSwapsBox");
  const proms = rec.swaps?.promoted || [], dems = rec.swaps?.demoted || [];
  if (!proms.length && !dems.length) {
    swapsBox.hidden = true;
    return;
  }
  swapsBox.hidden = false;
  swapsBox.innerHTML = `
    <div class="swap-col promote">
      <h3>온톨로지 승격 / 편입 (+${proms.length})</h3>
      ${proms.map(x => `
        <div class="swap-item">
          <strong>${safe(x.name)}</strong> <span class="badge b-ok">#${x.base_rank} → #${x.final_rank}</span>
          <p class="muted" style="margin-top:4px">${safe(x.rationale)}</p>
        </div>
      `).join("")}
    </div>
    <div class="swap-col demote">
      <h3>온톨로지 지뢰 제거 / 강등 (−${dems.length})</h3>
      ${dems.map(x => `
        <div class="swap-item">
          <strong>${safe(x.name)}</strong> <span class="badge b-miss">#${x.base_rank} → #${x.final_rank}</span>
          <p class="muted" style="margin-top:4px">${safe(x.rationale)}</p>
        </div>
      `).join("")}
    </div>
  `;
}

async function loadSimulations(simId = "") {
  const q = simId ? `?sim_id=${encodeURIComponent(simId)}` : "";
  try {
    const resp = await fetch(`/api/simulations${q}`);
    if (!resp.ok) throw new Error("sim");
    const data = await resp.json();
    simCatalog = data.catalog || [];
    simDetail = data.selected;
  } catch {
    byId("simArmCards").innerHTML = '<div class="card empty">저장된 실전 시뮬레이션을 불러오지 못했습니다.</div>';
    return;
  }
  const sel = byId("simSelect");
  if (!sel.options.length || simCatalog.length !== sel.options.length) {
    sel.replaceChildren(...simCatalog.map(c => new Option(
      `${c.label} (O ${signed(c.ontology_return_pct)} / N ${signed(c.no_ontology_return_pct)})`,
      c.sim_id,
    )));
  }
  if (!simDetail) {
    byId("simArmCards").innerHTML = '<div class="card empty">실전 백테스트 기록이 아직 없습니다. CLI simulate-config로 실행하세요.</div>';
    return;
  }
  sel.value = simDetail.sim_id;
  byId("btnCsvOnt").href = `/api/simulations/${encodeURIComponent(simDetail.sim_id)}/csv/ontology`;
  byId("btnCsvNo").href = `/api/simulations/${encodeURIComponent(simDetail.sim_id)}/csv/no_ontology`;
  const hasTxt = Boolean(simDetail.has_relation_text);
  byId("btnCsvTxt").hidden = !hasTxt;
  if (hasTxt) byId("btnCsvTxt").href = `/api/simulations/${encodeURIComponent(simDetail.sim_id)}/csv/relation_text`;
  byId("btnPnlTxt").hidden = !hasTxt;
  if (!hasTxt && simPnlArm === "relation_text") {
    simPnlArm = "ontology";
    byId("simPnlTabs").querySelectorAll("button").forEach(b => b.classList.toggle("active", b.dataset.pnlArm === "ontology"));
  }
  byId("simSubtitle").textContent = `${simDetail.subtitle || simDetail.label} · 모델 ${simDetail.model} · 초기자본 ${number(simDetail.initial_equity_krw)}원 · 최종평가 ${simDetail.final_valuation_date}`;

  byId("simArmCards").innerHTML = metrics((simDetail.arm_cards || []).map(c => [
    c.label,
    signed(c.return_pct),
    `${number(c.final_krw)}원 · MDD ${c.mdd_pct.toFixed(1)}% · Ret/|MDD| ${c.ret_to_mdd.toFixed(2)}`,
    c.arm === "ontology",
  ]));

  const metaParts = [`월별 Ontology 승률 ${simDetail.ont_monthly_wins}/${simDetail.rounds_count}회`];
  if (simDetail.exact_topk_rounds) {
    metaParts.push(`Top-K 원안 충실 O ${simDetail.exact_topk_rounds.ontology}/${simDetail.rounds_count} · N ${simDetail.exact_topk_rounds.no_ontology}/${simDetail.rounds_count}`);
  }
  if (simDetail.ontology_citation?.total) {
    metaParts.push(`온톨로지 전용 근거 인용 ${simDetail.ontology_citation.cited}/${simDetail.ontology_citation.total}건 (${simDetail.ontology_citation.pct}%)`);
  }
  byId("simMetaNote").textContent = metaParts.join(" · ");

  drawSimChart(simDetail.daily_series || []);
  renderSimSwaps();
  renderSimPnl();
  renderSimRounds();
}

function drawSimChart(series) {
  const svg = byId("simChartSvg");
  const leg = byId("simChartLegend");
  if (!series || series.length < 2) {
    svg.innerHTML = '<text x="480" y="135" text-anchor="middle" fill="#64748b">일별 시계열 데이터가 없습니다.</text>';
    leg.innerHTML = "";
    return;
  }
  const defs = [
    ["ontology", "Ontology GPT", "#3e54ce", "2.8", ""],
    ["relation_text", "관계 사실 평문 GPT", "#7952c5", "2.2", "8 3"],
    ["no_ontology", "No-Ontology GPT", "#087557", "2.4", ""],
    ["kospi", "KOSPI 단순 보유", "#ab3047", "1.7", "6 4"],
    ["equal_weight", "50종목 균등 보유", "#925418", "1.7", "3 3"],
  ].filter(([k]) => series.some(r => r[k] != null));

  leg.innerHTML = defs.map(([, label, color]) =>
    `<span><i class="line-swatch" style="--swatch:${color}"></i>${safe(label)}</span>`
  ).join("");

  const allVals = [0];
  series.forEach(r => defs.forEach(([k]) => { if (r[k] != null) allVals.push(r[k]); }));
  const minV = Math.min(...allVals) - 4, maxV = Math.max(...allVals) + 4;
  const W = 960, H = 270, padL = 56, padR = 24, padT = 18, padB = 30;
  const xOf = i => padL + (i / Math.max(1, series.length - 1)) * (W - padL - padR);
  const yOf = v => H - padB - ((v - minV) / Math.max(1e-6, maxV - minV)) * (H - padT - padB);

  const ticks = 4;
  const grid = Array.from({ length: ticks + 1 }, (_, i) => {
    const val = minV + (i / ticks) * (maxV - minV);
    const y = yOf(val);
    return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#e4eaf5"/>
            <text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#64748b" font-size="11">${val.toFixed(0)}%</text>`;
  }).join("");
  const y0 = yOf(0);
  const zeroLine = `<line x1="${padL}" y1="${y0.toFixed(1)}" x2="${W - padR}" y2="${y0.toFixed(1)}" stroke="#94a3b8" stroke-dasharray="4 3"/>`;

  const lines = defs.map(([k, , color, sw, dash]) => {
    const pts = series.map((r, i) => r[k] == null ? null : `${xOf(i).toFixed(1)},${yOf(r[k]).toFixed(1)}`).filter(Boolean).join(" ");
    return `<polyline fill="none" stroke="${color}" stroke-width="${sw}" stroke-dasharray="${dash}" points="${pts}"/>`;
  }).join("");

  const xLabels = [0, Math.floor(series.length / 2), series.length - 1].map((idx, pos) => {
    const anchor = pos === 0 ? "start" : pos === 2 ? "end" : "middle";
    return `<text x="${xOf(idx).toFixed(1)}" y="${H - 8}" text-anchor="${anchor}" fill="#64748b" font-size="11">${safe(series[idx].date)}</text>`;
  }).join("");

  svg.innerHTML = `${grid}${zeroLine}${lines}${xLabels}`;
}

function renderSimSwaps() {
  const card = byId("simSwapsCard");
  const swaps = simDetail?.swaps || [];
  if (!swaps.length) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  byId("simSwapsBody").innerHTML = swaps.map(s => {
    if (s.unchanged) {
      return `<tr><td class="num">${safe(s.decision_date)}</td><td colspan="2" class="muted">동일 Top-5 유지 (교체 없음)</td><td class="num">${signed(s.diff_pp, "%p")}</td></tr>`;
    }
    const promHtml = s.promoted.map(p => `<div><strong class="pos-txt">+ ${safe(p.name)}</strong> <span class="muted">${safe(p.rationale)}</span></div>`).join("");
    const demHtml = s.demoted.map(d => `<div><strong class="neg-txt">− ${safe(d.name)}</strong> <span class="muted">${safe(d.rationale)}</span></div>`).join("");
    const effectHtml = s.net_effect_krw != null
      ? `<div class="muted">1회차 순효과 ${s.net_effect_krw >= 0 ? "+" : ""}${number(s.net_effect_krw)}원</div>`
      : "";
    return `
      <tr>
        <td class="num">${safe(s.decision_date)}</td>
        <td class="stack">${promHtml || "—"}</td>
        <td class="stack">${demHtml || "—"}</td>
        <td class="num"><span class="badge ${s.diff_pp > 0 ? "b-ok" : s.diff_pp < 0 ? "b-miss" : ""}">${signed(s.diff_pp, "%p")}</span>${effectHtml}</td>
      </tr>
    `;
  }).join("");
}

function renderSimPnl() {
  const rows = simDetail?.traded_pnl?.[simPnlArm] || [];
  byId("simPnlBody").innerHTML = rows.map(r => `
    <tr>
      <td><strong>${safe(r.name)}</strong>${r.final_qty === 0 ? ' <span class="badge">전량매도</span>' : ""}</td>
      <td class="num">${number(r.final_qty)}주 <span class="muted">(${number(r.bought_qty)}/${number(r.sold_qty)})</span></td>
      <td class="num">${number(r.avg_buy_krw)}원</td>
      <td class="num">${number(r.market_value_krw)}원</td>
      <td class="num ${clsSign(r.realized_pnl_krw)}">${r.realized_pnl_krw >= 0 ? "+" : ""}${number(r.realized_pnl_krw)}원</td>
      <td class="num ${clsSign(r.total_pnl_krw)}">${r.total_pnl_krw >= 0 ? "+" : ""}${number(r.total_pnl_krw)}원 (${signed(r.total_return_pct)})</td>
    </tr>
  `).join("") || emptyRow(6, "거래 내역이 없습니다.");
}

function renderSimRounds() {
  const rows = simDetail?.rounds || [];
  const hasTxt = Boolean(simDetail?.has_relation_text);
  const head = byId("simRoundsHead");
  if (head) {
    head.innerHTML = hasTxt
      ? `<tr><th scope="col">결정일 (체결일)</th><th scope="col">Ontology 보유</th><th scope="col">관계 평문 보유</th><th scope="col">No-Ontology 보유</th><th scope="col">현금 O / T / N</th><th scope="col">다음 구간 O / T / N</th></tr>`
      : `<tr><th scope="col">결정일 (체결일)</th><th scope="col">Ontology 보유</th><th scope="col">No-Ontology 보유</th><th scope="col">현금 O / N</th><th scope="col">다음 구간 O / N</th></tr>`;
  }
  byId("simRoundsBody").innerHTML = rows.map(r => hasTxt ? `
    <tr>
      <td class="num stack"><strong>${safe(r.decision_date)}</strong><div class="muted">체결 ${safe(r.execution_date)}</div></td>
      <td class="path-text">${safe(r.ont_holdings.join(", ") || "현금 100%")}</td>
      <td class="path-text">${safe((r.txt_holdings || []).join(", ") || "현금 100%")}</td>
      <td class="path-text">${safe(r.no_holdings.join(", ") || "현금 100%")}</td>
      <td class="num">${r.cash_o_pct.toFixed(1)}% / ${r.cash_t_pct != null ? r.cash_t_pct.toFixed(1) + "%" : "—"} / ${r.cash_n_pct.toFixed(1)}%</td>
      <td class="num"><span class="${clsSign(r.next_ret_o_pct)}">${signed(r.next_ret_o_pct)}</span> / <span class="${clsSign(r.next_ret_t_pct)}">${r.next_ret_t_pct != null ? signed(r.next_ret_t_pct) : "—"}</span> / <span class="${clsSign(r.next_ret_n_pct)}">${signed(r.next_ret_n_pct)}</span> <span class="badge ${r.diff_pp > 0 ? "b-ok" : r.diff_pp < 0 ? "b-miss" : ""}">${signed(r.diff_pp, "%p")}</span></td>
    </tr>
  ` : `
    <tr>
      <td class="num stack"><strong>${safe(r.decision_date)}</strong><div class="muted">체결 ${safe(r.execution_date)}</div></td>
      <td class="path-text">${safe(r.ont_holdings.join(", ") || "현금 100%")}</td>
      <td class="path-text">${safe(r.no_holdings.join(", ") || "현금 100%")}</td>
      <td class="num">${r.cash_o_pct.toFixed(1)}% / ${r.cash_n_pct.toFixed(1)}%</td>
      <td class="num"><span class="${clsSign(r.next_ret_o_pct)}">${signed(r.next_ret_o_pct)}</span> / <span class="${clsSign(r.next_ret_n_pct)}">${signed(r.next_ret_n_pct)}</span> <span class="badge ${r.diff_pp > 0 ? "b-ok" : r.diff_pp < 0 ? "b-miss" : ""}">${signed(r.diff_pp, "%p")}</span></td>
    </tr>
  `).join("") || emptyRow(hasTxt ? 6 : 5, "회차 기록이 없습니다.");
}

byId("advisorDate").addEventListener("change", () => loadAdvisorTab({ autoRec: true }));
byId("btnRecFast").addEventListener("click", () => runAdvisorRecommend(false));
byId("btnRecLive").addEventListener("click", () => runAdvisorRecommend(true));
byId("screenerSearch").addEventListener("input", renderScreenerTable);
byId("screenerIndustry").addEventListener("change", renderScreenerTable);
byId("screenerSort").addEventListener("change", renderScreenerTable);
byId("feedFilterTabs").addEventListener("click", e => {
  const btn = e.target.closest("[data-feed]");
  if (!btn) return;
  feedFilter = btn.dataset.feed;
  byId("feedFilterTabs").querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
  renderLinkedFeed();
});
byId("simSelect").addEventListener("change", () => loadSimulations(byId("simSelect").value));
byId("simPnlTabs").addEventListener("click", e => {
  const btn = e.target.closest("[data-pnl-arm]");
  if (!btn) return;
  simPnlArm = btn.dataset.pnlArm;
  byId("simPnlTabs").querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
  renderSimPnl();
});
document.getElementById("tab-advisor").addEventListener("click", e => {
  const el = e.target.closest("[data-jump-graph]");
  if (!el || e.target.closest("a")) return;
  openCompanyGraph(el.dataset.jumpGraph, byId("advisorDate").value);
});

byId("companySearch").addEventListener("input", renderCompanyOptions);
byId("graphForm").addEventListener("submit", event => { event.preventDefault(); loadGraph(); });
byId("entitySelect").addEventListener("change", loadGraph);
byId("viewModeSelect").addEventListener("change", loadGraph);
byId("alertTable").addEventListener("click", saveDecision);
loadOverview({ initial: true }).catch(() => {
  byId("modeBanner").textContent = "데이터 로딩 실패 · 화면을 새로고침하세요.";
});
