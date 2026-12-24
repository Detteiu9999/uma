"use strict";

const $ = id => document.getElementById(id);
const escapeHTML = value => String(value).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const rate = value => value === null ? "—" : `${value.toFixed(1)}%`;
const labels = ["1着", "2着以内", "3着以内"];
let request, report;

function today() {
  const parts = new Intl.DateTimeFormat("en-US", {timeZone: "Asia/Tokyo", year: "numeric", month: "numeric"}).formatToParts(new Date());
  return Object.fromEntries(parts.filter(p => p.type !== "literal").map(p => [p.type, Number(p.value)]));
}

function options(id, items, selected, suffix = "") {
  const values = [...new Set([...items, ...(selected ? [selected] : [])])];
  $(id).innerHTML = (id === "place" ? '<option value="">すべて</option>' : "") + values.map(value => `<option value="${escapeHTML(value)}">${escapeHTML(value)}${suffix}</option>`).join("");
  $(id).value = selected;
}

function updatePeriod() {
  $("year-label").hidden = $("period").value === "all";
  $("month-label").hidden = $("period").value !== "month";
}

function renderGroups(id, groups) {
  $(id).innerHTML = groups.map(group => `<tr><td>${escapeHTML(group.label)}</td><td>${group.settled} / ${group.races}</td>${group.metrics.map(metric => `<td>${rate(metric.rate)}<small>${metric.hits} / ${metric.evaluated}頭</small></td>`).join("")}</tr>`).join("") || '<tr><td class="empty" colspan="5">対象データがありません</td></tr>';
}

function renderRaces() {
  if (!report) return;
  const open = new Set([...document.querySelectorAll(".race[open]")].map(el => el.dataset.id));
  const status = $("status").value;
  const races = report.races.filter(r => status === "all" || (status === "settled" ? r.settled : !r.settled));
  $("races").innerHTML = races.map(r => `<details class="race" data-id="${escapeHTML(r.id)}" ${open.has(r.id) ? "open" : ""}>
    <summary><div class="race-title"><b>${escapeHTML(`${r.place} ${r.number}R ${r.name}`)}</b><small>${escapeHTML(`${r.date || "開催日不明"} · ${r.id}`)}</small></div>
    <span class="badge ${r.settled ? "" : "pending"}">${r.settled ? "結果判明" : "結果待ち"}</span>
    <span class="race-score">${r.metrics.map((m, i) => `${labels[i]} ${m.hits}/${m.evaluated}頭`).join(" · ")}</span></summary>
    ${r.reason ? `<p class="note">${escapeHTML(r.reason)}。このレースは的中率の分母に含めていません。</p>` : ""}
    <p class="muted"><small>予想: ${escapeHTML(r.file)} / 結果: ${escapeHTML(r.source || "取得待ち")}</small></p>
    <div class="table-scroll"><table><thead><tr><th>馬番</th><th>馬名</th><th>1着確率</th><th>2着以内確率</th><th>3着以内確率</th><th>実着順</th></tr></thead><tbody>
    ${r.horses.map(h => `<tr><td>${h.number}</td><td class="horse-name">${escapeHTML(h.name)}</td>${h.probabilities.map((p, i) => `<td class="${h.selected[i] ? "pick" : ""}">${rate(p * 100)}${h.selected[i] ? `<small class="${h.outcomes[i] === true ? "hit" : h.outcomes[i] === false ? "miss" : ""}">評価対象 · ${h.outcomes[i] === true ? "的中" : h.outcomes[i] === false ? "不的中" : r.settled ? "除外" : "未判明"}</small>` : ""}</td>`).join("")}<td>${escapeHTML(h.finish)}</td></tr>`).join("")}
    </tbody></table></div></details>`).join("") || '<p class="empty">条件に一致するレースがありません。</p>';
}

function render(data, periodLabel) {
  report = data;
  options("year", data.years.map(String), $("year").value, "年");
  options("place", data.places, $("place").value);
  $("report-period").textContent = `${periodLabel}の予想的中率`;
  $("definition").textContent = `各確率の上位${data.top}頭を評価。的中率は「条件を満たした頭数 ÷ 評価対象頭数」です。${data.top === 1 ? "各レースの本命が何割的中したかを示します。" : "選択した各馬を1頭ずつ判定します。"}`;
  data.summary.metrics.forEach((metric, i) => {
    $(`rate-${i}`).textContent = rate(metric.rate);
    $(`bar-${i}`).style.width = `${metric.rate || 0}%`;
    $(`count-${i}`).textContent = `的中 ${metric.hits} / 評価 ${metric.evaluated}頭 · 取消等 ${metric.excluded}頭 · 保留 ${metric.pending}頭`;
  });
  $("coverage").textContent = `読込 ${data.loaded}レース / 表示対象 ${data.summary.races}レース / 結果判明 ${data.summary.settled}レース / 結果待ち ${data.summary.races - data.summary.settled}レース${data.unknown_dates ? `。開催日不明 ${data.unknown_dates}レースは月指定時に対象外になります。` : ""}`;
  $("updated").textContent = `最終更新 ${new Date(data.updated_at).toLocaleString("ja-JP", {timeZone: "Asia/Tokyo"})} JST`;
  $("sync").textContent = !data.sync.enabled ? "結果の自動取得は停止中（結果CSV・保存済み結果のみ使用）。"
    : data.sync.running ? `レース結果を取得中…残り ${data.sync.remaining}レース。取得できた分から順次反映します。`
      : "CSV_kekkaを優先して照合し、不足する結果はバックグラウンドで自動取得します。";
  renderGroups("by-date", data.by_date);
  renderGroups("by-place", data.by_place);
  renderRaces();
  $("warnings-panel").hidden = !data.warnings.length;
  $("warnings").innerHTML = data.warnings.map(w => `<li>${escapeHTML(w)}</li>`).join("");
}

async function refresh() {
  if (request) request.abort();
  const controller = new AbortController();
  request = controller;
  $("refresh").disabled = true;
  try {
    const params = new URLSearchParams({top: $("top").value, place: $("place").value});
    let periodLabel = "全期間";
    if ($("period").value !== "all") {
      params.set("year", $("year").value);
      periodLabel = `${$("year").value}年`;
      if ($("period").value === "month") {
        params.set("month", $("month").value);
        periodLabel += `${$("month").value}月`;
      }
    }
    const response = await fetch(`/api/predictions?${params}`, {signal: controller.signal, cache: "no-store"});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    render(data, periodLabel);
    $("error").hidden = true;
  } catch (error) {
    if (error.name !== "AbortError") {
      $("error").textContent = `更新できませんでした: ${error.message}。表示中の値は前回取得時のものです。`;
      $("error").hidden = false;
    }
  } finally {
    if (request === controller) {
      request = null;
      $("refresh").disabled = false;
    }
  }
}

options("year", [String(today().year)], String(today().year), "年");
options("month", Array.from({length: 12}, (_, i) => String(i + 1)), String(today().month), "月");
["period", "year", "month", "place", "top"].forEach(id => $(id).addEventListener("change", () => { updatePeriod(); refresh(); }));
$("status").addEventListener("change", renderRaces);
$("refresh").addEventListener("click", refresh);
for (const unit of ["month", "year"]) {
  $(`this-${unit}`).addEventListener("click", () => {
    const now = today();
    options("year", [...$("year").options].map(o => o.value), String(now.year), "年");
    $("month").value = String(now.month);
    $("period").value = unit;
    updatePeriod();
    refresh();
  });
}
setInterval(() => { if ($("auto").checked && !document.hidden && !request) refresh(); }, 30000);
refresh();
