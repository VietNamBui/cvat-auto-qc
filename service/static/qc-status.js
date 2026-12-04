/*
 * Auto QC in the CVAT UI.
 *
 * Injected into every CVAT page by nginx (sub_filter, see cvat-overlay/qc-inject.conf).
 *
 * 1. "Chạy QC" button (bottom corner of the Jobs / Tasks / Projects pages and of a job's
 *    workspace): opens a dialog listing the user's jobs; the user ticks some and presses
 *    "Tiến hành QC Auto" (POST /qc-api/run). QC does not start by itself any more, unless
 *    the service runs with QC_AUTO_RUN=true.
 * 2. Badge on each job card:
 *   - spinner "QC running" while a QC run of that job is waiting or running,
 *   - green dot "QC xong" when the last QC run finished (tooltip: result),
 *   - red dot "QC lỗi" if the QC run itself failed.
 * 3. [AUTO-QC] Issue comments shown as rich text, with "Báo lỗi rule này".
 * 4. "QC Auto" item in the CVAT header: opens the QC Auto app.
 *
 * The job stage/state is read from the card itself (no CVAT API calls: they are slow
 * and would load CVAT); QC progress comes from one request to /qc-api/status per tick.
 * Everything is best effort: any error leaves the page untouched.
 */
(function () {
  "use strict";
  if (window.__qcStatusLoaded) return;
  window.__qcStatusLoaded = true;
  var START_HASH = location.hash; // e.g. "#qc-auto/tickets/7": read before CVAT's router may rewrite the URL

  var POLL_MS = 2000;
  var FETCH_TIMEOUT_MS = 6000;
  var SKEW_MS = 3000; // tolerance between "card turned completed" and "QC finished" timestamps

  var css = [
    ".qc-badge{display:inline-flex;align-items:center;gap:6px;vertical-align:middle;",
    "padding:0 8px;border-radius:10px;font-size:12px;line-height:18px;white-space:nowrap;",
    "background:rgba(255,255,255,.95);box-shadow:0 0 0 1px #d9d9d9;color:#333;cursor:default}",
    ".qc-badge.qc-inline{margin-left:8px}",
    ".qc-badge.qc-on-preview{position:absolute;z-index:2;left:8px;bottom:8px}",
    ".qc-badge.qc-corner{position:absolute;z-index:2;right:8px;top:8px}",
    ".qc-spinner{width:12px;height:12px;border:2px solid rgba(24,144,255,.25);",
    "border-top-color:#1890ff;border-radius:50%;animation:qc-spin .8s linear infinite}",
    ".qc-dot{width:10px;height:10px;border-radius:50%}",
    ".qc-dot.qc-ok{background:#52c41a}.qc-dot.qc-fail{background:#ff4d4f}",
    ".qc-round{color:#888}",
    "@keyframes qc-spin{to{transform:rotate(360deg)}}",
  ].join("");
  var style = document.createElement("style");
  style.textContent = css;
  document.head.appendChild(style);

  // ---------------------------------------------------------------- cards

  function text(el) { return el ? (el.innerText || el.textContent || "").trim() : ""; }

  function taskPageState(root) {
    var stage = text(root.querySelector(".cvat-job-item-stage .ant-select-selection-item"));
    var state = text(root.querySelector(".cvat-job-item-state .ant-select-selection-item"));
    return stage && state ? { stage: stage.toLowerCase(), state: state.toLowerCase() } : null;
  }

  function jobsPageState(root) {
    var items = root.querySelectorAll(".ant-descriptions-item");
    for (var i = 0; i < items.length; i++) {
      var t = text(items[i]);
      if (/^stage and state/i.test(t)) {
        var v = t.replace(/^stage and state[:：]?/i, "").trim().toLowerCase().split(/\s+/);
        return v.length >= 2 ? { stage: v[0], state: v.slice(1).join(" ") } : null;
      }
    }
    return null;
  }

  function findCards() {
    var cards = [];
    document.querySelectorAll(".cvat-job-item[data-row-id]").forEach(function (root) {
      var id = parseInt(root.getAttribute("data-row-id"), 10);
      if (!id) return;
      var link = root.querySelector('a[href*="/jobs/' + id + '"]');
      var card = { id: id, root: root, dom: taskPageState(root) };
      if (link && link.parentElement) {
        card.mode = "qc-inline";
        card.place = function (b) { link.insertAdjacentElement("afterend", b); };
      } else {
        corner(card);
      }
      cards.push(card);
    });
    document.querySelectorAll(".cvat-job-page-list-item").forEach(function (root) {
      var m = text(root.querySelector(".cvat-job-page-list-item-id")).match(/(\d+)/);
      if (!m) return;
      var card = { id: parseInt(m[1], 10), root: root, dom: jobsPageState(root) };
      var preview = root.querySelector(".cvat-jobs-page-job-item-card-preview-wrapper");
      if (preview) {
        card.mode = "qc-on-preview";
        card.positioned = preview;
        card.place = function (b) { preview.appendChild(b); };
      } else {
        corner(card);
      }
      cards.push(card);
    });
    return cards;
  }

  function corner(card) {
    card.mode = "qc-corner";
    card.positioned = card.root;
    card.place = function (b) { card.root.appendChild(b); };
  }

  // ---------------------------------------------------------------- state

  var clockOffset = 0; // server time - browser time (ms)
  var seen = {}; // job id -> { submitted, since (server ms), atLoad }

  function serverNow() { return Date.now() + clockOffset; }

  var autoMode = false; // service: QC starts by itself when a job is submitted (QC_AUTO_RUN)

  function decide(card, qc) {
    var status = qc && qc.status;
    if (!autoMode) {
      // QC is started by hand: show only what the service knows about this job
      if (status === "queued" || status === "running") return { kind: "running", qc: qc };
      if (status === "done") return { kind: "done", qc: qc };
      if (status === "failed") return { kind: "failed", qc: qc };
      return null;
    }
    var dom = card.dom;
    var submitted = !!dom && dom.stage === "annotation" && dom.state === "completed";
    var prev = seen[card.id];

    if (submitted && !(prev && prev.submitted)) {
      // atLoad: the card already showed "completed" when we first saw it (fresh page data)
      seen[card.id] = { submitted: true, since: serverNow(), atLoad: !prev };
    } else if (!submitted) {
      seen[card.id] = { submitted: false };
    }
    var s = seen[card.id];

    // qc is always attached: the badge needs its run count even while running
    if (status === "queued" || status === "running") return { kind: "running", qc: qc };
    if (submitted && !s.atLoad) {
      // Submitted while we were watching: wait for a QC result newer than the submission.
      var fin = qc && qc.finished ? Date.parse(qc.finished) : NaN;
      if (!(fin >= s.since - SKEW_MS)) return { kind: "running", qc: qc };
    }
    if (status === "done") return { kind: "done", qc: qc };
    if (status === "failed") return { kind: "failed", qc: qc };
    if (submitted) return { kind: "running", qc: qc }; // submitted, not picked up yet
    return null;
  }

  // ---------------------------------------------------------------- render

  var ACTION = { rejected: "job bị trả về annotator", validation: "job đã chuyển reviewer", none: "" };

  // Number of the QC run shown on the badge: finished runs, +1 while a new run is pending.
  function runNumber(d) {
    var n = (d.qc && d.qc.runs) || 0;
    return d.kind === "running" ? n + 1 : n;
  }

  function tooltip(d) {
    var n = runNumber(d);
    if (d.kind === "running") return "Auto QC đang kiểm tra job này (lần " + n + ")";
    var qc = d.qc || {};
    var when = qc.finished ? new Date(qc.finished).toLocaleString() : "";
    if (d.kind === "failed") return "Auto QC gặp lỗi khi chạy lần " + n + " (" + when + "): " + (qc.message || "");
    var parts = ["Đã QC tự động " + n + " lần. Lần cuối lúc " + when + ": " +
                 (qc.errors || 0) + " error, " + (qc.warnings || 0) + " warning"];
    if (ACTION[qc.action]) parts.push(ACTION[qc.action]);
    return parts.join(" - ");
  }

  function render(card, d) {
    var all = card.root.querySelectorAll(".qc-badge");
    var badge = null;
    for (var i = 0; i < all.length; i++) {
      // keep exactly one badge per card, in the right place
      if (!badge && all[i].classList.contains(card.mode)) badge = all[i];
      else all[i].remove();
    }
    if (!d) {
      if (badge) badge.remove();
      return;
    }
    var key = d.kind + "|" + tooltip(d);
    if (badge && badge.getAttribute("data-key") === key) return;
    if (!badge) {
      if (card.positioned && getComputedStyle(card.positioned).position === "static") {
        card.positioned.style.position = "relative";
      }
      badge = document.createElement("span");
      badge.className = "qc-badge " + card.mode;
      badge.addEventListener("click", function (e) { e.stopPropagation(); });
      card.place(badge);
    }
    badge.setAttribute("data-key", key);
    badge.title = tooltip(d);
    var n = runNumber(d);
    var round = n > 0 ? ' <span class="qc-round">· lần ' + n + "</span>" : "";
    if (d.kind === "running") badge.innerHTML = '<span class="qc-spinner"></span>QC running' + round;
    else if (d.kind === "done") badge.innerHTML = '<span class="qc-dot qc-ok"></span>QC xong' + round;
    else badge.innerHTML = '<span class="qc-dot qc-fail"></span>QC lỗi' + round;
  }

  // ---------------------------------------------------------------- loop

  var lastQc = {};
  var busySince = 0;
  var lastFetch = 0;

  function fetchStatus(ids) {
    var ctrl = window.AbortController ? new AbortController() : null;
    var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, FETCH_TIMEOUT_MS) : null;
    return fetch("/qc-api/status?jobs=" + ids.join(","), {
      credentials: "same-origin", cache: "no-store", signal: ctrl ? ctrl.signal : undefined,
    })
      .then(function (r) { return r.ok ? r.json() : null; })
      .catch(function () { return null; })
      .then(function (data) { if (timer) clearTimeout(timer); return data; });
  }

  // Re-render immediately from the cards (instant spinner), then refresh QC status.
  // Diagnostics, readable from the browser console: window.__qcDebug
  var debug = window.__qcDebug = { ticks: 0, fetches: 0, lastError: null, cards: 0 };

  function paint(cards) {
    debug.cards = cards.length;
    cards.forEach(function (c) {
      try { render(c, decide(c, lastQc[c.id])); } catch (e) { debug.lastError = String(e && e.stack || e); }
    });
  }

  // ---------------------------------------------------------------- [AUTO-QC] Issue comments
  // CVAT shows comments as plain text in a <p>. The bot writes a structured plain-text
  // layout (sections, bullets, indentation); here it is re-rendered as rich HTML. The
  // original <p> is only hidden, so React keeps owning it and nothing is lost.

  var issueCss = [
    ".qc-issue{font-size:12.5px;line-height:1.55;color:#262626;white-space:normal;user-select:text}",
    ".qc-issue-head{font-weight:600;font-size:13.5px;line-height:1.4;margin:2px 0 8px;display:flex;gap:6px;align-items:baseline}",
    ".qc-issue-tag{flex:none;font-size:10px;font-weight:600;color:#fff;background:#8c8c8c;border-radius:3px;padding:0 5px;line-height:16px}",
    ".qc-issue-error .qc-issue-head{color:#cf1322}.qc-issue-warning .qc-issue-head{color:#ad6800}",
    ".qc-issue-fixed .qc-issue-head{color:#389e0d}.qc-issue-rerun .qc-issue-head{color:#096dd9}",
    ".qc-issue-label{font-weight:600;color:#595959;margin-top:8px}",
    ".qc-issue ul{margin:2px 0 0;padding-left:20px}.qc-issue li{margin:1px 0}",
    ".qc-issue ul.qc-sec-fix{background:#f6ffed;border-left:3px solid #52c41a;border-radius:2px;padding:4px 8px 4px 24px}",
    ".qc-issue ul.qc-sec-ref,.qc-issue .qc-sec-ref-label{color:#8c8c8c;font-size:11.5px}",
    ".qc-issue-problem{font-weight:600;margin-top:10px}",
    ".qc-issue-row{padding-left:18px;margin-top:2px}",
    ".qc-issue-row.qc-fix{background:#f6ffed;border-left:3px solid #52c41a;padding:3px 8px 3px 10px;margin-left:16px}",
    ".qc-issue a{word-break:break-all}",
    // "Báo lỗi" (false alarm) footer and form
    ".qc-report{margin-top:10px;padding-top:8px;border-top:1px dashed #d9d9d9}",
    ".qc-report-btn{border:1px solid #d9d9d9;background:#fff;border-radius:4px;padding:1px 8px;font-size:12px;cursor:pointer;color:#595959}",
    ".qc-report-btn:hover{color:#cf1322;border-color:#ffa39e}",
    ".qc-report-form{display:flex;flex-direction:column;gap:6px}",
    ".qc-report-form .qc-r-title{font-weight:600;font-size:12.5px}",
    ".qc-report-form label{display:flex;gap:6px;align-items:flex-start;font-size:12px;line-height:1.4;cursor:pointer}",
    ".qc-report-form label.qc-done{color:#8c8c8c;cursor:default}",
    ".qc-report-form input[type=checkbox]{margin-top:2px;accent-color:#1890ff}",
    ".qc-report-form textarea{width:100%;min-height:60px;resize:vertical;border:1px solid #d9d9d9;border-radius:4px;padding:4px 8px;font:inherit;font-size:12.5px}",
    ".qc-report-form textarea:focus{outline:none;border-color:#40a9ff;box-shadow:0 0 0 2px rgba(24,144,255,.2)}",
    ".qc-report-row{display:flex;gap:6px;justify-content:flex-end;align-items:center}",
    ".qc-report-row .qc-r-msg{flex:1;font-size:11.5px;color:#cf1322}",
    ".qc-report-send{border:1px solid #1890ff;background:#1890ff;color:#fff;border-radius:4px;padding:1px 10px;font-size:12px;cursor:pointer}",
    ".qc-report-send:disabled{opacity:.5;cursor:not-allowed}",
    ".qc-report-ok{font-size:12px;color:#389e0d}",
    ".qc-report a.qc-r-link{color:#1890ff;cursor:pointer}",
  ].join("");
  // ---------------------------------------------------------------- hover tooltip of [AUTO-QC] labels
  // On the canvas, hovering a collapsed Issue label shows CVAT's tooltip with the WHOLE first
  // comment. Ours is long, so the tooltip gets very tall, does not fit above or below the label
  // and is placed over it: the pointer is then on the tooltip, CVAT sees "mouse left the label",
  // hides the tooltip, the pointer is on the label again... and it blinks. AUTO-QC tooltips are
  // made transparent to the mouse and short (first lines, line breaks kept); clicking the label
  // still opens the full Issue. Marked in a MutationObserver callback, i.e. before the next paint.
  issueCss += ".qc-issue-tip{pointer-events:none}" +
    ".qc-issue-tip .ant-tooltip-inner{white-space:pre-line;max-width:380px;display:-webkit-box;" +
    "-webkit-line-clamp:8;-webkit-box-orient:vertical;overflow:hidden}";

  function markTooltip(tip) {
    var inner = tip.querySelector(".ant-tooltip-inner");
    var on = !!inner && (inner.textContent || "").indexOf("[AUTO-QC]") === 0;
    if (tip.classList.contains("qc-issue-tip") !== on) tip.classList.toggle("qc-issue-tip", on);
  }
  new MutationObserver(function (mutations) {
    for (var i = 0; i < mutations.length; i++) {
      var m = mutations[i], t = m.target.nodeType === 1 ? m.target : m.target.parentElement;
      var tip = t && t.closest && t.closest(".ant-tooltip");
      if (tip) markTooltip(tip);
      for (var j = 0; j < m.addedNodes.length; j++) {
        var n = m.addedNodes[j];
        if (n.nodeType !== 1) continue;
        if (n.matches(".ant-tooltip")) markTooltip(n);
        n.querySelectorAll(".ant-tooltip").forEach(markTooltip);
      }
    }
  }).observe(document.body, { childList: true, subtree: true, characterData: true });

  var issueStyle = document.createElement("style");
  issueStyle.textContent = issueCss;
  document.head.appendChild(issueStyle);

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  function linkify(s) {
    return esc(s).replace(/(https?:\/\/[^\s<]+)/g, '<a href="$1" target="_blank" rel="noopener">$1</a>');
  }

  function renderAutoQc(text) {
    var lines = text.split("\n");
    var head = lines[0].replace(/^\[AUTO-QC\]\s*/, "");
    var sev = /^✅/.test(head) ? "fixed" : /^🔁/.test(head) ? "rerun"   // follow-ups of a re-run
      : /⛔/.test(head) || (!/⚠/.test(head) && /⛔/.test(text)) ? "error" : "warning";
    var out = ['<div class="qc-issue qc-issue-' + sev + '"><div class="qc-issue-head">' +
               '<span class="qc-issue-tag">AUTO-QC</span><span>' + esc(head) + "</span></div>"];
    var section = "", inList = false;
    function closeList() { if (inList) { out.push("</ul>"); inList = false; } }
    for (var i = 1; i < lines.length; i++) {
      var line = lines[i], m;
      if (!line.trim()) { closeList(); continue; }
      if ((m = line.match(/^\s+•\s+(.*)$/))) {
        if (!inList) {
          var cls = section === "Cách sửa" ? "qc-sec-fix" : section === "Tham khảo" ? "qc-sec-ref" : "";
          out.push('<ul class="' + cls + '">');
          inList = true;
        }
        out.push("<li>" + linkify(m[1]) + "</li>");
        continue;
      }
      closeList();
      if ((m = line.match(/^(\d+)\.\s+(.*)$/))) {
        out.push('<div class="qc-issue-problem">' + esc(m[1] + ". " + m[2]) + "</div>");
      } else if ((m = line.match(/^\s+(Chi tiết|Cách sửa):\s*(.*)$/))) {
        out.push('<div class="qc-issue-row' + (m[1] === "Cách sửa" ? " qc-fix" : "") + '"><b>' +
                 esc(m[1]) + ":</b> " + linkify(m[2]) + "</div>");
      } else if ((m = line.match(/^(\S[^:]*):$/))) {
        section = m[1];
        out.push('<div class="qc-issue-label' + (section === "Tham khảo" ? " qc-sec-ref-label" : "") + '">' +
                 esc(section) + "</div>");
      } else {
        out.push("<div>" + linkify(line) + "</div>");
      }
    }
    closeList();
    out.push("</div>");
    return out.join("");
  }

  function formatIssueComments() {
    document.querySelectorAll(".cvat-issue-dialog-chat p").forEach(function (p) {
      var text = p.textContent || "";
      if (text.indexOf("[AUTO-QC]") !== 0) return;
      var box = p.nextElementSibling;
      if (box && box.classList.contains("qc-issue") && box.getAttribute("data-src") === text) return;
      if (!box || !box.classList.contains("qc-issue")) {
        box = document.createElement("div");
        p.insertAdjacentElement("afterend", box);
      }
      var wrap = document.createElement("div");
      wrap.innerHTML = renderAutoQc(text);
      box.className = wrap.firstChild.className;
      // status-only follow-ups of a re-run ("Vẫn còn", "Đã sửa") name no rule: nothing to report there
      var reportable = /(^|\n)\s*•?\s*Luật:/.test(text);
      box.innerHTML = wrap.firstChild.innerHTML + (reportable ?
        '<div class="qc-report"><button type="button" class="qc-report-btn" data-qc-report>⚑ Báo lỗi rule này</button></div>' : "");
      box.setAttribute("data-src", text);
      p.style.display = "none";
    });
  }

  // ---------------------------------------------------------------- "Báo lỗi" (false-alarm ticket)
  // The annotator thinks an AUTO-QC error is wrong: choose the rule(s), write why, send a ticket.
  // The service finds the Issue by its text in this job and identifies the user by the CVAT session.

  function currentJobId() {
    var m = location.pathname.match(/\/jobs\/(\d+)/);
    return m ? +m[1] : null;
  }

  function postJson(url, body) {
    return fetch(url, {
      method: "POST", credentials: "same-origin", cache: "no-store",
      headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (d) {
        if (!r.ok) throw new Error((d && typeof d.detail === "string" && d.detail) || ("HTTP " + r.status));
        return d;
      });
    });
  }

  function openReportForm(box) {
    var area = box.querySelector(".qc-report");
    var text = box.getAttribute("data-src") || "", job = currentJobId();
    if (!area || !job) return;
    area.innerHTML = '<div class="qc-report-ok" style="color:#8c8c8c">Đang tải…</div>';
    postJson("/qc-api/tickets/context", { job_id: job, text: text }).then(function (ctx) {
      var rows = ctx.rules.map(function (r) {
        var done = r.ticket;
        return '<label class="' + (done ? "qc-done" : "") + '"><input type="checkbox" value="' + esc(r.id) + '"' +
          (done ? " disabled" : (ctx.rules.length === 1 ? " checked" : "")) + "><span><b>" + esc(r.id) + "</b> · " +
          esc(r.desc) + (done ? ' <i>(đã báo · ticket #' + done.id + ")</i>" : "") + "</span></label>";
      }).join("");
      var allDone = ctx.rules.every(function (r) { return r.ticket; });
      area.innerHTML = '<div class="qc-report-form">' +
        '<div class="qc-r-title">Báo lỗi: rule nào báo sai ở frame ' + ctx.frame + "?</div>" + rows +
        (allDone ? '<div class="qc-report-ok">Bạn đã báo lỗi mọi rule của Issue này. ' +
          '<a class="qc-r-link" data-qc-open="' + ctx.rules[0].ticket.id + '" href="/qc-api/static/qc-auto.html#tickets/' +
            ctx.rules[0].ticket.id + '" target="_blank" rel="noopener">Xem ticket ↗</a></div>'
          : '<textarea placeholder="Lý do: vì sao bạn thấy lỗi này không đúng? (bắt buộc)" maxlength="2000"></textarea>') +
        '<div class="qc-report-row"><span class="qc-r-msg"></span>' +
        '<button type="button" class="qc-report-btn" data-qc-cancel>Hủy</button>' +
        (allDone ? "" : '<button type="button" class="qc-report-send" data-qc-send>Gửi</button>') + "</div></div>";
      var ta = area.querySelector("textarea");
      if (ta) {
        // keep CVAT's keyboard shortcuts away while typing
        ["keydown", "keyup", "keypress"].forEach(function (ev) {
          ta.addEventListener(ev, function (e) { e.stopPropagation(); });
        });
        ta.focus();
      }
    }).catch(function (err) {
      area.innerHTML = '<div class="qc-report-row"><span class="qc-r-msg">' + esc(err.message) + "</span>" +
        '<button type="button" class="qc-report-btn" data-qc-cancel>Đóng</button></div>';
    });
  }

  function sendReport(box) {
    var area = box.querySelector(".qc-report"), msg = area.querySelector(".qc-r-msg");
    var rules = [].map.call(area.querySelectorAll("input[type=checkbox]:checked:not(:disabled)"), function (c) { return c.value; });
    var reason = (area.querySelector("textarea") || {}).value || "";
    if (!rules.length) { msg.textContent = "Hãy chọn rule bị báo sai."; return; }
    if (!reason.trim()) { msg.textContent = "Hãy ghi lý do."; return; }
    var btn = area.querySelector("[data-qc-send]");
    btn.disabled = true; msg.textContent = "";
    postJson("/qc-api/tickets", { job_id: currentJobId(), text: box.getAttribute("data-src"), rules: rules, reason: reason })
      .then(function (d) {
        area.innerHTML = '<div class="qc-report-ok">✔ Đã gửi ' + d.ids.map(function (i) { return "ticket #" + i; }).join(", ") +
          ' cho dev. <a class="qc-r-link" data-qc-open="' + d.ids[0] + '" href="/qc-api/static/qc-auto.html#tickets/' +
          d.ids[0] + '" target="_blank" rel="noopener">Xem trong QC Auto ↗</a></div>';
      })
      .catch(function (err) { btn.disabled = false; msg.textContent = err.message; });
  }

  document.addEventListener("click", function (e) {
    var t = e.target;
    if (!t || !t.closest) return;
    var box = t.closest(".qc-issue");
    if (!box) return;
    if (t.closest("[data-qc-report]")) { e.stopPropagation(); openReportForm(box); }
    else if (t.closest("[data-qc-cancel]")) {
      e.stopPropagation();
      box.querySelector(".qc-report").innerHTML = '<button type="button" class="qc-report-btn" data-qc-report>⚑ Báo lỗi rule này</button>';
    } else if (t.closest("[data-qc-send]")) { e.stopPropagation(); sendReport(box); }
    else if (t.closest("[data-qc-open]")) { e.preventDefault(); e.stopPropagation(); openQc("#tickets/" + t.closest("[data-qc-open]").getAttribute("data-qc-open")); }
    else if (t.closest('a[href*="qc-auto.html#"]')) {   // "Xem tổng hợp": this job on the Dashboard tab
      var href = t.closest("a").getAttribute("href");
      e.preventDefault(); e.stopPropagation(); openQc(href.slice(href.indexOf("#")));
    }
  }, true);

  // ---------------------------------------------------------------- "QC Auto" menu item
  // Cloned from the last CVAT header button so it looks native. Opens the QC Auto app
  // (Rule & thuật toán, Rule set, Dashboard) in a frame below the CVAT header; any other
  // header button closes it.

  var MENU_ID = "qc-auto-menu";
  var APP_URL = "/qc-api/static/qc-auto.html";
  var HASH = "#qc-auto";
  var overlay = null;

  function ensureMenu() {
    var left = document.querySelector(".cvat-left-header");
    if (!left || document.getElementById(MENU_ID)) return;
    var buttons = left.querySelectorAll(".cvat-header-button");
    if (!buttons.length) return;
    var tpl = buttons[buttons.length - 1];
    var item = tpl.cloneNode(true);
    item.id = MENU_ID;
    item.classList.remove("cvat-active-header-button");
    item.setAttribute("href", APP_URL);
    item.removeAttribute("value");
    var label = item.querySelector("span") || item;
    label.textContent = "QC Auto";
    item.addEventListener("click", function (e) { e.preventDefault(); e.stopPropagation(); openQc(); });
    tpl.insertAdjacentElement("afterend", item);
    if (overlay && overlay.style.display !== "none") markActive(true);
  }

  function markActive(on) {
    var item = document.getElementById(MENU_ID);
    document.querySelectorAll(".cvat-left-header .cvat-header-button").forEach(function (b) {
      if (b === item) return;
      if (on && b.classList.contains("cvat-active-header-button")) {
        b.classList.remove("cvat-active-header-button");
        b.setAttribute("data-qc-was-active", "1");
      } else if (!on && b.getAttribute("data-qc-was-active")) {
        b.classList.add("cvat-active-header-button");
        b.removeAttribute("data-qc-was-active");
      }
    });
    if (item) item.classList.toggle("cvat-active-header-button", on);
  }

  // Right under CVAT's header. While CVAT is still starting (no header yet) the page loads but
  // stays invisible, so it never covers the header; it shows as soon as the header is drawn.
  var headerWatch = null;
  function placeOverlay() {
    var header = document.querySelector(".cvat-header");
    var bottom = header ? header.getBoundingClientRect().bottom : 0;
    if (!header || bottom <= 0) {
      overlay.style.visibility = "hidden";
      if (!headerWatch) {
        var since = Date.now();
        headerWatch = setInterval(function () {
          var h = document.querySelector(".cvat-header");
          if ((h && h.getBoundingClientRect().bottom > 0) || Date.now() - since > 20000) {
            clearInterval(headerWatch);
            headerWatch = null;
            if (overlay.style.display !== "none") placeOverlay();
            if (!h) overlay.style.visibility = "";   // no header after 20 s: show the page anyway
          }
        }, 50);
      }
      return;
    }
    overlay.style.top = bottom + "px";
    overlay.style.visibility = "";
  }

  var PENDING_KEY = "qc-auto-open";

  // QC Auto page requested when this tab was opened: "#qc-auto/tickets/7" -> "#tickets/7"
  function pendingTarget() {
    var target = null;
    if (START_HASH.indexOf(HASH) === 0) {
      var sub = START_HASH.slice(HASH.length);
      target = sub.charAt(0) === "/" ? "#" + sub.slice(1) : "";
    }
    try {
      var saved = JSON.parse(localStorage.getItem(PENDING_KEY) || "null");
      localStorage.removeItem(PENDING_KEY);
      if (target === null && saved && Date.now() - saved.at < 15000) target = saved.hash || "";
    } catch (e) { /* storage blocked */ }
    return target;
  }

  // In a job's annotation workspace the page has its own toolbar and the annotator's work under
  // it: the QC Auto page opens in a new tab there instead of covering the workspace.
  function inJobWorkspace() { return /^\/tasks\/\d+\/jobs\/\d+/.test(location.pathname); }

  // hash: optional page of the QC Auto app to show, e.g. "#tickets/12"
  function openQc(hash) {
    hash = typeof hash === "string" ? hash : "";
    if (inJobWorkspace()) {
      // a CVAT page in the new tab (keeps CVAT's header); it opens QC Auto at `hash` under the header.
      // The target also goes through localStorage in case CVAT drops the hash while routing.
      try { localStorage.setItem(PENDING_KEY, JSON.stringify({ hash: hash, at: Date.now() })); } catch (e) { /* private mode */ }
      window.open("/jobs" + HASH + (hash ? "/" + hash.slice(1) : ""), "_blank", "noopener");
      return;
    }
    if (overlay && hash) overlay.querySelector("iframe").src = APP_URL + "?t=" + Date.now() + hash;
    if (!overlay) {
      overlay = document.createElement("div");
      overlay.id = "qc-auto-overlay";
      overlay.style.cssText = "position:fixed;left:0;right:0;bottom:0;z-index:1000;background:#fff;";
      var frame = document.createElement("iframe");
      frame.src = APP_URL + hash;
      frame.title = "QC Auto";
      frame.style.cssText = "width:100%;height:100%;border:0;display:block;";
      frame.addEventListener("load", function () { frame.setAttribute("data-loaded", "1"); });
      overlay.appendChild(frame);
      document.body.appendChild(overlay);
      window.addEventListener("resize", function () { if (overlay.style.display !== "none") placeOverlay(); });
    }
    placeOverlay();
    overlay.style.display = "block";
    reloadIfBroken(overlay.querySelector("iframe"));
    markActive(true);
    if (location.hash !== HASH) history.replaceState(history.state, "", location.pathname + location.search + HASH);
  }

  // If the frame shows an error page (e.g. it was opened while the QC container was
  // restarting and got CVAT's "X-Frame-Options: deny" page instead), load it again.
  function reloadIfBroken(frame) {
    if (!frame || !frame.getAttribute("data-loaded")) return; // first load still in progress
    var ok = false;
    try {
      var doc = frame.contentDocument;
      ok = !!doc && doc.location.pathname === APP_URL && !!doc.getElementById("qc-app");
    } catch (e) {
      ok = false; // browser error pages are not readable: treat as broken
    }
    if (!ok) frame.src = APP_URL + "?t=" + Date.now();
  }

  function closeQc() {
    if (!overlay || overlay.style.display === "none") return;
    overlay.style.display = "none";
    markActive(false);
    if (location.hash === HASH) history.replaceState(history.state, "", location.pathname + location.search);
  }

  // any other header button (Projects, Tasks, Jobs...) closes the QC page
  document.addEventListener("click", function (e) {
    var b = e.target && e.target.closest && e.target.closest(".cvat-header-button, .cvat-header a");
    if (b && b.id !== MENU_ID) closeQc();
  }, true);
  window.addEventListener("popstate", closeQc);

  // ---------------------------------------------------------------- "Chạy QC" button + job picker
  // QC is started by people: a floating button opens a dialog with the jobs CVAT shows this
  // user; they tick jobs and press "Tiến hành QC Auto". The dialog then follows each run.

  var MAX_RUN = 50; // same limit as the service (MAX_RUN_JOBS)
  var ICON = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" ' +
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6l7-3z"/>' +
    '<path d="M9 12l2.2 2.2L15.5 10"/></svg>';

  var runCss = [
    "#qc-fab{position:fixed;right:24px;bottom:24px;z-index:990;display:inline-flex;align-items:center;gap:8px;height:44px;",
    "padding:0 18px 0 14px;border:0;border-radius:22px;background:#1890ff;color:#fff;font-size:14px;font-weight:500;",
    "box-shadow:0 4px 14px rgba(0,0,0,.28);cursor:pointer;transition:background .15s,transform .15s}",
    "#qc-fab:hover{background:#40a9ff;transform:translateY(-1px)}",
    "#qc-fab:focus-visible{outline:3px solid rgba(24,144,255,.45);outline-offset:2px}",
    // after "Tiến hành QC Auto": the dialog closes, this note stays above the button
    "#qc-run-toast{position:fixed;right:24px;bottom:80px;z-index:991;max-width:380px;display:flex;align-items:flex-start;gap:10px;",
    "padding:10px 12px 10px 14px;background:#fff;border-radius:8px;box-shadow:0 6px 20px rgba(0,0,0,.2);",
    "border-left:4px solid #1890ff;font-size:13px;line-height:1.5;color:#262626}",
    "#qc-run-toast.qc-ok{border-left-color:#52c41a}#qc-run-toast.qc-bad{border-left-color:#ff4d4f}",
    "#qc-run-toast .qc-t-text{flex:1}#qc-run-toast .qc-t-sub{font-size:12px;color:#8c8c8c;margin-top:2px}",
    "#qc-run-toast .qc-spinner{display:inline-block;vertical-align:-2px;margin-right:6px}",
    "#qc-run-toast button{font:inherit;cursor:pointer}",
    "#qc-run-toast .qc-t-x{border:0;background:none;color:#8c8c8c;font-size:18px;line-height:1;padding:0 2px}",
    "#qc-run-toast .qc-t-x:hover{color:#262626}",
    ".qc-run-mask{position:fixed;inset:0;z-index:1100;background:rgba(0,0,0,.45);display:flex;align-items:flex-start;justify-content:center;padding:6vh 16px 16px}",
    ".qc-run-dialog{width:880px;max-width:100%;max-height:86vh;display:flex;flex-direction:column;background:#fff;border-radius:8px;",
    "box-shadow:0 12px 40px rgba(0,0,0,.3);color:#262626;font-size:13.5px;line-height:1.5}",
    ".qc-run-head{display:flex;align-items:center;gap:10px;padding:14px 20px;border-bottom:1px solid #f0f0f0}",
    ".qc-run-head h2{flex:1;margin:0;font-size:16px;font-weight:600;display:flex;align-items:center;gap:8px;color:#262626}",
    ".qc-run-head h2 svg{color:#1890ff}",
    ".qc-run-x{border:0;background:none;font-size:22px;line-height:1;color:#8c8c8c;cursor:pointer;padding:2px 6px;border-radius:4px}",
    ".qc-run-x:hover{background:#f5f5f5;color:#262626}",
    ".qc-run-intro{padding:10px 20px 0;color:#595959;font-size:13px}",
    ".qc-run-tools{display:flex;flex-wrap:wrap;align-items:center;gap:10px 16px;padding:12px 20px}",
    ".qc-run-tools input[type=search]{flex:1;min-width:200px;height:32px;border:1px solid #d9d9d9;border-radius:6px;padding:0 10px;font:inherit}",
    ".qc-run-tools input[type=search]:focus{outline:none;border-color:#40a9ff;box-shadow:0 0 0 2px rgba(24,144,255,.2)}",
    ".qc-run-tools label{display:inline-flex;align-items:center;gap:6px;cursor:pointer;white-space:nowrap}",
    ".qc-run-tools label[hidden]{display:none}",
    ".qc-run-body{flex:1;min-height:120px;overflow:auto;border-top:1px solid #f0f0f0;border-bottom:1px solid #f0f0f0}",
    ".qc-run-body table{width:100%;border-collapse:collapse}",
    ".qc-run-body th{position:sticky;top:0;z-index:1;background:#fafafa;text-align:left;font-weight:600;font-size:12.5px;color:#595959;padding:8px 10px;border-bottom:1px solid #f0f0f0;white-space:nowrap}",
    ".qc-run-body td{padding:8px 10px;border-bottom:1px solid #f5f5f5;vertical-align:top}",
    ".qc-run-body tbody tr{cursor:pointer}.qc-run-body tbody tr:hover{background:#f5faff}",
    ".qc-run-body tr.qc-sel{background:#e6f7ff}",
    ".qc-run-body tr.qc-blocked{cursor:not-allowed;color:#bfbfbf}.qc-run-body tr.qc-blocked:hover{background:none}",
    ".qc-run-body td:first-child,.qc-run-body th:first-child{width:36px;padding-left:20px}",
    ".qc-run-body input[type=checkbox],.qc-run-tools input[type=checkbox]{width:16px;height:16px;accent-color:#1890ff;cursor:pointer}",
    ".qc-run-body a{color:#1890ff;font-weight:600}",
    ".qc-run-sub{font-size:12px;color:#8c8c8c}",
    ".qc-run-pill{display:inline-block;padding:0 7px;border-radius:10px;font-size:12px;line-height:20px;background:#f5f5f5;color:#595959;white-space:nowrap}",
    ".qc-run-st{min-width:190px}",
    ".qc-run-st .qc-ok{color:#389e0d}.qc-run-st .qc-bad{color:#cf1322}.qc-run-st .qc-wait{color:#096dd9}.qc-run-st .qc-mute{color:#8c8c8c}",
    ".qc-run-st .qc-spinner{display:inline-block;vertical-align:-2px;margin-right:6px}",
    ".qc-run-empty{padding:36px 20px;text-align:center;color:#8c8c8c}",
    ".qc-run-foot{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:12px 20px}",
    ".qc-run-msg{flex:1;min-width:160px;font-size:13px;color:#595959}",
    ".qc-run-msg.qc-bad{color:#cf1322}.qc-run-msg.qc-ok{color:#389e0d}",
    ".qc-run-btn{height:32px;padding:0 16px;border:1px solid #d9d9d9;border-radius:6px;background:#fff;color:#262626;font:inherit;cursor:pointer}",
    ".qc-run-btn:hover{border-color:#40a9ff;color:#1890ff}",
    ".qc-run-btn.qc-primary{border-color:#1890ff;background:#1890ff;color:#fff;font-weight:500;display:inline-flex;align-items:center;gap:6px}",
    ".qc-run-btn.qc-primary:hover{background:#40a9ff;border-color:#40a9ff;color:#fff}",
    ".qc-run-btn:disabled,.qc-run-btn.qc-primary:disabled{background:#f5f5f5;border-color:#d9d9d9;color:#bfbfbf;cursor:not-allowed}",
    ".qc-run-btn:focus-visible,.qc-run-x:focus-visible{outline:2px solid #1890ff;outline-offset:2px}",
  ].join("");
  var runStyle = document.createElement("style");
  runStyle.textContent = runCss;
  document.head.appendChild(runStyle);

  // The "Chạy QC" button lives on the Jobs list page only (/jobs), not on tasks, projects or a job's workspace.
  function onJobsPage() { return /^\/jobs\/?$/.test(location.pathname); }

  function ensureFab() {
    var fab = document.getElementById("qc-fab");
    var toast = document.getElementById("qc-run-toast");
    var appOpen = !!overlay && overlay.style.display !== "none";
    if (!onJobsPage() || appOpen) {
      if (fab) fab.style.display = "none";
      if (toast) toast.style.display = "none";
      if (picker && !onJobsPage()) closePicker();
      return;
    }
    if (toast) toast.style.display = "";
    if (!fab) {
      fab = document.createElement("button");
      fab.id = "qc-fab";
      fab.type = "button";
      fab.title = "Chọn job và chạy QC Auto";
      fab.setAttribute("aria-label", "Chạy QC Auto");
      fab.innerHTML = ICON + '<span class="qc-fab-label">Chạy QC</span>';
      fab.addEventListener("click", function (e) { e.preventDefault(); e.stopPropagation(); openPicker(); });
      document.body.appendChild(fab);
    }
    fab.style.display = "";
  }

  // ---------------------------------------------------------------- "QC job này" in a job's workspace
  // One click while annotating (handy in demos): save the annotations (QC reads what CVAT stored),
  // start QC on this job, follow it, then offer a reload so the new [AUTO-QC] Issues show up.

  var jobCss = [
    "#qc-job-btn{display:inline-flex;align-items:center;gap:6px;height:32px;margin:0 10px;padding:0 14px;align-self:center;",
    "border:0;border-radius:16px;background:#1890ff;color:#fff;font-size:13px;font-weight:500;white-space:nowrap;cursor:pointer}",
    "#qc-job-btn:hover{background:#40a9ff}#qc-job-btn:disabled{background:#91caff;cursor:progress}",
    "#qc-job-btn:focus-visible{outline:3px solid rgba(24,144,255,.45);outline-offset:2px}",
    "#qc-job-btn .qc-spinner{border-color:rgba(255,255,255,.35);border-top-color:#fff}",
    "#qc-job-toast{position:fixed;left:72px;bottom:24px;z-index:991;max-width:400px;display:flex;align-items:flex-start;gap:10px;",
    "padding:10px 12px 10px 14px;background:#fff;border-radius:8px;box-shadow:0 6px 20px rgba(0,0,0,.2);",
    "border-left:4px solid #1890ff;font-size:13px;line-height:1.5;color:#262626}",
    "#qc-job-toast.qc-ok{border-left-color:#52c41a}#qc-job-toast.qc-bad{border-left-color:#ff4d4f}",
    "#qc-job-toast .qc-t-text{flex:1}#qc-job-toast .qc-t-sub{font-size:12px;color:#8c8c8c;margin-top:2px}",
    "#qc-job-toast .qc-spinner{display:inline-block;vertical-align:-2px;margin-right:6px}",
    "#qc-job-toast .qc-t-reload{margin-top:6px;height:28px;padding:0 12px;border:1px solid #1890ff;border-radius:6px;",
    "background:#1890ff;color:#fff;font:inherit;cursor:pointer}#qc-job-toast .qc-t-reload:hover{background:#40a9ff}",
    "#qc-job-done{position:fixed;inset:0;z-index:2000;display:flex;align-items:center;justify-content:center;background:rgba(0,0,0,.4)}",
    "#qc-job-done .qc-done-box{display:flex;flex-direction:column;align-items:center;gap:16px;min-width:300px;padding:28px 36px;",
    "background:#fff;border-radius:10px;box-shadow:0 12px 40px rgba(0,0,0,.3);color:#262626;font-size:16px;font-weight:500;text-align:center}",
    "#qc-job-done .qc-done-spin{width:36px;height:36px;border:4px solid rgba(24,144,255,.2);border-top-color:#1890ff;",
    "border-radius:50%;animation:qc-spin .8s linear infinite}",
    "#qc-job-toast .qc-t-x{border:0;background:none;color:#8c8c8c;font-size:18px;line-height:1;padding:0 2px;cursor:pointer}",
  ].join("");
  var jobStyle = document.createElement("style");
  jobStyle.textContent = jobCss;
  document.head.appendChild(jobStyle);

  var quick = null; // { job, phase: saving | sending | queued | running | done | failed | skipped | refused, qc, msg }
  var quickFetch = 0;
  var QUICK_FINISHED = { done: 1, failed: 1, skipped: 1, refused: 1 };

  function ensureJobButton() {
    var btn = document.getElementById("qc-job-btn");
    var job = inJobWorkspace() ? currentJobId() : null;
    if (!job) {
      if (btn) btn.remove();
      var t = document.getElementById("qc-job-toast");
      if (t) t.remove();
      if (quick && QUICK_FINISHED[quick.phase]) quick = null;
      return;
    }
    if (btn && btn.getAttribute("data-job") !== String(job)) { btn.remove(); btn = null; }
    if (!btn) {
      btn = document.createElement("button");
      btn.id = "qc-job-btn";
      btn.type = "button";
      btn.setAttribute("data-job", String(job));
      btn.title = "Lưu annotation rồi chạy QC Auto cho job này";
      btn.addEventListener("click", function (e) { e.preventDefault(); e.stopPropagation(); quickRun(job); });
    }
    // Only in CVAT's annotation top bar: while the workspace is still loading there is no bar, and no button.
    var bar = document.querySelector(".cvat-annotation-header-right-group");
    if (!bar) { if (btn.parentNode) btn.remove(); return; }
    if (btn.parentNode !== bar) bar.insertBefore(btn, bar.firstChild);
    var running = quick && quick.job === job && !QUICK_FINISHED[quick.phase];
    var label = running ? '<span class="qc-spinner"></span>' + (quick.phase === "saving" ? "Đang lưu…" : "Đang QC…")
      : ICON + "<span>QC job này</span>";
    if (btn.getAttribute("data-label") !== label) { btn.innerHTML = label; btn.setAttribute("data-label", label); }
    btn.disabled = !!running;
  }

  function saveButton() {
    return document.querySelector(".cvat-annotation-header-save-button");
  }

  function isSaving(b) {
    return !!b && (b.disabled || b.classList.contains("ant-btn-loading") || /saving|đang lưu/i.test(text(b)));
  }

  // Click CVAT's own Save, then wait until it is done (at most 60 s; no Save button: go on).
  function saveAnnotations() {
    var b = saveButton();
    if (!b || isSaving(b)) return Promise.resolve(false); // no button, or disabled (nothing to save)
    b.click();
    return new Promise(function (resolve) {
      var started = Date.now();
      (function wait() {
        if (Date.now() - started > 60000) return resolve(true);
        if (Date.now() - started > 400 && !isSaving(saveButton())) return resolve(true);
        setTimeout(wait, 250);
      })();
    });
  }

  function quickRun(job) {
    if (quick && quick.job === job && !QUICK_FINISHED[quick.phase]) return;
    quick = { job: job, phase: "saving" };
    showJobToast();
    ensureJobButton();
    saveAnnotations().then(function () {
      if (!quick || quick.job !== job) return;
      quick.phase = "sending";
      showJobToast();
      return postJson("/qc-api/run", { jobs: [job] }).then(function (d) {
        if (!quick || quick.job !== job) return;
        var refused = (d.refused || [])[0];
        if (refused) { quick.phase = "refused"; quick.msg = refused.reason; }
        else { quick.phase = "queued"; quickFetch = 0; }
      });
    }).catch(function (err) {
      if (!quick || quick.job !== job) return;
      quick.phase = "refused";
      quick.msg = err.message;
    }).then(function () { showJobToast(); ensureJobButton(); });
  }

  function followQuick() {
    if (!quick || QUICK_FINISHED[quick.phase] || (quick.phase !== "queued" && quick.phase !== "running")) return;
    if (Date.now() - quickFetch < 1500) return;
    quickFetch = Date.now();
    var job = quick.job;
    fetchStatus([job]).then(function (data) {
      if (!quick || quick.job !== job || !data) return;
      var qc = (data.jobs || {})[job];
      if (!qc) return;
      if (qc.status === "running" || FINISHED[qc.status]) { quick.phase = qc.status; quick.qc = qc; }
      showJobToast();
      ensureJobButton();
    });
  }

  function showDoneAndReload() {
    if (document.getElementById("qc-job-done")) return;   // already reloading
    var m = document.createElement("div");
    m.id = "qc-job-done";
    m.setAttribute("role", "alertdialog");
    m.setAttribute("aria-live", "assertive");
    m.innerHTML = '<div class="qc-done-box"><span class="qc-done-spin"></span><div>Đã QC xong, đang tải lại trang…</div></div>';
    document.body.appendChild(m);
    var url = location.href;
    setTimeout(function () {
      try { location.reload(); } catch (e) { location.replace(url); }
      // still here a few seconds later (reload refused): navigate to the same address instead
      setTimeout(function () { location.replace(url); }, 4000);
    }, 1200);
  }

  function showJobToast() {
    var t = document.getElementById("qc-job-toast");
    if (!quick) { if (t) t.remove(); return; }
    if (!t) {
      t = document.createElement("div");
      t.id = "qc-job-toast";
      t.setAttribute("role", "status");
      t.addEventListener("click", function (e) {
        var b = e.target.closest && e.target.closest("button");
        if (!b) return;
        if (b.classList.contains("qc-t-reload")) { location.reload(); return; }
        t.remove();
        if (quick && QUICK_FINISHED[quick.phase]) quick = null;
      });
      document.body.appendChild(t);
    }
    var q = quick.qc || {}, html, sub = "", cls = "", reload = false;
    switch (quick.phase) {
      case "saving": html = '<span class="qc-spinner"></span>Đang lưu annotation…'; break;
      case "sending": html = '<span class="qc-spinner"></span>Đang gửi yêu cầu QC…'; break;
      case "queued": html = '<span class="qc-spinner"></span>Đang chờ QC job #' + quick.job + "…"; break;
      case "running": html = '<span class="qc-spinner"></span>Đang QC job #' + quick.job + "…"; break;
      case "done":
        // A centred pop-up, then reload: the new [AUTO-QC] Issues show up in the reloaded workspace.
        t.remove();
        showDoneAndReload();
        return;
      case "skipped": html = "Không QC: " + esc(q.message || "job không chạy được"); cls = "qc-bad"; break;
      case "failed": html = "QC lỗi khi chạy: " + esc(q.message || ""); cls = "qc-bad"; break;
      default: html = "Không chạy được QC: " + esc(quick.msg || ""); cls = "qc-bad";
    }
    t.className = cls;
    t.innerHTML = '<div class="qc-t-text">' + html + (sub ? '<div class="qc-t-sub">' + sub + "</div>" : "") +
      (reload ? '<button type="button" class="qc-t-reload">Tải lại trang</button>' : "") +
      '</div><button type="button" class="qc-t-x" aria-label="Đóng">×</button>';
  }

  var picker = null; // { root, jobs, sel, refused, started, q, mine, me, timer, lastFocus }
  var FINISHED = { done: 1, failed: 1, skipped: 1 };

  function $p(sel) { return picker.root.querySelector(sel); }

  function openPicker() {
    if (picker) return;
    var root = document.createElement("div");
    root.id = "qc-run-modal";
    root.className = "qc-run-mask";
    root.innerHTML =
      '<div class="qc-run-dialog" role="dialog" aria-modal="true" aria-labelledby="qc-run-title">' +
        '<div class="qc-run-head"><h2 id="qc-run-title">' + ICON + 'Chạy QC Auto</h2>' +
          '<button type="button" class="qc-run-x" data-qc-run="close" aria-label="Đóng">×</button></div>' +
        '<div class="qc-run-intro">Tích chọn job cần kiểm tra rồi bấm <b>Tiến hành QC Auto</b>. Lỗi tìm được sẽ được ghi thành Issue [AUTO-QC] trong job.</div>' +
        '<div class="qc-run-tools">' +
          '<input type="search" id="qc-run-q" placeholder="Tìm theo số job, tên task, project…" aria-label="Tìm job">' +
          '<label id="qc-run-mine-wrap" hidden><input type="checkbox" id="qc-run-mine"> Chỉ job giao cho tôi</label>' +
        '</div>' +
        '<div class="qc-run-body" id="qc-run-body"><div class="qc-run-empty">Đang tải danh sách job…</div></div>' +
        '<div class="qc-run-foot"><span class="qc-run-msg" id="qc-run-msg" role="status"></span>' +
          '<button type="button" class="qc-run-btn" data-qc-run="close">Đóng</button>' +
          '<button type="button" class="qc-run-btn qc-primary" data-qc-run="go" disabled>' + ICON + '<span id="qc-run-go-label">Tiến hành QC Auto</span></button></div>' +
      '</div>';
    picker = { root: root, jobs: [], sel: {}, refused: {}, started: {}, q: "", mine: false, me: null,
               timer: null, lastFocus: document.activeElement };
    // CVAT has global keyboard shortcuts: keep typing inside the dialog away from them
    ["keydown", "keyup", "keypress"].forEach(function (ev) {
      root.addEventListener(ev, function (e) {
        if (ev === "keydown" && e.key === "Escape") closePicker();
        e.stopPropagation();
      });
    });
    root.addEventListener("mousedown", function (e) { if (e.target === root) closePicker(); });
    root.addEventListener("click", onPickerClick);
    root.addEventListener("change", onPickerChange);
    root.addEventListener("input", function (e) {
      if (e.target.id === "qc-run-q") { picker.q = e.target.value; renderJobs(); }
    });
    document.body.appendChild(root);
    $p("#qc-run-q").focus();
    loadJobs();
    picker.timer = setInterval(pollPicker, POLL_MS);
  }

  function closePicker() {
    if (!picker) return;
    clearInterval(picker.timer);
    picker.root.remove();
    var back = picker.lastFocus;
    picker = null;
    if (back && back.focus) { try { back.focus(); } catch (e) { /* element is gone */ } }
  }

  function loadJobs() {
    fetch("/qc-api/my-jobs", { credentials: "same-origin", cache: "no-store" })
      .then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (d) {
          if (!r.ok) throw new Error((d && typeof d.detail === "string" && d.detail) || ("HTTP " + r.status));
          return d;
        });
      })
      .then(function (d) {
        if (!picker) return;
        picker.jobs = d.jobs || [];
        picker.me = d.username;
        picker.more = d.more || 0;
        var hasMine = picker.jobs.some(function (j) { return j.assignee && j.assignee === picker.me; });
        $p("#qc-run-mine-wrap").hidden = !hasMine;
        var here = currentJobId(); // opened from a job's workspace: that job is ticked already
        picker.jobs.forEach(function (j) { if (j.id === here && !j.blocked && !busy(j)) picker.sel[j.id] = true; });
        renderJobs();
      })
      .catch(function (err) {
        if (!picker) return;
        $p("#qc-run-body").innerHTML = '<div class="qc-run-empty">Không tải được danh sách job: ' + esc(err.message) + "</div>";
      });
  }

  function busy(j) { var st = j.qc && j.qc.status; return st === "queued" || st === "running"; }
  function selectable(j) { return !j.blocked && !busy(j); }

  function shownJobs() {
    var q = picker.q.trim().toLowerCase();
    var found = picker.jobs.filter(function (j) {
      if (picker.mine && j.assignee !== picker.me) return false;
      if (!q) return true;
      return ("#" + j.id + " " + (j.task || "") + " " + (j.project || "") + " " + (j.assignee || "")).toLowerCase().indexOf(q) >= 0;
    });
    // "93" or "#93": the job with exactly that id comes first, then the jobs that only contain it (#293, #393)
    var m = /^#?(\d+)$/.exec(q);
    if (m) {
      var id = Number(m[1]);
      found.sort(function (a, b) { return (b.id === id) - (a.id === id); });
    }
    return found;
  }

  function statusHtml(j) {
    if (picker.refused[j.id]) return '<span class="qc-bad">✖ ' + esc(picker.refused[j.id]) + "</span>";
    var qc = j.qc, st = qc && qc.status;
    if (st === "queued") return '<span class="qc-wait">⏳ Đang chờ tới lượt</span>';
    if (st === "running") return '<span class="qc-wait"><span class="qc-spinner"></span>Đang kiểm tra…</span>';
    if (st === "failed") return '<span class="qc-bad" title="' + esc(qc.message || "") + '">✖ QC gặp lỗi khi chạy</span>';
    if (st === "skipped") return '<span class="qc-mute">– Bỏ qua: ' + esc(qc.message || "") + "</span>";
    if (st === "done") {
      var e = qc.errors || 0, w = qc.warnings || 0;
      var when = qc.finished ? new Date(qc.finished).toLocaleString() : "";
      var head = e ? '<span class="qc-bad">✖ ' + e + " error" + (w ? ", " + w + " warning" : "") + "</span>"
                   : '<span class="qc-ok">✔ Không có error' + (w ? ", " + w + " warning" : "") + "</span>";
      var extra = [qc.action === "rejected" ? "job bị trả về" : "", when].filter(Boolean).join(" · ");
      return head + (extra ? '<div class="qc-run-sub">' + esc(extra) + "</div>" : "");
    }
    return '<span class="qc-mute">Chưa QC</span>';
  }

  function renderJobs() {
    var body = $p("#qc-run-body");
    var jobs = shownJobs();
    if (!picker.jobs.length) {
      body.innerHTML = '<div class="qc-run-empty">Không có job nào để QC. Danh sách này gồm các job bạn thấy ở trang Jobs của CVAT.</div>';
    } else if (!jobs.length) {
      body.innerHTML = '<div class="qc-run-empty">Không có job nào khớp với bộ lọc.</div>';
    } else {
      var rows = jobs.map(function (j) {
        var can = selectable(j), on = !!picker.sel[j.id] && can;
        var where = esc(j.task || ("Task #" + j.task_id)) +
          (j.project ? '<div class="qc-run-sub">' + esc(j.project) + "</div>" : "");
        return '<tr data-job="' + j.id + '" class="' + (on ? "qc-sel" : "") + (j.blocked ? " qc-blocked" : "") + '"' +
          (j.blocked ? ' title="' + esc(j.blocked) + '"' : "") + ">" +
          '<td><input type="checkbox" data-job="' + j.id + '"' + (on ? " checked" : "") + (can ? "" : " disabled") +
            ' aria-label="Chọn job ' + j.id + '"></td>' +
          '<td><a href="/tasks/' + j.task_id + "/jobs/" + j.id + '" target="_blank" rel="noopener">#' + j.id + "</a>" +
            (j.assignee ? '<div class="qc-run-sub">' + esc(j.assignee) + "</div>" : "") + "</td>" +
          "<td>" + where + "</td>" +
          '<td><span class="qc-run-pill">' + esc(j.stage || "") + " · " + esc(j.state || "") + "</span></td>" +
          "<td>" + (j.frames != null ? j.frames : "") + "</td>" +
          '<td class="qc-run-st" data-st="' + j.id + '">' + statusHtml(j) + "</td></tr>";
      }).join("");
      var able = jobs.filter(selectable);
      var allOn = able.length > 0 && able.every(function (j) { return picker.sel[j.id]; });
      body.innerHTML = '<table><thead><tr>' +
        '<th><input type="checkbox" id="qc-run-all"' + (allOn ? " checked" : "") + (able.length ? "" : " disabled") + ' aria-label="Chọn tất cả job đang hiện"></th>' +
        "<th>Job</th><th>Task / Project</th><th>Trạng thái</th><th>Frame</th><th>QC Auto</th></tr></thead><tbody>" + rows + "</tbody></table>" +
        (picker.more ? '<div class="qc-run-empty" style="padding:12px">Còn ' + picker.more + " job cũ hơn không hiện ở đây.</div>" : "");
    }
    updateFoot();
  }

  function chosen() {
    return picker.jobs.filter(function (j) { return picker.sel[j.id] && selectable(j); }).map(function (j) { return j.id; });
  }

  function updateFoot(text, cls) {
    var n = chosen().length;
    var go = $p('[data-qc-run="go"]');
    go.disabled = !n || n > MAX_RUN || !!picker.sending;
    $p("#qc-run-go-label").textContent = "Tiến hành QC Auto" + (n ? " (" + n + ")" : "");
    var msg = $p("#qc-run-msg");
    if (text === undefined) {
      if (n > MAX_RUN) { text = "Mỗi lần chỉ chạy tối đa " + MAX_RUN + " job."; cls = "qc-bad"; }
      else if (picker.note) { text = picker.note.text; cls = picker.note.cls; }
      else text = n ? "Đã chọn " + n + " job." : "Chưa chọn job nào.";
    }
    msg.className = "qc-run-msg" + (cls ? " " + cls : "");
    msg.innerHTML = text;
  }

  function onPickerChange(e) {
    var t = e.target;
    if (t.id === "qc-run-mine") { picker.mine = t.checked; renderJobs(); return; }
    if (t.id === "qc-run-all") {
      shownJobs().filter(selectable).forEach(function (j) { if (t.checked) picker.sel[j.id] = true; else delete picker.sel[j.id]; });
      picker.note = null;
      renderJobs();
      return;
    }
    var id = t.getAttribute && t.getAttribute("data-job");
    if (id && t.type === "checkbox") {
      if (t.checked) picker.sel[id] = true; else delete picker.sel[id];
      picker.note = null;
      renderJobs();
    }
  }

  function onPickerClick(e) {
    var t = e.target;
    var act = t.closest && t.closest("[data-qc-run]");
    if (act) {
      var what = act.getAttribute("data-qc-run");
      if (what === "close") closePicker();
      else if (what === "go") startRuns();
      else if (what === "reload") location.reload();
      return;
    }
    // a click anywhere on a row ticks it (links and the checkbox itself behave normally)
    if (t.closest && !t.closest("a, input") && t.closest("tbody tr[data-job]")) {
      var box = t.closest("tr").querySelector("input[type=checkbox]");
      if (box && !box.disabled) { box.checked = !box.checked; onPickerChange({ target: box }); }
    }
  }

  function startRuns() {
    var ids = chosen();
    if (!ids.length || picker.sending) return;
    picker.sending = true;
    updateFoot("Đang gửi yêu cầu…");
    postJson("/qc-api/run", { jobs: ids }).then(function (d) {
      if (!picker) return;
      picker.sending = false;
      (d.queued || []).forEach(function (id) {
        picker.started[id] = true;
        delete picker.sel[id];
        delete picker.refused[id];
        var j = jobById(id);
        if (j) j.qc = { status: "queued", runs: j.qc && j.qc.runs };
      });
      (d.refused || []).forEach(function (r) { picker.refused[r.id] = r.reason; delete picker.sel[r.id]; });
      var queued = d.queued || [], refused = d.refused || [];
      if (!queued.length) {   // nothing started: keep the dialog open so the reasons stay visible
        picker.note = { text: refused.length + " job không chạy được (xem cột QC Auto).", cls: "qc-bad" };
        renderJobs();
        return;
      }
      // Close the dialog and show the run on the job cards right away (spinner), without
      // waiting for the next status poll; a small note follows the runs until they finish.
      queued.forEach(function (id) {
        var j = jobById(id);
        lastQc[id] = { status: "queued", runs: (j && j.qc && j.qc.runs) || (lastQc[id] && lastQc[id].runs) || 0 };
      });
      tracked = { ids: queued.map(Number), refused: refused };
      closePicker();
      paint(findCards());
      lastFetch = 0;
      showToast();
    }).catch(function (err) {
      if (!picker) return;
      picker.sending = false;
      updateFoot("Không chạy được: " + esc(err.message), "qc-bad");
    });
  }

  // ---------------------------------------------------------------- note after the dialog closed
  var tracked = null; // { ids: [job id], refused: [{id, reason}] } of the last "Tiến hành QC Auto"

  function showToast() {
    if (!tracked) return;
    var t = document.getElementById("qc-run-toast");
    if (!t) {
      t = document.createElement("div");
      t.id = "qc-run-toast";
      t.setAttribute("role", "status");
      t.addEventListener("click", function (e) {
        var b = e.target.closest && e.target.closest("button");
        if (!b) return;
        t.remove();
        tracked = null;
      });
      document.body.appendChild(t);
    }
    var states = tracked.ids.map(function (id) { return lastQc[id] && lastQc[id].status; });
    var left = states.filter(function (st) { return !FINISHED[st]; }).length;
    var refused = tracked.refused.length
      ? '<div class="qc-t-sub">Không chạy: ' + tracked.refused.map(function (r) { return "#" + r.id + " (" + esc(r.reason) + ")"; }).join(", ") + "</div>"
      : "";
    var html, cls;
    if (left) {
      html = '<span class="qc-spinner"></span>Đang QC ' + tracked.ids.length + " job" +
        (left < tracked.ids.length ? " (xong " + (tracked.ids.length - left) + "/" + tracked.ids.length + ")" : "") + "…";
      cls = tracked.refused.length ? "qc-bad" : "";
    } else {
      var bad = tracked.ids.filter(function (id) { var q = lastQc[id]; return q && (q.status === "failed" || (q.status === "done" && q.errors)); }).length;
      html = "Đã QC xong " + tracked.ids.length + " job" + (bad ? ", " + bad + " job có error hoặc lỗi khi chạy" : "") + ".";
      cls = bad ? "qc-bad" : "qc-ok";
    }
    t.className = cls;
    t.innerHTML = '<div class="qc-t-text">' + html + refused + '</div><button type="button" class="qc-t-x" aria-label="Đóng">×</button>';
  }

  function trackRuns() {
    if (!tracked) return;
    var missing = tracked.ids.filter(function (id) { return !lastQc[id] || !FINISHED[lastQc[id].status]; });
    if (!missing.length) { showToast(); return; }
    // jobs not on this page of cards still need their status
    fetchStatus(missing).then(function (data) {
      if (!data || !tracked) return;
      missing.forEach(function (id) { var q = (data.jobs || {})[id]; if (q) lastQc[id] = q; });
      showToast();
    });
  }

  function jobById(id) {
    for (var i = 0; i < picker.jobs.length; i++) if (picker.jobs[i].id === +id) return picker.jobs[i];
    return null;
  }

  // Follow the runs while the dialog is open: only the status cells are rewritten.
  function pollPicker() {
    if (!picker || !picker.jobs.length) return;
    var ids = picker.jobs.map(function (j) { return j.id; });
    fetchStatus(ids).then(function (data) {
      if (!picker || !data) return;
      var changed = false;
      picker.jobs.forEach(function (j) {
        var qc = (data.jobs || {})[j.id] || null;
        var before = selectable(j);
        if (JSON.stringify(qc) !== JSON.stringify(j.qc || null)) {
          j.qc = qc;
          var cell = picker.root.querySelector('[data-st="' + j.id + '"]');
          if (cell) cell.innerHTML = statusHtml(j);
          if (before !== selectable(j)) changed = true; // its checkbox must be (un)locked
        }
        lastQc[j.id] = qc || lastQc[j.id]; // the badges on the page follow too
      });
      var started = Object.keys(picker.started);
      if (started.length && started.every(function (id) { var j = jobById(id); return j && j.qc && FINISHED[j.qc.status]; })) {
        var bad = started.filter(function (id) { var q = jobById(id).qc; return q.status === "done" && q.errors; }).length;
        picker.note = {
          text: "Đã QC xong " + started.length + " job" + (bad ? ", " + bad + " job có error" : "") + ".",
          cls: bad ? "qc-bad" : "qc-ok",
        };
        picker.started = {};
        changed = true;
      }
      if (changed) renderJobs();
      paint(findCards());
    });
  }

  function tick() {
    debug.ticks++;
    debug.visibility = document.visibilityState;
    try { ensureMenu(); } catch (e) { debug.lastError = String(e && e.stack || e); }
    try { ensureFab(); } catch (e) { debug.lastError = String(e && e.stack || e); }
    try { ensureJobButton(); followQuick(); } catch (e) { debug.lastError = String(e && e.stack || e); }
    try { if (overlay && overlay.style.display !== "none") placeOverlay(); } catch (e) { debug.lastError = String(e && e.stack || e); }
    try { formatIssueComments(); } catch (e) { debug.lastError = String(e && e.stack || e); }
    var cards = findCards();
    if (!cards.length) {
      // no job card on screen (e.g. filtered list): still follow the runs started from the dialog
      if (tracked && Date.now() - lastFetch >= 1500) { lastFetch = Date.now(); trackRuns(); }
      return;
    }
    paint(cards);
    if (busySince && Date.now() - busySince < FETCH_TIMEOUT_MS + 1000) return;
    // hidden tab: keep polling, but slowly (the tab refreshes at once when shown again)
    var minGap = document.visibilityState === "visible" ? 1500 : 10000;
    if (Date.now() - lastFetch < minGap) return;
    busySince = lastFetch = Date.now();
    var ids = Array.from(new Set(cards.map(function (c) { return c.id; })));
    fetchStatus(ids).then(function (data) {
      busySince = 0;
      debug.fetches++;
      debug.lastData = data;
      if (!data) return; // QC service unreachable: keep what is shown
      if (data.now) clockOffset = Date.parse(data.now) - Date.now();
      autoMode = !!data.auto;
      var fresh = data.jobs || {};
      if (tracked) tracked.ids.forEach(function (id) { if (!fresh[id] && lastQc[id]) fresh[id] = lastQc[id]; });
      lastQc = fresh;
      paint(findCards());
      trackRuns();
    });
  }

  // React to CVAT re-rendering a card (e.g. state changed to completed) without waiting.
  var pending = null;
  new MutationObserver(function (mutations) {
    for (var i = 0; i < mutations.length; i++) {
      var t = mutations[i].target;
      if (t && t.closest && t.closest(".qc-badge, #qc-fab, #qc-run-modal, #qc-run-toast, #qc-job-btn, #qc-job-toast, #qc-job-done")) continue; // our own changes
      if (pending) return;
      pending = setTimeout(function () { pending = null; tick(); }, 300);
      return;
    }
  }).observe(document.body, { childList: true, subtree: true, characterData: true });

  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "visible") { lastFetch = 0; tick(); }
  });
  setInterval(tick, POLL_MS);
  // Opened from a job's workspace, or a reload with the QC page open: start loading the QC page at
  // once (hidden until CVAT's header is there), not after the first tick.
  var startTarget = pendingTarget();
  if (startTarget !== null && !inJobWorkspace()) openQc(startTarget);
  setTimeout(tick, 800);
})();
