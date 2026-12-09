"use strict";
const $ = id => document.getElementById(id);
const node = (tag, cls, text) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined && text !== null) el.textContent = text;
  return el;
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  svg.setAttribute("aria-hidden", "true");
  return svg;
}
function button(label, click, cls, glyph) {
  const b = node("button", cls);
  b.type = "button";
  if (glyph) b.append(icon(glyph));
  b.append(document.createTextNode(label));
  b.addEventListener("click", click);
  return b;
}
function storageGet(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; }
  catch { return fallback; }
}
function storageSet(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); }
  catch { /* History remains usable in memory when browser storage is unavailable. */ }
}
const historyKey = "super-ui-history-v1";
const filterKeys = ["publisher", "edition", "kind", "from_date", "to_date", "size"];
const emptyFilters = () => ({publisher:"",edition:"",kind:"",from_date:"",to_date:"",size:"auto"});
const sessions = storageGet(historyKey, []);
let current = null;
let filters = emptyFilters();
let metadata = null;
let pending = null;
let toastTimer = null;
let timer = null;

function setTheme(theme) {
  const dark = theme === "dark";
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("lightTheme").setAttribute("aria-pressed", String(!dark));
  $("darkTheme").setAttribute("aria-pressed", String(dark));
  storageSet("super-theme", dark ? "dark" : "light");
}
setTheme(storageGet("super-theme", matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("lightTheme").onclick = () => setTheme("light");
$("darkTheme").onclick = () => setTheme("dark");
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $("toast").hidden = true, 3500);
}
function pretty(value) {
  return String(value || "").replace(/[-_]/g," ").replace(/\b\w/g, c => c.toUpperCase());
}
function fmt(value) { return Number.isFinite(value) ? new Intl.NumberFormat().format(value) : "—"; }
function day(value) {
  if (!value) return "—";
  const d = new Date(value + "T00:00:00");
  return Number.isNaN(+d) ? value : d.toLocaleDateString("en-GB", {day:"numeric",month:"short",year:"numeric"});
}
async function api(path, data) {
  const options = data === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)};
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Request failed.");
  return result;
}
function catalogOptions() {
  const all = metadata?.catalog || [];
  const fill = (el, values, label) => {
    const previous = el.value;
    el.replaceChildren(new Option(label,""));
    for (const value of [...new Set(values)].sort()) el.add(new Option(el.id === "publisher" ? pretty(value) : value, value));
    if ([...el.options].some(option => option.value === previous)) el.value = previous;
  };
  fill($("publisher"), all.map(row => row.publisher), "All publishers");
  fill($("edition"), all.filter(row => !$("publisher").value || row.publisher === $("publisher").value).map(row=>row.edition), "All editions");
}
async function loadArchive() {
  $("connectionLabel").textContent = "Checking archive…";
  try {
    metadata = await api("/api/archive");
    $("connectionDot").className = "connection-dot online";
    $("connectionLabel").textContent = "Archive connected";
    $("modelLabel").textContent = metadata.model + " · " + metadata.version;
    $("archiveDate").textContent = metadata.latest ? day(metadata.earliest) + " – " + day(metadata.latest) : "No indexed dates";
    $("articlesCount").textContent = fmt(metadata.articles);
    $("publishersCount").textContent = fmt(new Set(metadata.catalog.map(row => row.publisher)).size);
    $("issuesCount").textContent = fmt(metadata.issues);
    catalogOptions();
  } catch (error) {
    $("connectionDot").className = "connection-dot offline";
    $("connectionLabel").textContent = "Archive unavailable";
    $("archiveDate").textContent = error.message;
    $("modelLabel").textContent = "Check your archive index";
  }
}
$("refreshArchive").onclick = loadArchive;
$("publisher").onchange = catalogOptions;
$("filterButton").onclick = () => {
  $("publisher").value = filters.publisher;
  catalogOptions();
  for (const key of filterKeys) $(key).value = filters[key];
  $("filterError").textContent = "";
  $("filterDialog").showModal();
};
$("filterForm").onsubmit = event => {
  event.preventDefault();
  const next = Object.fromEntries(filterKeys.map(k => [k,$(k).value]));
  if (next.from_date && next.to_date && next.from_date > next.to_date) {
    $("filterError").textContent = "The start date must precede the end date.";
    return;
  }
  filters = next;
  showFilters();
  $("filterDialog").close();
  $("question").focus();
};
$("resetFilters").onclick = () => {
  filters = emptyFilters();
  for (const key of filterKeys) $(key).value = filters[key];
  catalogOptions();
  showFilters();
  $("filterError").textContent = "";
};
function showFilters() {
  const selected = filterKeys.filter(k => filters[k] && filters[k] !== "auto");
  $("filterCount").hidden = selected.length === 0;
  $("filterCount").textContent = selected.length;
  $("activeFilters").replaceChildren(...selected.map(k =>
    button((k === "from_date" ? "From " : k === "to_date" ? "To " : "") + (k === "publisher" ? pretty(filters[k]) : filters[k]) + " ×", () => {
      filters[k] = emptyFilters()[k]; showFilters();
    }, "filter-chip")));
  $("activeFilters").hidden = !selected.length;
}
$("archiveButton").onclick = () => {
  const list = $("archiveList");
  list.replaceChildren();
  $("archiveDescription").textContent = metadata ? fmt(metadata.articles) + " articles · " + fmt(metadata.chunks) + " indexed chunks" : "Archive metadata is unavailable.";
  for (const row of metadata?.catalog || []) {
    const item = node("article");
    item.append(node("strong", "", pretty(row.publisher) + " · " + row.edition),
      node("p", "", pretty(row.kind) + " · " + day(row.earliest) + " – " + day(row.latest)),
      button("Use this edition", () => {
        filters.publisher = row.publisher; filters.edition = row.edition; filters.kind = row.kind;
        showFilters();
        $("archiveDialog").close();
        $("question").focus();
      }));
    list.append(item);
  }
  $("archiveDialog").showModal();
};
document.querySelectorAll("[data-close]").forEach(b => b.onclick = () => $(b.dataset.close).close());
$("toggleNav").onclick = () => $("sidebar").classList.toggle("open");
$("closeNav").onclick = () => $("sidebar").classList.remove("open");
function save() {
  storageSet(historyKey, sessions.slice(0, 20));
}
function renderHistory() {
  const nav = $("history");
  nav.replaceChildren();
  for (const session of sessions) {
    const b = button("", () => {
      current = session;
      filters = {...emptyFilters(), ...session.turns.at(-1)?.query};
      filters = Object.fromEntries(filterKeys.map(key=>[key,filters[key]]));
      $("language").value = session.turns.at(-1)?.query.language || "auto";
      $("mode").value = session.turns.at(-1)?.query.mode || "auto";
      showFilters(); render(); $("sidebar").classList.remove("open");
    }, current === session ? "current" : "", "chat");
    b.append(node("span","",session.title));
    b.title = session.title;
    nav.append(b);
  }
  if (!sessions.length) nav.append(node("p","history-empty","Your conversations will appear here."));
}
function newChat() {
  current = null;
  filters = emptyFilters();
  $("language").value = "auto"; $("mode").value = "auto";
  $("question").value = "";
  $("sidebar").classList.remove("open");
  showFilters(); render(); $("question").focus();
}
$("newChat").onclick = newChat;
$("clearHistory").onclick = () => {
  if (pending) return toast("Wait for the current request to finish.");
  if (sessions.length && confirm("Clear all saved conversations in this browser?")) {
    sessions.splice(0); save(); newChat();
  }
};
document.addEventListener("keydown", e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); newChat(); }
  if (e.key === "Escape") $("sidebar").classList.remove("open");
});
document.querySelectorAll("[data-question]").forEach(b => b.onclick = () => {
  $("question").value = b.dataset.question;
  $("mode").value = b.dataset.mode || "auto";
  $("question").focus();
});
function sourceLabel(e) {
  return [pretty(e.publisher), e.edition, e.issue_date ? day(e.issue_date) : "", e.pages?.length ? "PDF p. " + e.pages.join(", ") : ""].filter(Boolean).join(" · ");
}
function safeLink(url) {
  try { const link = new URL(url); return ["https:", "http:"].includes(link.protocol) ? link.href : null; }
  catch { return null; }
}
function sourceCard(e, n) {
  const details = node("details","source-card");
  const summary = node("summary");
  const title = node("span","source-title", e.headline || pretty(e.publisher) || "Newspaper evidence");
  title.append(node("small","",sourceLabel(e)));
  summary.append(node("span","source-number", n), title);
  details.append(summary);
  const body = node("div","source-body");
  body.append(node("blockquote","", e.quote || "No evidence excerpt supplied."));
  const url = safeLink(e.source_url);
  if (url) {
    const a = node("a","","Open source website");
    a.href=url; a.target="_blank"; a.rel="noopener noreferrer"; a.append(icon("ext")); body.append(a);
  }
  details.append(body);
  return details;
}
function claimsInto(parent, claims) {
  const sources = new Map();
  const cards = [];
  for (const c of claims || []) {
    const p = node("p","claim", c.text + " ");
    const seen = new Set();
    for (const e of c.evidence || []) {
      const key = JSON.stringify([e.publisher,e.issue_date,e.edition,e.chunk_id,e.quote]);
      if (!sources.has(key)) {
        const n = sources.size + 1;
        const card = sourceCard(e,n);
        sources.set(key,{n,card});
        cards.push(card);
      }
      const entry = sources.get(key);
      if (!seen.has(entry.n)) {
        seen.add(entry.n);
        p.append(button("[" + entry.n + "]", () => {
          entry.card.open = true;
          entry.card.scrollIntoView({behavior:"smooth",block:"nearest"});
        },"cite-btn"));
      }
    }
    parent.append(p);
  }
  if (cards.length) {
    const heading = node("div","source-heading");
    heading.append(icon("book"),document.createTextNode("Source evidence · " + cards.length));
    parent.append(heading,...cards);
  }
}
function setPending(value) {
  pending = value;
  $("send").disabled = !!pending;
}
function renderResult(parent, output, turn) {
  if (output.message) parent.append(node("p","answer-text",output.message));
  if (output.type === "answer") {
    claimsInto(parent,output.claims);
  } else {
    const pg = output.pagination;
    parent.append(node("p","answer-text",fmt(pg.total_articles) + " matching articles in the indexed archive."));
    if (output.counts?.length) {
      const table = node("div","count-table");
      for (const row of output.counts) {
        const line = node("div");
        line.append(node("span","",pretty(row.name)),node("strong","",fmt(row.articles)));
        table.append(line);
      }
      parent.append(table);
    }
    if (output.unresolved) parent.append(node("div","notice",output.unresolved + " articles have unresolved relevance classification."));
    for (const article of output.articles || []) {
      const card = node("article","article-card");
      const relation = article.relation === "other_edition_mention" ? " · Mention in another edition" : article.relation === "topic_literal_unverified" ? " · Text match, unverified relevance" : "";
      card.append(node("div","article-meta",sourceLabel(article) + relation),
        node("h3","", article.number + ". " + (article.headline || "Article")));
      if (article.claims?.length) claimsInto(card,article.claims);
      if (article.original_excerpt) {
        card.append(node("div","original-label","ORIGINAL EXTRACT · SUMMARY UNCONFIRMED"),
          node("div","raw-text",article.original_excerpt.text));
      }
      if (article.chunks?.length) {
        const original = node("details","source-card");
        const summary = node("summary","","Read original newspaper text");
        const body = node("div","source-body");
        for (const chunk of article.chunks) {
          if (chunk.subheading) body.append(node("strong","",chunk.subheading));
          body.append(node("p","raw-text",chunk.text));
        }
        original.append(summary,body); card.append(original);
      } else if (!article.claims?.length && !article.original_excerpt) {
        card.append(node("p","notice","Use Original article text to view this report."));
      }
      if (article.summary_status === "partial") card.append(node("div","notice","Some details could not be confirmed."));
      parent.append(card);
    }
    const paging = node("div","pagination");
    const prev = button("← Previous",()=>changePage(turn,pg.page-1,output.detail));
    const next = button("Next →",()=>changePage(turn,pg.page+1,output.detail));
    prev.disabled = !pg.has_previous || !!pending; next.disabled = !pg.has_next || !!pending;
    const detail = node("select");
    detail.setAttribute("aria-label","Article display style");
    for (const [val,label] of [["small","Brief"],["medium","Standard"],["large","Detailed"],["extra-large","Original article text"]]) detail.add(new Option(label,val));
    detail.value = output.detail; detail.disabled = !!pending;
    detail.onchange = () => changePage(turn,pg.page,detail.value);
    paging.append(prev,node("span","",`Page ${pg.page} of ${pg.pages}`),next,detail);
    parent.append(paging);
  }
  if (output.note) parent.append(node("div","notice",output.note));
  const coverage = output.coverage || {};
  if (coverage.latest_publication_date) parent.append(node("p","article-meta","Indexed dates: " + day(coverage.earliest_publication_date) + " – " + day(coverage.latest_publication_date)));
  const actions = node("div","response-actions");
  const copy = button("Copy answer",async()=>{
    const text = copyText(output);
    try { await navigator.clipboard.writeText(text); toast("Answer copied."); }
    catch { toast("Clipboard unavailable. Select the answer text to copy."); }
  },"","copy");
  const retry = button("Ask again",()=>submit(turn.query),"","refresh");
  retry.disabled = !!pending;
  actions.append(copy,retry);
  parent.append(actions);
}
function copyText(r) {
  if (r.type === "answer") return [r.message,...(r.claims || []).map(c =>
    c.text + "\n" + [...new Set((c.evidence || []).map(sourceLabel))].join("\n")),r.note].filter(Boolean).join("\n\n");
  return (r.articles || []).map(a=>[a.headline,sourceLabel(a),...(a.claims || []).map(c=>c.text),a.original_excerpt?.text,...(a.chunks || []).map(c=>c.text)].filter(Boolean).join("\n")).join("\n\n");
}
function render(scroll=true) {
  renderHistory();
  const hasTurns = !!current?.turns.length;
  $("welcome").hidden = hasTurns;
  const msg = $("messages");
  msg.replaceChildren();
  for (const t of current?.turns || []) {
    const article = node("article","turn");
    const question = node("div","question-block");
    question.append(node("div","question-bubble",t.query.question));
    const response = node("div","response");
    const avatar = node("span","assistant-avatar"); avatar.append(icon("logo"));
    const content = node("div","response-main");
    const head = node("div","response-head");
    head.append(node("strong","","SUPER"));
    if (t.output) head.append(node("small","",t.output.model + " · " + t.output.elapsed + "s"));
    content.append(head);
    if (t.output) renderResult(content,t.output,t);
    if (t.error) {
      content.append(node("div","notice error",t.error));
      const retry = button("Retry question", () => submit(t.query), "subtle-btn");
      retry.disabled = !!pending;content.append(retry);
    }
    if (pending?.turn === t) {
      const progress = node("div","loading");
      progress.append(node("span","spinner"),node("span","loading-text","Searching the archive…"));
      content.append(progress);
    } else if (!t.output && !t.error) {
      content.append(node("div","notice","This question was interrupted. Ask it again to continue."),
        button("Ask again",()=>submit(t.query),"subtle-btn"));
    }
    response.append(avatar,content); article.append(question,response); msg.append(article);
  }
  if (scroll) requestAnimationFrame(() => $("content").scrollTop = $("content").scrollHeight);
}
function begin(turn) {
  setPending({turn,start:Date.now()});
  render();
  clearInterval(timer);
  timer = setInterval(()=>{
    const text = document.querySelector(".loading-text");
    if (text && pending) text.textContent = "Searching the archive… " + Math.floor((Date.now()-pending.start)/1000) + "s";
  },1000);
}
function finish() {
  clearInterval(timer); setPending(null); save(); render(false);
}
async function submit(query) {
  if (pending) return toast("A question is already being processed.");
  if (!query.question.trim()) return;
  if (!current) {
    current = {id:crypto.randomUUID(), title:query.question.slice(0,70), turns:[]};
    sessions.unshift(current); if (sessions.length > 20) sessions.pop();
  }
  const turn = {query};
  current.turns.push(turn);
  $("question").value="";
  begin(turn);
  try { turn.output = await api("/api/ask",query); }
  catch(error) { turn.error = error.message; }
  finally { finish(); }
}
async function changePage(turn,page,size) {
  if (pending) return;
  const token = turn.output.token;
  if (!token) return toast("Ask this question again to open more articles.");
  delete turn.error;
  begin(turn);
  try { turn.output = await api("/api/page",{token,page,size}); }
  catch(error) { turn.error = error.message; }
  finally { finish(); }
}
$("askForm").onsubmit = event => {
  event.preventDefault();
  if (!$("question").value.trim()) return;
  submit({...filters,question:$("question").value.trim(),language:$("language").value,mode:$("mode").value});
};
$("question").addEventListener("keydown",event=>{
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!pending) $("askForm").requestSubmit();
  }
});
renderHistory(); showFilters(); loadArchive();
