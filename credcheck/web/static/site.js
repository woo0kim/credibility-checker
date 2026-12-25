"use strict";
// Shows one finding at a time. Without this script every finding is simply listed on the page.
const inspector = document.getElementById("inspector");
if (inspector) {
  document.documentElement.classList.add("js");
  const links = [...inspector.querySelectorAll(".findings a")];
  const articles = [...inspector.querySelectorAll(".details article")];
  const pane = inspector.querySelector(".details");

  const open = (id, chosen) => {
    const article = articles.find((a) => a.id === id);
    if (!article) return;
    articles.forEach((a) => a.classList.toggle("open", a === article));
    links.forEach((a) => {
      const current = a.hash === "#" + id;
      if (current) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
      if (current && a.closest("details")) a.closest("details").open = true;
    });
    inspector.classList.toggle("showing", chosen);
    pane.scrollTop = 0;
    if (chosen && matchMedia("(max-width: 820px)").matches) inspector.scrollIntoView();
  };

  inspector.addEventListener("click", (event) => {
    const link = event.target.closest("a");
    if (!link || event.metaKey || event.ctrlKey || event.shiftKey) return;
    if (link.classList.contains("back")) {
      event.preventDefault();
      inspector.classList.remove("showing");
      inspector.scrollIntoView();
      inspector.querySelector(".findings a[aria-current]")?.focus();
    } else if (links.includes(link)) {
      event.preventDefault();
      history.replaceState(null, "", link.hash);
      open(link.hash.slice(1), true);
      articles.find((a) => a.classList.contains("open"))?.focus({ preventScroll: true });
    }
  });
  inspector.querySelector(".findings").addEventListener("keydown", (event) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    const at = links.indexOf(document.activeElement);
    if (!step || at < 0) return;
    event.preventDefault();
    const next = links.filter((a) => a.offsetParent).at((links.filter((a) => a.offsetParent).indexOf(links[at]) + step) % links.length);
    if (next) { next.focus(); open(next.hash.slice(1), false); }
  });
  const asked = location.hash.slice(1);
  const known = articles.some((a) => a.id === asked);
  open(known ? asked : articles[0].id, known);
  addEventListener("hashchange", () => open(location.hash.slice(1), true));
}

// Follows a running check and shows the report when it's ready.
const progress = document.getElementById("progress");
if (progress) {
  const stage = document.getElementById("stage");
  const look = async () => {
    try {
      const answer = await fetch("/api/r/" + progress.dataset.id);
      if (answer.status === 404 || answer.status === 410) return location.reload();
      const now = await answer.json();
      if (now.status === "done" || now.status === "failed") return location.reload();
      if (stage.textContent !== now.stage) stage.textContent = now.stage;
    } catch { /* offline for a moment, keep trying */ }
    setTimeout(look, document.hidden ? 10000 : 2500);
  };
  setTimeout(look, 1500);
}
