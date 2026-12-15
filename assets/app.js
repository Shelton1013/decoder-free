document.addEventListener("DOMContentLoaded", () => {
  // 1. Theme toggle
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("df-report-theme");
  if (savedTheme === "dark") {
    root.setAttribute("data-theme", "dark");
  }
  const themeBtns = document.querySelectorAll(".theme-btn");
  const syncThemeLabel = () => {
    const isDark = root.getAttribute("data-theme") === "dark";
    themeBtns.forEach((b) => (b.textContent = isDark ? "☀ 浅色" : "☾ 暗色"));
  };
  syncThemeLabel();
  themeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      if (next === "dark") root.setAttribute("data-theme", "dark");
      else root.removeAttribute("data-theme");
      localStorage.setItem("df-report-theme", next);
      syncThemeLabel();
    });
  });

  // 2. Mobile drawer
  const sidebar = document.querySelector(".sidebar");
  const menuBtn = document.querySelector(".menu-btn");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
    document.querySelectorAll(".toc-link").forEach((a) => {
      a.addEventListener("click", () => sidebar.classList.remove("open"));
    });
  }

  // 3. Reading progress bar + active TOC highlight
  const progressBar = document.getElementById("progress-bar");
  const sections = Array.from(document.querySelectorAll("section[id], div[id].anchor-target"));
  const tocLinks = Array.from(document.querySelectorAll(".toc-link"));

  const onScroll = () => {
    const doc = document.documentElement;
    const scrollTop = window.scrollY || doc.scrollTop;
    const scrollHeight = doc.scrollHeight - doc.clientHeight;
    if (progressBar && scrollHeight > 0) {
      progressBar.style.width = `${Math.min(100, (scrollTop / scrollHeight) * 100)}%`;
    }

    let currentId = "";
    for (const sec of sections) {
      const rect = sec.getBoundingClientRect();
      if (rect.top <= 130) currentId = sec.id;
    }
    tocLinks.forEach((link) => {
      const target = link.getAttribute("href")?.replace("#", "");
      link.classList.toggle("active", target === currentId);
    });
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // 4. Copy buttons for code blocks
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const pre = btn.closest(".code-wrap")?.querySelector("pre");
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.innerText);
        const old = btn.textContent;
        btn.textContent = "✓ 已复制";
        setTimeout(() => (btn.textContent = old), 1400);
      } catch (_) {
        btn.textContent = "复制失败";
      }
    });
  });

  // 5. Lightbox for clicking any image
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-cap");
  if (lb && lbImg) {
    document.querySelectorAll("figure.fig-card img").forEach((img) => {
      img.addEventListener("click", () => {
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        const cap = img.closest("figure")?.querySelector("figcaption")?.innerText || img.alt || "";
        if (lbCap) lbCap.textContent = cap;
        lb.classList.add("open");
      });
    });
    lb.addEventListener("click", () => lb.classList.remove("open"));
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") lb.classList.remove("open");
    });
  }
});
