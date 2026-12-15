document.addEventListener("DOMContentLoaded", () => {
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("df-report-theme");
  if (savedTheme === "dark") root.setAttribute("data-theme", "dark");

  const themeBtns = document.querySelectorAll(".theme-btn");
  const syncTheme = () => {
    const dark = root.getAttribute("data-theme") === "dark";
    themeBtns.forEach((b) => (b.textContent = dark ? "☀ 浅色" : "☾ 暗色"));
  };
  syncTheme();
  themeBtns.forEach((b) =>
    b.addEventListener("click", () => {
      const dark = root.getAttribute("data-theme") === "dark";
      if (dark) root.removeAttribute("data-theme");
      else root.setAttribute("data-theme", "dark");
      localStorage.setItem("df-report-theme", dark ? "light" : "dark");
      syncTheme();
    })
  );

  // Mobile sidebar
  const sidebar = document.querySelector(".sidebar");
  const menuBtn = document.querySelector(".menu-btn");
  if (menuBtn && sidebar) {
    menuBtn.addEventListener("click", () => sidebar.classList.toggle("open"));
    document.querySelectorAll(".toc-link").forEach((a) =>
      a.addEventListener("click", () => sidebar.classList.remove("open"))
    );
  }

  // Scroll spy & progress bar
  const slides = Array.from(document.querySelectorAll("section.slide"));
  const tocLinks = Array.from(document.querySelectorAll(".toc-link"));
  const progressBar = document.getElementById("progress-bar");

  const onScroll = () => {
    if (document.body.classList.contains("slide-mode")) return;
    const doc = document.documentElement;
    const top = window.scrollY || doc.scrollTop;
    const max = doc.scrollHeight - doc.clientHeight;
    if (progressBar && max > 0) progressBar.style.width = `${Math.min(100, (top / max) * 100)}%`;

    let curr = slides[0]?.id || "";
    for (const s of slides) {
      if (s.getBoundingClientRect().top <= 130) curr = s.id;
    }
    tocLinks.forEach((l) => l.classList.toggle("active", l.getAttribute("href") === `#${curr}`));
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // Slide Presentation Mode
  let currentIdx = 0;
  const counterEl = document.getElementById("slide-counter");
  const titleEl = document.getElementById("slide-title-hud");
  const containerEl = document.querySelector(".container");

  const showSlide = (idx) => {
    currentIdx = Math.max(0, Math.min(slides.length - 1, idx));
    slides.forEach((s, i) => s.classList.toggle("active-slide", i === currentIdx));
    if (counterEl) counterEl.textContent = `${currentIdx + 1} / ${slides.length}`;
    const h = slides[currentIdx]?.querySelector("h2, h1")?.innerText || "";
    if (titleEl) titleEl.textContent = h.slice(0, 48);
    if (containerEl) containerEl.scrollTop = 0;
  };

  const toggleSlideMode = (forceState) => {
    const enter = typeof forceState === "boolean" ? forceState : !document.body.classList.contains("slide-mode");
    if (enter) {
      // start from currently visible slide
      let visibleIdx = 0;
      slides.forEach((s, i) => {
        if (s.getBoundingClientRect().top <= 160) visibleIdx = i;
      });
      document.body.classList.add("slide-mode");
      showSlide(visibleIdx);
    } else {
      document.body.classList.remove("slide-mode");
      slides[currentIdx]?.scrollIntoView({ behavior: "instant" });
      onScroll();
    }
  };

  document.querySelectorAll(".slide-toggle-btn").forEach((btn) =>
    btn.addEventListener("click", () => toggleSlideMode())
  );
  document.getElementById("prev-slide")?.addEventListener("click", () => showSlide(currentIdx - 1));
  document.getElementById("next-slide")?.addEventListener("click", () => showSlide(currentIdx + 1));
  document.getElementById("exit-slide")?.addEventListener("click", () => toggleSlideMode(false));

  document.addEventListener("keydown", (e) => {
    const lb = document.getElementById("lightbox");
    if (lb?.classList.contains("open")) {
      if (e.key === "Escape") lb.classList.remove("open");
      return;
    }
    if (e.key === "p" || e.key === "P") {
      if (e.target.tagName !== "INPUT" && e.target.tagName !== "TEXTAREA") toggleSlideMode();
      return;
    }
    if (!document.body.classList.contains("slide-mode")) return;
    if (e.key === "ArrowRight" || e.key === "PageDown" || e.key === " ") {
      e.preventDefault();
      showSlide(currentIdx + 1);
    } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
      e.preventDefault();
      showSlide(currentIdx - 1);
    } else if (e.key === "Escape") {
      toggleSlideMode(false);
    }
  });

  // Lightbox
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lightbox-img");
  const lbCap = document.getElementById("lightbox-cap");
  if (lb && lbImg) {
    document.querySelectorAll("figure.fig img").forEach((img) => {
      img.addEventListener("click", () => {
        lbImg.src = img.src;
        lbImg.alt = img.alt;
        if (lbCap) lbCap.textContent = img.closest("figure")?.querySelector("figcaption")?.innerText || "";
        lb.classList.add("open");
      });
    });
    lb.addEventListener("click", () => lb.classList.remove("open"));
  }
});
