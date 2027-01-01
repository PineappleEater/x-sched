/* A message at the top of the page that goes away by itself. */
let leaving = 0;

export function toast(text, failed = false) {
  document.querySelector(".toast")?.remove();
  clearTimeout(leaving);
  const box = document.createElement("div");
  box.className = "toast" + (failed ? " failed" : "");
  box.setAttribute("role", "status");
  box.textContent = text;
  document.body.append(box);
  leaving = setTimeout(() => {
    box.classList.add("fade");
    setTimeout(() => box.remove(), 350);
  }, 5000);
}
