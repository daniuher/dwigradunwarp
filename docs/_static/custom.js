(function () {
  var REPO_URL = "https://github.com/daniuher/dwigradunwarp";
  var LABEL = "GitHub repository";
  var GITHUB_SVG =
    '<svg viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">' +
    '<path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 ' +
    '0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53' +
    '.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 ' +
    '0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 ' +
    '2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 ' +
    '3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>' +
    "</svg>";

  function createGitHubLink(extraClass) {
    var wrapper = document.createElement("div");
    wrapper.className = "github-link-container " + extraClass;

    var link = document.createElement("a");
    link.className = "muted-link";
    link.href = REPO_URL;
    link.title = LABEL;
    link.setAttribute("aria-label", LABEL);
    link.innerHTML = GITHUB_SVG;

    var hiddenText = document.createElement("span");
    hiddenText.className = "visually-hidden";
    hiddenText.textContent = LABEL;
    link.appendChild(hiddenText);

    wrapper.appendChild(link);
    return wrapper;
  }

  function insertInto(containerSelector, extraClass) {
    var container = document.querySelector(containerSelector);
    if (!container || container.querySelector("." + extraClass)) {
      return;
    }
    var toggle = container.querySelector(".theme-toggle-container");
    var node = createGitHubLink(extraClass);
    if (toggle) {
      container.insertBefore(node, toggle);
    } else {
      container.appendChild(node);
    }
  }

  function init() {
    insertInto(".content-icon-container", "github-link-content");
    insertInto(".mobile-header .header-right", "github-link-header");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
