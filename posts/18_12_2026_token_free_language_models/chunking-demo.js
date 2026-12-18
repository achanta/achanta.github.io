/* Chunking demo for "Token-Free Language Models".
 *
 * Splits the text into fixed-size chunks of N characters and, separately, into
 * word chunks that end after each run of spaces. Each chunk is drawn as a
 * coloured chip, with spaces shown as an open box.
 */
(function () {
  "use strict";
  var root = document.currentScript && document.currentScript.previousElementSibling;
  if (!root) return;

  var CHIP = ["#dbe8ff", "#ffe3c7", "#d8f3dc", "#f6d9f2"];
  var TEXT = "the cat sat on the mat because the cat was tired of the cat next door";

  if (!document.getElementById("cd-style")) {
    var st = document.createElement("style");
    st.id = "cd-style";
    st.textContent =
      ".cd{border:1px solid #ddd;border-radius:6px;padding:12px 14px;background:#fcfcfc;font-size:0.9em;line-height:1.4}" +
      ".cd-head{display:block;margin:14px 0 4px;color:#666}.cd-head:first-child{margin-top:0}" +
      ".cd input[type=text]{display:block;width:100%;box-sizing:border-box;margin-top:4px;font:inherit;" +
      "padding:6px 8px;border:1px solid #bbb;border-radius:4px;background:#fff;color:inherit}" +
      ".cd input[type=range]{vertical-align:middle;width:170px;margin-left:8px}" +
      ".cd-row{line-height:2}" +
      ".cd-chip{display:inline-block;font-family:\"SF Mono\",Menlo,Consolas,monospace;font-size:0.95em;" +
      "line-height:1.5;padding:1px 6px;margin:2px 1px;border-radius:4px;white-space:pre}" +
      ".cd-stats{font-size:0.85em;color:#666;margin:12px 0 0}";
    document.head.appendChild(st);
  }

  root.className = "cd";
  root.innerHTML =
    '<label class="cd-head">Text<input type="text" class="cd-text" spellcheck="false"></label>' +
    '<label class="cd-head">Fixed chunk size: <b class="cd-nval"></b> characters' +
    '<input type="range" class="cd-n" min="2" max="12" step="1"></label>' +
    '<span class="cd-head">Fixed-size chunks</span><div class="cd-row cd-fixed"></div>' +
    '<span class="cd-head">Word-based chunks (split after spaces)</span><div class="cd-row cd-words"></div>' +
    '<p class="cd-stats"></p>';

  var q = function (c) { return root.querySelector(c); };
  var textIn = q(".cd-text"), nIn = q(".cd-n");
  var encoder = window.TextEncoder ? new TextEncoder() : null;
  textIn.value = TEXT;
  nIn.value = 4;

  function draw(target, parts) {
    target.textContent = "";
    parts.forEach(function (part, i) {
      var span = document.createElement("span");
      span.className = "cd-chip";
      span.style.background = CHIP[i % CHIP.length];
      span.textContent = part.replace(/ /g, "\u2423");
      target.appendChild(span);
    });
  }

  function render() {
    var text = textIn.value, chars = Array.from(text), n = +nIn.value, fixed = [];
    for (var i = 0; i < chars.length; i += n) fixed.push(chars.slice(i, i + n).join(""));
    var words = text.match(/\S+\s*|\s+/g) || [];
    q(".cd-nval").textContent = n;
    draw(q(".cd-fixed"), fixed);
    draw(q(".cd-words"), words);
    var bytes = encoder ? " (" + encoder.encode(text).length + " bytes)" : "";
    q(".cd-stats").textContent = chars.length + " characters" + bytes + " \u2192 " +
      fixed.length + " fixed-size chunks, or " + words.length + " word chunks.";
  }

  textIn.addEventListener("input", render);
  nIn.addEventListener("input", render);
  render();
})();
