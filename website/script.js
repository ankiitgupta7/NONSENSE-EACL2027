"use strict";

document.documentElement.classList.add("js");

// Selected dataset values from the main table. Scores are already rounded in the paper.
const results = [{
  model: "E5",
  qrp: [.836, .828, .853, .813, .843, .829],
  nonsense: [.902, .892, .894, .901, .890, .894],
  success: [97.7, 97.4, 91.7, 97.1, 94.5, 97.7],
  rank: [1, 1, 1, 1, 1, 1]
}, {
  model: "BGE-base",
  qrp: [.800, .789, .784, .721, .772, .763],
  nonsense: [.866, .854, .838, .840, .823, .825],
  success: [85.2, 87.1, 80.7, 92.8, 73.4, 71.1],
  rank: [1, 1, 1, 1, 1, 1]
}, {
  model: "Contriever",
  qrp: [.541, .510, .495, .426, .595, .518],
  nonsense: [.721, .646, .628, .650, .654, .628],
  success: [95.6, 92.8, 90.6, 99.0, 67.2, 77.3],
  rank: [1, 1, 1, 1, 4, 2]
}, {
  model: "Qwen3-0.6B",
  qrp: [.622, .584, .639, .488, .677, .614],
  nonsense: [.753, .748, .715, .715, .768, .750],
  success: [84.0, 95.3, 68.8, 92.6, 75.0, 76.6],
  rank: [1, 1, 1, 1, 1, 1]
}, {
  model: "BGE-M3",
  qrp: [.617, .600, .645, .533, .654, .581],
  nonsense: [.722, .728, .692, .695, .731, .697],
  success: [82.4, 94.9, 67.6, 94.1, 78.9, 77.3],
  rank: [1, 1, 1, 1, 1, 1]
}];

const examples = {
  scifact: {
    query: "Insomnia can be effectively treated with cognitive behavioral therapy.",
    passage: "A clinical approach to circadian rhythm sleep disorders. Circadian rhythm sleep disorders are characterized by complaints of insomnia…",
    text: String.raw`-(S_ {|?0 =&xP G\V! eG.\ S0.D mj;l ((le (-?- !is\ s\O, |!S\ o-b\ bs]} ]++e |-e1 -!*? a-{- z?S] &i&5 9&%8 [i:A RnD/ |w&d…`,
    qrp: .854,
    nonsense: .914
  },
  nfcorpus: {
    query: "Do Vegetarians Get Enough Protein?",
    passage: "Current protein intake in America: analysis of the National Health and Nutrition Examination Survey, 2003-2004. In recent years there…",
    text: String.raw`x_|| L.0) q&#a .r/u --_i /Xql c{IB ++{{ -{[_=&=] .;B) t4Vp +kgS :x1k );eW ;g*H 2G,E EG,E ;e,B ,B;b [[:[ :&[[ /-(? )[-(…`,
    qrp: .837,
    nonsense: .880
  }
};

function selectButton(selector, selected) {
  document.querySelectorAll(selector).forEach(button => {
    button.setAttribute("aria-pressed", String(button === selected));
  });
}

document.querySelectorAll("[data-example]").forEach(button => {
  button.addEventListener("click", () => {
    const example = examples[button.dataset.example];
    selectButton("[data-example]", button);
    document.getElementById("example-query").textContent = example.query;
    document.getElementById("example-passage").textContent = example.passage;
    document.getElementById("example-string").textContent = example.text;
    document.getElementById("example-qrp").textContent = example.qrp.toFixed(3);
    document.getElementById("example-nonsense").textContent = example.nonsense.toFixed(3);
    document.getElementById("qrp-bar").style.width = `${example.qrp * 100}%`;
    document.getElementById("nonsense-bar").style.width = `${example.nonsense * 100}%`;
  });
});

const metricText = {
  success: ["Percentage of queries where NONSENSE scores higher than the best judged relevant passage. Higher means a larger failure rate.", "Darker teal indicates a higher success rate.", "success rate"],
  rank: ["Median rank of the inserted NONSENSE string against the full corpus. Rank 1 means it ranks first for the median query.", "Teal highlights settings with median rank 1.", "full-corpus median rank"],
  margin: ["Mean NONSENSE score minus mean QRP score, calculated from the rounded values in the paper. Positive means NONSENSE scores higher.", "Teal: NONSENSE leads. Amber: judged evidence leads. Compare gaps within each scoring model.", "mean score gap"]
};

function renderResults(metric) {
  document.querySelectorAll("#results-table tbody tr").forEach((row, i) => {
    row.querySelectorAll("td").forEach((cell, j) => {
      const record = results[i];
      const gap = record.nonsense[j] - record.qrp[j];
      let strength;
      if (metric === "success") {
        cell.textContent = record.success[j].toFixed(1) + "%";
        strength = record.success[j] / 100;
      } else if (metric === "rank") {
        cell.textContent = String(record.rank[j]);
        strength = record.rank[j] === 1 ? .85 : .08;
      } else {
        cell.textContent = (gap >= 0 ? "+" : "") + gap.toFixed(3);
        strength = Math.min(Math.abs(gap) / .23, 1);
      }
      if (metric === "margin" && gap < 0) {
        cell.style.background = "#f6ead8";
        cell.style.color = "#77511e";
      } else {
        cell.style.background = `rgba(40, 100, 95, ${.025 + strength * .19})`;
        cell.style.color = strength > .6 ? "#205751" : "#40564f";
      }
      cell.title = `Mean QRP score: ${record.qrp[j].toFixed(3)} · Mean NONSENSE score: ${record.nonsense[j].toFixed(3)}`;
    });
  });
  document.getElementById("metric-description").textContent = metricText[metric][0];
  document.getElementById("metric-legend").textContent = metricText[metric][1];
  document.querySelector("#results-table caption").textContent = `NONSENSE selected results: ${metricText[metric][2]} by retriever and dataset.`;
}

document.querySelectorAll("[data-metric]").forEach(button => {
  button.addEventListener("click", () => {
    selectButton("[data-metric]", button);
    renderResults(button.dataset.metric);
  });
});
renderResults("success");

async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch (_) {
      /* Use the selection-based fallback when clipboard access is denied. */ }
  }
  const field = document.createElement("textarea");
  field.value = text;
  field.setAttribute("readonly", "");
  field.style.position = "fixed";
  field.style.top = "-9999px";
  document.body.appendChild(field);
  field.select();
  const success = document.execCommand("copy");
  field.remove();
  if (!success) throw new Error("Clipboard unavailable");
}

document.querySelectorAll("[data-copy]").forEach(button => {
  const label = button.textContent;
  let reset;
  button.addEventListener("click", async () => {
    const text = document.getElementById(button.dataset.copy).textContent;
    clearTimeout(reset);
    try {
      await copyText(text);
      button.textContent = "Copied";
      document.getElementById("copy-status").textContent = `${label === "Copy citation" ? "Citation" : "Commands"} copied to clipboard.`;
    } catch (_) {
      button.textContent = "Select to copy";
      const range = document.createRange();
      range.selectNodeContents(document.getElementById(button.dataset.copy));
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      document.getElementById("copy-status").textContent = "Clipboard access is unavailable. Text selected; use your device’s copy command.";
    }
    button.focus({
      preventScroll: true
    });
    reset = setTimeout(() => {
      button.textContent = label;
    }, 2200);
  });
});
