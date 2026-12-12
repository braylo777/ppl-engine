// PPL-3.0 Belief score. Scale: 0 = Fear = FALSE, 1 = Belief = TRUE.
// Port of ppl/belief.py: same patterns, same order of sums. No dependencies.
// The score measures closeness to Scripture's own belief and fear passages. It is not a fact check.
(function (root) {
  "use strict";
  var WS = "[ \\t\\n\\r\\f\\v]+";
  var POSSESSIVE = /['’][sS](?![A-Za-z])/g;
  // (^|[^A-Za-z]) stands in for Python's (?<![A-Za-z]); the captured character is put back.
  var FEAR_LORD = new RegExp("(^|[^A-Za-z])fear(?:eth|ed|est|ing)?" + WS + "(?:of" + WS + ")?(?:the" + WS + "lord|god)(?![A-Za-z])", "gi");
  var FEAR_NOT = new RegExp("(^|[^A-Za-z])(?:fear" + WS + "(?:ye" + WS + "|thou" + WS + ")?not(?!" + WS + "(?:the" + WS + "lord|god)(?![A-Za-z]))|(?:be" + WS + "not|not" + WS + "be)" + WS + "afraid)(?![A-Za-z])", "gi");
  var WORD = /[A-Za-z]+/g;
  var SPACES = /[\u00a0\u2000-\u200b\u202f\u3000]/g; // no-break and wide spaces -> plain space

  function features(text) {
    var t = String(text).replace(SPACES, " ").replace(POSSESSIVE, "");
    t = t.replace(FEAR_LORD, "$1 fearlord ");
    t = t.replace(FEAR_NOT, "$1 fearnot ");
    return (t.match(WORD) || []).map(function (w) { return w.toLowerCase(); });
  }

  function beliefScore(text, weights) {
    var toks = features(text), known = [], total = 0, best = {}, i;
    for (i = 0; i < toks.length; i++) {
      if (Object.prototype.hasOwnProperty.call(weights, toks[i])) known.push([toks[i], weights[toks[i]]]);
    }
    for (i = 0; i < known.length; i++) { total += known[i][1]; best[known[i][0]] = known[i][1]; }
    var mean = known.length ? total / known.length : 0;
    var top = Object.keys(best).map(function (k) { return [k, best[k]]; })
      .sort(function (a, b) { return Math.abs(b[1]) - Math.abs(a[1]) || (a[0] < b[0] ? -1 : 1); })
      .slice(0, 5);
    return {
      score: 1 / (1 + Math.exp(-mean)),
      coverage: toks.length ? known.length / toks.length : 0,
      words: toks.length,
      known: known.length,
      top: top,
    };
  }

  var api = { features: features, beliefScore: beliefScore };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PPLBelief = api;
})(typeof self !== "undefined" ? self : this);
