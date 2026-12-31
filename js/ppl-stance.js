// PPL stance score. 0 = denies belief or states fear, 1 = affirms belief or denies fear.
// Port of ppl/stance.py: same patterns, same order. Needs js/ppl-belief.js. No other dependency.
// Scores text, never a person. Not a fact check.
(function (root) {
  "use strict";
  var B = typeof module !== "undefined" && module.exports ? require("./ppl-belief.js") : root.PPLBelief;
  var REACH = 3; // words between a denial word and its belief or fear word, at most
  var BELIEF_WORD = /^(believ|belief|faith(?!less)|trust(?!ee)|hop(?:e|ing)|confiden)[a-z]*$/;
  var BELIEF_VERB = /^(?:believ(?:e|ed|es|eth|est)|trust(?:s|ed|eth|est)?|hope(?:s|d|th|st)?)$/;
  var FEAR_WORD = /^(?:fear(?:s|ed|eth|est|ing|ful)?|afraid|scared|frightened|affrighted|terrified|terrors?|dread(?:s|ed|ing)?|dismayed)$/;
  var FEAR_VERB = /^(?:fear|dread)(?:s|ed|eth|est)?$/;
  var GRAMMAR = /^(?:not|never|no|cannot|neither|nor|none|nobody)$/;
  var LEXICAL = /^(?:without|los(?:t|e|es|ing)|stop(?:s|ped|ping)?|ceas(?:e|es|ed|ing)|refus(?:e|es|ed|ing)|doubt(?:s|ed|ing)?)$/;
  var PRONOUN = /^(?:him|them|it|me|us|you|ye|thou|thee|they|he|she|we|i|her)$/;
  var STEM = { believ: "believe", belief: "believe", faith: "faith", trust: "trust", hope: "hope", hoping: "hope", confiden: "confidence" };
  var CLAUSE = /[.,;:!?()\[\]"\u201c\u201d\u2014\n]|--|\b(?:but|because|though|although|while)\b/i;
  var CONTRACTED = /\b(ca|wo|sha|[a-z]+)n['\u2019]t\b/gi;
  var FULL = { ca: "can", wo: "will", sha: "shall" };

  function has(o, k) { return Object.prototype.hasOwnProperty.call(o, k); }
  function isDoubt(t) { return t.indexOf("doubt") === 0; }
  function isBelief(t) { return BELIEF_WORD.test(t); }

  function tokens(clause) {
    return B.features(clause.replace(CONTRACTED, function (_, a) {
      var k = a.toLowerCase();
      return (has(FULL, k) ? FULL[k] : a) + " not";
    }));
  }

  // [position of "not"] when it stands right after the verb at i, with 0 or 1 pronoun between; else [].
  function after(toks, i, verb) {
    if (!verb.test(toks[i])) return [];
    var k = i + 1 < toks.length && PRONOUN.test(toks[i + 1]) ? i + 2 : i + 1;
    return toks[k] === "not" && toks[k + 1] !== "only" ? [k] : [];
  }

  // null, or {position: true} for the denial words of a clause that denies belief or (if fear) fear.
  function denial(toks, fear) {
    var used = {}, denied = false;
    toks.forEach(function (t, i) {
      var doubt = isDoubt(t), afraid = fear && FEAR_WORD.test(t), grammar = [], lexical = [], j;
      if (!doubt && !afraid && !isBelief(t)) return;
      for (j = Math.max(0, i - REACH); j < i; j++) {
        if (toks[j + 1] === "only" || (afraid && toks.slice(j, i).some(isDoubt))) continue;
        if (GRAMMAR.test(toks[j])) grammar.push(j);
        if (LEXICAL.test(toks[j])) lexical.push(j);
      }
      if (doubt) lexical.push(i);
      grammar = grammar.concat(after(toks, i, BELIEF_VERB));
      if (afraid) {
        grammar = grammar.concat(after(toks, i, FEAR_VERB).filter(function (k) {
          return toks[k + 1] !== "god" && !(toks[k + 1] === "the" && toks[k + 2] === "lord");
        }));
      }
      if ((grammar.length > 0) !== (lexical.length > 0)) {
        grammar.concat(lexical).forEach(function (k) { used[k] = true; });
        denied = true;
      }
    });
    return denied ? used : null;
  }

  function stanceTokens(text) {
    var out = [], denied = false, all = B.features(text), fear = all.indexOf("fearnot") < 0;
    String(text).split(CLAUSE).forEach(function (clause) {
      var toks = tokens(clause), used = denial(toks, fear);
      if (!used) return;
      denied = true;
      var rest = toks.filter(function (_, j) { return !used[j]; });
      out = out.concat(rest);
      if (!rest.some(isBelief) && Object.keys(used).some(function (j) { return isDoubt(toks[j]); })) out.push("trust");
    });
    return { tokens: denied ? out : all, denied: denied };
  }

  function knownForm(t, weights) {
    if (has(weights, t)) return t;
    if (FEAR_WORD.test(t)) return "afraid";
    var m = BELIEF_WORD.exec(t);
    return m ? STEM[m[1]] : t;
  }

  function stanceScore(text, weights) {
    var s = stanceTokens(text), total = 0, n = 0;
    if (!s.denied) return { score: B.beliefScore(text, weights).score, denied: false };
    s.tokens.forEach(function (t) {
      var k = knownForm(t, weights);
      if (has(weights, k)) { total += weights[k]; n++; }
    });
    return { score: 1 / (1 + Math.exp(n ? total / n : 0)), denied: true };
  }

  var api = { stanceTokens: stanceTokens, stanceScore: stanceScore };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PPLStance = api;
})(typeof self !== "undefined" ? self : this);
