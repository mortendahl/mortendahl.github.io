/*
 * Handwritten figures written in TeX.
 *
 * On posts with handwritten figures (`handwritten: true`), display math is a figure: it's drawn in the
 * handwriting font, while MathJax still does the layout: superscripts, subscripts, aligned "=" signs,
 * matrices and so on. Colors from \class{math-...}{...} are kept. Inline math, and display math that
 * contains \class{no-handwritten}{...}, stay in MathJax's own style. The filter marks each figure's math
 * element with class "hw", which css/handwritten-mathjax.css styles.
 *
 * Used by the browser during `make serve` (see _includes/mathjax.html) and by
 * _scripts/prerender-math.js during `make build`, so that both render figures the same way:
 * - `filter` is a MathJax TeX post-filter: it swaps each identifier, number and operator in the parsed
 *   formula for a text node, which MathJax draws in the surrounding font;
 * - `setFigureMetrics` tells MathJax the handwriting font's x-height, which it scales the layout to.
 */
(function (root) {
  // operators get a class so css/handwritten-mathjax.css can space them like the drawings
  var OPERATOR_CLASS = {
    '=': 'hw-rel', '≡': 'hw-rel',
    '+': 'hw-bin', '−': 'hw-bin', '-': 'hw-bin', '⋅': 'hw-bin', '·': 'hw-bin',
    ',': 'hw-punct'
  };
  // the handwriting font has the middle dot but not the math dot operator that \cdot produces
  var REPLACE = { '⋅': '·' };

  // Height of the handwriting font's lowercase letters, as a fraction of its size. MathJax scales the
  // layout to the x-height of the surrounding font; the 0.365 that browsers read from Indie Flower's
  // font file is smaller than its letters (0.48), which leaves too little room in brackets and rows.
  var X_HEIGHT = 0.48;

  // more room between the rows of derivations (\begin{aligned}) than MathJax's default, like the drawings
  var DERIVATION_ROW_SPACING = '0.9em';

  // Figures are drawn a little larger than the text around them, like the drawings, and one-line
  // figures (no derivation, matrix or vector) larger still, so that a lone equation stands out.
  var FIGURE_SIZE = 1.1;
  var ONE_LINE_FIGURE_SIZE = 1.5;

  var FIGURE_CLASS = 'hw';
  var OPT_OUT_CLASS = 'no-handwritten';

  function hasClass(node, name) {
    var classes = node.attributes && node.attributes.getExplicit('class');
    return typeof classes === 'string' && classes.split(/\s+/).indexOf(name) >= 0;
  }

  // Display math is a figure, unless \class{no-handwritten}{...} appears anywhere in it.
  function isFigure(math, root) {
    if (!math.display || !root) return false;
    var optedOut = false;
    root.walkTree(function (node) { if (hasClass(node, OPT_OUT_CLASS)) optedOut = true; });
    return !optedOut;
  }

  // Brackets that grow with their contents (\left[, matrices) and arrows are drawn by MathJax, which
  // builds them from pieces of its own font: as handwritten text they couldn't stretch.
  function isStretchyOrArrow(mo) {
    var text = mo.getText();
    var code = text.length === 1 ? text.charCodeAt(0) : 0;
    var arrow = (code >= 0x2190 && code <= 0x21FF) || (code >= 0x27F0 && code <= 0x27FF) || (code >= 0x2900 && code <= 0x297F);
    return arrow || mo.attributes.getExplicit('stretchy') === true || mo.attributes.getExplicit('fence') === true;
  }

  function filter(args) {
    var data = args.data;
    if (!isFigure(args.math, data.root)) return;
    var classes = data.root.attributes.getExplicit('class');
    data.root.attributes.set('class', classes ? classes + ' ' + FIGURE_CLASS : FIGURE_CLASS);
    var oneLine = true;
    data.root.walkTree(function (node) { if (node.isKind('mtable')) oneLine = false; });
    data.root.attributes.set('mathsize', ((oneLine ? ONE_LINE_FIGURE_SIZE : FIGURE_SIZE) * 100) + '%');
    var tokens = [];
    data.root.walkTree(function (node) {
      // spacing set here, unlike in CSS, is accounted for by MathJax when it sizes brackets;
      // derivations are display style, matrices and arrays aren't, so they keep their spacing
      var display = node.isKind('mtable') && node.attributes.getExplicit('displaystyle');
      if (display === true || display === 'true') node.attributes.set('rowspacing', DERIVATION_ROW_SPACING);
      if (node.isKind('mi') || node.isKind('mn')) tokens.push(node);
      else if (node.isKind('mo') && !isStretchyOrArrow(node)) tokens.push(node);
    });
    tokens.forEach(function (token) {
      var text = token.getText();
      if (!text) return;
      var mtext = data.nodeFactory.create('token', 'mtext', {}, REPLACE[text] || text);
      // keep the symbol's own attributes, such as the color class that \class{math-green}{x} puts
      // on a single symbol, but not its font variant, so it's drawn in the handwriting font
      var attributes = token.attributes.getAllAttributes();
      Object.keys(attributes).forEach(function (name) {
        if (name !== 'mathvariant') mtext.attributes.set(name, attributes[name]);
      });
      var classes = [attributes['class'], token.isKind('mo') && OPERATOR_CLASS[text]].filter(Boolean);
      if (classes.length) mtext.attributes.set('class', classes.join(' '));
      token.parent.replaceChild(mtext, token);
    });
  }

  // For a figure, use the handwriting font's x-height instead of the one MathJax measured or, at build
  // time, assumed, so that MathJax spaces the handwriting as it is drawn. (The figure's size is set
  // with mathsize in the filter above.) Call after MathJax has computed the metrics and before it
  // typesets.
  function setFigureMetrics(item, outputJax) {
    if (!isFigure(item, item.root)) return;
    var m = item.metrics;
    item.setMetrics(m.em, m.em * X_HEIGHT, m.containerWidth, X_HEIGHT / outputJax.font.params.x_height);
  }

  var api = {
    filter: filter,
    // Run before MathJax's own clean-up filters (priorities -6 to -1), which among other things mark
    // each node with its script level: that's what makes text in superscripts and subscripts smaller.
    priority: -10,
    setFigureMetrics: setFigureMetrics
  };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.HandwrittenMath = api;
})(this);
