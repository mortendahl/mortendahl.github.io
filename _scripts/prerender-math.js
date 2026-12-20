#!/usr/bin/env node
// Render the math in a built site at build time, so readers don't need to run MathJax.
//
// usage: node _scripts/prerender-math.js [site dir, default _site]
//
// Only pages that include _includes/mathjax.html (posts with `mathjax: true`) are touched. Their
// settings are read from the page's #mathjax-config block, the same settings MathJax uses in the
// browser during `make serve`. The math is rendered as HTML and CSS (MathJax's CHTML output, with
// its fonts self-hosted in js/mathjax/), with hidden MathML for screen readers, and the config block
// is removed. Any TeX error fails the build.
//
// On pages whose settings turn on handwritten figures ("handwritten": true, see _includes/mathjax.html),
// display math is drawn as handwritten figures by js/handwritten-mathjax.js, as in the browser. That's the
// only part that relies on MathJax internals; other pages, and all pages with `handwritten_mathjax: false`
// in _config.yml, are rendered with plain MathJax.

const fs = require('fs');
const path = require('path');
const SRC = path.dirname(require.resolve('@mathjax/src/cjs/mathjax.js'));
const { mathjax } = require(`${SRC}/mathjax.js`);
const { TeX } = require(`${SRC}/input/tex.js`);
const { CHTML } = require(`${SRC}/output/chtml.js`);
const { liteAdaptor } = require(`${SRC}/adaptors/liteAdaptor.js`);
const { RegisterHTMLHandler } = require(`${SRC}/handlers/html.js`);
const { AssistiveMmlHandler } = require(`${SRC}/a11y/assistive-mml.js`);
const { MathJaxNewcmFont } = require('@mathjax/mathjax-newcm-font/cjs/chtml.js');
require(`${SRC}/util/entities/all.js`); // HTML entities, so parsing pages needs no async loading
require(`${SRC}/util/asyncLoad/node.js`); // the font loads the data for some characters on demand

const CONFIG_BLOCK = /<script type="application\/json" id="mathjax-config">([\s\S]*?)<\/script>\s*/;

// The TeX packages the browser has (see _includes/mathjax.html): MathJax's defaults, and the extensions it
// loads when a post first uses one of their macros. Unlike in the browser, an undefined macro or a TeX error
// must fail the build, not render in red, so noundefined is left out (and require and autoload, which only
// load the others).
const DEFAULT_PACKAGES = ['base', 'ams', 'newcommand', 'textmacros', 'configmacros'];
const { AutoloadConfiguration } = require(`${SRC}/input/tex/autoload/AutoloadConfiguration.js`);
const PACKAGES = [...new Set([...DEFAULT_PACKAGES, ...Object.keys(AutoloadConfiguration.options.autoload)])];
for (const name of PACKAGES) {
  const dir = `${SRC}/input/tex/${name}`;
  const file = fs.readdirSync(dir).find(f => f.endsWith('Configuration.js'));
  require(`${dir}/${file}`);
}

const adaptor = liteAdaptor();
AssistiveMmlHandler(RegisterHTMLHandler(adaptor));

function htmlFiles(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap(entry => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return htmlFiles(full);
    return entry.name.endsWith('.html') ? [full] : [];
  });
}

async function renderPage(html) {
  const config = JSON.parse(html.match(CONFIG_BLOCK)[1]);
  const tex = new TeX({ ...config.tex, packages: PACKAGES });
  const chtml = new CHTML({ ...config.chtml, fontData: MathJaxNewcmFont });
  const doc = mathjax.document(html.replace(CONFIG_BLOCK, ''), { InputJax: tex, OutputJax: chtml });
  if (config.handwritten) await renderHandwritten(doc, tex, chtml);
  else await mathjax.handleRetriesFor(() => doc.render());

  const errors = [];
  for (const item of doc.math) {
    item.root.walkTree(node => {
      if (node.isKind('merror')) {
        errors.push(`${node.attributes.get('data-mjx-error') || 'TeX error'} in: ${item.math.trim()}`);
      }
    });
  }

  // MathJax copies each formula's TeX onto every part of it (data-latex), for its menu and explorer,
  // which the site doesn't load. Dropping them makes a math page about a fifth smaller.
  for (const item of doc.math) dropLatex(item.typesetRoot);

  adaptor.append(adaptor.head(doc.document), chtml.styleSheet(doc));
  const out = adaptor.doctype(doc.document) + '\n' + adaptor.outerHTML(adaptor.root(doc.document)) + '\n';

  // TeX that MathJax didn't recognize as math (e.g. unbalanced braces) would show up raw on the page
  const prose = adaptor.outerHTML(adaptor.body(doc.document))
    .replace(/<(pre|code|script|style)\b[\s\S]*?<\/\1>/g, '')
    .replace(/<[^>]*>/g, ' ');
  for (const raw of prose.match(/\\[([][^]{0,60}/g) || []) {
    errors.push(`unrendered TeX (unbalanced braces?) at: ${raw.replace(/\s+/g, ' ').trim()}`);
  }

  return { out, count: Array.from(doc.math).length, errors };
}

function dropLatex(node) {
  if (adaptor.kind(node) === '#text' || adaptor.kind(node) === '#comment') return;
  adaptor.removeAttribute(node, 'data-latex');
  for (const child of adaptor.childNodes(node)) dropLatex(child);
}

// Handwritten figures: the same steps as the browser does during `make serve` (see _includes/mathjax.html).
async function renderHandwritten(doc, tex, chtml) {
  const handwritten = require('../js/handwritten-mathjax.js');
  tex.postFilters.add(handwritten.filter, handwritten.priority);

  // MathJax scales math to the x-height of the surrounding font. Node can't measure it and assumes
  // half the font size, which is right for the body font (Lora); for handwritten figures, use the
  // handwriting font's, as the browser does.
  doc.findMath().compile().getMetrics();
  for (const item of doc.math) handwritten.setFigureMetrics(item, chtml);
  await mathjax.handleRetriesFor(() => doc.render());

  // Node can't measure fonts, so MathJax guessed the width of text in math: drop the guess and let
  // the browser size it from the real font, as the browser does (and the minimum widths of tables, such
  // as aligned derivations, which were computed from those guesses)
  const dropStyle = (tag, property) => {
    for (const node of adaptor.tags(adaptor.body(doc.document), tag)) {
      const style = (adaptor.getAttribute(node, 'style') || '')
        .replace(new RegExp(`(^|;)\\s*${property}:[^;]*;?`), '$1').trim();
      if (style) adaptor.setAttribute(node, 'style', style);
      else adaptor.removeAttribute(node, 'style');
    }
  };
  dropStyle('mjx-utext', 'width');
  dropStyle('mjx-mtable', 'min-width');
}

async function main() {
  const siteDir = process.argv[2] || '_site';
  let pages = 0;
  let equations = 0;
  let failed = false;

  for (const file of htmlFiles(siteDir)) {
    const html = fs.readFileSync(file, 'utf8');
    if (!CONFIG_BLOCK.test(html)) continue;
    const { out, count, errors } = await renderPage(html);
    for (const error of errors) console.error(`${path.relative(siteDir, file)}: ${error}`);
    failed = failed || errors.length > 0;
    fs.writeFileSync(file, out);
    pages += 1;
    equations += count;
  }

  console.log(`prerender-math: rendered ${equations} equations on ${pages} pages`);
  if (failed) {
    console.error('prerender-math: TeX errors found, see above');
    process.exit(1);
  }
}

main().catch(error => {
  console.error(error);
  process.exit(1);
});
