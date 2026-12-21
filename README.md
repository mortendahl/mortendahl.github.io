# Blog

## Running locally

Start a Jekyll container (on host):

```sh
./docker.sh
```

This builds an image from `Dockerfile` (the `jekyll/jekyll` image plus npm) and starts it. Docker caches the image, so only the first run is slow.

Then in the container:

```sh
make install
make serve
```

The site is served at http://localhost:4000. Use `make serve-drafts` instead to include drafts.

`make install` also runs `npm install` when npm is available. Node is used to render math for publishing (see "Rendering" below) and to rebuild the theme's CSS. Without npm, `make serve` still works, but `make build` and `make preview` don't.

To check the site as it would be published, with math rendered into the pages, run:

```sh
make preview
```

This runs `make build` and serves the result at http://localhost:4000 without rebuilding, so rerun it after changes. Use `make build` alone to only build into `_site/`.

The Gemfile uses the `github-pages` gem, so the local build uses the same gem versions as GitHub Pages.

### Publishing

The GitHub Actions workflow in `.github/workflows/pages.yml` runs `make build` on every push to any branch, so a TeX error fails that branch's build, and publishes the result on GitHub Pages when the push is to `master`. For that, the repository's Pages source must be "GitHub Actions" (Settings > Pages > Build and deployment). With it on "Deploy from a branch", GitHub builds `master` itself instead, with the math rendered in the browser, and the workflow's deploy step fails.

## Math

MathJax is loaded only on pages that ask for it. Add `mathjax: true` to a post's front matter, then write TeX between `$$ ... $$` (inline or as its own paragraph) or `$ ... $` (inline).

### Rendering

Math is rendered in one of two ways, both using MathJax 4.1.3's CHTML output (HTML and CSS, with MathJax's own web fonts) and the same settings:

- `make serve` (development): MathJax renders the math in the browser, so changes show up as soon as you save. GitHub Pages' own build from a branch would also work this way.
- `make build` and `make preview` (production, and what the site is published with): Jekyll builds with `_config.prerender.yml` added, which leaves out the MathJax script, then `_scripts/prerender-math.js` renders the math into each page, with hidden MathML for screen readers. Readers don't load or run MathJax, only its fonts, and math shows even with JavaScript off. A TeX error, including an undefined macro, fails the build instead of showing up in red on the page.

The settings (TeX delimiters, a post's `mathjax_macros`, where MathJax's fonts are, and whether the page has handwritten math) are written once into each math page by `_includes/mathjax.html`, and both ways read them from there. On posts with `handwritten: true`, both also draw display math as handwritten figures (see "Handwritten figures"); everything else is plain MathJax.

The RSS feed (`feed.xml`) isn't rendered, and feed readers don't run MathJax, so math would show as raw TeX there. Instead, the feed shows only each post's `description` (the summary every post has in its front matter, which the front page also shows), with a link to the post. This is set for the whole site in `_config.yml` (`feed: excerpt_only: true`), so new posts need nothing extra.

A post can define its own TeX macros under `mathjax_macros` in its front matter, written without the leading backslash and in single quotes so YAML keeps the backslashes, e.g. `x: '\class{math-green}{x}'` lets the post write `\x` for a green x. A macro with arguments is a list of the definition and the number of arguments, e.g. `arr: ['\mathrel{\class{math-#1}{\longmapsto}}', 1]` lets the post write `\arr{blue}` for a blue arrow.

### Colors

Math is colored with CSS classes, `\class{math-blue}{...}` in TeX and `class="math-blue"` in handwritten SVG diagrams, so the shades are defined once in `css/colors.css` and are the same in every post and figure. They're the colors of the original hand-drawn equation images, slightly darkened, and are used by role:

- `math-blue`: fixed public parameters, such as the modulus and generator ($$n$$ and $$g$$ in Paillier).
- `math-green` and `math-brown`: a first and a second value that the explanation keeps apart, such as plaintexts $$x_1$$ and $$x_2$$.
- `math-red` and `math-orange`: a first and a second piece of randomness, such as $$r_1$$ and $$r_2$$.
- `math-purple`: a third value, such as the combined randomness $$t = r \cdot s$$ in Paillier.

In a post about several parties, such as secure aggregation, the colors instead tell the parties apart.

Color only what helps the explanation, and give a symbol the same color everywhere in a post.

### Handwritten figures

On a post with `handwritten: true` in its front matter, derivations and all other display math (math shown on its own line) are drawn as handwritten figures, in the Indie Flower font and styled like the original drawings. Math inside sentences stays plain MathJax. That loads the handwriting font (`css/handwritten.css`), the styles for diagrams (`css/handwritten-svg.css`) and, unless handwritten math is turned off (see below), the styles and code that draw math in the handwriting font (`css/handwritten-mathjax.css` and `js/handwritten-mathjax.js`). The font is self-hosted in `assets/fonts/indie-flower/` (SIL Open Font License).

Write an equation, derivation, vector or matrix in TeX as display math, in `$$ ... $$` on lines of its own with a blank line before and after, using the post's color macros like the rest of its math:

```tex
$$
\begin{aligned}
\mathsf{enc}(\xa, \r) \cdot \g^{\xb} &= (\g^{\xa} \cdot \r^{\n}) \cdot \g^{\xb} \\
&= \g^{\xa + \xb} \cdot \r^{\n} \quad = \mathsf{enc}(\xa + \xb, \r)
\end{aligned}
$$
```

To show one equation as plain MathJax instead, wrap it in `\class{no-handwritten}{...}`. No post needs this at the moment.

MathJax lays it out, and `js/handwritten-mathjax.js` draws every symbol in the handwriting font instead of MathJax's fonts, with two exceptions: brackets that grow with their contents (matrices, `\left[ ... \right]`) and arrows stay in MathJax's style, since they have to stretch. Exponents stack over subscripts as in typeset math ($$r_1^n$$). A one-line figure, with no derivation, matrix or vector, is drawn larger than the others so that it stands out (`ONE_LINE_FIGURE_SIZE`). Put a note such as "where t = r · s" in `\class{hw-note}{...}` to make it smaller. See Paillier part 1 for derivations.

When a post shows the same values in many figures, define each once as a macro and build the figures from those. Secure Aggregation part 1 does this for its example: `\vect{blue}{s_{01}}{644\\280}` is a labeled blue vector, defined once as `\sab`, so a figure reads `\xa \arr{blue} \saa , \sab , \sac`. See its front matter for the helpers (labeled vectors, colored arrows, weights, bracketed columns).

Figures are centered and scroll sideways on their own when they're wider than the column, such as on phones; the page itself doesn't.

Keep spacing out of CSS: MathJax sizes brackets from its own layout, so padding added with CSS makes contents stick out of them. Use TeX instead, such as `\\[0.6em]` for more room after a row. Derivations (`\begin{aligned}`) already get extra room between rows.

### Diagrams

Diagrams that aren't equations are SVG files in `_includes/diagrams/`, in a folder named like the post's folder in `assets/` (`paillier/`, `sda/`), put into the post inline. Handwritten diagrams, such as the network in Secure Aggregation part 1, go in a `<div class="hw-svg">`, so that they use the handwriting font and the math colors:

```html
<div class="hw-svg" style="max-width: 400px">{% include diagrams/sda/network.svg %}</div>
```

`max-width` sets how wide the diagram is drawn; text and lines scale with it. The styles are in `css/handwritten-svg.css`.

Other diagrams, such as the plaintexts and ciphertexts in Paillier part 1, set their fonts and colors on each element and go in a plain `<div>`.

The files can be edited by hand or in [Inkscape](https://inkscape.org/). Inkscape doesn't load the site's styles, so it shows handwritten diagrams in black and in another font, and labels may look a little off; check the result with `make serve`. When editing:

- In handwritten diagrams, color an element with its class (`class="line math-blue"`, `class="math-green"`), in Inkscape's XML editor (Edit > XML Editor). Don't use Inkscape's color picker: it writes a fixed color that overrides the class.
- In handwritten diagrams, give a line the class `line` and the arrowhead `marker-end="url(#secagg-arrow)"`. There's one arrowhead per diagram, and it takes the color of its line.
- Give each diagram's arrowhead its own name, such as `secagg-arrow` and `paillier-arrow`: all diagrams on a page share one set of names.
- Save with File > Save As, as "Plain SVG". Inkscape's own format adds markup the site doesn't need.
- Keep the file free of blank lines: the post's Markdown would end the diagram at the first one.

### Turning off handwritten math

To fall back to plain MathJax, set `handwritten_mathjax: false` in `_config.yml`. Figures then render as ordinary MathJax display math, from the same TeX and in the same colors, and no code that relies on MathJax internals runs, in `make serve` or `make build`. Diagrams stay handwritten SVG, and nothing in the posts needs to change.

This works because the handwriting is a separate layer on top of standard TeX. To keep it that way, write figures in standard TeX with `\class{...}` for colors, as now; the only handwriting-specific markup is `\class{hw-note}{...}`, which in plain MathJax just shows at normal size, and `\class{no-handwritten}{...}`, which then does nothing.

Turn it off if a MathJax upgrade breaks the handwritten figures (see "Pinned MathJax version"). Plain MathJax is configured with documented options only, so for a newer 4.x version it should keep working as is.

### Code or math?

The blog is code-first: use backticks when pointing at the code, and MathJax when stating something about the values. The test is "would I copy this into the Python code?" If yes, use backticks.

1. Backticks for anything from the post's code: functions, variables, attributes and expressions that run as written, e.g. `add_cipher`, `ek.nn`, `c == enc(ek, x, r)`.
2. MathJax for notation Python can't express directly or expresses badly: modular inverses and powers ($$x^{-1}$$, $$r^n$$), sets ($$\mathbb{Z}_n^*$$), magnitudes ($$2^{2048}$$), indexed families ($$r_1, r_2$$), and derivations where `=` means "equals" rather than assignment or `==`.
3. Never mix the two within one expression or statement; pick one form for all of it.
4. When math describes something the code implements, link them once, e.g. "the order of $$n$$, i.e. $$(p - 1)(q - 1)$$ (`order_of_n` in the code)".
5. A name mentioned on its own in the prose keeps the same form throughout the post. Math names use the same letter and case as the code, so a fixed constant `Q` is $$Q$$ while a function argument `q` that is still being searched for is $$q$$. A name with a meaning in the math (such as $$n$$, $$x$$ or $$T$$) is always math, and a name that only exists in the code (such as `ek.nn`, `A_values` or `omega4`) is always code. Code expressions can still contain math names, e.g. `pow(r, ek.n, ek.nn)`, and vice versa.
6. Stick to one form per sentence where possible. If a sentence needs both, move the code part into its own sentence ("In the code this is `A_values[i]`."). A short parenthetical link as in rule 4 is fine.
7. When in doubt, use backticks.
8. Colors only appear in math and handwritten figures, and follow the roles under "Colors" above. Code is never colored.

The difference between the two forms is visible on its own: in code you call `enc(ek, x, r)`, while in math the key is dropped and it's $$\mathsf{enc}(x, r)$$; likewise `*` vs $$\cdot$$, `==` vs $$=$$, and `r1` vs $$r_1$$.

### Self-hosting

MathJax is self-hosted in `js/mathjax/` (version in `js/mathjax/VERSION`), with only the parts the site uses:

- `startup.js`, which the page loads, and `core.js`;
- TeX input (`input/tex.js`), with all TeX extensions in `input/tex/extensions/`, which MathJax loads when a post first uses one;
- HTML output (`output/chtml.js`), and hidden MathML for screen readers (`a11y/assistive-mml.js`);
- the New Computer Modern math font in `fonts/mathjax-newcm-font/`.

`_includes/mathjax.html` loads these by name instead of MathJax's all-in-one `tex-chtml.js`, which also has a menu and speech and braille output. The build doesn't use those, and they also change the layout, so the browser would render differently from the build. A page downloads only the fonts it uses.

The handwriting font is self-hosted too, so math pages don't depend on any external service.

### Pinned MathJax version

MathJax is pinned to 4.1.3, and must be the same version in both places:

- `js/mathjax/`: the browser files and fonts, used by `make serve` (the version is in `js/mathjax/VERSION`);
- `package.json`: `@mathjax/src` and `@mathjax/mathjax-newcm-font`, used by `make build`, and `mathjax`, the browser files that `js/mathjax/` is copied from. All three at the same exact version, with no `^`.

The handwritten figures rely on MathJax internals that a new version may change. `js/handwritten-mathjax.js` adds a TeX post-filter that rewrites the parsed formula, and overrides the font metrics MathJax measured. `_scripts/prerender-math.js` and `_includes/mathjax.html` remove text and table widths MathJax wrote into the page. A stylesheet rule also depends on MathJax: `css/mathjax.css` keeps inline math from making lines taller, which only works while MathJax doesn't break lines inside inline math. So treat an upgrade as a small project rather than a file copy:

1. Update the three versions in `package.json` and run `npm install`. Replace the files in `js/mathjax/` with the same files from `node_modules/mathjax/` (and `LICENSE`), and `js/mathjax/fonts/mathjax-newcm-font/` with `chtml.js`, `chtml/dynamic/` and `chtml/woff2/` from `node_modules/@mathjax/mathjax-newcm-font/`. Update `js/mathjax/VERSION`.
2. Run `make build`: it fails on TeX errors, including errors from the filter.
3. Look at Paillier part 1 and Secure Aggregation part 1 with both `make serve` and `make preview`, and check that they look the same in both.

If the handwritten figures don't work with the new version and fixing them can wait, set `handwritten_mathjax: false` (see "Turning off handwritten math") and upgrade anyway.

## Third-party libraries

jQuery and Bootstrap are in `js/` and `css/`. The pages load the minified `.min` files, and the readable files next to them are from the same releases. To patch a library, edit the readable file and point `_includes/head.html` or `_includes/footer.html` at it instead of the `.min` file.

The theme's own CSS and JS are built from `less/clean-blog.less` and `js/clean-blog.js` with `grunt` (after `npm install`). To change styles or behaviour, edit those rather than the library files.
